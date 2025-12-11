import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from tensorflow.keras.models import load_model
from tensorflow.keras.layers import Multiply, Permute, Reshape, Dense
from sklearn.preprocessing import MinMaxScaler
import os
from sklearn.metrics import classification_report, confusion_matrix, mean_squared_error, mean_absolute_error

# --- KONFIGURASI ---
DATA_FILENAME = 'btc_1h_data_2018_to_2025.csv'
MODEL_FILENAME = 'combine_model.keras'
SEQ_LEN = 60

st.set_page_config(page_title="BTC AI Viewer", layout="wide")
st.title("⚡ Bitcoin AI Predictor (Model: Bi-LSTM + Attention)")

# --- 1. DEFINISI CUSTOM LAYER ---
def attention_layer(inputs, time_steps):
    a = Permute((2, 1))(inputs)
    a = Reshape((inputs.shape[2], time_steps))(a)
    a = Dense(time_steps, activation='softmax')(a)
    a_probs = Permute((2, 1), name='attention_vec')(a)
    output_attention_mul = Multiply()([inputs, a_probs])
    return output_attention_mul

# --- 2. FUNGSI PROSES DATA (Fix Infinity) ---
def process_data_for_model(df):
    data = df.copy()
    data['Log_Ret'] = np.log(data['Close'] / data['Close'].shift(1).replace(0, np.nan))
    close_safe = data['Close'].replace(0, np.nan)
    data['Upper_Shadow'] = (data['High'] - data[['Close', 'Open']].max(axis=1)) / close_safe
    data['Lower_Shadow'] = (data[['Close', 'Open']].min(axis=1) - data['Low']) / close_safe
    vol_safe = data['Volume'].shift(1).replace(0, 1)
    data['Log_Vol'] = np.log(data['Volume'] / vol_safe)
    
    delta = data['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    loss = loss.replace(0, np.nan) 
    rs = gain / loss
    data['RSI'] = 100 - (100 / (1 + rs))
    data['RSI'] = data['RSI'].fillna(50)
    
    ema12 = data['Close'].ewm(span=12, adjust=False).mean()
    ema26 = data['Close'].ewm(span=26, adjust=False).mean()
    data['MACD_Norm'] = (ema12 - ema26) / close_safe
    data['Actual_Dir'] = (data['Close'].shift(-1) > data['Close']).astype(int)

    data.replace([np.inf, -np.inf], np.nan, inplace=True)
    data.dropna(inplace=True)
    return data

# --- 3. SEQUENCE ---
def create_sequences_for_prediction(data_scaled, seq_len):
    X = []
    for i in range(seq_len, len(data_scaled)):
        X.append(data_scaled[i-seq_len:i])
    return np.array(X)

# --- 4. LOAD MODEL & DATA ---
@st.cache_resource
def load_ai_model():
    if not os.path.exists(MODEL_FILENAME): return None
    return load_model(MODEL_FILENAME, custom_objects={'attention_layer': attention_layer})

@st.cache_data
def get_full_data_with_predictions():
    if not os.path.exists(DATA_FILENAME): return None
    df = pd.read_csv(DATA_FILENAME)
    
    col_map = {c.lower(): c for c in df.columns}
    rename_dict = {}
    if 'open time' in col_map: rename_dict[col_map['open time']] = 'Date'
    elif 'date' in col_map: rename_dict[col_map['date']] = 'Date'
    for c in ['Open', 'High', 'Low', 'Close', 'Volume']:
        if c.lower() in col_map: rename_dict[col_map[c.lower()]] = c
            
    df.rename(columns=rename_dict, inplace=True)
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values('Date').reset_index(drop=True)
    
    df_processed = process_data_for_model(df)
    feature_cols = ['Open', 'High', 'Low', 'Close', 'Volume', 'Log_Ret', 'Upper_Shadow', 'Lower_Shadow', 'Log_Vol', 'RSI', 'MACD_Norm']
    scaler = MinMaxScaler()
    data_scaled = scaler.fit_transform(df_processed[feature_cols])
    
    LIMIT_DATA = 20000 
    if len(data_scaled) > LIMIT_DATA:
        data_scaled_trimmed = data_scaled[-LIMIT_DATA:]
        df_final_view = df_processed.iloc[-LIMIT_DATA:].copy()
    else:
        data_scaled_trimmed = data_scaled
        df_final_view = df_processed.copy()

    X_input = create_sequences_for_prediction(data_scaled_trimmed, SEQ_LEN)
    df_view = df_final_view.iloc[SEQ_LEN:].copy().reset_index(drop=True)
    
    return df_view, X_input

# ==========================================
# LOGIKA UTAMA
# ==========================================

model = load_ai_model()
if model is None:
    st.error(f"❌ File model '{MODEL_FILENAME}' tidak ditemukan!")
    st.stop()

with st.spinner('Sedang memproses data...'):
    data_pack = get_full_data_with_predictions()

if data_pack is None:
    st.error(f"❌ File csv '{DATA_FILENAME}' tidak ditemukan!")
    st.stop()

df, X_input = data_pack

if 'predictions' not in st.session_state:
    with st.spinner('Model sedang memprediksi...'):
        preds = model.predict(X_input, verbose=0)
        st.session_state['predictions'] = preds[0].flatten()

# --- BAGIAN PENTING: MENGHITUNG KEYAKINAN (CONFIDENCE) ---
pred_probs = st.session_state['predictions']
df['prob_naik'] = pred_probs

# Logic: Kalau > 0.5 berarti NAIK, kalau < 0.5 berarti TURUN
df['pred_class'] = (df['prob_naik'] > 0.5).astype(int)
df['label'] = df['pred_class'].map({1: 'NAIK', 0: 'TURUN'})

# Logic Keyakinan: 
# Jika Naik (0.8) -> Keyakinan 80%
# Jika Turun (0.2) -> Keyakinan (1 - 0.2) = 80%
df['confidence'] = np.where(df['prob_naik'] > 0.5, df['prob_naik'], 1 - df['prob_naik'])

df['is_correct'] = df['pred_class'] == df['Actual_Dir']

# ==========================================
# TAMPILAN
# ==========================================

min_date = df['Date'].min().date()
max_date = df['Date'].max().date()

col_input, col_res = st.columns([1, 4])

with col_input:
    st.subheader("📅 Pilih Tanggal")
    selected_date = st.date_input("Tanggal:", value=max_date, min_value=min_date, max_value=max_date)
    
    # --- TAMBAHAN NOTE DI SINI ---
    st.markdown("---")
    st.info(
        """
        **ℹ️ Catatan Metodologi:**
        
        Hasil ini bukan prediksi sekaligus untuk 24 jam.
        
        Model melakukan **24x prediksi individu** (step-by-step). 
        Setiap jam, model melihat data historis sebelumnya untuk memprediksi harga 1 jam ke depan.
        """
    )

start_ts = pd.to_datetime(selected_date)
end_ts = start_ts + pd.Timedelta(hours=23, minutes=59)
day_df = df[(df['Date'] >= start_ts) & (df['Date'] <= end_ts)]

with col_res:
    if not day_df.empty:
        acc = day_df['is_correct'].mean()
        correct = day_df['is_correct'].sum()
        wrong = len(day_df) - correct
        avg_conf = day_df['confidence'].mean() 
        
        m1, m2, m3, m4 = st.columns(4)
        
        # --- TAMBAHAN TOOLTIP (help=...) ---
        # Ini akan muncul kalau mouse diarahkan ke angka/label metrik
        m1.metric("Akurasi Harian", f"{acc:.0%}", help="Persentase ketepatan prediksi dari total 24 jam pada hari ini.")
        m2.metric("Benar (Win)", f"{correct}", help="Jumlah jam dimana model menebak arah harga dengan benar.")
        m3.metric("Salah (Loss)", f"{wrong}", help="Jumlah jam dimana model salah menebak arah harga.")
        m4.metric("Avg Keyakinan", f"{avg_conf:.1%}", help="Rata-rata tingkat kepercayaan model (probabilitas) sepanjang hari ini.")

        # --- PLOT GRAFIK (Sama seperti sebelumnya) ---
        fig = go.Figure()
        
        # ... (Sisa kode plot grafik ke bawah SAMA PERSIS, tidak perlu diubah) ...

        # Garis Harga
        fig.add_trace(go.Scatter(
            x=day_df['Date'], y=day_df['Close'],
            mode='lines', name='Harga',
            line=dict(color='#2E86C1', width=2),
            hovertemplate='<b>Harga:</b> $%{y:,.2f}<extra></extra>'
        ))

        # Marker WIN (Hijau)
        correct_pts = day_df[day_df['is_correct'] == True]
        if not correct_pts.empty:
            fig.add_trace(go.Scatter(
                x=correct_pts['Date'], y=correct_pts['Close'],
                mode='markers', name='WIN (Benar)',
                marker=dict(symbol='triangle-up', color='#00E676', size=14, line=dict(width=1, color='black')),
                customdata=np.stack((
                    correct_pts['confidence'] * 100, # Pake kolom Confidence
                    correct_pts['label']
                ), axis=-1),
                hovertemplate=(
                    "<b>✅ PREDIKSI BENAR!</b><br>" +
                    "Harga: $%{y:,.2f}<br>" +
                    "Model Bilang: <b>%{customdata[1]}</b><br>" +
                    "Yakin: <b>%{customdata[0]:.2f}%</b><br>" + # Tampil Keyakinan
                    "<extra></extra>"
                )
            ))

        # Marker LOSS (Merah)
        wrong_pts = day_df[day_df['is_correct'] == False]
        if not wrong_pts.empty:
            fig.add_trace(go.Scatter(
                x=wrong_pts['Date'], y=wrong_pts['Close'],
                mode='markers', name='LOSS (Salah)',
                marker=dict(symbol='triangle-down', color='#FF1744', size=14, line=dict(width=1, color='black')),
                customdata=np.stack((
                    wrong_pts['confidence'] * 100, # Pake kolom Confidence
                    wrong_pts['label']
                ), axis=-1),
                hovertemplate=(
                    "<b>❌ PREDIKSI SALAH!</b><br>" +
                    "Harga: $%{y:,.2f}<br>" +
                    "Model Bilang: <b>%{customdata[1]}</b><br>" +
                    "Yakin: <b>%{customdata[0]:.2f}%</b><br>" + # Tampil Keyakinan
                    "<extra></extra>"
                )
            ))

        fig.update_layout(
            title=dict(text=f"Analisa AI: {selected_date.strftime('%d %B %Y')}", font=dict(size=20)),
            xaxis_title="Jam", yaxis_title="Harga (USD)",
            height=600, margin=dict(l=20, r=20, t=50, b=20),
            hovermode="closest", template="plotly_dark",
            legend=dict(orientation="h", y=1.02, x=0.5, xanchor="center")
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Tabel Data
        with st.expander("Lihat Data Detail"):
            # Kita tampilin kolom confidence, bukan prob_naik biar gak bingung
            show_cols = ['Date', 'Close', 'label', 'confidence', 'is_correct']
            st.dataframe(day_df[show_cols].style.format({'confidence': '{:.2%}', 'Close': '${:,.2f}'}))
            
    else:
        st.warning(f"Data tidak tersedia untuk tanggal {selected_date}.")

# ==========================================
# BAGIAN BAWAH: DASHBOARD ANALISIS DATASET
# ==========================================
st.markdown("---")
st.header("🔍 Bedah Dataset & Fitur (Feature Engineering)")

# Kita fokuskan 1 Tab dulu
# Buat Tabs biar rapi
tab1, tab2, tab3 = st.tabs(["📂 Dataset & Features", "📈 Training History", "✅ Evaluation Metrics"])

with tab1:
    # --- BAGIAN 1: DATA MENTAH ---
    st.subheader("1. Sampel Data Awal (Head)")
    st.caption("5 baris pertama dari data yang digunakan setelah preprocessing.")
    st.dataframe(df.head(), use_container_width=True)

    col_info1, col_info2 = st.columns(2)
    with col_info1:
        st.info(f"**Total Baris Data:** {len(df):,} baris")
    with col_info2:
        st.info(f"**Rentang Waktu:** {df['Date'].min().date()} s/d {df['Date'].max().date()}")

    # --- BAGIAN 2: PEMBAGIAN TRAIN vs TEST ---
    st.subheader("2. Simulasi Split Data (Train vs Test)")
    st.caption("Visualisasi bagaimana data dibagi untuk melatih model. Biasanya 80% untuk latihan (Train) dan 20% untuk ujian (Test).")
    
    # Asumsi Split 80:20 (Standar Deep Learning)
    split_idx = int(len(df) * 0.8)
    train_data = df.iloc[:split_idx]
    test_data = df.iloc[split_idx:]

    fig_split = go.Figure()
    
    # Plot Training Data (Biru)
    fig_split.add_trace(go.Scatter(
        x=train_data['Date'], y=train_data['Close'],
        mode='lines', name='Training Set (80%)',
        line=dict(color='#00B0FF', width=1.5)
    ))
    
    # Plot Testing Data (Oranye)
    fig_split.add_trace(go.Scatter(
        x=test_data['Date'], y=test_data['Close'],
        mode='lines', name='Testing Set (20%)',
        line=dict(color='#FF9100', width=1.5)
    ))

    fig_split.update_layout(
        title="Timeline Harga Bitcoin (Train vs Test Split)",
        xaxis_title="Tahun", yaxis_title="Harga (USD)",
        height=450, template="plotly_dark",
        legend=dict(orientation="h", y=1.1, x=0.5, xanchor="center")
    )
    st.plotly_chart(fig_split, use_container_width=True)

    # --- BAGIAN 3: FEATURE ENGINEERING ---
    st.subheader("3. Analisis Fitur Tambahan (Extra Features)")
    st.caption("Fitur-fitur turunan yang dibuat agar model lebih pintar membaca pola pasar.")

    # A. RSI & MACD (Indikator Tren & Momentum)
    col_f1, col_f2 = st.columns(2)
    
    with col_f1:
        st.markdown("**RSI (Relative Strength Index)**")
        st.caption("Mendeteksi Jenuh Beli (>70) atau Jenuh Jual (<30).")
        fig_rsi = go.Figure()
        fig_rsi.add_trace(go.Scatter(x=df['Date'], y=df['RSI'], line=dict(color='#E040FB', width=1)))
        # Garis batas 70 dan 30
        fig_rsi.add_hline(y=70, line_dash="dot", line_color="red", annotation_text="Overbought")
        fig_rsi.add_hline(y=30, line_dash="dot", line_color="green", annotation_text="Oversold")
        fig_rsi.update_layout(height=300, margin=dict(l=0, r=0, t=30, b=0), template="plotly_dark")
        st.plotly_chart(fig_rsi, use_container_width=True)

    with col_f2:
        st.markdown("**MACD Normalized**")
        st.caption("Mendeteksi perubahan momentum harga.")
        fig_macd = go.Figure()
        fig_macd.add_trace(go.Scatter(x=df['Date'], y=df['MACD_Norm'], fill='tozeroy', line=dict(color='#00E676', width=1)))
        fig_macd.add_hline(y=0, line_color="white", line_width=0.5)
        fig_macd.update_layout(height=300, margin=dict(l=0, r=0, t=30, b=0), template="plotly_dark")
        st.plotly_chart(fig_macd, use_container_width=True)

    # B. Log Return & Volatility (PENTING BUAT MODEL)
    st.markdown("**Logarithmic Return (Volatilitas)**")
    st.caption("Ini fitur paling penting. Model LSTM lebih suka data stasioner (naik-turun di sekitar angka 0) daripada harga mentah.")
    
    fig_log = go.Figure()
    fig_log.add_trace(go.Scatter(
        x=df['Date'], y=df['Log_Ret'],
        mode='lines', line=dict(color='#FFFF00', width=0.5),
        name='Log Return'
    ))
    fig_log.update_layout(
        height=300, template="plotly_dark",
        yaxis_title="Persentase Perubahan",
        margin=dict(l=0, r=0, t=30, b=0)
    )
    st.plotly_chart(fig_log, use_container_width=True)
    
# --- TAB 2: TRAINING HISTORY (KHUSUS MULTI-OUTPUT MODEL) ---
with tab2:
    st.header("📈 Performa Training (Multi-Output)")
    st.caption("Model ini belajar dua hal sekaligus: Arah Harga (Direction) dan Volatilitas (Volatility).")

    LOG_FILE = 'training_log.csv' 
    
    if os.path.exists(LOG_FILE):
        history_df = pd.read_csv(LOG_FILE)
        
        # --- 1. GRAFIK AKURASI ARAH (Paling Penting) ---
        st.subheader("1. Kemampuan Menebak Arah (Direction Accuracy)")
        st.markdown("Seberapa pintar model menebak **NAIK/TURUN**?")
        
        fig_acc = go.Figure()
        # Train
        fig_acc.add_trace(go.Scatter(
            y=history_df['out_dir_accuracy'], 
            mode='lines', name='Training Acc', line=dict(color='#00E676')
        ))
        # Validation
        fig_acc.add_trace(go.Scatter(
            y=history_df['val_out_dir_accuracy'], 
            mode='lines', name='Validasi Acc', line=dict(color='#FF1744', dash='dot')
        ))
        
        fig_acc.update_layout(
            height=400, template="plotly_dark",
            xaxis_title="Epoch", yaxis_title="Akurasi (0.0 - 1.0)",
            legend=dict(orientation="h", y=1.1)
        )
        st.plotly_chart(fig_acc, use_container_width=True)

        # --- 2. GRAFIK ERROR VOLATILITAS (MAE) ---
        col_vol1, col_vol2 = st.columns(2)
        
        with col_vol1:
            st.subheader("2. Error Volatilitas (MAE)")
            st.markdown("Seberapa meleset model menebak **besar pergerakan**?")
            
            fig_vol = go.Figure()
            fig_vol.add_trace(go.Scatter(y=history_df['out_vol_mae'], mode='lines', name='Train MAE', line=dict(color='cyan')))
            fig_vol.add_trace(go.Scatter(y=history_df['val_out_vol_mae'], mode='lines', name='Val MAE', line=dict(color='orange', dash='dot')))
            
            fig_vol.update_layout(height=350, template="plotly_dark", xaxis_title="Epoch", yaxis_title="Mean Absolute Error")
            st.plotly_chart(fig_vol, use_container_width=True)

        # --- 3. TOTAL LOSS ---
        with col_vol2:
            st.subheader("3. Total Loss System")
            st.markdown("Kombinasi error Arah + Volatilitas.")
            
            fig_loss = go.Figure()
            fig_loss.add_trace(go.Scatter(y=history_df['loss'], mode='lines', name='Total Train Loss', line=dict(color='white')))
            fig_loss.add_trace(go.Scatter(y=history_df['val_loss'], mode='lines', name='Total Val Loss', line=dict(color='gray', dash='dot')))
            
            fig_loss.update_layout(height=350, template="plotly_dark", xaxis_title="Epoch", yaxis_title="Loss")
            st.plotly_chart(fig_loss, use_container_width=True)

    else:
        st.error("⚠️ File 'training_log.csv' tidak ditemukan!")
        st.info("Jalankan kode `pd.DataFrame(history.history).to_csv('training_log.csv')` di notebook kamu, lalu upload filenya ke sini.")

# --- TAB 3: EVALUATION METRICS ---
with tab3:
    st.header("📝 Laporan Evaluasi Model (Multi-Output)")
    
    # --- 1. PERSIAPAN DATA EVALUASI ---
    # Kita butuh mengambil prediksi mentah lagi dari session state atau model
    # Karena model kamu multi-output, preds adalah list: [pred_arah, pred_volatilitas]
    
    if 'predictions' in st.session_state:
        # Asumsi preds sudah tersimpan di session_state saat start
        # Tapi karena bentuknya list, kita harus hati-hati mengambilnya
        # Kita run predict ulang sebentar khusus untuk X_input yang valid (biar aman)
        
        # Ambil data yang punya Target (Actual) yang valid (tidak NaN)
        # Kita harus hitung ulang Target Volatilitas Actual untuk perbandingan
        eval_df = df.copy()
        
        # Hitung Actual Volatility (Sesuai rumus notebook: Return 4 jam ke depan)
        # Note: Shift negatif (-4) artinya melihat ke masa depan
        eval_df['Actual_Vol'] = (eval_df['Close'].shift(-4) / eval_df['Close'] - 1).abs()
        
        # Hapus baris paling bawah yang tidak punya masa depan (NaN)
        eval_df = eval_df.dropna(subset=['Actual_Dir', 'Actual_Vol'])
        
        # Sesuaikan X_input agar panjangnya sama dengan eval_df
        # Karena kita drop beberapa baris terakhir, kita potong X_input
        limit_idx = len(eval_df)
        X_eval = X_input[:limit_idx]
        
        # Prediksi ulang untuk data evaluasi
        preds_eval = model.predict(X_eval, verbose=0)
        
        # Unpack hasil prediksi
        y_pred_probs = preds_eval[0].flatten() # Arah (Probabilitas)
        y_pred_vol = preds_eval[1].flatten()   # Volatilitas (Nilai)
        
        y_true_dir = eval_df['Actual_Dir'].values
        y_true_vol = eval_df['Actual_Vol'].values
        
        # Konversi Probabilitas ke Kelas (0 atau 1)
        y_pred_class = (y_pred_probs > 0.5).astype(int)

        # =========================================
        # BAGIAN A: EVALUASI ARAH (CLASSIFICATION)
        # =========================================
        st.subheader("A. Evaluasi Prediksi Arah (Direction)")
        st.caption("Seberapa akurat model menebak NAIK (1) atau TURUN (0)?")
        
        col_c1, col_c2 = st.columns([1, 2])
        
        with col_c1:
            # Confusion Matrix
            cm = confusion_matrix(y_true_dir, y_pred_class)
            
            fig_cm = go.Figure(data=go.Heatmap(
                z=cm,
                x=['Prediksi TURUN', 'Prediksi NAIK'],
                y=['Actual TURUN', 'Actual NAIK'],
                colorscale='Blues',
                text=cm,
                texttemplate="%{text}",
                showscale=False
            ))
            fig_cm.update_layout(
                title="Confusion Matrix", 
                width=300, height=300,
                margin=dict(l=10, r=10, t=40, b=10)
            )
            st.plotly_chart(fig_cm, use_container_width=True)
            
        with col_c2:
            # Classification Report
            report = classification_report(y_true_dir, y_pred_class, output_dict=True)
            report_df = pd.DataFrame(report).transpose()
            
            # Styling tabel biar cantik
            st.markdown("**Detailed Metrics:**")
            st.dataframe(
                report_df.style.background_gradient(cmap='Greens', subset=['f1-score', 'precision', 'recall'])
                               .format("{:.2%}")
            )
            
            st.info("""
            **Cara Baca:**
            * **Precision:** Kalau model bilang "Naik", seberapa sering itu beneran Naik?
            * **Recall:** Dari semua kejadian "Naik" di pasar, berapa banyak yang berhasil ditangkap model?
            * **F1-Score:** Rata-rata harmonis antara Precision dan Recall (Penting untuk data tidak seimbang).
            """)

        # =========================================
        # BAGIAN B: EVALUASI VOLATILITAS (REGRESSION)
        # =========================================
        st.markdown("---")
        st.subheader("B. Evaluasi Prediksi Volatilitas (Regression)")
        st.caption("Seberapa dekat tebakan besar pergerakan harga dengan aslinya?")
        
        # Hitung Metrics Error
        # MAE: Rata-rata kesalahan absolut (dalam desimal, misal 0.01 artinya beda 1%)
        mae = mean_absolute_error(y_true_vol, y_pred_vol)
        mse = mean_squared_error(y_true_vol, y_pred_vol)
        rmse = np.sqrt(mse)
        
        col_r1, col_r2, col_r3 = st.columns(3)
        col_r1.metric("MAE (Mean Absolute Error)", f"{mae:.5f}", help="Rata-rata selisih murni antara prediksi dan asli.")
        col_r2.metric("RMSE (Root Mean Sq Error)", f"{rmse:.5f}", help="Hukuman lebih besar untuk kesalahan yang fatal (outliers).")
        col_r3.metric("MSE (Mean Squared Error)", f"{mse:.6f}")
        
        # Plot Scatter: Prediksi vs Aktual
        # Kalau model sempurna, titik-titik akan membentuk garis diagonal lurus
        st.markdown("**Scatter Plot: Actual vs Predicted Volatility**")
        
        # Sampling data biar plot gak terlalu berat (ambil 500 data acak)
        if len(y_true_vol) > 500:
            idx = np.random.choice(len(y_true_vol), 500, replace=False)
            plot_true = y_true_vol[idx]
            plot_pred = y_pred_vol[idx]
        else:
            plot_true = y_true_vol
            plot_pred = y_pred_vol
            
        fig_reg = go.Figure()
        fig_reg.add_trace(go.Scatter(
            x=plot_true, y=plot_pred,
            mode='markers',
            marker=dict(color='orange', size=5, opacity=0.6),
            name='Data Point'
        ))
        
        # Garis Diagonal (Perfect Prediction)
        max_val = max(plot_true.max(), plot_pred.max())
        fig_reg.add_trace(go.Scatter(
            x=[0, max_val], y=[0, max_val],
            mode='lines',
            line=dict(color='white', dash='dash'),
            name='Ideal (Perfect)'
        ))
        
        fig_reg.update_layout(
            xaxis_title="Actual Volatility",
            yaxis_title="Predicted Volatility",
            template="plotly_dark",
            height=400,
            title="Sebaran Prediksi Volatilitas (Sample 500 Data)"
        )
        st.plotly_chart(fig_reg, use_container_width=True)
        
    else:
        st.warning("Data prediksi belum tersedia. Silakan jalankan model terlebih dahulu.")