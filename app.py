import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics.pairwise import cosine_similarity

# --- KOORDINASI HALAMAN WEB ---
st.set_page_config(page_title="Rekomendasi Menu Makanan", layout="wide")

st.title("Sistem Rekomendasi Menu Makanan Berdasarkan Kebutuhan Kalori Harian")
st.write("Aplikasi Prototipe Berbasis Web - Tugas Proyek Inovasi & Skripsi")
st.markdown("---")

# --- 1. MEMUAT DATASET ---
@st.cache_data
def load_data():
    df = pd.read_csv('Food_Nutrition_Dataset.csv')
    kolom_nutrisi = ['calories', 'protein', 'carbs', 'fat']
    scaler = MinMaxScaler()
    fitur_scaled = scaler.fit_transform(df[kolom_nutrisi])
    return df, scaler, fitur_scaled

try:
    df, scaler, fitur_scaled = load_data()
except FileNotFoundError:
    st.error("Waduh! File 'Food_Nutrition_Dataset.csv' belum dimasukkan ke dalam folder yang sama dengan app.py!")
    st.stop()

# --- 2. MEMBUAT SIDEBAR FORM INPUT ---
st.sidebar.header("Form Input Profil Fisik")

bb = st.sidebar.number_input("Berat Badan (KG):", min_value=30, max_value=200, value=70)
tb = st.sidebar.number_input("Tinggi Badan (CM):", min_value=100, max_value=250, value=170)
usia = st.sidebar.number_input("Usia (Tahun):", min_value=10, max_value=100, value=22)
gender = st.sidebar.selectbox("Jenis Kelamin:", ["Pria", "Wanita"])
aktivitas = st.sidebar.selectbox("Tingkat Aktivitas Harian:", ["Sangat Jarang", "Jarang", "Cukup", "Aktif", "Sangat Aktif"])
top_n = st.sidebar.slider("Jumlah Rekomendasi Menu:", min_value=5, max_value=20, value=10)

# --- 3. PROSES TOMBOL HITUNG ---
if st.sidebar.button("Hitung & Beri Rekomendasi"):
    
    # Perhitungan BMR & TDEE (Mifflin-St Jeor)
    if gender == 'Pria':
        bmr = (10 * bb) + (6.25 * tb) - (5 * usia) + 5
    else:
        bmr = (10 * bb) + (6.25 * tb) - (5 * usia) - 161
        
    faktor_aktif = {
        "Sangat Jarang": 1.2, "Jarang": 1.375, "Cukup": 1.55, 
        "Aktif": 1.725, "Sangat Aktif": 1.9
    }
    tdee = bmr * faktor_aktif[aktivitas]
    target_kalori_porsi = tdee / 3
    
    # Pembagian Nutrisi Makro Per Porsi
    target_protein = (target_kalori_porsi * 0.2) / 4
    target_carbs = (target_kalori_porsi * 0.5) / 4
    target_fat = (target_kalori_porsi * 0.3) / 9
    
    # Vektor Target Pengguna & Normalisasi
    vec_target = np.array([[target_kalori_porsi, target_protein, target_carbs, target_fat]])
    vec_target_scaled = scaler.transform(vec_target)
    
    # Perhitungan Cosine Similarity
    skor_kemiripan = cosine_similarity(vec_target_scaled, fitur_scaled).flatten()
    
    df_hasil = df.copy()
    df_hasil['similarity_score'] = skor_kemiripan
    df_teratas = df_hasil.sort_values(by='similarity_score', ascending=False).head(top_n)
    
    # --- TAMPILAN OUTPUT DI HALAMAN WEB ---
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("📊 Ringkasan Kebutuhan Energi")
        st.info(f"**Total Energi Harian (TDEE):** {tdee:.2f} kkal")
        st.success(f"**Target Batas Kalori Per Porsi Makan:** {target_kalori_porsi:.2f} kkal")
        
        st.write(f"• Target Protein: {target_protein:.2f} gram")
        st.write(f"• Target Karbohidrat: {target_carbs:.2f} gram")
        st.write(f"• Target Lemak: {target_fat:.2f} gram")
        
    with col2:
        st.subheader("📈 Visualisasi Sebaran Kalori")
        fig, ax = plt.subplots(figsize=(6, 4))
        colors = plt.cm.Blues(np.linspace(0.4, 0.8, top_n))[::-1]
        
        ax.barh(df_teratas['food_name'][::-1], df_teratas['calories'][::-1], color=colors)
        ax.axvline(x=target_kalori_porsi, color='red', linestyle='--', linewidth=1.5, label='Batas Target')
        ax.set_xlabel('Kalori (kkal)', fontsize=8)
        ax.tick_params(axis='both', labelsize=7)
        ax.legend(prop={'size': 7})
        st.pyplot(fig)
        
    st.markdown("---")
    st.subheader(f"📋 Top {top_n} Menu Makanan Hasil Rekomendasi (Cosine Similarity)")
    
    # Merapikan tampilan tabel untuk user
    tabel_web = df_teratas[['food_name', 'category', 'calories', 'protein', 'carbs', 'fat', 'similarity_score']].rename(
        columns={
            'food_name': 'Nama Makanan', 'category': 'Kategori', 'calories': 'Kalori (kkal)',
            'protein': 'Protein (g)', 'carbs': 'Karbohidrat (g)', 'fat': 'Lemak (g)', 'similarity_score': 'Skor Kemiripan'
        }
    )
    st.dataframe(tabel_web.style.format({'Skor Kemiripan': '{:.4f}'}), use_container_width=True)

else:
    st.info("Silakan isi data fisik Anda di sebelah kiri, lalu klik tombol 'Hitung & Beri Rekomendasi' untuk melihat hasil website.")