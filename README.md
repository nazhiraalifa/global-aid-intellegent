# 🌍 Global Aid Intelligence — HELP International Clustering Atlas

Aplikasi analitik interaktif berbasis **Streamlit**, **Plotly**, dan **Scikit-Learn** untuk mengelompokkan 167 negara berdasarkan 9 indikator sosial-ekonomi dan kesehatan guna menentukan prioritas alokasi bantuan finansial HELP International.

## Fitur Utama
- **Peta Dunia Interaktif & Inspektor Negara:** Klik langsung negara di peta choropleth atau cari melalui dropdown autocomplete untuk melihat profil 9 indikator, perbandingan terhadap rata-rata dunia, radar chart, dan rekomendasi bantuan.
- **Global Overview & EDA:** KPI ringkasan global, filter interaktif, radar chart antar klaster, scatter plot kustom (termasuk PC1/PC2/PC3), boxplot distribusi, dan ekspor CSV.
- **Evaluasi & Perbandingan Model:** Perbandingan K-Means, Hierarchical (Ward), dan Gaussian Mixture Model (GMM) menggunakan Silhouette Score, Davies-Bouldin Index, Calinski-Harabasz Index, serta Scree Plot PCA.
- **Simulasi Negara Baru:** Prediksi klaster real-time menggunakan pipeline model terlatih (`kmeans_pipeline.pkl`) dengan 3 tombol preset.

## Cara Menjalankan Secara Lokal
```bash
pip install -r requirements.txt
streamlit run app.py
```

## 👥 Group 13

| No | Nama | NRP |
| :---: | :--- | :---: |
| 1 | Prasasti Ratu Kinasih | 5003241041 |
| 2 | Nazhira Alifa Prasetya | 5003241052 |
| 3 | Gregorius Sebastian Maitimo | 5003241100 |
