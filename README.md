# 🫀 Prediksi Penyakit Jantung Koroner

Aplikasi Streamlit untuk Final Project Data Mining dan Visualisasi.
Model: **regresi logistik biner** dan **random forest** pada Heart Attack Analysis & Prediction Dataset (296 pasien setelah praproses).

## Isi repositori
| Berkas | Fungsi |
|---|---|
| `app.py` | Kode aplikasi. Model dilatih otomatis dari `heart_clean.xlsx` saat aplikasi dibuka |
| `heart_clean.xlsx` | Dataset bersih hasil praproses |
| `requirements.txt` | Daftar pustaka Python |
| `README.md` | Petunjuk ini |

## Menu aplikasi
1. **Prediksi**: isi data pasien di sidebar, lalu lihat peluang sakit menurut kedua model dan faktor yang mendorong prediksi.
2. **Eksplorasi data**: klik variabel untuk melihat grafik beserta uji Chi-square atau Mann–Whitney.
3. **Kesesuaian model**: uji serentak, uji parsial (Wald), odds ratio, Hosmer–Lemeshow, dan ringkasan model.
4. **Kinerja & perbandingan**: matriks konfusi dengan ambang yang bisa digeser, kurva ROC, kepentingan variabel, validasi silang, dan uji McNemar.

## Deploy ke Streamlit Community Cloud
1. Unggah keempat berkas ke repositori GitHub publik (langsung di halaman utama, bukan di dalam folder).
2. Buka https://share.streamlit.io lalu masuk dengan akun GitHub.
3. Klik **Create app** → **Deploy a public app from GitHub**.
4. Isi Repository, Branch `main`, dan Main file path `app.py`, lalu klik **Deploy**.

## Menjalankan di laptop
```
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Jika terjadi error
- **ModuleNotFoundError** → periksa bahwa `requirements.txt` sudah terunggah dan berisi nama pustaka yang diminta.
- **FileNotFoundError: heart_clean.xlsx** → berkas Excel belum diunggah atau berada di dalam folder.
- **Error lain saat deploy** → klik **Manage app** di pojok kanan bawah untuk membaca log, lalu klik **Reboot app** setelah berkas diperbaiki.

*Aplikasi ini adalah alat bantu pembelajaran, bukan alat diagnosis.*
