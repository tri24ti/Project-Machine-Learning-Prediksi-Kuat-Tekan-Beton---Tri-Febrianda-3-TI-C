# Streamlit – Prediksi Kuat Tekan Beton

Aplikasi membandingkan Linear Regression dan Random Forest Regressor untuk dataset Concrete Compressive Strength.

## Menjalankan secara lokal

1. Install Python 3.10 atau lebih baru.
2. Buka terminal di folder project.
3. Buat virtual environment (opsional tetapi disarankan):
   ```bash
   python -m venv .venv
   ```
4. Aktifkan environment:
   - Windows CMD: `.venv\\Scripts\\activate`
   - PowerShell: `.venv\\Scripts\\Activate.ps1`
5. Install library:
   ```bash
   pip install -r requirements.txt
   ```
6. Jalankan aplikasi:
   ```bash
   streamlit run app.py
   ```

## Deploy ke Streamlit Community Cloud

1. Upload `app.py`, `requirements.txt`, dan `Concrete_Data.xlsx` ke satu repository GitHub.
2. Buka https://share.streamlit.io/ dan login dengan GitHub.
3. Pilih **Create app**.
4. Pilih repository, branch, dan file utama `app.py`.
5. Klik **Deploy**.

Jangan upload file yang berisi password, token, atau data pribadi.

## Catatan metodologi

Preprocessing mengikuti notebook: hapus duplikat, isi missing value numerik dengan median, split 80:20 dengan `random_state=42`; StandardScaler hanya untuk Linear Regression; Random Forest memakai 100 trees dan `random_state=42`.

Evaluasi dihitung dari hold-out test set. Untuk fitur prediksi interaktif, model akhir dilatih ulang menggunakan seluruh data bersih.
