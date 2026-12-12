# Analisis Sentimen Komentar YouTube tentang Pelemahan Rupiah

Repositori kode, data, dan keluaran pendukung artikel ilmiah perbandingan **Naïve Bayes Classifier (NBC)** dan **Random Forest Classifier (RFC)** pada analisis sentimen 5.530 komentar YouTube terkait pelemahan nilai tukar rupiah, dilengkapi analisis kalibrasi probabilitas (*Brier Score* & ECE) dan validasi label **InSet Lexicon** terhadap anotasi manual (`n = 400`).

**Penulis:** Haidar Prayoga, Ahmad Jazuli, dan Tutik Khotimah — Program Studi Teknik Informatika, Universitas Muria Kudus.

> Detail metodologi, tabel ablasi kamus, hasil evaluasi lengkap, keterbatasan, dan referensi tersedia di [docs/metodologi_dan_hasil.md](docs/metodologi_dan_hasil.md).

---

## Ringkasan Temuan

- **Distribusi sentimen:** negatif 42,57% (2.354), positif 32,13% (1.777), netral 25,30% (1.399).
- **Performa klasifikasi:** RFC unggul signifikan (uji McNemar, $p < 0{,}001$) dengan akurasi **63,56%** dan F1-macro **62,42%**, dibanding NBC (**57,14%** / **49,58%**) maupun NBC prior seragam (**60,76%** / **58,27%**).
- **Kalibrasi probabilitas:** RFC lebih terkalibrasi (**ECE 0,031**, Brier 0,500) daripada NBC (**ECE 0,060**, Brier 0,532).
- **Validitas leksikon:** Penyesuaian kamus domain menaikkan akurasi InSet terhadap label acuan manual dari **51,00%** menjadi **68,75%** ($\kappa = 0{,}530$).

---

## Struktur Direktori

```text
.
├── src/                        # Modul inti pipeline
│   ├── config.py               # Path, parameter eksperimen, kamus slang & negasi
│   ├── praproses.py            # Praproses teks 2 tahap & pemecah klausa
│   ├── pelabelan.py            # Kamus InSet, aturan overlap/negasi/kontras, audit
│   ├── modeling.py             # Split beku 80:20, TF-IDF, pelatihan NBC & RFC
│   ├── evaluasi.py             # Metrik, 5-fold CV, McNemar, bootstrap CI, gold standard
│   ├── kalibrasi.py            # Multi-class Brier Score & ECE 10 bin
│   └── visualisasi.py          # Grafik output/ (.png) & aset jurnal/ (.jpg, .csv)
├── scripts/                    # Skrip utilitas pengumpulan & anotasi data
│   ├── scraping_komentar.py
│   ├── ambil_metadata_video.py
│   └── gabung_anotasi.py
├── tests/                      # Unit test (unittest / pytest)
├── assets/                     # CSS dasbor Streamlit
├── docs/                       # Dokumentasi metodologi & hasil lengkap
├── data/
│   ├── raw/                    # daftar_video.txt, komentar_raw.csv, metadata_video.csv
│   ├── processed/              # komentar_clean.csv, split_ids.csv
│   ├── annotation/             # anotasi_sampel_blind.csv, anotasi_manual.csv, perlu_diskusi.csv
│   └── lexicon/                # inset_positif.txt, inset_negatif.txt, koreksi_domain.csv
├── output/                     # Tabel metrik, grafik, ringkasan JSON, dan folder jurnal/
├── .streamlit/config.toml      # Konfigurasi tema gelap Streamlit
├── main.py                     # Entrypoint pipeline utama
├── dashboard.py                # Aplikasi dasbor Streamlit
├── requirements.txt            # Dependensi inti (versi tersemat)
├── requirements-optional.txt   # Dependensi opsional untuk skrip di scripts/
├── CHANGELOG.md
└── LICENSE
```

---

## Instalasi dan Penggunaan

Membutuhkan Python 3.10+ (hasil pada repositori ini dihasilkan dengan Python 3.14, `scikit-learn==1.8.0`, dan `PySastrawi==1.2.1`).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 1. Menjalankan Pipeline Utama
```powershell
python main.py
```
Menghasilkan seluruh tabel, grafik, `output/hasil_ringkasan.json`, serta berkas model `.pkl` (diabaikan oleh Git, dibuat ulang secara lokal). Untuk mendiagnosis skor leksikon satu komentar:
```powershell
python main.py --jelaskan "Rupiah anjlok tapi ekspor tetap bagus"
```

### 2. Menjalankan Dasbor Streamlit
```powershell
streamlit run dashboard.py
```
Buka `http://localhost:8501` untuk melihat ringkasan data, visualisasi metrik & kalibrasi, tabel komentar, serta uji prediksi langsung.

### 3. Menjalankan Unit Test
```powershell
python -m unittest discover -s tests -v
```

### 4. Skrip Utilitas (Opsional)
Pasang `pip install -r requirements-optional.txt` bila perlu menjalankan ulang skrip pengumpulan data atau penggabungan anotasi:
```powershell
python scripts/scraping_komentar.py
python scripts/ambil_metadata_video.py
python scripts/gabung_anotasi.py
python scripts/gabung_anotasi.py --cek
```
> **Catatan:** Mengubah `data/raw/komentar_raw.csv` akan membuat ulang `data/processed/split_ids.csv` sehingga sampel anotasi lama tidak lagi selaras.

---

## Catatan Data, Privasi, dan Ketentuan YouTube

- Berkas `data/raw/komentar_raw.csv` hanya menyimpan teks komentar, jumlah suka, waktu relatif, dan URL video. **Nama pengguna, ID akun, dan identitas pribadi tidak disimpan.**
- Pengumpulan komentar publik dilakukan untuk tujuan penelitian akademik non-komersial dan tetap tunduk pada Ketentuan Layanan YouTube.

---

## Lisensi

Proyek ini dirilis di bawah lisensi [MIT](LICENSE).
