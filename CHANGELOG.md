# Changelog

Riwayat perubahan utama pada pipeline penelitian analisis sentimen komentar YouTube.

## [v6] — Refactoring Struktur & Kebersihan Repositori
- Memecah `main.py` menjadi modul terstruktur di `src/` (`config`, `praproses`, `pelabelan`, `modeling`, `evaluasi`, `kalibrasi`, `visualisasi`).
- Memindahkan skrip utilitas (`scraping_komentar.py`, `ambil_metadata_video.py`, `gabung_anotasi.py`) ke `scripts/`.
- Memindahkan `.streamlit/config.toml` ke root proyek dan mengekstrak CSS dasbor ke `assets/dashboard.css`.
- Menghapus folder/berkas duplikat (`data/data/`, `output/output/`, `perlu_diskusi.csv` di root), membuang sinkronisasi salinan otomatis, dan mengabaikan berkas biner `*.pkl` serta `__pycache__/` di Git.
- Menambahkan unit test di `tests/` untuk praproses, negasi, klausa kontras, aturan overlap, koreksi domain, dan kalibrasi.
- Menyematkan versi dependensi di `requirements.txt`, memisahkan dependensi opsional ke `requirements-optional.txt`, serta memisahkan dokumentasi teknis lengkap ke `docs/metodologi_dan_hasil.md`.

## [v5] — Sinkronisasi Modul & Penyempurnaan Praproses
- Memindahkan aturan praproses dan pelabelan ke modul bersama agar dasbor memakai aturan yang identik dengan pipeline.
- Menerapkan faktor pelemahan negasi `-0,74` (Hutto & Gilbert, 2014) dan koreksi kamus domain (`data/lexicon/koreksi_domain.csv`).
- Menambahkan normalisasi negasi tidak baku (`jgn`, `gk`, `engga`, dll.), mention bertanda hubung, normalisasi NFKC, dan penghapusan karakter berlebar nol.

## [v4] — Pembersihan Kata Tugas, Aturan Overlap, & Bootstrap CI
- Membuang kata tugas (stopword Sastrawi) dari kamus sentimen kecuali kata yang memang bermuatan sentimen, serta mengekspor `output/kata_tugas_dibuang_dari_kamus.csv`.
- Mengganti perlakuan kata ganda (overlap) dari default positif menjadi aturan `maks_abs` (nilai mutlak terbesar menang, seri diabaikan) dengan analisis sensitivitas.
- Menambahkan bootstrap 95% CI untuk selisih F1-macro RFC terhadap NBC.
- Menambahkan ringkasan metadata video (`data/raw/metadata_video.csv`) dan ekspor komentar kosong setelah praproses.

## [v3] — Pelabelan Sadar Klausa & Pembekuan Split
- Memperkenalkan pelabelan sadar klausa: negasi berhenti di batas klausa/kalimat, serta pembobotan klausa sebelum (`0,5`) dan sesudah (`1,5`) kata kontras.
- Membekukan split latih/uji di `data/processed/split_ids.csv` agar sampel anotasi tidak bergeser ketika aturan kamus diperbarui.
- Menambahkan ablasi `baseline` vs `klausa`, audit kamus, penanda diagnostik (`kontras`, `campuran`, `fokus_kreator`), dan sensitivitas parameter terhadap gold standard.

## [v2] — Perbaikan Leakage & Evaluasi Kalibrasi
- Memperbaiki regex reduksi huruf berulang menjadi `(.)\1{2,} -> \1`.
- Membuang duplikat dan melakukan split 80:20 *sebelum* `fit` TF-IDF untuk mencegah data leakage.
- Menjadikan metrik macro-average sebagai metrik utama, menambahkan 5-fold stratified CV, uji McNemar, kalibrasi probabilitas (Brier Score, ECE 10 bin, reliability diagram), dan ekspor sampel anotasi manual.
