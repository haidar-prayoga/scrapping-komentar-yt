# Metodologi dan Hasil Lengkap

Dokumen ini memuat rincian data, metodologi, hasil evaluasi, keterbatasan, dan daftar referensi penelitian **Analisis Sentimen Komentar YouTube tentang Pelemahan Rupiah**.

---

## 1. Data

### Sumber
- 13 video dari 13 kanal: 7 kanal berita dan 6 kanal kreator edukasi finansial. Daftar URL ada di `data/raw/daftar_video.txt` dan metadatanya di `data/raw/metadata_video.csv`.
- Kriteria pemilihan video: membahas pelemahan nilai tukar rupiah terhadap dolar Amerika Serikat dan memiliki kolom komentar aktif berbahasa Indonesia.
- Video diunggah antara 8 April dan 7 Juni 2026.
- Komentar dikumpulkan dengan `youtube-comment-downloader` (tanpa kunci API).

### Jumlah Data
| Tahap | Jumlah | Keterangan |
| --- | ---: | --- |
| Komentar mentah | 5.733 | `data/raw/komentar_raw.csv` |
| Setelah duplikat dibuang | 5.632 | 101 komentar duplikat dibuang sebelum pembagian data |
| Data bersih | 5.530 | 102 komentar yang menjadi kosong setelah praproses dikeluarkan (`output/komentar_dibuang_kosong.csv`) |
| Data latih | 4.424 | 80%, stratified |
| Data uji | 1.106 | 20%, stratified; dibekukan di `data/processed/split_ids.csv` |

### Skema Berkas Data
- `data/raw/komentar_raw.csv`: berkas data mentah yang tersimpan saat ini memiliki 4 kolom (`komentar`, `likes`, `tanggal`, `video`) dari eksekusi awal pengumpul data. Skrip `scripts/scraping_komentar.py` versi terbaru juga menyertakan kolom `tanggal_perkiraan`, `cid`, dan `balasan`.
- `data/processed/komentar_clean.csv`: data bersih beserta hasil pelabelan (`label_baseline`, `label_klausa`, `label` aktif, `komentar_bersih`, dan penanda diagnostik).
- Nama dan identitas akun pengomentar tidak disimpan.

### Distribusi Sentimen
| Kelas | Jumlah | Persentase |
| --- | ---: | ---: |
| Negatif | 2.354 | 42,57% |
| Positif | 1.777 | 32,13% |
| Netral | 1.399 | 25,30% |

Cakupan leksikon sebesar 77,02% (proporsi komentar yang memuat sedikitnya satu kata kamus). Dari 1.399 komentar netral, 1.271 tidak memuat kata kamus sama sekali dan 128 memiliki skor yang saling meniadakan. Sebanyak 12,01% komentar memuat kata kontras dan 21,86% memuat klausa positif sekaligus negatif.

Distribusi menurut jenis kanal:

| Jenis kanal | Video | Komentar | Negatif | Netral | Positif |
| --- | ---: | ---: | ---: | ---: | ---: |
| Kreator edukasi finansial | 6 | 5.042 | 2.136 (42,36%) | 1.251 (24,81%) | 1.655 (32,82%) |
| Berita | 7 | 488 | 218 (44,67%) | 148 (30,33%) | 122 (25,00%) |
| **Total** | **13** | **5.530** | **2.354 (42,57%)** | **1.399 (25,30%)** | **1.777 (32,13%)** |

Kanal kreator menyumbang 91,18% komentar meskipun hanya terdiri atas 6 video. Pada sampel acuan (`n = 400`), 39 komentar (9,75%) ditujukan kepada kreator (misalnya ucapan terima kasih), bukan langsung kepada kondisi ekonomi.

---

## 2. Metodologi

### Pelabelan dengan InSet Lexicon
InSet Lexicon (Koto & Rahmaningtyas, 2017) memberi bobot polaritas −5 sampai +5 pada setiap kata. Kamus asli memuat 3.609 kata positif dan 6.579 kata negatif.

Pelabelan dilakukan pada token **sebelum stemming** karena kamus InSet memuat bentuk berimbuhan (*meningkat*, *membaik*, *bermanfaat*). Stemming baru diterapkan sesudah pelabelan untuk membentuk fitur TF-IDF.

Komentar *d* dipecah menjadi segmen klausa (tanda baca sebagai batas klausa/kalimat) dan dihitung dengan:

```
S(d)     = Σ_j  β_j · Σ_(i dalam klausa j)  η_i · w_i
label(d) = positif jika S(d) > 0 | netral jika S(d) = 0 | negatif jika S(d) < 0
```

- `w_i`: bobot InSet token ke-*i* (0 jika tidak ada di kamus).
- `β_j`: bobot klausa (`0,5` sebelum kata kontras *tapi/tetapi/namun/melainkan/padahal/sayangnya*, `1,5` sesudah kata kontras, `1,0` tanpa kata kontras).
- `η_i`: faktor negasi (`-0,74`, mengikuti VADER Hutto & Gilbert, 2014) bila token ke-*i* berada dalam jendela 3 token setelah kata negasi (*tidak, bukan, belum, jangan, tanpa, kurang, tiada*) pada klausa yang sama.

### Penyesuaian Kamus untuk Domain Ekonomi
1. **Membuang kata tugas:** 181 stopword Sastrawi yang tidak bermuatan opini dikeluarkan, kecuali 17 kata bersentimen (*masalah, penting, percuma*, dll.) — lihat `output/kata_tugas_dibuang_dari_kamus.csv`.
2. **Koreksi kata domain:** 126 kata dikoreksi di `data/lexicon/koreksi_domain.csv` (K1: kata fungsi/modalitas $\rightarrow$ 0; K2: kata topik ekonomi/pemerintahan seperti *nilai, harga, presiden* $\rightarrow$ 0; K3: kata arah/derajat seperti *turun, tinggi* $\rightarrow$ 0; K4: perbaikan sisi kata ganda; K5: koreksi manual *mahal* dan *mandiri*).
3. **Menangani kata ganda:** 1.135 kata muncul di kamus positif sekaligus negatif; aturan `maks_abs` memilih bobot dengan nilai mutlak terbesar dan mengabaikan yang seri.

Kamus aktif akhir memuat **2.732 kata positif** dan **5.836 kata negatif**.

### Praproses Teks
- **Tahap 1 (sebelum pelabelan):** normalisasi NFKC & penghapusan karakter berlebar nol, hapus tautan/mention/tagar/angka, lowercase, reduksi huruf berulang $\ge 3$ menjadi satu, normalisasi slang (`SLANG_DICT`), dan tokenisasi sadar tanda baca.
- **Tahap 2 (fitur TF-IDF):** stopword Sastrawi selektif (mempertahankan kata negasi dan 10 kata sentimen whitelist), buang token $< 4$ huruf (kecuali negasi), dan stemming *Enhanced Confix Stripping* (`PySastrawi`).

### Fitur, Model, & Evaluasi
- **TF-IDF:** unigram + bigram, maks 5.000 fitur, `min_df=2`, norma L2, di-`fit` hanya pada data latih.
- **Model:** `MultinomialNB` ($\alpha = 1$), `MultinomialNB(fit_prior=False)` (pembanding prior seragam), dan `RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)`.
- **Evaluasi:** akurasi, precision/recall/F1 macro & weighted, 5-fold *stratified CV* (TF-IDF di-fit ulang per fold), uji McNemar, 1.000× bootstrap 95% CI untuk selisih F1-macro, *Multi-class Brier Score*, dan ECE 10 bin.
- **Validasi label acuan:** 400 komentar acak dari data uji dilabeli manual oleh anotator pertama dan diperiksa oleh anotator kedua (`label_konsensus` dan `target_opini`).

---

## 3. Hasil dan Pembahasan

### Validitas Label InSet (`n = 400`)
| Kamus | Akurasi | F1 macro | Cohen's Kappa |
| --- | ---: | ---: | ---: |
| InSet asli (kata ganda dihitung positif) | 51,00% | 48,09% | 0,279 |
| + buang kata tugas | 55,00% | 53,61% | 0,333 |
| + aturan kata ganda \|bobot\| terbesar | 58,50% | 57,11% | 0,371 |
| **+ koreksi kamus domain (dipakai)** | **68,75%** | **68,42%** | **0,530** |

Pelabelan tanpa aturan klausa menghasilkan akurasi 69,25% ($\kappa = 0{,}537$), dan uji sensitivitas 9 kombinasi parameter negasi/kontras berkisar antara 68,75%–69,75%, menunjukkan bahwa peningkatan validitas utama bersumber dari koreksi kamus domain.

### Kinerja Klasifikasi (Data Uji `n = 1.106`)
| Metrik | NBC | NBC (prior seragam) | RFC |
| --- | ---: | ---: | ---: |
| Akurasi | 57,14% | 60,76% | **63,56%** |
| Precision macro | 62,25% | 60,26% | **64,27%** |
| Recall macro | 50,83% | 57,80% | **63,49%** |
| F1-score macro | 49,58% | 58,27% | **62,42%** |
| F1-score weighted | 52,89% | 59,94% | **63,17%** |
| Recall kelas netral | 16,43% | 40,71% | **73,57%** |
| CV 5-fold: akurasi | 55,74% ± 1,04 | — | **63,18% ± 1,24** |
| CV 5-fold: F1 macro | 46,52% ± 1,69 | — | **62,27% ± 1,28** |

- **Uji McNemar:** $b = 150$, $c = 221$, $\chi^2 = 13{,}21$, $p = 0{,}00028$ (binomial eksak $p = 0{,}00027$) $\rightarrow$ perbedaan signifikan pada $\alpha = 0{,}05$.
- **Bootstrap 95% CI selisih F1-macro:** RFC $-$ NBC = **+12,83 poin** `[+9,41; +16,30]`; RFC $-$ NBC (prior seragam) = **+4,10 poin** `[+0,93; +7,20]`.

### Keyakinan dan Kalibrasi
| Ukuran | NBC | RFC |
| --- | ---: | ---: |
| Rata-rata keyakinan | 0,549 | 0,639 |
| Keyakinan prediksi benar | 0,590 | 0,671 |
| Keyakinan prediksi salah | 0,493 | 0,584 |
| *Multi-class Brier Score* | 0,532 | **0,500** |
| ECE (10 interval) | 0,060 | **0,031** |

### Kesesuaian Model dengan Label Acuan (`n = 400`)
| Pemberi label | Akurasi | F1 macro |
| --- | ---: | ---: |
| InSet Lexicon yang dipakai | 68,75% | 68,42% |
| NBC | 47,00% | 41,75% |
| RFC | 55,00% | 54,40% |

Akurasi data uji (63,56%) merepresentasikan kesesuaian model terhadap label InSet, bukan ketepatan langsung terhadap penilaian manusia.

---

## 4. Keterbatasan
1. Daftar koreksi kamus disusun dari kata berpengaruh pada keseluruhan korpus (termasuk data uji), meskipun tanpa menggunakan label acuan.
2. Label acuan berasal dari satu anotator utama yang diperiksa anotator kedua (melihat label pertama), sehingga *inter-annotator agreement* independen tidak dilaporkan.
3. Sebanyak 91,18% komentar berasal dari kanal kreator edukasi finansial.

---

## 5. Referensi
1. F. Koto and G. Y. Rahmaningtyas, "InSet lexicon: Evaluation of a word list for Indonesian sentiment analysis in microblogs," *IALP*, 2017, pp. 391–394.
2. C. J. Hutto and E. Gilbert, "VADER: A parsimonious rule-based model for sentiment analysis of social media text," *ICWSM*, 2014, pp. 216–225.
3. C. Guo et al., "On calibration of modern neural networks," *ICML (PMLR)*, 2017, pp. 1321–1330.
4. G. W. Brier, "Verification of forecasts expressed in terms of probability," *Mon. Weather Rev.*, 1950.
5. Q. McNemar, "Note on the sampling error of the difference between correlated proportions or percentages," *Psychometrika*, 1947.
6. J. Cohen, "A coefficient of agreement for nominal scales," *Educ. Psychol. Meas.*, 1960.
