"""
Dashboard interaktif Streamlit untuk analisis sentimen komentar YouTube.

Pemakaian:
    streamlit run dashboard.py
"""

import json
import os
import pickle
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from src.config import (
    CLEAN_CSV,
    DIR_ASSETS,
    DIR_OUTPUT,
    KONTRAS_POST,
    KONTRAS_PRE,
    KOREKSI_CSV,
    NBC_PKL,
    NEGASI_FAKTOR,
    NEG_TXT,
    POS_TXT,
    RFC_PKL,
    RINGKASAN_JSON,
    SPLIT_CSV,
    TFIDF_PKL,
)
from src.pelabelan import bangun_kamus, label_teks
from src.praproses import buat_stemmer_dan_stopword, clean_post_stem, tokenize_pra_stem

warnings.filterwarnings('ignore')

st.set_page_config(
    page_title="Dashboard Analisis Sentimen",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

CSS_PATH = os.path.join(DIR_ASSETS, 'dashboard.css')
if os.path.exists(CSS_PATH):
    with open(CSS_PATH, encoding='utf-8') as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

COLORS      = {'positif': '#22c55e', 'negatif': '#ef4444', 'netral': '#3b82f6'}
PALETTE_NBC = '#F39C12'
PALETTE_RFC = '#8E44AD'


@st.cache_data
def load_data():
    return pd.read_csv(CLEAN_CSV) if os.path.exists(CLEAN_CSV) else None


@st.cache_resource
def load_models():
    if all(os.path.exists(p) for p in (NBC_PKL, RFC_PKL, TFIDF_PKL)):
        with open(NBC_PKL, 'rb') as f:
            nbc = pickle.load(f)
        with open(RFC_PKL, 'rb') as f:
            rfc = pickle.load(f)
        with open(TFIDF_PKL, 'rb') as f:
            tfidf = pickle.load(f)
        return nbc, rfc, tfidf
    return None, None, None


@st.cache_resource
def load_sastrawi():
    try:
        _, stop_words, fast_stem = buat_stemmer_dan_stopword()
        return stop_words, fast_stem
    except Exception:
        return set(), (lambda w: w)


@st.cache_resource
def load_lexicon():
    stop_words, _ = load_sastrawi()
    kamus = bangun_kamus(POS_TXT, NEG_TXT, stop_words, KOREKSI_CSV)
    return kamus['pos'], kamus['neg']


@st.cache_data
def load_ringkasan():
    if os.path.exists(RINGKASAN_JSON):
        with open(RINGKASAN_JSON, encoding='utf-8') as f:
            return json.load(f)
    return {}


def show_image(path: str, caption: str = ''):
    if os.path.exists(path):
        st.image(Image.open(path), caption=caption, width='stretch')
    else:
        st.warning(f"Gambar belum tersedia: `{path}`. Jalankan `python main.py` terlebih dahulu.")


# =============================================================================
# HEADER & SIDEBAR
# =============================================================================
st.markdown("""
<div class="main-header">
    <h1>📊 Dashboard Analisis Sentimen YouTube</h1>
    <p>Kondisi Ekonomi Indonesia &mdash; Pelemahan Nilai Tukar Rupiah</p>
    <p style="font-size:0.8rem; color:#64748b; margin-top:0.5rem;">
        Algoritma: Naive Bayes Classifier &nbsp;|&nbsp; Random Forest Classifier &nbsp;|&nbsp;
        Labeling: InSet Lexicon Bahasa Indonesia
    </p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## ⚙️ Navigasi")
    tab_sel = st.radio(
        "Pilih Halaman",
        ["🏠 Gambaran Umum", "📈 Visualisasi", "📋 Data Komentar", "🔮 Prediksi Sentimen"],
        label_visibility="collapsed",
        key="nav_tab",
    )
    st.markdown("---")
    st.markdown("### 📌 Tentang Proyek")
    st.markdown("""
    **Topik:** Analisis Sentimen
    **Data:** Komentar YouTube
    **Sumber:** Channel berita & kreator edukasi finansial
    **Metode:** NBC & RFC
    **Labeling:** InSet Lexicon
    """)
    st.markdown("---")
    st.markdown("### 🚀 Cara Menjalankan")
    st.code("streamlit run dashboard.py", language="powershell")

df = load_data()
nbc_model, rfc_model, tfidf_model = load_models()
kata_positif, kata_negatif = load_lexicon()


# =============================================================================
# TAB 1 — GAMBARAN UMUM
# =============================================================================
if tab_sel == "🏠 Gambaran Umum":
  with st.container(key="page_gambaran_umum"):
    st.markdown('<div class="section-title">Ringkasan Dataset</div>', unsafe_allow_html=True)

    if df is not None:
        total     = len(df)
        n_positif = int((df['label'] == 'positif').sum()) if 'label' in df.columns else 0
        n_negatif = int((df['label'] == 'negatif').sum()) if 'label' in df.columns else 0
        n_netral  = int((df['label'] == 'netral').sum())  if 'label' in df.columns else 0

        for col, (val, lbl, color) in zip(st.columns(4), [
            (total, "Total Komentar", "#38bdf8"),
            (n_positif, "Sentimen Positif", "#22c55e"),
            (n_negatif, "Sentimen Negatif", "#ef4444"),
            (n_netral, "Sentimen Netral", "#3b82f6"),
        ]):
            with col:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="value" style="color:{color}">{val:,}</div>
                    <div class="label">{lbl}</div>
                </div>""", unsafe_allow_html=True)

        st.markdown('<div class="section-title">Alur Pipeline Metodologi</div>', unsafe_allow_html=True)
        n_video = load_ringkasan().get('sumber', {}).get('video', '-')
        steps = [
            ("1", "Pengumpulan Data", f"Komentar dari {n_video} video YouTube (kanal berita & kreator edukasi finansial); komentar kosong & duplikat dibuang"),
            ("2", "Praproses Tahap 1", "Pembersihan tautan/mention/tagar/angka → huruf kecil → pengurangan huruf berulang → normalisasi kata tidak baku → tokenisasi"),
            ("3", "Pelabelan InSet Lexicon", f"Per klausa; negasi jendela 3 token (×{NEGASI_FAKTOR}); bobot kontras {KONTRAS_PRE}/{KONTRAS_POST}; kata tugas dibuang & koreksi kamus domain"),
            ("4", "Praproses Tahap 2", "Stopword selektif → buang token < 4 huruf (kecuali negasi) → stemming ECS (PySastrawi)"),
            ("5", "Split & TF-IDF", "Stratified 80:20 lalu TF-IDF (unigram+bigram, 5.000 fitur, min_df=2) di-fit hanya pada data latih"),
            ("6", "Pemodelan", "MultinomialNB (α=1) dan Random Forest (100 pohon, class_weight='balanced')"),
            ("7", "Evaluasi", "Accuracy, precision/recall/F1 macro, 5-fold stratified CV, uji McNemar"),
            ("8", "Keyakinan & Kalibrasi", "predict_proba → rata-rata keyakinan, benar vs salah, Multi-class Brier, ECE 10 bin, reliability diagram"),
        ]
        for num, title, desc in steps:
            col_num, col_content = st.columns([1, 10])
            with col_num:
                st.markdown(f"""
                <div style='background:#0f3460;color:#38bdf8;font-weight:700;
                            font-size:1.1rem;border-radius:50%;width:40px;height:40px;
                            display:flex;align-items:center;justify-content:center;
                            margin-top:6px;'>
                    {num}
                </div>""", unsafe_allow_html=True)
            with col_content:
                st.markdown(f"**{title}**  \n{desc}")

        if 'label' in df.columns:
            st.markdown('<div class="section-title">Distribusi Sentimen</div>', unsafe_allow_html=True)
            label_counts = df['label'].value_counts()
            fig, ax = plt.subplots(figsize=(6, 3))
            colors = [COLORS.get(l, '#64748b') for l in label_counts.index]
            bars = ax.barh(label_counts.index, label_counts.values, color=colors, edgecolor='none')
            for bar, val in zip(bars, label_counts.values):
                ax.text(
                    bar.get_width() + 1, bar.get_y() + bar.get_height() / 2,
                    f'{val:,} ({val / total * 100:.1f}%)', va='center',
                    fontsize=11, fontweight='bold', color='white',
                )
            ax.set_facecolor('#0f172a')
            fig.patch.set_facecolor('#0f172a')
            ax.tick_params(colors='white')
            ax.spines[:].set_visible(False)
            ax.set_xlim(0, label_counts.max() * 1.3)
            st.pyplot(fig)
            plt.close()
    else:
        st.warning("Data belum tersedia. Jalankan `python main.py` terlebih dahulu.")

    if nbc_model and rfc_model:
        st.markdown('<div class="section-title">Performa Model (Ringkasan)</div>', unsafe_allow_html=True)
        st.info("Lihat detail metrik dan confusion matrix di tab **Visualisasi**.")


# =============================================================================
# TAB 2 — VISUALISASI
# =============================================================================
elif tab_sel == "📈 Visualisasi":
  with st.container(key="page_visualisasi"):
    st.markdown('<div class="section-title">Visualisasi Hasil Analisis Sentimen</div>', unsafe_allow_html=True)

    if df is None:
        st.warning("Data belum tersedia. Jalankan `python main.py` terlebih dahulu.")
    else:
        st.markdown("#### 📋 Tabel Perbandingan Performa: Naive Bayes vs Random Forest")

        if nbc_model and rfc_model and tfidf_model:
            try:
                if not os.path.exists(SPLIT_CSV):
                    raise FileNotFoundError("split_ids.csv belum ada; jalankan main.py")
                sp = pd.read_csv(SPLIT_CSV)
                ids_uji = set(sp.loc[sp['subset'] == 'uji', 'id_komentar'])
                df_uji = df[df['id_komentar'].isin(ids_uji)]
                X_test = tfidf_model.transform(df_uji['komentar_bersih'].fillna(''))
                y_test = df_uji['label']
                y_pred_nbc = nbc_model.predict(X_test)
                y_pred_rfc = rfc_model.predict(X_test)
                st.caption(
                    f"Data uji: {len(df_uji):,} komentar (split beku 80:20, sama dengan main.py). "
                    "Presisi, recall, dan F1 memakai rata-rata macro."
                )

                metrik_rows = []
                for metrik, fn in [
                    ("Akurasi (%)", lambda yp: accuracy_score(y_test, yp) * 100),
                    ("Presisi macro (%)", lambda yp: precision_score(y_test, yp, average='macro', zero_division=0) * 100),
                    ("Recall macro (%)", lambda yp: recall_score(y_test, yp, average='macro', zero_division=0) * 100),
                    ("F1-Score macro (%)", lambda yp: f1_score(y_test, yp, average='macro', zero_division=0) * 100),
                    ("F1-Score weighted (%)", lambda yp: f1_score(y_test, yp, average='weighted', zero_division=0) * 100),
                ]:
                    nbc_val, rfc_val = fn(y_pred_nbc), fn(y_pred_rfc)
                    selisih = rfc_val - nbc_val
                    pemenang = "🟡 NBC" if nbc_val > rfc_val else ("🟣 RFC" if rfc_val > nbc_val else "🟰 Seri")
                    metrik_rows.append({
                        "Metrik": metrik,
                        "Naive Bayes (NBC) 🟡": f"{nbc_val:.2f}%",
                        "Random Forest (RFC) 🟣": f"{rfc_val:.2f}%",
                        "Selisih": f"{'+' if selisih >= 0 else ''}{selisih:.2f}%",
                        "Unggul": pemenang,
                    })
                st.dataframe(pd.DataFrame(metrik_rows), width='stretch', hide_index=True, key="tabel_metrik_model")

                st.markdown("#### 📊 Grafik Perbandingan Performa (NBC vs RFC)")
                metrik_names = ["Akurasi", "Presisi\n(macro)", "Recall\n(macro)", "F1-Score\n(macro)"]
                nbc_vals_plot = [
                    accuracy_score(y_test, y_pred_nbc) * 100,
                    precision_score(y_test, y_pred_nbc, average='macro', zero_division=0) * 100,
                    recall_score(y_test, y_pred_nbc, average='macro', zero_division=0) * 100,
                    f1_score(y_test, y_pred_nbc, average='macro', zero_division=0) * 100,
                ]
                rfc_vals_plot = [
                    accuracy_score(y_test, y_pred_rfc) * 100,
                    precision_score(y_test, y_pred_rfc, average='macro', zero_division=0) * 100,
                    recall_score(y_test, y_pred_rfc, average='macro', zero_division=0) * 100,
                    f1_score(y_test, y_pred_rfc, average='macro', zero_division=0) * 100,
                ]

                x, width = np.arange(len(metrik_names)), 0.35
                fig, ax = plt.subplots(figsize=(10, 5))
                fig.patch.set_facecolor('#0f172a')
                ax.set_facecolor('#0f172a')
                bars1 = ax.bar(x - width / 2, nbc_vals_plot, width, label='Naive Bayes (NBC)', color=PALETTE_NBC, zorder=3)
                bars2 = ax.bar(x + width / 2, rfc_vals_plot, width, label='Random Forest (RFC)', color=PALETTE_RFC, zorder=3)
                for bars, clr in ((bars1, PALETTE_NBC), (bars2, PALETTE_RFC)):
                    for bar in bars:
                        h = bar.get_height()
                        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f'{h:.1f}%',
                                ha='center', va='bottom', fontsize=10, fontweight='bold', color=clr)
                ax.set_xticks(x)
                ax.set_xticklabels(metrik_names, fontsize=12, color='white')
                ax.set_ylim(0, 115)
                ax.set_ylabel('Nilai (%)', fontsize=11, color='white')
                ax.set_title('Perbandingan Performa NBC vs RFC\n(Analisis Sentimen Komentar YouTube - Pelemahan Rupiah)',
                             fontsize=12, fontweight='bold', color='white', pad=12)
                ax.tick_params(colors='white')
                ax.spines[:].set_visible(False)
                ax.grid(axis='y', linestyle='--', alpha=0.2, color='white', zorder=0)
                ax.legend(fontsize=11, facecolor='#1e293b', labelcolor='white', edgecolor='#334155', loc='upper right')
                st.pyplot(fig)
                plt.close()

                st.markdown("---")
                best_acc = "Random Forest" if rfc_vals_plot[0] > nbc_vals_plot[0] else "Naive Bayes"
                best_f1  = "Random Forest" if rfc_vals_plot[3] > nbc_vals_plot[3] else "Naive Bayes"
                st.success(f"""
**Kesimpulan Perbandingan Model:**
- 🏆 **{best_acc}** memiliki **Akurasi tertinggi** ({max(nbc_vals_plot[0], rfc_vals_plot[0]):.2f}%)
- 🏆 **{best_f1}** memiliki **F1-Score macro tertinggi** ({max(nbc_vals_plot[3], rfc_vals_plot[3]):.2f}%)
- Signifikansi perbedaan akurasi diuji dengan uji McNemar (lihat bagian kalibrasi & uji statistik di bawah).
                """)
            except Exception as e:
                st.warning(f"Tidak dapat menghitung metrik: {e}")
                show_image(os.path.join(DIR_OUTPUT, 'perbandingan_performa.png'))
        else:
            st.warning("Model belum tersedia. Jalankan `python main.py` terlebih dahulu.")

        st.markdown("---")
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("#### 🥧 Distribusi Label Sentimen")
            show_image(os.path.join(DIR_OUTPUT, 'distribusi_label.png'))
        with col2:
            st.markdown("#### 📊 Perbandingan Performa (dari file)")
            show_image(os.path.join(DIR_OUTPUT, 'perbandingan_performa.png'))

        st.markdown("---")
        st.markdown("#### 🔲 Confusion Matrix")
        show_image(os.path.join(DIR_OUTPUT, 'confusion_matrix.png'))

        st.markdown("---")
        st.markdown("#### 🎯 Probabilitas Keyakinan & Kalibrasi Model")
        rk = load_ringkasan()
        ky = rk.get('keyakinan', {})
        if ky:
            baris_k = []
            for nama in ('Naive Bayes', 'Random Forest'):
                v = ky.get(nama, {})
                baris_k.append({
                    'Model': nama,
                    'Rata-rata keyakinan': f"{v.get('confidence_rata2', float('nan')):.4f}",
                    'Keyakinan (benar)': f"{v.get('confidence_rata2_benar', float('nan')):.4f}",
                    'Keyakinan (salah)': f"{v.get('confidence_rata2_salah', float('nan')):.4f}",
                    'Multi-class Brier': f"{v.get('brier_multiclass', float('nan')):.4f}",
                    'ECE (10 bin)': f"{v.get('ece_10bin', float('nan')):.4f}",
                })
            st.dataframe(pd.DataFrame(baris_k), width='stretch', hide_index=True, key="tabel_kalibrasi")
            st.caption("Brier dan ECE: semakin kecil semakin baik (model semakin terkalibrasi).")
        else:
            st.info("Ringkasan kalibrasi belum ada. Jalankan `python main.py`.")

        kc1, kc2 = st.columns(2)
        with kc1:
            show_image(os.path.join(DIR_OUTPUT, 'reliability_diagram.png'), 'Reliability diagram')
        with kc2:
            show_image(os.path.join(DIR_OUTPUT, 'distribusi_confidence.png'),
                       'Distribusi keyakinan: prediksi benar vs salah')

        mc = rk.get('mcnemar')
        if mc:
            st.markdown(
                f"**Uji McNemar (NBC vs RFC):** b = {mc['b_hanya_NB_benar']}, c = {mc['c_hanya_RF_benar']}, "
                f"χ² = {mc['chi2']:.4f}, p = {mc['p_chi2']:.4f} → "
                + ("perbedaan **signifikan**" if mc['signifikan_alpha_0_05'] else "perbedaan **tidak signifikan**")
                + " (α = 0,05)."
            )

        st.markdown("---")
        st.markdown("#### ☁️ WordCloud per Kelas Sentimen")
        for col, (judul, fname) in zip(st.columns(3), [
            ("**Positif**", 'wordcloud_positif.png'),
            ("**Negatif**", 'wordcloud_negatif.png'),
            ("**Netral**", 'wordcloud_netral.png'),
        ]):
            with col:
                st.markdown(judul)
                show_image(os.path.join(DIR_OUTPUT, fname))


# =============================================================================
# TAB 3 — DATA KOMENTAR
# =============================================================================
elif tab_sel == "📋 Data Komentar":
  with st.container(key="page_data_komentar"):
    st.markdown('<div class="section-title">Tabel Data Komentar</div>', unsafe_allow_html=True)

    if df is None:
        st.warning("Data belum tersedia. Jalankan `python main.py` terlebih dahulu.")
    else:
        col_f1, col_f2, col_f3 = st.columns([2, 2, 3])
        with col_f1:
            filter_label = st.selectbox(
                "Filter Sentimen",
                ["Semua", "positif", "negatif", "netral"],
                key="filter_sentimen",
            )
        with col_f2:
            n_tampil = st.selectbox(
                "Tampilkan baris",
                [50, 100, 200, 500],
                index=0,
                key="n_tampil_komentar",
            )
        with col_f3:
            cari = st.text_input(
                "Cari kata dalam komentar...",
                placeholder="Ketik kata kunci...",
                key="cari_komentar",
            )

        df_show = df
        if filter_label != "Semua" and 'label' in df_show.columns:
            df_show = df_show[df_show['label'] == filter_label]
        if cari and 'komentar' in df_show.columns:
            df_show = df_show[df_show['komentar'].astype(str).str.contains(cari, case=False, regex=False, na=False)]

        st.caption(f"Menampilkan {min(n_tampil, len(df_show)):,} dari {len(df_show):,} data")
        cols_display = [c for c in ['komentar', 'komentar_bersih', 'label', 'likes', 'tanggal'] if c in df_show.columns]
        st.dataframe(
            df_show[cols_display].head(n_tampil).reset_index(drop=True),
            width='stretch',
            height=500,
            key="tabel_data_komentar",
        )

        csv_data = df_show[cols_display].to_csv(index=False, encoding='utf-8-sig').encode('utf-8-sig')
        st.download_button(
            label="📥 Download Data (CSV)",
            data=csv_data,
            file_name='komentar_sentimen.csv',
            mime='text/csv',
            key="download_data_komentar",
        )


# =============================================================================
# TAB 4 — PREDIKSI SENTIMEN
# =============================================================================
elif tab_sel == "🔮 Prediksi Sentimen":
  with st.container(key="page_prediksi_sentimen"):
    st.markdown('<div class="section-title">Prediksi Sentimen Komentar Baru</div>', unsafe_allow_html=True)

    if nbc_model is None or rfc_model is None:
        st.warning("Model belum tersedia. Jalankan `python main.py` terlebih dahulu.")
    else:
        st.markdown(
            "Masukkan komentar berbahasa Indonesia tentang kondisi ekonomi/rupiah, "
            "lalu klik **Prediksi** untuk melihat hasil analisis sentimen dari kedua model."
        )

        contoh = st.selectbox("📝 Atau pilih contoh komentar:", [
            "(pilih contoh...)",
            "Rupiah semakin anjlok tidak ada harapan, harga barang mahal semua susah",
            "Alhamdulillah pemerintah berhasil menstabilkan nilai rupiah, ekonomi kita menguat",
            "Nilai tukar rupiah terhadap dolar hari ini bergerak di kisaran normal",
            "PHK massal terjadi dimana-mana karena rupiah melemah bangkrut semua",
            "Cadangan devisa Indonesia masih aman dan kuat, optimis ekonomi pulih",
        ], key="contoh_komentar")
        komentar_input = st.text_area(
            "Masukkan komentar:",
            value="" if contoh == "(pilih contoh...)" else contoh,
            height=120,
            placeholder="Contoh: Rupiah terus anjlok, harga bahan pokok naik, susah hidup rakyat kecil...",
            key="input_komentar",
        )

        if st.button("🔮 Prediksi Sentimen", type="primary", width='stretch', key="btn_prediksi"):
            if not komentar_input.strip():
                st.error("Harap masukkan teks komentar terlebih dahulu.")
            else:
                stop_words, fast_stem = load_sastrawi()
                with st.spinner("Memproses..."):
                    pred_lex, skor_lex = label_teks(komentar_input, kata_positif, kata_negatif)
                    teks_bersih = clean_post_stem(tokenize_pra_stem(komentar_input), stop_words, fast_stem)

                    vektor   = tfidf_model.transform([teks_bersih])
                    pred_nbc = nbc_model.predict(vektor)[0]
                    pred_rfc = rfc_model.predict(vektor)[0]
                    prob_nbc = nbc_model.predict_proba(vektor)[0]
                    prob_rfc = rfc_model.predict_proba(vektor)[0]
                    classes  = nbc_model.classes_

                st.markdown("---")
                st.markdown("#### Hasil Prediksi")
                for col, (nama, pred) in zip(st.columns(3), [
                    ("Lexicon (InSet)", pred_lex),
                    ("Naive Bayes", pred_nbc),
                    ("Random Forest", pred_rfc),
                ]):
                    emoji = {"positif": "😊", "negatif": "😟", "netral": "😐"}.get(pred, "")
                    warna = {"positif": "prediksi-positif", "negatif": "prediksi-negatif", "netral": "prediksi-netral"}.get(pred, "")
                    with col:
                        st.markdown(f"""
                        <div class="prediksi-box {warna}">
                            {emoji} {pred.upper()}<br>
                            <small style="font-weight:400;font-size:0.8rem;">{nama}</small>
                        </div>""", unsafe_allow_html=True)

                st.markdown("---")
                with st.expander("🔍 Detail Preprocessing"):
                    st.markdown(f"**Teks asli:** {komentar_input}")
                    st.markdown(f"**Setelah preprocessing:** `{teks_bersih}`")
                    st.markdown(f"**Skor InSet (per klausa, negasi ×{NEGASI_FAKTOR}):** `{skor_lex:+.2f}`")

                st.markdown("#### Probabilitas Keyakinan Model")

                def show_prob_chart(probs, cls_labels, title):
                    fig, ax = plt.subplots(figsize=(5, 2.5))
                    bar_colors = [COLORS.get(c, '#3b82f6') for c in cls_labels]
                    bars = ax.barh(cls_labels, probs * 100, color=bar_colors, edgecolor='none')
                    for bar, val in zip(bars, probs * 100):
                        ax.text(
                            bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                            f'{val:.1f}%', va='center', fontsize=10, color='white', fontweight='bold',
                        )
                    ax.set_xlim(0, 115)
                    ax.set_facecolor('#0f172a')
                    fig.patch.set_facecolor('#0f172a')
                    ax.tick_params(colors='white')
                    ax.spines[:].set_visible(False)
                    ax.set_title(title, color='white', fontsize=11, fontweight='bold', pad=8)
                    return fig

                prob_col1, prob_col2 = st.columns(2)
                with prob_col1:
                    fig = show_prob_chart(prob_nbc, classes, "Naive Bayes - Probabilitas")
                    st.pyplot(fig)
                    plt.close()
                with prob_col2:
                    fig = show_prob_chart(prob_rfc, classes, "Random Forest - Probabilitas")
                    st.pyplot(fig)
                    plt.close()


# =============================================================================
# FOOTER
# =============================================================================
st.markdown("---")
st.markdown("""
<div style="text-align:center;color:#475569;font-size:0.8rem;padding:1rem 0;">
    Dashboard Analisis Sentimen &mdash; Kondisi Ekonomi Indonesia &bull;
    Program Studi Teknik Informatika S1 &bull;
    Naive Bayes &amp; Random Forest + InSet Lexicon
</div>
""", unsafe_allow_html=True)
