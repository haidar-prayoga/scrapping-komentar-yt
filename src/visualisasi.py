"""Pembuatan visualisasi grafik PNG (output/) dan aset artikel jurnal (output/jurnal/)."""

import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix
from wordcloud import WordCloud

from src.config import KANAL_BERITA, RANDOM_STATE


def buat_visualisasi_output(
    df_clean: pd.DataFrame,
    hasil_evaluasi: dict,
    analisis_kal: dict,
    y_test,
    labels_order: list,
    dir_output: str,
):
    """Menghasilkan seluruh grafik PNG untuk dashboard dan eksplorasi di output/."""
    sns.set_theme(style='whitegrid')
    plt.rcParams['font.sans-serif'] = 'DejaVu Sans'

    # 1. Distribusi label
    plt.figure(figsize=(7, 6))
    lc = df_clean['label'].value_counts()
    cp = {'positif': '#2ecc71', 'negatif': '#e74c3c', 'netral': '#3498db'}
    plt.pie(
        lc.values,
        labels=[f"{k.capitalize()} ({v:,})" for k, v in zip(lc.index, lc.values)],
        autopct='%1.1f%%',
        colors=[cp.get(c, '#95a5a6') for c in lc.index],
        startangle=140,
        explode=[0.04 if c == 'positif' else 0 for c in lc.index],
        shadow=True,
    )
    plt.title('Distribusi Sentimen Opini Publik YouTube (InSet Lexicon)',
              fontsize=13, fontweight='bold', pad=15)
    plt.tight_layout()
    plt.savefig(os.path.join(dir_output, 'distribusi_label.png'), dpi=300)
    plt.close()

    # 2. Perbandingan performa (macro)
    metrik_kolom = ['Akurasi', 'Precision_macro', 'Recall_macro', 'F1_macro']
    metrik_label = ['Akurasi', 'Precision\n(macro)', 'Recall\n(macro)', 'F1-Score\n(macro)']
    nb_s = [hasil_evaluasi['Naive Bayes'][m] * 100 for m in metrik_kolom]
    rf_s = [hasil_evaluasi['Random Forest'][m] * 100 for m in metrik_kolom]
    x, w = np.arange(len(metrik_kolom)), 0.35
    fig, ax = plt.subplots(figsize=(9, 5.5))
    r1 = ax.bar(x - w / 2, nb_s, w, label='Naive Bayes Classifier', color='#F39C12')
    r2 = ax.bar(x + w / 2, rf_s, w, label='Random Forest Classifier', color='#8E44AD')
    ax.set_ylabel('Persentase (%)', fontsize=11, fontweight='bold')
    ax.set_title('Perbandingan Kinerja Model: NBC vs Random Forest (macro-average)',
                 fontsize=13, fontweight='bold', pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(metrik_label, fontsize=11)
    ax.set_ylim(0, 105)
    ax.legend(frameon=True, facecolor='white', framealpha=0.9)
    for rs in (r1, r2):
        for r in rs:
            ax.annotate(
                f'{r.get_height():.2f}%',
                xy=(r.get_x() + r.get_width() / 2, r.get_height()),
                xytext=(0, 3), textcoords='offset points', ha='center', va='bottom',
                fontsize=9, fontweight='bold',
            )
    plt.tight_layout()
    plt.savefig(os.path.join(dir_output, 'perbandingan_performa.png'), dpi=300)
    plt.close()

    # 3. Confusion matrix (individual & gabungan)
    for model_name, suf in [('Naive Bayes', 'nbc'), ('Random Forest', 'rfc')]:
        cm = confusion_matrix(y_test, hasil_evaluasi[model_name]['y_pred'], labels=labels_order)
        plt.figure(figsize=(6, 5))
        sns.heatmap(
            cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=[l.capitalize() for l in labels_order],
            yticklabels=[l.capitalize() for l in labels_order],
        )
        plt.title(f'Confusion Matrix — {model_name}', fontsize=12, fontweight='bold', pad=12)
        plt.xlabel('Prediksi Model', fontsize=10, fontweight='bold')
        plt.ylabel('Label Aktual', fontsize=10, fontweight='bold')
        plt.tight_layout()
        plt.savefig(os.path.join(dir_output, f'confusion_matrix_{suf}.png'), dpi=300)
        plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (model_name, cm_name) in zip(axes, [('Naive Bayes', 'Oranges'), ('Random Forest', 'Purples')]):
        cm = confusion_matrix(y_test, hasil_evaluasi[model_name]['y_pred'], labels=labels_order)
        sns.heatmap(
            cm, annot=True, fmt='d', cmap=cm_name, ax=ax,
            xticklabels=[l.capitalize() for l in labels_order],
            yticklabels=[l.capitalize() for l in labels_order],
        )
        ax.set_title(f'Confusion Matrix: {model_name}', fontsize=12, fontweight='bold')
        ax.set_xlabel('Prediksi Model', fontsize=10)
        ax.set_ylabel('Label Aktual', fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(dir_output, 'confusion_matrix.png'), dpi=300)
    plt.close()

    # 4. Reliability diagram
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    for ax, (nama, warna) in zip(axes, [('Naive Bayes', '#F39C12'), ('Random Forest', '#8E44AD')]):
        tb = analisis_kal[nama]['tabel_bin'].dropna()
        ax.plot([0, 1], [0, 1], '--', color='gray', label='Kalibrasi sempurna')
        ax.plot(tb['conf'], tb['acc'], marker='o', color=warna, label=nama)
        for _, r in tb.iterrows():
            ax.annotate(f"{int(r['n'])}", (r['conf'], r['acc']), textcoords='offset points',
                        xytext=(0, 7), ha='center', fontsize=8)
        ax.set_title(
            f"{nama}\nECE={analisis_kal[nama]['ece_10bin']:.3f} | "
            f"Brier={analisis_kal[nama]['brier_multiclass']:.3f}",
            fontsize=11, fontweight='bold',
        )
        ax.set_xlabel('Rata-rata keyakinan per bin')
        ax.set_xlim(0, 1.02)
        ax.set_ylim(0, 1.05)
        ax.legend(loc='upper left')
    axes[0].set_ylabel('Akurasi aktual per bin')
    plt.suptitle('Reliability Diagram (angka = jumlah sampel per bin)', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(dir_output, 'reliability_diagram.png'), dpi=300)
    plt.close()

    # 5. Distribusi confidence: benar vs salah
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=False)
    bins_h = np.linspace(0.3, 1.0, 15)
    for ax, nama in zip(axes, ['Naive Bayes', 'Random Forest']):
        cf, bn = analisis_kal[nama]['conf'], analisis_kal[nama]['benar']
        ax.hist(cf[bn], bins=bins_h, alpha=0.65, label='Prediksi benar', color='#2ecc71')
        ax.hist(cf[~bn], bins=bins_h, alpha=0.65, label='Prediksi salah', color='#e74c3c')
        ax.set_title(nama, fontsize=12, fontweight='bold')
        ax.set_xlabel('Confidence = max P(y|x)')
        ax.set_ylabel('Jumlah komentar')
        ax.legend()
    plt.suptitle('Distribusi Probabilitas Keyakinan: Prediksi Benar vs Salah',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(dir_output, 'distribusi_confidence.png'), dpi=300)
    plt.close()

    # 6. WordCloud
    for sentimen, cmap_wc in [('positif', 'Greens'), ('negatif', 'Reds'), ('netral', 'Blues')]:
        teks = ' '.join(df_clean[df_clean['label'] == sentimen]['komentar_bersih'])
        if teks.strip():
            wc = WordCloud(
                width=800, height=450, background_color='white', colormap=cmap_wc,
                max_words=150, random_state=RANDOM_STATE,
            ).generate(teks)
            plt.figure(figsize=(10, 5.5))
            plt.imshow(wc, interpolation='bilinear')
            plt.axis('off')
            plt.title(f'WordCloud Sentimen {sentimen.capitalize()}',
                      fontsize=14, fontweight='bold', pad=12)
            plt.tight_layout()
            plt.savefig(os.path.join(dir_output, f'wordcloud_{sentimen}.png'), dpi=300)
            plt.close()
    print("[OK] Semua gambar tersimpan di output/.")


def buat_aset_jurnal(
    df_clean: pd.DataFrame,
    hasil_evaluasi: dict,
    analisis_kal: dict,
    y_test,
    labels_order: list,
    meta_csv: str,
    dir_jurnal: str,
) -> dict:
    """Menghasilkan gambar JPEG 300 dpi hitam-putih & tabel jenis kanal untuk artikel jurnal."""
    os.makedirs(dir_jurnal, exist_ok=True)
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'DejaVu Serif'],
        'font.size': 10,
    })

    def simpan_jpg(fig, nama):
        fig.savefig(
            os.path.join(dir_jurnal, nama), dpi=300, format='jpg',
            bbox_inches='tight', pil_kwargs={'quality': 95},
        )
        plt.close(fig)

    dist_kanal = None
    if os.path.exists(meta_csv):
        mv = pd.read_csv(meta_csv)
        mv['kanal'] = mv['kanal'].astype(str).str.strip()
        mv['jenis_kanal'] = np.where(mv['kanal'].isin(KANAL_BERITA), 'Berita', 'Kreator')
        peta_jenis = dict(zip(mv['url'], mv['jenis_kanal']))
        jenis = df_clean['video'].map(peta_jenis)
        if jenis.notna().all():
            tb = pd.crosstab(jenis, df_clean['label'])
            tb['jumlah_video'] = mv.groupby('jenis_kanal').size()
            tb['total_komentar'] = tb[['negatif', 'netral', 'positif']].sum(axis=1)
            tb.to_csv(os.path.join(dir_jurnal, 'tabel_distribusi_per_jenis_kanal.csv'))
            dist_kanal = {j: {k: int(v) for k, v in tb.loc[j].items()} for j in tb.index}
            print(tb)

    # Gambar: perbandingan kinerja (batang berarsir hitam-putih)
    kol = ['Akurasi', 'Precision_macro', 'Recall_macro', 'F1_macro']
    lbl = ['Akurasi', 'Presisi\n(macro)', 'Recall\n(macro)', 'F1-Score\n(macro)']
    mdl = [
        ('Naive Bayes', 'NBC', '///', 'white'),
        ('Naive Bayes (prior seragam)', 'NBC (prior seragam)', '...', 'white'),
        ('Random Forest', 'RFC', 'xxx', '#BFBFBF'),
    ]
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    xb, wb = np.arange(len(kol)), 0.26
    for k_, (nm, lab_m, hatch, fc) in enumerate(mdl):
        v = [hasil_evaluasi[nm][c] * 100 for c in kol]
        bars = ax.bar(xb + (k_ - 1) * wb, v, wb, label=lab_m, hatch=hatch,
                      facecolor=fc, edgecolor='black', linewidth=0.8)
        for b_ in bars:
            ax.text(b_.get_x() + b_.get_width() / 2, b_.get_height() + 1,
                    f'{b_.get_height():.1f}', ha='center', va='bottom', fontsize=7)
    ax.set_xticks(xb)
    ax.set_xticklabels(lbl)
    ax.set_ylabel('Nilai (%)')
    ax.set_ylim(0, 85)
    ax.legend(frameon=False, ncol=3, loc='upper center', bbox_to_anchor=(0.5, 1.13), fontsize=8)
    for sp_ in ('top', 'right'):
        ax.spines[sp_].set_visible(False)
    simpan_jpg(fig, 'gambar_kinerja_model.jpg')

    # Gambar: reliability diagram (hitam-putih)
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    ax.plot([0, 1], [0, 1], linestyle=':', color='black', linewidth=1, label='Kalibrasi sempurna')
    for nm, lab_m, mk_, ls_ in [('Naive Bayes', 'NBC', 'o', '--'), ('Random Forest', 'RFC', 's', '-')]:
        tbin = analisis_kal[nm]['tabel_bin'].dropna()
        ax.plot(
            tbin['conf'], tbin['acc'], marker=mk_, linestyle=ls_, color='black',
            markerfacecolor='white' if mk_ == 'o' else 'black', linewidth=1, markersize=5,
            label=f"{lab_m} (ECE = {analisis_kal[nm]['ece_10bin']:.3f})",
        )
    ax.set_xlabel('Rata-rata keyakinan per interval')
    ax.set_ylabel('Akurasi per interval')
    ax.set_xlim(0.3, 1.0)
    ax.set_ylim(0.3, 1.02)
    ax.legend(frameon=False, fontsize=8, loc='upper left')
    for sp_ in ('top', 'right'):
        ax.spines[sp_].set_visible(False)
    simpan_jpg(fig, 'gambar_reliability_diagram.jpg')

    # Gambar: confusion matrix (skala abu-abu)
    fig, axs = plt.subplots(1, 2, figsize=(6.5, 2.9))
    for ax, nm, lab_m in zip(axs, ['Naive Bayes', 'Random Forest'], ['NBC', 'RFC']):
        cm_ = confusion_matrix(y_test, hasil_evaluasi[nm]['y_pred'], labels=labels_order)
        sns.heatmap(
            cm_, annot=True, fmt='d', cmap='Greys', cbar=False, ax=ax,
            linewidths=0.5, linecolor='black', annot_kws={'fontsize': 9},
            xticklabels=[l.capitalize() for l in labels_order],
            yticklabels=[l.capitalize() for l in labels_order],
        )
        ax.set_title(lab_m, fontsize=10)
        ax.set_xlabel('Prediksi')
        ax.set_ylabel('Aktual')
    plt.tight_layout()
    simpan_jpg(fig, 'gambar_confusion_matrix.jpg')
    print(f"[OK] Tabel & gambar jurnal tersimpan di {dir_jurnal}")
    return dist_kanal
