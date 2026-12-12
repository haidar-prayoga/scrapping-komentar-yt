"""Entrypoint pipeline analisis sentimen komentar YouTube (InSet Lexicon, NBC, RFC)."""

import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

from src.config import (
    ANOTASI_BLIND,
    ANOTASI_DONE,
    BUANG_STOPWORD_DARI_KAMUS,
    CLEAN_CSV,
    DIR_ANOTASI,
    DIR_JURNAL,
    DIR_OUTPUT,
    DIR_PROCESSED,
    KONTRAS_POST,
    KONTRAS_PRE,
    KOREKSI_CSV,
    LABEL_MODE,
    META_CSV,
    NEGASI_FAKTOR,
    NEG_TXT,
    OVERLAP_RULE,
    POLA_FOKUS_KREATOR,
    POS_TXT,
    RANDOM_STATE,
    RAW_CSV,
    RINGKASAN_JSON,
    SPLIT_CSV,
    STOPWORD_SENTIMEN_TETAP,
)
from src.evaluasi import (
    bootstrap_selisih_f1,
    evaluasi_gold_standard,
    evaluasi_model_uji,
    jalankan_cross_validation,
    uji_mcnemar,
)
from src.kalibrasi import analisis_kalibrasi
from src.modeling import (
    bangun_fitur_tfidf,
    latih_semua_model,
    muat_atau_buat_split,
    simpan_model,
)
from src.pelabelan import (
    audit_dan_ablasi_kamus,
    bangun_kamus,
    jelaskan_komentar,
    label_baseline,
    label_klausa,
)
from src.praproses import (
    buat_stemmer_dan_stopword,
    clean_post_stem,
    parse_klausa,
    tokenize_pra_stem,
)
from src.visualisasi import buat_aset_jurnal, buat_visualisasi_output

warnings.filterwarnings('ignore')


def _to_py(o):
    """Konversi tipe numpy agar dapat diserialisasi ke JSON."""
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def _muat_kamus_dan_ringkasan(stop_words: set) -> tuple:
    print("=" * 70)
    print("1. MEMUAT SASTRAWI & KAMUS INSET LEXICON")
    print("=" * 70)

    kamus = bangun_kamus(
        POS_TXT, NEG_TXT, stop_words, KOREKSI_CSV, OVERLAP_RULE,
        buang_stopword=BUANG_STOPWORD_DARI_KAMUS,
    )
    pos_raw, neg_raw = kamus['pos_raw'], kamus['neg_raw']
    pos_dict, neg_dict = kamus['pos'], kamus['neg']
    kata_tugas = kamus['kata_tugas_dibuang']
    overlap = set(pos_raw) & set(neg_raw)
    pendek = sum(1 for w in list(pos_raw) + list(neg_raw) if len(w) < 4)

    print(f"Kamus Positif (asli) : {len(pos_raw):,} kata")
    print(f"Kamus Negatif (asli) : {len(neg_raw):,} kata")
    print(f"Kata ada di KEDUA kamus     : {len(overlap):,}")
    print(f"Entri kamus dengan panjang < 4 huruf: {pendek:,}")
    print(f"Kata tugas dibuang dari kamus : {len(kata_tugas):,} (stopword Sastrawi, kecuali "
          f"{len(STOPWORD_SENTIMEN_TETAP)} yang dipertahankan)")
    pd.DataFrame({
        'kata': sorted(kata_tugas),
        'bobot_pos_asli': [pos_raw.get(w) for w in sorted(kata_tugas)],
        'bobot_neg_asli': [neg_raw.get(w) for w in sorted(kata_tugas)],
    }).to_csv(os.path.join(DIR_OUTPUT, 'kata_tugas_dibuang_dari_kamus.csv'), index=False)

    n_koreksi = len(kamus['koreksi'])
    print(f"Koreksi domain diterapkan     : {n_koreksi} kata"
          + (f" ({KOREKSI_CSV})" if n_koreksi else " (data/lexicon/koreksi_domain.csv tidak ada)"))
    print(f"Aturan kata ganda (overlap)   : '{OVERLAP_RULE}' -> kamus aktif "
          f"+{len(pos_dict):,} / -{len(neg_dict):,}")
    print(f"Faktor negasi = {NEGASI_FAKTOR} | bobot kontras = {KONTRAS_PRE}/{KONTRAS_POST}")

    ringkasan_lex = {
        'leksikon': {
            'positif': len(pos_raw), 'negatif': len(neg_raw),
            'overlap': len(overlap), 'entri_kurang_4_huruf': pendek,
            'kata_tugas_dibuang': len(kata_tugas), 'aturan_overlap': OVERLAP_RULE,
            'aktif_positif': len(pos_dict), 'aktif_negatif': len(neg_dict),
            'faktor_negasi': NEGASI_FAKTOR, 'kontras_pre': KONTRAS_PRE, 'kontras_post': KONTRAS_POST,
        },
        'koreksi_domain': n_koreksi,
    }
    return kamus, ringkasan_lex


def _ringkas_sumber_dan_metadata(df: pd.DataFrame, ringkasan: dict):
    for kol in ['video_id', 'video', 'judul_video', 'kanal', 'channel', 'nama_kanal']:
        if kol in df.columns:
            print(f"Jumlah {kol:<12} unik        : {df[kol].nunique():,}")
            ringkasan.setdefault('sumber', {})[kol] = int(df[kol].nunique())
            df[kol].value_counts().to_csv(os.path.join(DIR_OUTPUT, f'sumber_{kol}.csv'))

    if os.path.exists(META_CSV) and 'video' in df.columns:
        meta = pd.read_csv(META_CSV)
        kunci = next((k for k in ('video_id', 'judul', 'url')
                      if k in meta.columns and df['video'].isin(meta[k]).mean() > 0.9), None)
        if kunci is None:
            print("[PERINGATAN] metadata_video.csv tidak cocok dengan kolom 'video' pada data raw.")
            return
        meta = meta.drop_duplicates(kunci)
        jml = df.groupby('video').size().rename('komentar_terkumpul')
        rv = meta.merge(jml, left_on=kunci, right_index=True, how='left')
        rv.to_csv(os.path.join(DIR_OUTPUT, 'ringkasan_video.csv'), index=False)
        info = {'jumlah_video': int(len(rv))}
        if 'kanal' in rv.columns:
            info['jumlah_kanal'] = int(rv['kanal'].nunique())
        if 'tanggal_unggah' in rv.columns:
            tg = pd.to_datetime(rv['tanggal_unggah'], errors='coerce')
            info['tanggal_unggah_terlama'] = str(tg.min().date())
            info['tanggal_unggah_terbaru'] = str(tg.max().date())
        print(f"Metadata video                 : {info}")
        ringkasan['video'] = info
    else:
        print("Metadata video                 : tidak ada (data/raw/metadata_video.csv)")


def _proses_data_raw(kamus: dict, stop_words: set, fast_stem, ringkasan: dict) -> tuple:
    print("\n" + "=" * 70)
    print("3. MEMPROSES DATA RAW DARI YOUTUBE")
    print("=" * 70)

    if not os.path.exists(RAW_CSV):
        raise FileNotFoundError(f"File raw data tidak ditemukan di: {RAW_CSV}")

    df = pd.read_csv(RAW_CSV)
    n_raw = len(df)
    print(f"Data raw dimuat                : {n_raw:,} baris")
    _ringkas_sumber_dan_metadata(df, ringkasan)

    df = df.dropna(subset=['komentar']).copy()
    df['_kunci'] = (df['komentar'].astype(str).str.lower()
                    .str.replace(r'\s+', ' ', regex=True).str.strip())
    df = df[df['_kunci'] != '']
    n_nonkosong = len(df)
    df = df.drop_duplicates(subset='_kunci').drop(columns='_kunci').reset_index(drop=True)
    n_dedup = len(df)
    print(f"Setelah buang kosong           : {n_nonkosong:,}")
    print(f"Setelah deduplikasi            : {n_dedup:,}  (duplikat dibuang: {n_nonkosong - n_dedup:,})")

    df.insert(0, 'id_komentar', np.arange(len(df)))
    pos_dict, neg_dict = kamus['pos'], kamus['neg']

    t0 = time.time()
    tokens_list = df['komentar'].apply(tokenize_pra_stem)
    hasil_label = [label_baseline(tk, pos_dict, neg_dict) for tk in tokens_list]
    df['label_baseline'] = [h[0] for h in hasil_label]
    df['skor_baseline']  = [h[1] for h in hasil_label]
    df['n_cocok']        = [h[2] for h in hasil_label]

    parsed = df['komentar'].apply(parse_klausa)
    parsed_map = dict(zip(df['id_komentar'], parsed))
    tokens_map = dict(zip(df['id_komentar'], tokens_list))
    hasil_k = [label_klausa(p, pos_dict, neg_dict) for p in parsed]
    df['label_klausa']  = [h[0] for h in hasil_k]
    df['skor_klausa']   = [h[1] for h in hasil_k]
    df['kontras']       = [h[2] for h in hasil_k]
    df['campuran']      = [h[3] for h in hasil_k]
    df['fokus_kreator'] = df['komentar'].astype(str).str.lower().str.contains(
        POLA_FOKUS_KREATOR, regex=True
    )

    if LABEL_MODE == 'baseline':
        df['label'], df['skor'] = df['label_baseline'], df['skor_baseline']
    else:
        df['label'], df['skor'] = df['label_klausa'], df['skor_klausa']
    print(f"LABEL_MODE aktif: {LABEL_MODE}")

    df['komentar_bersih'] = tokens_list.apply(lambda tk: clean_post_stem(tk, stop_words, fast_stem))
    df[df['komentar_bersih'].str.strip() == ''][['id_komentar', 'komentar']].to_csv(
        os.path.join(DIR_OUTPUT, 'komentar_dibuang_kosong.csv'), index=False,
    )
    df_clean = df[df['komentar_bersih'].str.strip() != ''].copy().reset_index(drop=True)
    print(f"Dibuang karena kosong setelah praproses: {(df['komentar_bersih'].str.strip() == '').sum():,} "
          f"(lihat output/komentar_dibuang_kosong.csv)")
    print(f"Praproses & pelabelan selesai ({time.time() - t0:.1f} dtk). Total data bersih: {len(df_clean):,}")

    df_clean.to_csv(CLEAN_CSV, index=False, encoding='utf-8')

    dist = df_clean['label'].value_counts()
    dist_pct = df_clean['label'].value_counts(normalize=True) * 100
    print("\nDistribusi sentimen:")
    for k in dist.index:
        print(f"  {k:<8}: {dist[k]:>6,}  ({dist_pct[k]:.2f}%)")

    cakupan = (df_clean['n_cocok'] > 0).mean() * 100
    net = df_clean[df_clean['label'] == 'netral']
    net_tanpa_kata = (net['n_cocok'] == 0).sum()
    net_saling_tiadakan = (net['n_cocok'] > 0).sum()
    print(f"\nCakupan leksikon (komentar >=1 kata cocok): {cakupan:.2f}%")
    print(f"Netral tanpa kata cocok       : {net_tanpa_kata:,}")
    print(f"Netral karena skor saling meniadakan: {net_saling_tiadakan:,}")

    ringkasan['data'] = {
        'raw': n_raw, 'setelah_buang_kosong': n_nonkosong,
        'setelah_dedup': n_dedup, 'bersih': len(df_clean),
        'distribusi': {k: int(v) for k, v in dist.items()},
        'distribusi_persen': {k: round(float(v), 2) for k, v in dist_pct.items()},
        'cakupan_leksikon_persen': round(float(cakupan), 2),
        'netral_tanpa_kata_cocok': int(net_tanpa_kata),
        'netral_skor_saling_meniadakan': int(net_saling_tiadakan),
    }
    return df_clean, tokens_map, parsed_map


def run_pipeline():
    """Menjalankan seluruh tahapan pipeline penelitian dari data mentah hingga ekspor output."""
    for d in (DIR_PROCESSED, DIR_ANOTASI, DIR_OUTPUT, DIR_JURNAL):
        os.makedirs(d, exist_ok=True)

    _, stop_words, fast_stem = buat_stemmer_dan_stopword()
    kamus, ringkasan = _muat_kamus_dan_ringkasan(stop_words)

    df_clean, tokens_map, parsed_map = _proses_data_raw(kamus, stop_words, fast_stem, ringkasan)
    hasil_audit = audit_dan_ablasi_kamus(
        df_clean, tokens_map, parsed_map, kamus, stop_words, DIR_OUTPUT, LABEL_MODE,
    )
    berubah = hasil_audit['berubah']
    ringkasan['sensitivitas_overlap_label'] = hasil_audit['sensitivitas_overlap_label']
    ringkasan['ablasi_label'] = hasil_audit['ablasi_label']

    print("\n" + "=" * 70)
    print("4. SPLIT DATA 80:20 LALU TF-IDF (tanpa kebocoran)")
    print("=" * 70)
    idx_train, idx_test = muat_atau_buat_split(df_clean, SPLIT_CSV)
    X_tr_txt = df_clean.loc[idx_train, 'komentar_bersih']
    X_te_txt = df_clean.loc[idx_test, 'komentar_bersih']
    y_train  = df_clean.loc[idx_train, 'label']
    y_test   = df_clean.loc[idx_test, 'label']

    tfidf, X_train, X_test = bangun_fitur_tfidf(X_tr_txt, X_te_txt)
    print(f"Dimensi fitur TF-IDF : {X_train.shape[1]:,}")
    print(f"Data latih           : {X_train.shape[0]:,}")
    print(f"Data uji             : {X_test.shape[0]:,}")
    ringkasan['split'] = {
        'latih': int(X_train.shape[0]), 'uji': int(X_test.shape[0]), 'fitur': int(X_train.shape[1]),
    }

    print("\n" + "=" * 70)
    print("5. MELATIH MODEL (NBC & RFC)")
    print("=" * 70)
    models = latih_semua_model(X_train, y_train, RANDOM_STATE)
    labels_order = [str(c) for c in models['Naive Bayes'].classes_]
    print(f"Urutan kelas model: {labels_order}")

    print("\n" + "=" * 70)
    print("6. EVALUASI MODEL")
    print("=" * 70)
    hasil_evaluasi, metrik_json, cm_json = evaluasi_model_uji(
        models, X_test, y_test, labels_order, DIR_OUTPUT,
    )
    ringkasan['metrik'] = metrik_json
    ringkasan['confusion_matrix'] = cm_json

    print("\n" + "=" * 70)
    print("7. 5-FOLD STRATIFIED CROSS-VALIDATION (data latih)")
    print("=" * 70)
    ringkasan['cv'] = jalankan_cross_validation(X_tr_txt, y_train, DIR_OUTPUT)

    print("\n" + "=" * 70)
    print("8. UJI McNEMAR")
    print("=" * 70)
    ringkasan['mcnemar'] = uji_mcnemar(
        y_test.values,
        hasil_evaluasi['Naive Bayes']['y_pred'],
        hasil_evaluasi['Random Forest']['y_pred'],
    )
    print("\nBootstrap 95% CI selisih F1-macro (1000 resampel data uji):")
    ringkasan['bootstrap_f1_macro'] = bootstrap_selisih_f1(y_test.values, hasil_evaluasi)

    print("\n" + "=" * 70)
    print("9. PROBABILITAS KEYAKINAN & KALIBRASI")
    print("=" * 70)
    analisis_kal, keyakinan_ringkas = analisis_kalibrasi(
        models, X_test, y_test, df_clean.loc[idx_test, 'id_komentar'].values, DIR_OUTPUT,
    )
    ringkasan['keyakinan'] = keyakinan_ringkas

    print("\n" + "=" * 70)
    print("10. ANOTASI MANUAL (Cohen's Kappa & Gold Standard)")
    print("=" * 70)
    out_gold, baris_ab = evaluasi_gold_standard(
        df_clean, idx_test, hasil_evaluasi, labels_order, parsed_map, kamus, stop_words,
        {
            'anotasi_blind': ANOTASI_BLIND,
            'anotasi_done': ANOTASI_DONE,
            'dir_output': DIR_OUTPUT,
            'dir_jurnal': DIR_JURNAL,
            'pos_txt': POS_TXT,
            'neg_txt': NEG_TXT,
            'koreksi_csv': KOREKSI_CSV,
        },
    )
    if out_gold is not None:
        ringkasan['gold_standard'] = out_gold

    print("\n" + "=" * 70)
    print("11. VISUALISASI -> output/")
    print("=" * 70)
    buat_visualisasi_output(df_clean, hasil_evaluasi, analisis_kal, y_test, labels_order, DIR_OUTPUT)

    print("\n" + "=" * 70)
    print("11b. TABEL & GAMBAR JURNAL -> output/jurnal/")
    print("=" * 70)
    dist_kanal = buat_aset_jurnal(
        df_clean, hasil_evaluasi, analisis_kal, y_test, labels_order, META_CSV, DIR_JURNAL,
    )
    if dist_kanal is not None:
        ringkasan['distribusi_per_jenis_kanal'] = dist_kanal
    if baris_ab is not None:
        ringkasan['ablasi_kamus_vs_acuan'] = baris_ab

    print("\n" + "=" * 70)
    print("12. MENYIMPAN RINGKASAN & MODEL")
    print("=" * 70)
    with open(RINGKASAN_JSON, 'w', encoding='utf-8') as f:
        json.dump(ringkasan, f, indent=2, ensure_ascii=False, default=_to_py)
    simpan_model(models, tfidf, DIR_OUTPUT)
    print("[OK] output/hasil_ringkasan.json, model_nbc.pkl, model_rfc.pkl, tfidf_vectorizer.pkl")
    print("\n" + "=" * 70)
    print("PIPELINE SELESAI. Jalankan dasbor: streamlit run dashboard.py")
    print("=" * 70)

    if berubah.any():
        print("\nDIAGNOSIS 5 KOMENTAR YANG LABELNYA BERUBAH (aturan v3):")
        for _, r in df_clean[berubah].sample(min(5, int(berubah.sum())), random_state=RANDOM_STATE).iterrows():
            print(f"  label v2={r['label_baseline']} | label v3={r['label_klausa']}")
            jelaskan_komentar(str(r['komentar']), kamus)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    if '--jelaskan' in sys.argv:
        _, stop_words, _ = buat_stemmer_dan_stopword()
        kamus = bangun_kamus(
            POS_TXT, NEG_TXT, stop_words, KOREKSI_CSV, OVERLAP_RULE,
            buang_stopword=BUANG_STOPWORD_DARI_KAMUS,
        )
        for teks_ in sys.argv[sys.argv.index('--jelaskan') + 1:]:
            jelaskan_komentar(teks_, kamus)
        return

    run_pipeline()


if __name__ == '__main__':
    main()
