"""Evaluasi klasifikasi, cross-validation, uji McNemar, bootstrap CI, dan validasi gold standard."""

import os

import numpy as np
import pandas as pd
from scipy.stats import chi2 as chi2_dist
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

try:
    from scipy.stats import binomtest
except Exception:
    binomtest = None

from src.config import (
    ANOTASI_INDEPENDEN,
    ANOTASI_N,
    KONTRAS_PRE,
    N_FOLDS,
    OVERLAP_RULE,
    RANDOM_STATE,
    TFIDF_PARAMS,
)
from src.pelabelan import bangun_kamus, label_klausa, terapkan_aturan_overlap
from src.praproses import parse_klausa


def hitung_metrik(y_true, y_pred) -> dict:
    """Menghitung akurasi serta precision, recall, F1 macro dan weighted."""
    return {
        'Akurasi':            accuracy_score(y_true, y_pred),
        'Precision_macro':    precision_score(y_true, y_pred, average='macro',    zero_division=0),
        'Recall_macro':       recall_score(y_true, y_pred, average='macro',       zero_division=0),
        'F1_macro':           f1_score(y_true, y_pred, average='macro',           zero_division=0),
        'Precision_weighted': precision_score(y_true, y_pred, average='weighted', zero_division=0),
        'Recall_weighted':    recall_score(y_true, y_pred, average='weighted',    zero_division=0),
        'F1_weighted':        f1_score(y_true, y_pred, average='weighted',        zero_division=0),
    }


def evaluasi_model_uji(models: dict, X_test, y_test, labels_order: list, dir_output: str):
    """Mengevaluasi seluruh model pada data uji dan mengekspor metrik_model.csv & metrik_per_kelas.csv."""
    model_eval = [
        ('Naive Bayes', models['Naive Bayes']),
        ('Random Forest', models['Random Forest']),
        ('Naive Bayes (prior seragam)', models['Naive Bayes (prior seragam)']),
    ]
    hasil_evaluasi = {}
    for nama, model in model_eval:
        y_pred = model.predict(X_test)
        m = hitung_metrik(y_test, y_pred)
        m['y_pred'] = y_pred
        hasil_evaluasi[nama] = m
        print(f"\n--- {nama} ---")
        for k, v in m.items():
            if k != 'y_pred':
                print(f"  {k:<19}: {v * 100:6.2f}%")
        print(classification_report(y_test, y_pred, labels=labels_order, zero_division=0))

    tabel_metrik = pd.DataFrame({
        n: {k: v for k, v in m.items() if k != 'y_pred'}
        for n, m in hasil_evaluasi.items()
    }).T
    tabel_metrik.to_csv(os.path.join(dir_output, 'metrik_model.csv'), float_format='%.6f')

    rows = []
    for nama, _ in model_eval:
        rep = classification_report(
            y_test, hasil_evaluasi[nama]['y_pred'],
            labels=labels_order, output_dict=True, zero_division=0,
        )
        for k in labels_order:
            rows.append({
                'model': nama,
                'kelas': k,
                **{a: rep[k][a] for a in ('precision', 'recall', 'f1-score', 'support')},
            })
    pd.DataFrame(rows).to_csv(
        os.path.join(dir_output, 'metrik_per_kelas.csv'),
        index=False, float_format='%.6f',
    )

    metrik_json = {
        n: {k: float(v) for k, v in m.items() if k != 'y_pred'}
        for n, m in hasil_evaluasi.items()
    }
    cm_json = {
        'urutan_kelas': labels_order,
        **{
            n: confusion_matrix(y_test, hasil_evaluasi[n]['y_pred'], labels=labels_order).tolist()
            for n, _ in model_eval
        },
    }
    return hasil_evaluasi, metrik_json, cm_json


def jalankan_cross_validation(
    X_tr_txt,
    y_train,
    dir_output: str,
    tfidf_params: dict = None,
    n_folds: int = N_FOLDS,
    random_state: int = RANDOM_STATE,
) -> list:
    """5-fold stratified CV dengan TF-IDF di-fit ulang di setiap lipatan."""
    params = TFIDF_PARAMS if tfidf_params is None else tfidf_params
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_state)
    rows_cv = []
    kandidat = [
        ('Naive Bayes', MultinomialNB()),
        ('Random Forest', RandomForestClassifier(
            n_estimators=100, random_state=random_state, n_jobs=-1, class_weight='balanced',
        )),
    ]
    for nama, model in kandidat:
        pipe = Pipeline([('tfidf', TfidfVectorizer(**params)), ('clf', model)])
        cv = cross_validate(pipe, X_tr_txt, y_train, cv=skf,
                            scoring=['accuracy', 'f1_macro'], n_jobs=1)
        rows_cv.append({
            'model': nama,
            'akurasi_mean': cv['test_accuracy'].mean(),
            'akurasi_std': cv['test_accuracy'].std(),
            'f1_macro_mean': cv['test_f1_macro'].mean(),
            'f1_macro_std': cv['test_f1_macro'].std(),
        })
        print(f"{nama:<14} akurasi {cv['test_accuracy'].mean()*100:.2f}% ± {cv['test_accuracy'].std()*100:.2f} | "
              f"F1 macro {cv['test_f1_macro'].mean()*100:.2f}% ± {cv['test_f1_macro'].std()*100:.2f}")

    pd.DataFrame(rows_cv).to_csv(
        os.path.join(dir_output, 'cv_hasil.csv'), index=False, float_format='%.6f',
    )
    return rows_cv


def uji_mcnemar(y_true, y_pred_nb, y_pred_rf) -> dict:
    """Menguji perbedaan akurasi NBC vs RFC pada data uji yang sama."""
    benar_nb = (y_pred_nb == y_true)
    benar_rf = (y_pred_rf == y_true)
    b = int(np.sum(benar_nb & ~benar_rf))
    c = int(np.sum(~benar_nb & benar_rf))
    if b + c > 0:
        chi2_stat = (abs(b - c) - 1) ** 2 / (b + c)
        p_chi2 = float(chi2_dist.sf(chi2_stat, 1))
        p_exact = float(binomtest(min(b, c), b + c, 0.5).pvalue) if binomtest else None
    else:
        chi2_stat, p_chi2, p_exact = 0.0, 1.0, 1.0

    p_pakai = p_exact if (p_exact is not None and (b + c) < 25) else p_chi2
    print(f"Hanya NB benar (b): {b:,} | Hanya RF benar (c): {c:,}")
    print(f"chi2 = {chi2_stat:.4f} | p (chi2) = {p_chi2:.4f} | p (exact) = {p_exact}")
    print("Kesimpulan (alpha=0.05):",
          "perbedaan SIGNIFIKAN" if p_pakai < 0.05 else "perbedaan TIDAK signifikan")
    return {
        'b_hanya_NB_benar': b,
        'c_hanya_RF_benar': c,
        'chi2': float(chi2_stat),
        'p_chi2': p_chi2,
        'p_exact': p_exact,
        'signifikan_alpha_0_05': bool(p_pakai < 0.05),
    }


def bootstrap_selisih_f1(
    y_true,
    hasil_evaluasi: dict,
    random_state: int = RANDOM_STATE,
    n_resamples: int = 1000,
) -> dict:
    """Menghitung selang kepercayaan bootstrap 95% untuk selisih F1-macro RFC terhadap NBC."""
    rng_b = np.random.RandomState(random_state)
    yt = np.asarray(y_true)
    n_uji = len(yt)
    pred_b = {
        n: hasil_evaluasi[n]['y_pred']
        for n in ('Naive Bayes', 'Random Forest', 'Naive Bayes (prior seragam)')
    }
    sel_nb, sel_nbu = [], []
    for _ in range(n_resamples):
        ib = rng_b.randint(0, n_uji, n_uji)
        f_rf = f1_score(yt[ib], pred_b['Random Forest'][ib], average='macro')
        sel_nb.append(f_rf - f1_score(yt[ib], pred_b['Naive Bayes'][ib], average='macro'))
        sel_nbu.append(f_rf - f1_score(yt[ib], pred_b['Naive Bayes (prior seragam)'][ib], average='macro'))

    boot = {}
    for nama_b, arr in (('RF_minus_NB', sel_nb), ('RF_minus_NB_prior_seragam', sel_nbu)):
        lo, hi = np.percentile(arr, [2.5, 97.5])
        boot[nama_b] = {
            'rata2': float(np.mean(arr)),
            'ci95_bawah': float(lo),
            'ci95_atas': float(hi),
            'signifikan': bool(lo > 0 or hi < 0),
        }
        print(f"  {nama_b:<28}: {np.mean(arr)*100:+.2f} poin  CI95 [{lo*100:+.2f}, {hi*100:+.2f}]"
              f"  -> {'signifikan' if boot[nama_b]['signifikan'] else 'TIDAK signifikan'}")
    return boot


def evaluasi_gold_standard(
    df_clean: pd.DataFrame,
    idx_test,
    hasil_evaluasi: dict,
    labels_order: list,
    parsed_map: dict,
    kamus: dict,
    stop_words: set,
    paths: dict,
) -> tuple:
    """Mengekspor sampel blind (jika belum ada) dan mengevaluasi gold standard + ablasi kamus."""
    anotasi_blind = paths['anotasi_blind']
    anotasi_done = paths['anotasi_done']
    dir_output = paths['dir_output']
    dir_jurnal = paths['dir_jurnal']

    if not os.path.exists(anotasi_blind):
        rng = np.random.RandomState(RANDOM_STATE)
        n_s = min(ANOTASI_N, len(idx_test))
        pilih = rng.choice(np.array(idx_test), size=n_s, replace=False)
        blind = df_clean.loc[pilih, ['id_komentar', 'komentar']].copy()
        blind['anotator_1'] = ''
        blind['anotator_2'] = ''
        blind['label_konsensus'] = ''
        blind['target_opini'] = ''
        blind.to_csv(anotasi_blind, index=False, encoding='utf-8-sig')
        print(f"[OK] Sampel anotasi (n={n_s}) diekspor: {anotasi_blind}")
    else:
        print(f"Sampel anotasi sudah ada (tidak ditimpa): {anotasi_blind}")

    if not os.path.exists(anotasi_done):
        print("anotasi_manual.csv belum ada -> tahap Kappa & gold standard dilewati.")
        return None, None

    gold = pd.read_csv(anotasi_done)
    for kol in ('anotator_1', 'anotator_2', 'label_konsensus'):
        gold[kol] = gold[kol].astype(str).str.strip().str.lower()
    gold = gold[gold['label_konsensus'].isin(labels_order)]

    ids_uji = set(df_clean.loc[idx_test, 'id_komentar'])
    if not set(gold['id_komentar']).issubset(ids_uji):
        print("[PERINGATAN] Ada id anotasi yang bukan data uji -> berpotensi bocor. "
              "Regenerate sampel jika data berubah.")
    gold = gold[gold['id_komentar'].isin(ids_uji)]
    if len(gold) == 0:
        print("File anotasi ada tetapi belum terisi/valid.")
        return None, None

    pos_uji = pd.Series(np.arange(len(idx_test)), index=df_clean.loc[idx_test, 'id_komentar'].values)
    ix = pos_uji.loc[gold['id_komentar']].values
    ref = df_clean.set_index('id_komentar')
    idxs = gold['id_komentar'].values
    lab_leks = ref.loc[idxs, 'label'].values
    gold_y = gold['label_konsensus'].values

    out_gold = {
        'n': int(len(gold)),
        'desain_anotasi': (
            'dua anotator independen' if ANOTASI_INDEPENDEN else
            'label peneliti diperiksa anotator kedua (kappa antaranotator tidak dilaporkan)'
        ),
        'kappa_leksikon_vs_konsensus': float(cohen_kappa_score(lab_leks, gold_y)),
        'akurasi_leksikon_vs_gold': float(accuracy_score(gold_y, lab_leks)),
        'f1_macro_leksikon_vs_gold': float(f1_score(gold_y, lab_leks, average='macro')),
    }
    if ANOTASI_INDEPENDEN:
        out_gold['kappa_antar_anotator'] = float(
            cohen_kappa_score(gold['anotator_1'], gold['anotator_2'])
        )

    for nama in ('Naive Bayes', 'Random Forest'):
        yp = hasil_evaluasi[nama]['y_pred'][ix]
        out_gold[f'akurasi_{nama}_vs_gold'] = float(accuracy_score(gold_y, yp))
        out_gold[f'f1_macro_{nama}_vs_gold'] = float(f1_score(gold_y, yp, average='macro'))

    for nm in ('baseline', 'klausa'):
        lab = ref.loc[idxs, f'label_{nm}'].values
        out_gold[f'akurasi_leksikon_{nm}_vs_gold'] = float(accuracy_score(gold_y, lab))
        out_gold[f'f1_macro_leksikon_{nm}_vs_gold'] = float(f1_score(gold_y, lab, average='macro'))
        out_gold[f'kappa_leksikon_{nm}_vs_gold'] = float(cohen_kappa_score(gold_y, lab))

    if 'target_opini' in gold.columns:
        tg = gold['target_opini'].astype(str).str.strip().str.lower().values
        out_gold['target_distribusi'] = pd.Series(tg).value_counts().to_dict()
        m_eko = (tg == 'ekonomi')
        if m_eko.sum() >= 30:
            out_gold['n_target_ekonomi'] = int(m_eko.sum())
            out_gold['f1_macro_leksikon_vs_gold_ekonomi'] = float(
                f1_score(gold_y[m_eko], lab_leks[m_eko], average='macro')
            )
            for nama in ('Naive Bayes', 'Random Forest'):
                yp = hasil_evaluasi[nama]['y_pred'][ix]
                out_gold[f'f1_macro_{nama}_vs_gold_ekonomi'] = float(
                    f1_score(gold_y[m_eko], yp[m_eko], average='macro')
                )

    baris_s = []
    for nf in (-1.0, -0.74, -0.5):
        for po in (1.0, 1.5, 2.0):
            labs = [
                label_klausa(parsed_map[i], kamus['pos'], kamus['neg'], nf, KONTRAS_PRE, po)[0]
                for i in idxs
            ]
            baris_s.append({
                'neg_faktor': nf, 'kontras_post': po,
                'f1_macro_vs_gold': f1_score(gold_y, labs, average='macro'),
                'akurasi_vs_gold': accuracy_score(gold_y, labs),
            })
    pd.DataFrame(baris_s).to_csv(
        os.path.join(dir_output, 'sensitivitas_parameter_gold.csv'),
        index=False, float_format='%.6f',
    )

    pos_k, neg_k = kamus['pos_k'], kamus['neg_k']
    baris_o = []
    for rule in ('positif', 'negatif', 'maks_abs', 'jumlah', 'abaikan'):
        p_, n_ = terapkan_aturan_overlap(pos_k, neg_k, rule)
        labs = [label_klausa(parsed_map[i_], p_, n_)[0] for i_ in idxs]
        baris_o.append({
            'aturan_overlap': rule,
            'akurasi_vs_gold': accuracy_score(gold_y, labs),
            'f1_macro_vs_gold': f1_score(gold_y, labs, average='macro'),
            'kappa_vs_gold': cohen_kappa_score(gold_y, labs),
        })
    pd.DataFrame(baris_o).to_csv(
        os.path.join(dir_output, 'sensitivitas_overlap_gold.csv'),
        index=False, float_format='%.6f',
    )

    for k, v in out_gold.items():
        print(f"  {k:<34}: {v:.4f}" if isinstance(v, float) else f"  {k:<34}: {v}")

    # Tabel ablasi kamus vs acuan untuk jurnal
    teks_gold = ref.loc[idxs, 'komentar'].values
    varian = [
        ('InSet asli (kata ganda dihitung positif)',
         dict(stop_words=set(), koreksi_csv=None, overlap_rule='positif', buang_stopword=False)),
        ('+ buang kata tugas',
         dict(stop_words=stop_words, koreksi_csv=None, overlap_rule='positif')),
        ('+ aturan kata ganda |bobot| terbesar',
         dict(stop_words=stop_words, koreksi_csv=None, overlap_rule=OVERLAP_RULE)),
        ('+ koreksi kamus domain (dipakai)',
         dict(stop_words=stop_words, koreksi_csv=paths['koreksi_csv'], overlap_rule=OVERLAP_RULE)),
    ]
    baris_ab = []
    for nama_v, kw in varian:
        kv = bangun_kamus(paths['pos_txt'], paths['neg_txt'], **kw)
        lab_v = [label_klausa(parse_klausa(t), kv['pos'], kv['neg'])[0] for t in teks_gold]
        baris_ab.append({
            'kamus': nama_v,
            'akurasi': accuracy_score(gold_y, lab_v),
            'f1_macro': f1_score(gold_y, lab_v, average='macro'),
            'kappa': cohen_kappa_score(gold_y, lab_v),
        })
    df_ab = pd.DataFrame(baris_ab)
    df_ab.to_csv(os.path.join(dir_jurnal, 'tabel_ablasi_kamus_vs_acuan.csv'),
                 index=False, float_format='%.4f')
    print(df_ab.round(4).to_string(index=False))

    return out_gold, baris_ab
