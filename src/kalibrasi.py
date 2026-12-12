"""Analisis keyakinan prediksi dan kalibrasi probabilitas (Brier Score & ECE)."""

import os

import numpy as np
import pandas as pd

from src.config import N_BINS


def brier_multiclass(P, y_true, classes) -> float:
    """Menghitung Multi-class Brier Score (semakin kecil semakin baik)."""
    Y = (np.asarray(y_true)[:, None] == np.asarray(classes)[None, :]).astype(float)
    return float(np.mean(np.sum((P - Y) ** 2, axis=1)))


def ece_top_label(conf, benar, n_bins: int = N_BINS):
    """Menghitung Expected Calibration Error (ECE) pada top-label confidence."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    n, ece, tabel = len(conf), 0.0, []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi)
        cnt = int(mask.sum())
        if cnt == 0:
            tabel.append({'bin': f'({lo:.1f},{hi:.1f}]', 'n': 0, 'conf': np.nan, 'acc': np.nan})
            continue
        acc_b, conf_b = float(benar[mask].mean()), float(conf[mask].mean())
        ece += cnt / n * abs(acc_b - conf_b)
        tabel.append({'bin': f'({lo:.1f},{hi:.1f}]', 'n': cnt, 'conf': conf_b, 'acc': acc_b})
    return float(ece), pd.DataFrame(tabel)


def analisis_kalibrasi(models: dict, X_test, y_test, id_test, dir_output: str):
    """Menganalisis kalibrasi NBC & RFC dan mengekspor tabel kalibrasi & probabilitas."""
    analisis = {}
    keyakinan_ringkas = {}
    proba_out = pd.DataFrame({'id_komentar': id_test, 'label_aktual': y_test.values})
    rows_kelas = []

    for nama in ('Naive Bayes', 'Random Forest'):
        model = models[nama]
        P = model.predict_proba(X_test)
        classes = model.classes_
        pred = classes[P.argmax(axis=1)]
        conf = P.max(axis=1)
        benar = (pred == y_test.values)

        brier = brier_multiclass(P, y_test.values, classes)
        ece, tabel_bin = ece_top_label(conf, benar)
        tag = 'nbc' if nama == 'Naive Bayes' else 'rfc'
        tabel_bin.to_csv(
            os.path.join(dir_output, f'kalibrasi_bin_{tag}.csv'),
            index=False, float_format='%.6f',
        )

        ringkas = {
            'akurasi': float(benar.mean()),
            'confidence_rata2': float(conf.mean()),
            'confidence_rata2_benar': float(conf[benar].mean()) if benar.any() else None,
            'confidence_rata2_salah': float(conf[~benar].mean()) if (~benar).any() else None,
            'gap_overconfidence': float(conf.mean() - benar.mean()),
            'brier_multiclass': brier,
            'ece_10bin': ece,
        }
        analisis[nama] = {**ringkas, 'tabel_bin': tabel_bin, 'conf': conf, 'benar': benar}
        keyakinan_ringkas[nama] = ringkas

        print(f"\n--- {nama} ---")
        for k, v in ringkas.items():
            print(f"  {k:<26}: {v:.4f}" if v is not None else f"  {k:<26}: -")
        for k in classes:
            m = (pred == k)
            if m.any():
                rows_kelas.append({
                    'model': nama,
                    'kelas_prediksi': k,
                    'n': int(m.sum()),
                    'confidence_rata2': float(conf[m].mean()),
                    'akurasi_pada_kelas': float(benar[m].mean()),
                })
        proba_out[f'pred_{tag}'] = pred
        proba_out[f'conf_{tag}'] = conf
        for j, k in enumerate(classes):
            proba_out[f'P_{k}_{tag}'] = P[:, j]

    pd.DataFrame(rows_kelas).to_csv(
        os.path.join(dir_output, 'keyakinan_per_kelas.csv'), index=False, float_format='%.6f',
    )
    proba_out.to_csv(
        os.path.join(dir_output, 'proba_data_uji.csv'), index=False, float_format='%.6f',
    )
    pd.DataFrame([{**{'model': n}, **keyakinan_ringkas[n]} for n in analisis]).to_csv(
        os.path.join(dir_output, 'keyakinan_ringkas.csv'), index=False, float_format='%.6f',
    )
    print("\n[OK] keyakinan_ringkas.csv, keyakinan_per_kelas.csv, proba_data_uji.csv tersimpan.")
    return analisis, keyakinan_ringkas
