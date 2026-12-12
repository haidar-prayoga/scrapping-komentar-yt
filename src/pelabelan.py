"""Pembangunan kamus InSet Lexicon, pelabelan sentimen, dan audit kamus."""

import os

import pandas as pd
from sklearn.metrics import cohen_kappa_score

from src.config import (
    JENDELA_NEGASI,
    KATA_NEGASI,
    KONTRAS_POST,
    KONTRAS_PRE,
    NEGASI_FAKTOR,
    OVERLAP_RULE,
    RANDOM_STATE,
    STOPWORD_SENTIMEN_TETAP,
)
from src.praproses import parse_klausa


def load_lexicon_dict(file_path: str) -> dict:
    """Memuat kamus InSet (format: kata<TAB>bobot)."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Kamus leksikon tidak ditemukan: {file_path}")
    d = {}
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line or line.lower().startswith('word'):
                continue
            parts = line.split('\t')
            try:
                d[parts[0].strip().lower()] = float(parts[1])
            except (IndexError, ValueError):
                continue
    if not d:
        raise ValueError(f"Kamus kosong / format tidak terbaca: {file_path}")
    return d


def terapkan_aturan_overlap(pos0: dict, neg0: dict, aturan: str):
    """Menyelesaikan kata yang muncul di kamus positif dan negatif sekaligus."""
    P, N = dict(pos0), dict(neg0)
    for w in set(pos0) & set(neg0):
        wp, wn = abs(pos0[w]), -abs(neg0[w])
        if aturan == 'positif':
            N.pop(w)
        elif aturan == 'negatif':
            P.pop(w)
        elif aturan == 'maks_abs':
            if wp > abs(wn):
                N.pop(w)
            elif wp < abs(wn):
                P.pop(w)
            else:
                P.pop(w)
                N.pop(w)
        elif aturan == 'jumlah':
            P.pop(w)
            N.pop(w)
            net = wp + wn
            if net > 0:
                P[w] = net
            elif net < 0:
                N[w] = net
        elif aturan == 'abaikan':
            P.pop(w)
            N.pop(w)
        else:
            raise ValueError(f"OVERLAP_RULE tidak dikenal: {aturan}")
    return P, N


def bangun_kamus(
    pos_txt: str,
    neg_txt: str,
    stop_words: set,
    koreksi_csv: str = None,
    overlap_rule: str = OVERLAP_RULE,
    buang_stopword: bool = True,
) -> dict:
    """Membangun kamus aktif: muat asli -> buang kata tugas -> koreksi domain -> aturan overlap."""
    pos_raw = load_lexicon_dict(pos_txt)
    neg_raw = load_lexicon_dict(neg_txt)
    pos, neg = dict(pos_raw), dict(neg_raw)

    kata_tugas = set()
    if buang_stopword:
        kata_tugas = (set(stop_words) - STOPWORD_SENTIMEN_TETAP) & (set(pos) | set(neg))
        for w in kata_tugas:
            pos.pop(w, None)
            neg.pop(w, None)

    koreksi = []
    if koreksi_csv and os.path.exists(koreksi_csv):
        kor = pd.read_csv(koreksi_csv)
        for _, r in kor.iterrows():
            w = str(r['kata']).strip().lower()
            b = float(r['bobot'])
            pos.pop(w, None)
            neg.pop(w, None)
            if b > 0:
                pos[w] = b
            elif b < 0:
                neg[w] = b
            koreksi.append(w)

    pos_k, neg_k = dict(pos), dict(neg)
    pos_akt, neg_akt = terapkan_aturan_overlap(pos_k, neg_k, overlap_rule)
    return {
        'pos': pos_akt, 'neg': neg_akt,
        'pos_raw': pos_raw, 'neg_raw': neg_raw,
        'pos_k': pos_k, 'neg_k': neg_k,
        'kata_tugas_dibuang': kata_tugas,
        'koreksi': koreksi,
        'overlap_rule': overlap_rule,
    }


def label_klausa(
    kalimat_list: list,
    pdict: dict,
    ndict: dict,
    neg_faktor=None,
    pre=None,
    post=None,
    window: int = JENDELA_NEGASI,
):
    """Pelabelan InSet sadar klausa. Mengembalikan `(label, skor, ada_kontras, campuran)`."""
    neg_faktor = NEGASI_FAKTOR if neg_faktor is None else neg_faktor
    pre  = KONTRAS_PRE  if pre  is None else pre
    post = KONTRAS_POST if post is None else post
    total, ada_kontras, ada_pos, ada_neg = 0.0, False, False, False

    for segs, kidx in kalimat_list:
        if kidx is not None:
            ada_kontras = True
        for j, seg in enumerate(segs):
            bobot = 1.0 if kidx is None else (pre if j < kidx else post)
            skor_seg, neg_until = 0.0, -1
            for i, t in enumerate(seg):
                if t in KATA_NEGASI:
                    neg_until = i + window
                    continue
                if t in pdict:
                    w = pdict[t]
                elif t in ndict:
                    w = -abs(ndict[t])
                else:
                    continue
                skor_seg += neg_faktor * w if i <= neg_until else w
            if skor_seg > 0:
                ada_pos = True
            elif skor_seg < 0:
                ada_neg = True
            total += bobot * skor_seg

    label = 'positif' if total > 0 else ('negatif' if total < 0 else 'netral')
    return label, total, ada_kontras, (ada_pos and ada_neg)


def label_baseline(tokens: list, pdict: dict, ndict: dict, window: int = JENDELA_NEGASI):
    """Aturan v2 tanpa batas klausa (untuk ablasi). Mengembalikan `(label, skor, n_cocok)`."""
    score, n_cocok, neg_until = 0.0, 0, -1
    for i, t in enumerate(tokens):
        if t in KATA_NEGASI:
            neg_until = i + window
            continue
        negated = (i <= neg_until)
        if t in pdict:
            n_cocok += 1
            w = pdict[t]
            score += -w if negated else w
        elif t in ndict:
            n_cocok += 1
            w = abs(ndict[t])
            score += w if negated else -w
    lab = 'positif' if score > 0 else ('negatif' if score < 0 else 'netral')
    return lab, score, n_cocok


def label_teks(teks: str, pdict: dict, ndict: dict):
    """Pembantu ringkas untuk melabeli satu string komentar mentah dengan mode klausa."""
    lab, skor, _, _ = label_klausa(parse_klausa(teks), pdict, ndict)
    return lab, skor


def jelaskan_komentar(teks: str, kamus: dict):
    """Menampilkan kontribusi skor per kata untuk diagnosis satu komentar."""
    pos_dict, neg_dict = kamus['pos'], kamus['neg']
    pos_raw, neg_raw = kamus['pos_raw'], kamus['neg_raw']
    print("\nKOMENTAR:", teks[:140].replace("\n", " "))
    print(f"  [overlap='{OVERLAP_RULE}' | faktor negasi={NEGASI_FAKTOR} | "
          f"kontras={KONTRAS_PRE}/{KONTRAS_POST}]")
    skor_total = 0.0
    for segs, kidx in parse_klausa(teks):
        for j, seg in enumerate(segs):
            bobot = 1.0 if kidx is None else (KONTRAS_PRE if j < kidx else KONTRAS_POST)
            print(f"  segmen {j} (bobot {bobot}): {seg}")
            neg_until = -1
            for i, t in enumerate(seg):
                if t in KATA_NEGASI:
                    neg_until = i + JENDELA_NEGASI
                    print(f"     [{i}] {t:<12} NEGASI")
                    continue
                if t in pos_dict:
                    w = pos_dict[t]
                elif t in neg_dict:
                    w = -abs(neg_dict[t])
                else:
                    if t in pos_raw or t in neg_raw:
                        if t in kamus['kata_tugas_dibuang']:
                            alasan_ = "kata tugas dibuang dari kamus"
                        elif t in kamus['koreksi']:
                            alasan_ = "koreksi domain (bobot 0)"
                        else:
                            alasan_ = f"aturan overlap='{OVERLAP_RULE}'"
                        print(f"     [{i}] {t:<12} DIABAIKAN (kamus asli: pos={pos_raw.get(t)}, "
                              f"neg={neg_raw.get(t)}; {alasan_})")
                    continue
                v = (NEGASI_FAKTOR * w if i <= neg_until else w) * bobot
                skor_total += v
                print(f"     [{i}] {t:<12} bobot={w:+.0f}{' (dinegasi)' if i <= neg_until else ''} -> {v:+.2f}"
                      f"   [kamus asli: pos={pos_raw.get(t)}, neg={neg_raw.get(t)}]")
    print(f"  TOTAL = {skor_total:+.2f}")


def audit_dan_ablasi_kamus(
    df_clean: pd.DataFrame,
    tokens_map: dict,
    parsed_map: dict,
    kamus: dict,
    stop_words: set,
    dir_output: str,
    label_mode: str,
) -> dict:
    """Menjalankan ablasi baseline vs klausa, audit pengaruh kata kamus, dan sensitivitas overlap."""
    pos_dict, neg_dict = kamus['pos'], kamus['neg']
    pos_raw, neg_raw = kamus['pos_raw'], kamus['neg_raw']
    pos_k, neg_k = kamus['pos_k'], kamus['neg_k']

    print("\n" + "-" * 70)
    print("ABLASI PELABELAN: baseline (v2) vs klausa (v3)")
    print("-" * 70)
    ct = pd.crosstab(df_clean['label_baseline'], df_clean['label_klausa'],
                     rownames=['baseline'], colnames=['klausa'])
    print(ct)
    ct.to_csv(os.path.join(dir_output, 'ablasi_label_crosstab.csv'))

    berubah = df_clean['label_baseline'] != df_clean['label_klausa']
    kappa_mode = cohen_kappa_score(df_clean['label_baseline'], df_clean['label_klausa'])
    print(f"Label berubah: {int(berubah.sum()):,} komentar ({berubah.mean()*100:.2f}%) | "
          f"Kappa antar-aturan = {kappa_mode:.4f}")
    print(f"Komentar dengan kata kontras  : {df_clean['kontras'].mean()*100:.2f}%")
    print(f"Komentar bersentimen campuran : {df_clean['campuran'].mean()*100:.2f}%")

    contoh = df_clean[berubah]
    if len(contoh) > 0:
        contoh.sample(min(150, len(contoh)), random_state=RANDOM_STATE)[
            ['id_komentar', 'komentar', 'label_baseline', 'label_klausa',
             'skor_baseline', 'skor_klausa', 'kontras', 'campuran']
        ].to_csv(os.path.join(dir_output, 'contoh_perbedaan_label.csv'), index=False)

    fk = df_clean.groupby('label')['fokus_kreator'].mean() * 100
    print("Persentase komentar berfokus apresiasi video/kreator (heuristik) per label:")
    for k, v in fk.items():
        print(f"  {k:<8}: {v:.2f}%")

    kontrib = {}
    for i_d in df_clean['id_komentar']:
        for t in tokens_map[i_d]:
            if t in pos_dict or t in neg_dict:
                kontrib[t] = kontrib.get(t, 0) + 1
    rows_a = []
    for w, n in kontrib.items():
        wd = pos_dict[w] if w in pos_dict else -abs(neg_dict[w])
        rows_a.append({
            'kata': w, 'frekuensi': n, 'bobot_dipakai': wd,
            'bobot_pos_asli': pos_raw.get(w), 'bobot_neg_asli': neg_raw.get(w),
            'overlap': (w in pos_raw and w in neg_raw), 'stopword': w in stop_words,
            'pengaruh_total': n * abs(wd),
        })
    audit = pd.DataFrame(rows_a).sort_values('pengaruh_total', ascending=False)
    audit.head(200).to_csv(os.path.join(dir_output, 'audit_kata_kamus.csv'), index=False)
    pangsa_stop = (
        audit.head(200).loc[audit.head(200)['stopword'], 'pengaruh_total'].sum()
        / max(audit.head(200)['pengaruh_total'].sum(), 1e-9) * 100
    )
    print(f"\nPangsa pengaruh stopword pada 200 kata teratas: {pangsa_stop:.1f}%")
    print("25 kata kamus paling berpengaruh (kata, frekuensi, bobot dipakai, overlap, stopword):")
    for _, r in audit.head(25).iterrows():
        print(f"  {r['kata']:<14}{int(r['frekuensi']):>6}   bobot={r['bobot_dipakai']:+.0f}   "
              f"overlap={'Y' if r['overlap'] else '-'}  stop={'Y' if r['stopword'] else '-'}")

    frek_all = {}
    for i_d in df_clean['id_komentar']:
        for t in tokens_map[i_d]:
            frek_all[t] = frek_all.get(t, 0) + 1
    ov = sorted(set(pos_raw) & set(neg_raw))
    df_ov = pd.DataFrame({
        'kata': ov,
        'bobot_pos': [pos_raw[w] for w in ov],
        'bobot_neg': [neg_raw[w] for w in ov],
        'frekuensi': [frek_all.get(w, 0) for w in ov],
    }).sort_values('frekuensi', ascending=False)
    df_ov.to_csv(os.path.join(dir_output, 'overlap_kamus.csv'), index=False)
    ada_ov = df_clean['id_komentar'].map(
        lambda i_: any((t in pos_raw and t in neg_raw) for t in tokens_map[i_])
    ).mean() * 100
    print(f"\nKata di kedua kamus: {len(ov):,} | komentar memuat >=1 kata overlap: {ada_ov:.1f}%")
    for _, r in df_ov.head(15).iterrows():
        print(f"  {r['kata']:<14}{int(r['frekuensi']):>6}   pos={r['bobot_pos']:+.0f}  neg={r['bobot_neg']:+.0f}")

    baris_ol = []
    lab_aktif = df_clean['label_klausa']
    for rule in ('positif', 'negatif', 'maks_abs', 'jumlah', 'abaikan'):
        p_, n_ = terapkan_aturan_overlap(pos_k, neg_k, rule)
        labs = pd.Series([label_klausa(parsed_map[i_], p_, n_)[0] for i_ in df_clean['id_komentar']])
        vc = labs.value_counts(normalize=True) * 100
        baris_ol.append({
            'aturan_overlap': rule,
            'persen_positif': vc.get('positif', 0.0),
            'persen_negatif': vc.get('negatif', 0.0),
            'persen_netral': vc.get('netral', 0.0),
            'kappa_vs_aturan_aktif': cohen_kappa_score(lab_aktif.values, labs.values),
        })
    df_ol = pd.DataFrame(baris_ol)
    df_ol.to_csv(os.path.join(dir_output, 'sensitivitas_overlap_label.csv'),
                 index=False, float_format='%.4f')
    print("\nDistribusi label menurut aturan kata ganda (%):")
    print(df_ol.round(2).to_string(index=False))

    return {
        'berubah': berubah,
        'sensitivitas_overlap_label': baris_ol,
        'ablasi_label': {
            'mode_aktif': label_mode,
            'persen_berubah': round(float(berubah.mean() * 100), 2),
            'kappa_antar_aturan': float(kappa_mode),
            'persen_kontras': round(float(df_clean['kontras'].mean() * 100), 2),
            'persen_campuran': round(float(df_clean['campuran'].mean() * 100), 2),
            'persen_fokus_kreator_per_label': {k: round(float(v), 2) for k, v in fk.items()},
        },
    }
