"""
Penggabungan label dari Anotator 1 & Anotator 2, perhitungan Cohen's Kappa,
dan penyaringan perbedaan label untuk diskusi konsensus.

Mendukung workflow 2 berkas Excel independen (utama):
  - data/annotation/anotasi_anotator1.xlsx (sheet 'Anotasi')
  - data/annotation/anotasi_anotator2.xlsx (sheet 'Anotasi')
Serta mengekspor perbedaan ke `perlu_diskusi.xlsx` (dan `perlu_diskusi.csv`).

Pemakaian:
  python scripts/gabung_anotasi.py        # gabung anotator 1 & 2, ekspor perlu_diskusi.xlsx/.csv
  python scripts/gabung_anotasi.py --cek  # validasi perlu_diskusi.xlsx/.csv & sinkron ke anotasi_manual.csv
"""

import argparse
import math
import os
import re
import sys
import xml.etree.ElementTree as ET
import zipfile

import pandas as pd
import xlsxwriter
from sklearn.metrics import cohen_kappa_score

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIR_ANOTASI = os.path.join(BASE_DIR, 'data', 'annotation')
XLSX_A1 = os.path.join(DIR_ANOTASI, 'anotasi_anotator1.xlsx')
XLSX_A2 = os.path.join(DIR_ANOTASI, 'anotasi_anotator2.xlsx')
XLSX_LEGACY = os.path.join(DIR_ANOTASI, 'anotasi_anotator-2.xlsx')
CSV_A1 = os.path.join(DIR_ANOTASI, 'anotasi_anotator1.csv')
CSV_A2 = os.path.join(DIR_ANOTASI, 'anotasi_anotator2.csv')
CSV_MANUAL = os.path.join(DIR_ANOTASI, 'anotasi_manual.csv')
CSV_DISKUSI = os.path.join(DIR_ANOTASI, 'perlu_diskusi.csv')
XLSX_DISKUSI = os.path.join(DIR_ANOTASI, 'perlu_diskusi.xlsx')

VALID_LABELS = {'positif', 'negatif', 'netral'}
_NS_MAIN = {'m': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
_RE_COL = re.compile(r'^([A-Z]+)')


def _norm_label(s: pd.Series) -> pd.Series:
    return s.fillna('').astype(str).str.strip().str.lower()


def _col_to_idx(col_letters: str) -> int:
    idx = 0
    for ch in col_letters:
        idx = idx * 26 + (ord(ch) - ord('A') + 1)
    return idx - 1


def baca_sheet_xlsx(xlsx_path: str, sheet_target: str = 'Anotasi') -> pd.DataFrame:
    """Membaca satu sheet Excel (.xlsx) ke DataFrame tanpa bergantung pada openpyxl."""
    with zipfile.ZipFile(xlsx_path) as z:
        shared_strings = []
        if 'xl/sharedStrings.xml' in z.namelist():
            ss_root = ET.fromstring(z.read('xl/sharedStrings.xml'))
            shared_strings = [''.join(si.itertext()) for si in ss_root]

        wb_root = ET.fromstring(z.read('xl/workbook.xml'))
        rels_root = ET.fromstring(z.read('xl/_rels/workbook.xml.rels'))
        rel_map = {
            rel.attrib['Id']: rel.attrib['Target'].lstrip('/')
            for rel in rels_root
        }

        target_file = None
        sheets = wb_root.findall('.//m:sheets/m:sheet', _NS_MAIN)
        for sh in sheets:
            if sh.attrib.get('name') == sheet_target:
                rid = sh.attrib.get('{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id')
                target = rel_map.get(rid, '')
                target_file = target if target.startswith('xl/') else f'xl/{target}'
                break
        if target_file is None and sheets:
            rid = sheets[0].attrib.get('{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id')
            target = rel_map.get(rid, '')
            target_file = target if target.startswith('xl/') else f'xl/{target}'
        if not target_file or target_file not in z.namelist():
            raise ValueError(f"Sheet '{sheet_target}' tidak ditemukan pada {xlsx_path}")

        ws_root = ET.fromstring(z.read(target_file))
        rows = []
        for row_el in ws_root.findall('.//m:sheetData/m:row', _NS_MAIN):
            row_dict = {}
            for c_el in row_el.findall('m:c', _NS_MAIN):
                ref = c_el.attrib.get('r', '')
                m = _RE_COL.match(ref)
                if not m:
                    continue
                col_i = _col_to_idx(m.group(1))
                ctype = c_el.attrib.get('t', '')
                if ctype == 'inlineStr':
                    val = ''.join(c_el.itertext())
                else:
                    v_el = c_el.find('m:v', _NS_MAIN)
                    if v_el is None or v_el.text is None:
                        val = ''
                    elif ctype == 's':
                        val = shared_strings[int(v_el.text)]
                    else:
                        val = v_el.text
                row_dict[col_i] = val
            if row_dict:
                rows.append(row_dict)

    if not rows:
        return pd.DataFrame()
    max_col = max(max(r.keys()) for r in rows) + 1
    header = [str(rows[0].get(i, f'col_{i}')).strip() for i in range(max_col)]
    body = [[r.get(i, '') for i in range(max_col)] for r in rows[1:]]
    return pd.DataFrame(body, columns=header)


def tulis_diskusi_xlsx(df_beda: pd.DataFrame, out_path: str):
    """Menulis file Excel diskusi konsensus (perbandingan A1 vs A2 + dropdown konsensus)."""
    df_beda = df_beda.reset_index(drop=True)
    n_rows = len(df_beda)
    last_row = n_rows + 1

    wb = xlsxwriter.Workbook(out_path)
    ws_panduan = wb.add_worksheet('Panduan')
    ws_diskusi = wb.add_worksheet('Diskusi')

    fmt_judul = wb.add_format({
        'bold': True, 'font_size': 14, 'font_color': '#1F3864',
        'font_name': 'Arial', 'valign': 'top', 'text_wrap': True,
    })
    fmt_sub = wb.add_format({
        'bold': True, 'font_size': 11, 'font_color': '#1F3864',
        'font_name': 'Arial', 'bg_color': '#D9E1F2', 'valign': 'top', 'text_wrap': True,
    })
    fmt_sub_fill = wb.add_format({
        'font_size': 11, 'font_name': 'Arial', 'bg_color': '#D9E1F2',
        'valign': 'top', 'text_wrap': True,
    })
    fmt_kunci = wb.add_format({
        'bold': True, 'font_size': 11, 'font_name': 'Arial', 'valign': 'top', 'text_wrap': True,
    })
    fmt_isi = wb.add_format({
        'font_size': 11, 'font_name': 'Arial', 'valign': 'top', 'text_wrap': True,
    })

    ws_panduan.set_column('A:A', 22)
    ws_panduan.set_column('B:B', 95)
    panduan_rows = [
        (1, 'DISKUSI KONSENSUS LABEL', '', fmt_judul, fmt_isi, 30),
        (2, 'Tujuan', 'Menentukan label final (label_konsensus) untuk komentar yang penilaiannya berbeda antara Anotator 1 dan Anotator 2.', fmt_kunci, fmt_isi, 28),
        (3, 'Cara mengisi', 'Buka lembar "Diskusi". Bandingkan kolom D (Anotator 1) dan kolom E (Anotator 2), lalu pilih keputusan akhir pada kolom F (label_konsensus) melalui dropdown.', fmt_kunci, fmt_isi, 36),
        (4, 'Setelah selesai', 'Simpan file ini lalu jalankan: python scripts/gabung_anotasi.py --cek', fmt_kunci, fmt_isi, 24),
        (5, '', '', fmt_kunci, fmt_isi, 14),
        (6, 'PROGRES', '', fmt_sub, fmt_sub_fill, 22),
    ]
    for r, ca, cb, fa, fb, ht in panduan_rows:
        ws_panduan.set_row(r - 1, ht)
        ws_panduan.write(r - 1, 0, ca, fa)
        ws_panduan.write(r - 1, 1, cb, fb)
    ws_panduan.write(6, 0, 'Konsensus terisi', fmt_kunci)
    ws_panduan.write_formula(6, 1, f'=COUNTA(Diskusi!F2:F{last_row})&" dari {n_rows}"', fmt_isi)

    fmt_header = wb.add_format({
        'bold': True, 'font_size': 11, 'font_color': '#FFFFFF', 'font_name': 'Arial',
        'bg_color': '#1F3864', 'align': 'center', 'valign': 'vcenter',
        'border': 1, 'border_color': '#BFBFBF',
    })
    fmt_num = wb.add_format({
        'font_size': 10, 'font_name': 'Arial', 'align': 'center', 'valign': 'top',
        'border': 1, 'border_color': '#BFBFBF',
    })
    fmt_teks = wb.add_format({
        'font_size': 10, 'font_name': 'Arial', 'align': 'left', 'valign': 'top',
        'text_wrap': True, 'border': 1, 'border_color': '#BFBFBF',
    })
    fmt_a12 = wb.add_format({
        'font_size': 10, 'font_name': 'Arial', 'align': 'center', 'valign': 'top',
        'bg_color': '#F2F4F8', 'border': 1, 'border_color': '#BFBFBF',
    })
    fmt_kons = wb.add_format({
        'font_size': 10, 'font_name': 'Arial', 'align': 'center', 'valign': 'top',
        'bg_color': '#FFFF00', 'border': 1, 'border_color': '#BFBFBF',
    })
    fmt_target = wb.add_format({
        'font_size': 10, 'font_name': 'Arial', 'align': 'center', 'valign': 'top',
        'bg_color': '#FFF2CC', 'border': 1, 'border_color': '#BFBFBF',
    })

    ws_diskusi.set_column('A:A', 7)
    ws_diskusi.set_column('B:B', 12)
    ws_diskusi.set_column('C:C', 85)
    ws_diskusi.set_column('D:D', 13)
    ws_diskusi.set_column('E:E', 13)
    ws_diskusi.set_column('F:F', 17)
    ws_diskusi.set_column('G:G', 15)
    ws_diskusi.set_column('H:H', 28)

    headers = [
        'no', 'id_komentar', 'komentar', 'anotator_1',
        'anotator_2', 'label_konsensus', 'target_opini', 'catatan',
    ]
    ws_diskusi.set_row(0, 24)
    for col_idx, h in enumerate(headers):
        ws_diskusi.write(0, col_idx, h, fmt_header)

    for row_idx, r in df_beda.iterrows():
        excel_r = row_idx + 1
        teks = str(r['komentar'])
        est_lines = max(1, math.ceil(len(teks) / 80))
        ws_diskusi.set_row(excel_r, min(140, max(24, est_lines * 15.5)))

        ws_diskusi.write_number(excel_r, 0, row_idx + 1, fmt_num)
        ws_diskusi.write_number(excel_r, 1, int(r['id_komentar']), fmt_num)
        ws_diskusi.write_string(excel_r, 2, teks, fmt_teks)
        ws_diskusi.write_string(excel_r, 3, str(r['anotator_1']), fmt_a12)
        ws_diskusi.write_string(excel_r, 4, str(r['anotator_2']), fmt_a12)

        kons = str(r.get('label_konsensus', '') or '').strip().lower()
        if kons in VALID_LABELS:
            ws_diskusi.write_string(excel_r, 5, kons, fmt_kons)
        else:
            ws_diskusi.write_blank(excel_r, 5, None, fmt_kons)

        tg = str(r.get('target_opini', '') or '').strip().lower()
        if tg:
            ws_diskusi.write_string(excel_r, 6, tg, fmt_target)
        else:
            ws_diskusi.write_blank(excel_r, 6, None, fmt_target)
        ws_diskusi.write_blank(excel_r, 7, None, fmt_teks)

    ws_diskusi.freeze_panes(1, 0)
    if n_rows > 0:
        ws_diskusi.autofilter(0, 0, n_rows, 7)
        ws_diskusi.data_validation(1, 5, n_rows, 5, {
            'validate': 'list',
            'source': ['positif', 'negatif', 'netral'],
            'error_type': 'stop',
            'error_title': 'Label konsensus tidak valid',
            'error_message': 'Pilih positif, negatif, atau netral.',
        })
        ws_diskusi.data_validation(1, 6, n_rows, 6, {
            'validate': 'list',
            'source': ['ekonomi', 'kreator', 'lainnya'],
            'error_type': 'stop',
            'error_title': 'Target opini tidak valid',
            'error_message': 'Pilih ekonomi, kreator, atau lainnya.',
        })
    ws_diskusi.activate()
    wb.close()


def _muat_tabel_anotasi(xlsx_path: str, csv_path: str) -> pd.DataFrame:
    if os.path.exists(xlsx_path):
        df = baca_sheet_xlsx(xlsx_path, 'Anotasi')
    elif os.path.exists(csv_path):
        df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    else:
        sys.exit(f"[ERROR] File {xlsx_path} tidak ditemukan. Jalankan `python scripts/siapkan_anotasi.py` dulu.")

    kol_label = 'label' if 'label' in df.columns else 'label_sentimen'
    out = pd.DataFrame({
        'id_komentar': pd.to_numeric(df['id_komentar'], errors='coerce'),
        'komentar': df['komentar'].astype(str),
        'label': _norm_label(df[kol_label]),
        'target_opini': _norm_label(df['target_opini']) if 'target_opini' in df.columns else '',
    }).dropna(subset=['id_komentar'])
    out['id_komentar'] = out['id_komentar'].astype(int)
    return out


def gabung_dua_anotator():
    """Menggabungkan anotasi independen dari Anotator 1 dan Anotator 2."""
    print("=" * 70)
    print("GABUNG ANOTASI: Anotator 1 + Anotator 2 (Independen)")
    print("=" * 70)

    df1 = _muat_tabel_anotasi(XLSX_A1, CSV_A1).rename(columns={'label': 'l1', 'target_opini': 't1'})
    df2 = _muat_tabel_anotasi(XLSX_A2, CSV_A2).rename(columns={'label': 'l2', 'target_opini': 't2'})

    merged = df1[['id_komentar', 'komentar', 'l1', 't1']].merge(
        df2[['id_komentar', 'l2', 't2']], on='id_komentar', how='inner',
    )

    valid_mask = merged['l1'].isin(VALID_LABELS) & merged['l2'].isin(VALID_LABELS)
    n_belum = int((~valid_mask).sum())
    if n_belum > 0:
        print(f"[INFO] {n_belum:,} dari {len(merged):,} baris belum terisi valid oleh kedua anotator.")
    df_valid = merged[valid_mask].copy()
    if len(df_valid) == 0:
        sys.exit("[ERROR] Belum ada baris yang memiliki label valid dari kedua anotator.")

    a1, a2 = df_valid['l1'], df_valid['l2']
    kappa = cohen_kappa_score(a1, a2)
    sepakat = (a1 == a2).mean() * 100
    beda_mask = (a1 != a2)
    n_beda = int(beda_mask.sum())

    print("\n--- Evaluasi Inter-Annotator Agreement (Independen) ---")
    print(f"Total Baris Valid           : {len(df_valid):,}")
    print(f"Jumlah Komentar Sepakat     : {len(df_valid) - n_beda:,} ({sepakat:.2f}%)")
    print(f"Jumlah Perlu Diskusi (Beda) : {n_beda:,} ({100 - sepakat:.2f}%)")
    print(f"Cohen's Kappa Antar-Anotator: {kappa:.4f}")

    target_final = df_valid['t1'].where(df_valid['t1'] != '', df_valid['t2'])
    out_manual = pd.DataFrame({
        'id_komentar': df_valid['id_komentar'],
        'komentar': df_valid['komentar'],
        'anotator_1': a1,
        'anotator_2': a2,
        'label_konsensus': a1.where(~beda_mask, ''),
        'target_opini': target_final,
    })

    df_beda = out_manual[beda_mask].copy()
    df_beda.to_csv(CSV_DISKUSI, index=False, encoding='utf-8-sig')
    tulis_diskusi_xlsx(df_beda, XLSX_DISKUSI)
    out_manual.to_csv(CSV_MANUAL, index=False, encoding='utf-8-sig')

    print(f"\n[OK] File beda anotasi disimpan ke: {XLSX_DISKUSI}")
    print(f"                                   {CSV_DISKUSI}")
    print(f"[OK] File gabungan disimpan ke   : {CSV_MANUAL}")
    if n_beda > 0:
        print("Langkah berikut: isi `label_konsensus` di perlu_diskusi.xlsx, lalu jalankan `--cek`.")


def gabung_dan_ekspor_diskusi_legacy():
    print("=" * 70)
    print("GABUNG ANOTASI (LEGACY XLSX): Update Anotator 2 & Ekspor Perlu Diskusi")
    print("=" * 70)
    if not os.path.exists(CSV_MANUAL) or not os.path.exists(XLSX_LEGACY):
        sys.exit(f"[ERROR] File {CSV_MANUAL} atau {XLSX_LEGACY} tidak ditemukan.")

    df_manual = pd.read_csv(CSV_MANUAL)
    df_a2 = baca_sheet_xlsx(XLSX_LEGACY, 'Anotasi')
    df_a2['id_komentar'] = pd.to_numeric(df_a2['id_komentar'], errors='coerce').astype('Int64')
    df_a2['label'] = _norm_label(df_a2['label'])
    peta_a2 = dict(zip(df_a2['id_komentar'], df_a2['label']))

    cocok = 0
    for idx, row in df_manual.iterrows():
        val_a2 = peta_a2.get(int(row['id_komentar']))
        if val_a2 in VALID_LABELS:
            df_manual.at[idx, 'anotator_2'] = val_a2
            cocok += 1
    print(f"[OK] Berhasil memperbarui {cocok} label anotator_2 dari {XLSX_LEGACY}")

    for col in ('anotator_1', 'anotator_2'):
        df_manual[col] = _norm_label(df_manual[col])

    a1, a2 = df_manual['anotator_1'], df_manual['anotator_2']
    kappa = cohen_kappa_score(a1, a2)
    sepakat = (a1 == a2).mean() * 100
    beda_mask = (a1 != a2)
    n_beda = int(beda_mask.sum())
    print(f"Sepakat: {len(df_manual) - n_beda}/{len(df_manual)} ({sepakat:.2f}%) | Kappa: {kappa:.4f}")

    for idx in df_manual[~beda_mask].index:
        df_manual.at[idx, 'label_konsensus'] = df_manual.at[idx, 'anotator_1']

    cols_export = ['id_komentar', 'komentar', 'anotator_1', 'anotator_2', 'label_konsensus', 'target_opini']
    df_beda = df_manual[beda_mask][cols_export].copy()
    df_beda.to_csv(CSV_DISKUSI, index=False, encoding='utf-8-sig')
    tulis_diskusi_xlsx(df_beda, XLSX_DISKUSI)
    df_manual.to_csv(CSV_MANUAL, index=False, encoding='utf-8-sig')
    print(f"[OK] Disimpan ke {XLSX_DISKUSI}, {CSV_DISKUSI}, dan {CSV_MANUAL}")


def cek_dan_terapkan_konsensus():
    print("=" * 70)
    print("GABUNG ANOTASI --CEK: Validasi & Penerapan Konsensus")
    print("=" * 70)

    if os.path.exists(XLSX_DISKUSI):
        df_diskusi = baca_sheet_xlsx(XLSX_DISKUSI, 'Diskusi')
        df_diskusi['id_komentar'] = pd.to_numeric(df_diskusi['id_komentar'], errors='coerce').astype(int)
        sumber = XLSX_DISKUSI
    elif os.path.exists(CSV_DISKUSI):
        df_diskusi = pd.read_csv(CSV_DISKUSI)
        sumber = CSV_DISKUSI
    else:
        sys.exit(f"[ERROR] File {XLSX_DISKUSI} / {CSV_DISKUSI} tidak ditemukan. Jalankan tanpa --cek dulu.")

    print(f"Membaca konsensus dari: {sumber}")
    df_manual = pd.read_csv(CSV_MANUAL).set_index('id_komentar')

    df_diskusi['label_konsensus'] = _norm_label(df_diskusi['label_konsensus'])
    missing = df_diskusi['label_konsensus'] == ''
    if missing.any():
        print(f"[PERINGATAN] Ada {missing.sum()} baris di {os.path.basename(sumber)} yang belum diisi label_konsensus-nya!")
        print(df_diskusi[missing][['id_komentar', 'komentar', 'anotator_1', 'anotator_2']].head(5))
        sys.exit(1)

    invalids = set(df_diskusi['label_konsensus']) - VALID_LABELS
    if invalids:
        print(f"[ERROR] Ditemukan label konsensus tidak valid: {invalids}")
        print("Label harus salah satu dari: positif, negatif, atau netral.")
        sys.exit(1)

    for _, r in df_diskusi.iterrows():
        id_k = int(r['id_komentar'])
        if id_k in df_manual.index:
            df_manual.loc[id_k, 'label_konsensus'] = r['label_konsensus']
            if 'target_opini' in r and pd.notna(r['target_opini']) and str(r['target_opini']).strip():
                df_manual.loc[id_k, 'target_opini'] = str(r['target_opini']).strip().lower()

    sepakat_mask = df_manual['anotator_1'] == df_manual['anotator_2']
    df_manual.loc[sepakat_mask, 'label_konsensus'] = df_manual.loc[sepakat_mask, 'anotator_1']

    df_out = df_manual.reset_index()
    df_out.to_csv(CSV_MANUAL, index=False, encoding='utf-8-sig')
    df_diskusi.to_csv(CSV_DISKUSI, index=False, encoding='utf-8-sig')

    kappa = cohen_kappa_score(df_out['anotator_1'], df_out['anotator_2'])
    dist_k = df_out['label_konsensus'].value_counts()
    dist_tg = df_out['target_opini'].value_counts()

    print("[SUKSES] Seluruh label konsensus valid dan telah disinkronkan ke anotasi_manual.csv!")
    print(f"Cohen's Kappa Antar-Anotator: {kappa:.4f}")
    print("\nDistribusi Label Konsensus Final:")
    for k, v in dist_k.items():
        print(f"  {k:<8}: {v:>4} ({v/len(df_out)*100:.2f}%)")
    print("\nDistribusi Target Opini:")
    for k, v in dist_tg.items():
        print(f"  {k:<8}: {v:>4} ({v/len(df_out)*100:.2f}%)")
    print("\nSekarang silakan jalankan: python main.py")


def main():
    parser = argparse.ArgumentParser(description="Penggabungan & Evaluasi Anotasi Multi-Anotator")
    parser.add_argument('--cek', action='store_true', help="Validasi dan sinkronisasi hasil diskusi konsensus")
    parser.add_argument('--legacy-xlsx', action='store_true', help="Gunakan berkas lama anotasi_anotator-2.xlsx")
    args = parser.parse_args()

    if args.cek:
        cek_dan_terapkan_konsensus()
    elif args.legacy_xlsx:
        gabung_dan_ekspor_diskusi_legacy()
    else:
        gabung_dua_anotator()


if __name__ == '__main__':
    main()
