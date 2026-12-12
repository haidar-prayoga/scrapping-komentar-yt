"""
Menyiapkan dua berkas Excel (.xlsx) siap pakai dan blind untuk Anotator 1 dan Anotator 2
berdasarkan seluruh data bersih (data/processed/komentar_clean.csv), meniru tata letak
pedoman + dropdown validasi seperti data/annotation/anotasi_anotator-2.xlsx.

Pemakaian:
  python scripts/siapkan_anotasi.py         # membuat .xlsx untuk Anotator 1 & 2
  python scripts/siapkan_anotasi.py --csv   # juga membuat versi .csv
"""

import argparse
import math
import os
import re
import sys

import pandas as pd
import xlsxwriter

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.config import CLEAN_CSV, DIR_ANOTASI, RANDOM_STATE

OUT_XLSX_A1 = os.path.join(DIR_ANOTASI, 'anotasi_anotator1.xlsx')
OUT_XLSX_A2 = os.path.join(DIR_ANOTASI, 'anotasi_anotator2.xlsx')
OUT_CSV_A1  = os.path.join(DIR_ANOTASI, 'anotasi_anotator1.csv')
OUT_CSV_A2  = os.path.join(DIR_ANOTASI, 'anotasi_anotator2.csv')

_RE_LEBAR_NOL   = re.compile('[​‌‍⁠﻿\ufeff]')
_RE_WHITESPACE  = re.compile(r'[\r\n\t]+')
_RE_MULTI_SPACE = re.compile(r' {2,}')


def rapikan_teks_csv(teks: str) -> str:
    """Merapikan teks komentar menjadi satu baris bersih tanpa newline/karakter lebar nol."""
    if not isinstance(teks, str):
        return ''
    t = _RE_LEBAR_NOL.sub('', teks)
    t = _RE_WHITESPACE.sub(' ', t)
    t = _RE_MULTI_SPACE.sub(' ', t)
    return t.strip()


def buat_tabel_anotasi(df_clean: pd.DataFrame, random_state: int = RANDOM_STATE) -> pd.DataFrame:
    """Menyusun DataFrame anotasi blind yang diacak deterministik dan rapi per baris."""
    df_acak = df_clean[['id_komentar', 'komentar']].sample(
        frac=1.0, random_state=random_state,
    ).reset_index(drop=True)

    return pd.DataFrame({
        'no': range(1, len(df_acak) + 1),
        'id_komentar': df_acak['id_komentar'].astype(int),
        'komentar': df_acak['komentar'].apply(rapikan_teks_csv),
        'label': '',
        'target_opini': '',
        'catatan': '',
    })


def tulis_workbook_anotasi(df_out: pd.DataFrame, out_path: str, nomor_anotator: int):
    """Menulis workbook Excel dengan lembar `Pedoman` dan `Anotasi` lengkap dengan dropdown."""
    n_rows = len(df_out)
    last_row = n_rows + 1  # baris 1 = header

    wb = xlsxwriter.Workbook(out_path)
    ws_pedoman = wb.add_worksheet('Pedoman')
    ws_anotasi = wb.add_worksheet('Anotasi')

    # --- Format Pedoman ---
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
        'bold': True, 'font_size': 11, 'font_color': '#000000',
        'font_name': 'Arial', 'valign': 'top', 'text_wrap': True,
    })
    fmt_isi = wb.add_format({
        'font_size': 11, 'font_name': 'Arial', 'valign': 'top', 'text_wrap': True,
    })
    fmt_identitas = wb.add_format({
        'font_size': 11, 'font_name': 'Arial', 'bg_color': '#FFFF00',
        'valign': 'top', 'text_wrap': True,
    })

    ws_pedoman.set_column('A:A', 22)
    ws_pedoman.set_column('B:B', 95)

    pedoman_rows = [
        (1, 'PEDOMAN ANOTASI SENTIMEN', '', fmt_judul, fmt_isi, 36),
        (2, 'Penelitian', 'Analisis Sentimen Opini Publik terhadap Pelemahan Rupiah Menggunakan Naive Bayes dan Random Forest', fmt_kunci, fmt_isi, 28.5),
        (3, 'Tugas', 'Beri satu label sentimen (positif, negatif, atau netral) untuk setiap komentar pada lembar "Anotasi", kolom D.', fmt_kunci, fmt_isi, 28.5),
        (4, 'Cara mengisi', 'Pilih label di kolom D (dropdown) dan sasaran opini di kolom E (opsional, dropdown). Kolom F (catatan) boleh diisi bila ragu. Kolom A-C jangan diubah.', fmt_kunci, fmt_isi, 36),
        (5, '', '', fmt_kunci, fmt_isi, 15),
        (6, 'DEFINISI LABEL', '', fmt_sub, fmt_sub_fill, 22),
        (7, 'positif', 'Komentar menunjukkan sikap baik: memuji, mendukung, optimis, bersyukur, berharap baik, atau berterima kasih (termasuk kepada pembuat video).', fmt_kunci, fmt_isi, 28.5),
        (8, 'negatif', 'Komentar menunjukkan sikap buruk: mengeluh, mengkritik, khawatir, kecewa, marah, pesimis, atau menyindir secara negatif.', fmt_kunci, fmt_isi, 28.5),
        (9, 'netral', 'Komentar tanpa sikap yang jelas: bertanya, menyampaikan informasi atau fakta, memberi saran tanpa penilaian, atau tidak berkaitan dengan topik.', fmt_kunci, fmt_isi, 28.5),
        (10, '', '', fmt_kunci, fmt_isi, 15),
        (11, 'ATURAN TAMBAHAN', '', fmt_sub, fmt_sub_fill, 22),
        (12, '1. Sikap umum', 'Nilai sentimen komentar secara keseluruhan, apa pun sasarannya (ekonomi, pemerintah, atau pembuat video).', fmt_kunci, fmt_isi, 28.5),
        (13, '2. Komentar campuran', 'Bila ada sikap positif dan negatif sekaligus, pilih sikap yang paling ditekankan penulis. Bila benar-benar seimbang, pilih netral.', fmt_kunci, fmt_isi, 30),
        (14, '3. Sindiran', 'Nilai berdasarkan maksud penulis, bukan kata yang dipakai. Contoh: "Hebat ya, rupiah makin anjlok" = negatif.', fmt_kunci, fmt_isi, 28.5),
        (15, '4. Bahasa tidak baku', 'Singkatan, bahasa gaul, dan emoji dibaca sesuai maksudnya.', fmt_kunci, fmt_isi, 20),
        (16, '5. Kemandirian', 'Isi sendiri tanpa berdiskusi dengan anotator lain, tanpa melihat label anotator lain atau label program, dan tanpa bantuan AI. Diskusi dilakukan setelah kedua anotator selesai.', fmt_kunci, fmt_isi, 36),
        (17, '', '', fmt_kunci, fmt_isi, 15),
        (18, 'CONTOH', '', fmt_sub, fmt_sub_fill, 22),
        (19, 'positif', '"Terima kasih penjelasannya, jadi lebih tenang menghadapi rupiah melemah."', fmt_kunci, fmt_isi, 20),
        (20, 'negatif', '"Harga sembako naik terus, rakyat kecil makin susah."', fmt_kunci, fmt_isi, 20),
        (21, 'netral', '"Kalau rupiah melemah, sebaiknya simpan emas atau dolar?"', fmt_kunci, fmt_isi, 20),
        (22, '', '', fmt_kunci, fmt_isi, 15),
        (23, 'PROGRES', '', fmt_sub, fmt_sub_fill, 22),
    ]
    for r, col_a, col_b, f_a, f_b, ht in pedoman_rows:
        ws_pedoman.set_row(r - 1, ht)
        ws_pedoman.write(r - 1, 0, col_a, f_a)
        ws_pedoman.write(r - 1, 1, col_b, f_b)

    ws_pedoman.write(23, 0, 'Komentar terisi', fmt_kunci)
    ws_pedoman.write_formula(23, 1, f'=COUNTA(Anotasi!D2:D{last_row})&" dari {n_rows}"', fmt_isi)
    ws_pedoman.write(24, 0, f'Anotator {nomor_anotator}', fmt_kunci)
    ws_pedoman.write(24, 1, 'Isi nama/inisial di sini: ', fmt_identitas)

    # --- Format Anotasi ---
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
    fmt_label = wb.add_format({
        'font_size': 10, 'font_name': 'Arial', 'align': 'center', 'valign': 'top',
        'bg_color': '#FFFF00', 'border': 1, 'border_color': '#BFBFBF',
    })
    fmt_target = wb.add_format({
        'font_size': 10, 'font_name': 'Arial', 'align': 'center', 'valign': 'top',
        'bg_color': '#FFF2CC', 'border': 1, 'border_color': '#BFBFBF',
    })

    ws_anotasi.set_column('A:A', 7)
    ws_anotasi.set_column('B:B', 12)
    ws_anotasi.set_column('C:C', 90)
    ws_anotasi.set_column('D:D', 14)
    ws_anotasi.set_column('E:E', 15)
    ws_anotasi.set_column('F:F', 30)

    headers = ['no', 'id_komentar', 'komentar', 'label', 'target_opini', 'catatan']
    ws_anotasi.set_row(0, 24)
    for col_idx, h in enumerate(headers):
        ws_anotasi.write(0, col_idx, h, fmt_header)

    for row_idx, r in df_out.iterrows():
        excel_r = row_idx + 1
        teks = str(r['komentar'])
        est_lines = max(1, math.ceil(len(teks) / 85))
        ws_anotasi.set_row(excel_r, min(140, max(24, est_lines * 15.5)))

        ws_anotasi.write_number(excel_r, 0, int(r['no']), fmt_num)
        ws_anotasi.write_number(excel_r, 1, int(r['id_komentar']), fmt_num)
        ws_anotasi.write_string(excel_r, 2, teks, fmt_teks)
        ws_anotasi.write_blank(excel_r, 3, None, fmt_label)
        ws_anotasi.write_blank(excel_r, 4, None, fmt_target)
        ws_anotasi.write_blank(excel_r, 5, None, fmt_teks)

    ws_anotasi.freeze_panes(1, 0)
    ws_anotasi.autofilter(0, 0, n_rows, 5)
    ws_anotasi.data_validation(1, 3, n_rows, 3, {
        'validate': 'list',
        'source': ['positif', 'negatif', 'netral'],
        'error_type': 'stop',
        'error_title': 'Label tidak valid',
        'error_message': 'Pilih positif, negatif, atau netral.',
    })
    ws_anotasi.data_validation(1, 4, n_rows, 4, {
        'validate': 'list',
        'source': ['ekonomi', 'kreator', 'lainnya'],
        'error_type': 'stop',
        'error_title': 'Target opini tidak valid',
        'error_message': 'Pilih ekonomi, kreator, atau lainnya.',
    })
    ws_anotasi.activate()
    wb.close()


def main():
    parser = argparse.ArgumentParser(description='Buat berkas anotasi Excel (dan opsional CSV) untuk Anotator 1 & 2')
    parser.add_argument('--csv', action='store_true', help='Sekalian ekspor versi CSV')
    args = parser.parse_args()

    if not os.path.exists(CLEAN_CSV):
        sys.exit(f"[ERROR] File {CLEAN_CSV} tidak ditemukan. Jalankan `python main.py` dulu.")

    os.makedirs(DIR_ANOTASI, exist_ok=True)
    df_clean = pd.read_csv(CLEAN_CSV)
    df_out = buat_tabel_anotasi(df_clean, RANDOM_STATE)

    tulis_workbook_anotasi(df_out, OUT_XLSX_A1, nomor_anotator=1)
    tulis_workbook_anotasi(df_out, OUT_XLSX_A2, nomor_anotator=2)

    print(f"[OK] Dibuat 2 file Excel siap isi ({len(df_out):,} baris, dropdown + Pedoman):")
    print(f"     -> {OUT_XLSX_A1}")
    print(f"     -> {OUT_XLSX_A2}")

    if args.csv:
        df_out.to_csv(OUT_CSV_A1, index=False, encoding='utf-8-sig')
        df_out.to_csv(OUT_CSV_A2, index=False, encoding='utf-8-sig')
        print(f"     -> {OUT_CSV_A1}")
        print(f"     -> {OUT_CSV_A2}")


if __name__ == '__main__':
    main()
