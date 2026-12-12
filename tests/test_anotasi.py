"""Unit test untuk generator dan pembaca workbook anotasi Excel/CSV."""

import os
import tempfile
import unittest

import pandas as pd

from scripts.gabung_anotasi import baca_sheet_xlsx, tulis_diskusi_xlsx
from scripts.siapkan_anotasi import (
    buat_tabel_anotasi,
    rapikan_teks_csv,
    tulis_workbook_anotasi,
)


class TestSiapkanAnotasi(unittest.TestCase):
    def test_rapikan_teks_csv_hapus_newline_dan_lebar_nol(self):
        teks = "Baris satu\n\nBaris\tdua\u200b   tiga"
        self.assertEqual(rapikan_teks_csv(teks), "Baris satu Baris dua tiga")

    def test_buat_tabel_anotasi_skema_dan_panjang(self):
        df = pd.DataFrame({
            "id_komentar": [10, 20, 30],
            "komentar": ["satu\ndua", "tiga", "empat"],
        })
        out = buat_tabel_anotasi(df, random_state=42)
        self.assertEqual(
            list(out.columns),
            ["no", "id_komentar", "komentar", "label", "target_opini", "catatan"],
        )
        self.assertEqual(list(out["no"]), [1, 2, 3])
        self.assertEqual(set(out["id_komentar"]), {10, 20, 30})
        self.assertTrue((out["label"] == "").all())
        self.assertTrue(all("\n" not in k for k in out["komentar"]))

    def test_tulis_dan_baca_workbook_xlsx(self):
        df = pd.DataFrame({
            "id_komentar": [101, 202],
            "komentar": ["Bagus sekali", "Parah anjlok"],
        })
        tabel = buat_tabel_anotasi(df, random_state=42)
        with tempfile.TemporaryDirectory() as tmp:
            xlsx_path = os.path.join(tmp, "anotasi_test.xlsx")
            tulis_workbook_anotasi(tabel, xlsx_path, nomor_anotator=1)

            pedoman = baca_sheet_xlsx(xlsx_path, "Pedoman")
            anotasi = baca_sheet_xlsx(xlsx_path, "Anotasi")
            self.assertFalse(pedoman.empty)
            self.assertEqual(len(anotasi), 2)
            self.assertEqual(
                list(anotasi.columns),
                ["no", "id_komentar", "komentar", "label", "target_opini", "catatan"],
            )
            self.assertEqual(set(anotasi["id_komentar"]), {"101", "202"})

    def test_tulis_dan_baca_diskusi_xlsx(self):
        df_beda = pd.DataFrame({
            "id_komentar": [55],
            "komentar": ["Komentar beda"],
            "anotator_1": ["netral"],
            "anotator_2": ["negatif"],
            "label_konsensus": [""],
            "target_opini": ["ekonomi"],
        })
        with tempfile.TemporaryDirectory() as tmp:
            diskusi_path = os.path.join(tmp, "perlu_diskusi.xlsx")
            tulis_diskusi_xlsx(df_beda, diskusi_path)
            diskusi = baca_sheet_xlsx(diskusi_path, "Diskusi")
            self.assertEqual(len(diskusi), 1)
            self.assertEqual(diskusi.loc[0, "anotator_1"], "netral")
            self.assertEqual(diskusi.loc[0, "anotator_2"], "negatif")


if __name__ == "__main__":
    unittest.main()
