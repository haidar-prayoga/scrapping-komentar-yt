"""Unit test untuk aturan overlap kamus, koreksi domain, dan metrik kalibrasi."""

import os
import tempfile
import unittest

import numpy as np

from src.config import KOREKSI_CSV, NEG_TXT, POS_TXT
from src.kalibrasi import brier_multiclass, ece_top_label
from src.pelabelan import bangun_kamus, terapkan_aturan_overlap


class TestKamusDanKalibrasi(unittest.TestCase):
    def test_terapkan_aturan_overlap_varian(self):
        pos = {"sama": 2.0, "seri": 3.0, "unik_pos": 4.0}
        neg = {"sama": -5.0, "seri": -3.0, "unik_neg": -2.0}

        p_max, n_max = terapkan_aturan_overlap(pos, neg, "maks_abs")
        self.assertNotIn("sama", p_max)
        self.assertIn("sama", n_max)
        self.assertNotIn("seri", p_max)
        self.assertNotIn("seri", n_max)

        p_pos, n_pos = terapkan_aturan_overlap(pos, neg, "positif")
        self.assertIn("sama", p_pos)
        self.assertNotIn("sama", n_pos)

        p_sum, n_sum = terapkan_aturan_overlap(pos, neg, "jumlah")
        self.assertAlmostEqual(n_sum["sama"], -3.0)
        self.assertNotIn("seri", p_sum)
        self.assertNotIn("seri", n_sum)

    def test_bangun_kamus_proyek_menerapkan_koreksi_domain(self):
        if not (os.path.exists(POS_TXT) and os.path.exists(NEG_TXT)):
            self.skipTest("File kamus InSet tidak tersedia.")
        kamus = bangun_kamus(POS_TXT, NEG_TXT, {"tetap", "amat", "masalah"}, KOREKSI_CSV)
        # Kata topik 'nilai' dikoreksi ke bobot 0 sehingga tidak ada di pos maupun neg aktif
        self.assertNotIn("nilai", kamus["pos"])
        self.assertNotIn("nilai", kamus["neg"])
        # 'masalah' ada di STOPWORD_SENTIMEN_TETAP sehingga tetap dipertahankan
        self.assertNotIn("masalah", kamus["kata_tugas_dibuang"])
        self.assertIn("tetap", kamus["kata_tugas_dibuang"])
        self.assertNotIn("tetap", kamus["pos"])

    def test_bangun_kamus_koreksi_custom_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            p_path = os.path.join(tmp, "pos.txt")
            n_path = os.path.join(tmp, "neg.txt")
            k_path = os.path.join(tmp, "kor.csv")
            with open(p_path, "w", encoding="utf-8") as f:
                f.write("word\tweight\nbagus\t3\nnilai\t5\n")
            with open(n_path, "w", encoding="utf-8") as f:
                f.write("word\tweight\nburuk\t-4\n")
            with open(k_path, "w", encoding="utf-8") as f:
                f.write("kata,bobot,kategori,alasan\nnilai,0,K2,netral\n")

            kamus = bangun_kamus(p_path, n_path, set(), k_path)
            self.assertIn("bagus", kamus["pos"])
            self.assertNotIn("nilai", kamus["pos"])
            self.assertIn("buruk", kamus["neg"])

    def test_brier_dan_ece_prediksi_sempurna_nol(self):
        classes = np.array(["negatif", "netral", "positif"])
        y_true = np.array(["negatif", "netral", "positif"])
        P = np.eye(3)
        self.assertAlmostEqual(brier_multiclass(P, y_true, classes), 0.0)
        ece, _ = ece_top_label(np.ones(3), np.array([True, True, True]), n_bins=10)
        self.assertAlmostEqual(ece, 0.0)


if __name__ == "__main__":
    unittest.main()
