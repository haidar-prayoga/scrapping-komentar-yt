"""Unit test untuk praproses teks dan pelabelan InSet Lexicon."""

import unittest

from src.pelabelan import label_baseline, label_klausa, label_teks
from src.praproses import (
    bersihkan_dasar,
    clean_post_stem,
    parse_klausa,
    siapkan_stopword,
    tokenize_pra_stem,
)


class TestPraproses(unittest.TestCase):
    def test_bersihkan_dasar_menghapus_noise_dan_reduksi_huruf(self):
        teks = "Cek https://contoh.com @akun-yt.id #rupiah 17500 baguuus kalau.kita\u200b!"
        hasil = bersihkan_dasar(teks)
        self.assertNotIn("https://", hasil)
        self.assertNotIn("@akun", hasil)
        self.assertNotIn("#rupiah", hasil)
        self.assertNotIn("17500", hasil)
        self.assertIn("bagus", hasil)
        self.assertIn("kalau kita", hasil)
        self.assertNotIn("\u200b", hasil)

    def test_tokenize_pra_stem_normalisasi_slang(self):
        tokens = tokenize_pra_stem("gak mantul boncos tks")
        self.assertEqual(tokens, ["tidak", "mantap", "rugi", "terima", "kasih"])

    def test_clean_post_stem_mempertahankan_negasi_dan_whitelist(self):
        stop_aktif = siapkan_stopword({"yang", "dari", "tidak", "baik"})
        self.assertNotIn("tidak", stop_aktif)
        self.assertNotIn("baik", stop_aktif)

        hasil = clean_post_stem(["tidak", "baik", "yang", "dan", "ekonomi"], stop_aktif, lambda w: w)
        self.assertEqual(hasil, "tidak baik ekonomi")


class TestPelabelanInSet(unittest.TestCase):
    def setUp(self):
        self.pos = {"suka": 3.0, "bagus": 4.0, "untung": 3.0}
        self.neg = {"panik": -4.0, "rugi": -3.0, "jelek": -4.0}

    def test_negasi_positif_menjadi_negatif(self):
        label, skor = label_teks("tidak suka", self.pos, self.neg)
        self.assertEqual(label, "negatif")
        self.assertAlmostEqual(skor, 3.0 * -0.74)

    def test_negasi_negatif_menjadi_positif(self):
        label, skor = label_teks("gak panik", self.pos, self.neg)
        self.assertEqual(label, "positif")
        self.assertAlmostEqual(skor, -4.0 * -0.74)

    def test_negasi_berhenti_di_batas_kalimat(self):
        parsed = parse_klausa("tidak. bagus")
        label, skor, _, _ = label_klausa(parsed, self.pos, self.neg)
        self.assertEqual(label, "positif")
        self.assertAlmostEqual(skor, 4.0)

    def test_jendela_negasi_maksimal_tiga_token(self):
        # Token ke-4 setelah "tidak" (indeks 4 > 0 + 3) tidak lagi ternegasi
        label, skor = label_teks("tidak satu dua tiga bagus", self.pos, self.neg)
        self.assertEqual(label, "positif")
        self.assertAlmostEqual(skor, 4.0)

    def test_pembobotan_klausa_kontras(self):
        # Sebelum "tapi" bobot 0.5, sesudah "tapi" bobot 1.5 -> 0.5*4 + 1.5*(-4) = -4.0
        parsed = parse_klausa("bagus tapi jelek")
        label, skor, ada_kontras, campuran = label_klausa(parsed, self.pos, self.neg)
        self.assertTrue(ada_kontras)
        self.assertTrue(campuran)
        self.assertEqual(label, "negatif")
        self.assertAlmostEqual(skor, 0.5 * 4.0 + 1.5 * -4.0)

    def test_netral_tanpa_kata_kamus(self):
        label, skor = label_teks("rupiah hari ini bergerak biasa", self.pos, self.neg)
        self.assertEqual(label, "netral")
        self.assertEqual(skor, 0.0)

    def test_label_baseline_membalik_penuh(self):
        lab, skor, n_cocok = label_baseline(["tidak", "suka"], self.pos, self.neg)
        self.assertEqual(lab, "negatif")
        self.assertEqual(skor, -3.0)
        self.assertEqual(n_cocok, 1)


if __name__ == "__main__":
    unittest.main()
