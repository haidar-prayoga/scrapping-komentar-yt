"""Konfigurasi terpusat: direktori, parameter eksperimen, dan konstanta pelabelan."""

import os

# =============================================================================
# DIREKTORI & BERKAS
# =============================================================================
BASE_DIR      = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIR_RAW       = os.path.join(BASE_DIR, 'data', 'raw')
DIR_PROCESSED = os.path.join(BASE_DIR, 'data', 'processed')
DIR_LEXICON   = os.path.join(BASE_DIR, 'data', 'lexicon')
DIR_ANOTASI   = os.path.join(BASE_DIR, 'data', 'annotation')
DIR_OUTPUT    = os.path.join(BASE_DIR, 'output')
DIR_JURNAL    = os.path.join(DIR_OUTPUT, 'jurnal')
DIR_ASSETS    = os.path.join(BASE_DIR, 'assets')

RAW_CSV        = os.path.join(DIR_RAW,       'komentar_raw.csv')
META_CSV       = os.path.join(DIR_RAW,       'metadata_video.csv')
CLEAN_CSV      = os.path.join(DIR_PROCESSED, 'komentar_clean.csv')
SPLIT_CSV      = os.path.join(DIR_PROCESSED, 'split_ids.csv')
POS_TXT        = os.path.join(DIR_LEXICON,   'inset_positif.txt')
NEG_TXT        = os.path.join(DIR_LEXICON,   'inset_negatif.txt')
KOREKSI_CSV    = os.path.join(DIR_LEXICON,   'koreksi_domain.csv')
ANOTASI_BLIND  = os.path.join(DIR_ANOTASI,   'anotasi_sampel_blind.csv')
ANOTASI_DONE   = os.path.join(DIR_ANOTASI,   'anotasi_manual.csv')
RINGKASAN_JSON = os.path.join(DIR_OUTPUT,    'hasil_ringkasan.json')
NBC_PKL        = os.path.join(DIR_OUTPUT,    'model_nbc.pkl')
RFC_PKL        = os.path.join(DIR_OUTPUT,    'model_rfc.pkl')
TFIDF_PKL      = os.path.join(DIR_OUTPUT,    'tfidf_vectorizer.pkl')

# =============================================================================
# PARAMETER EKSPERIMEN
# =============================================================================
RANDOM_STATE = 42
TEST_SIZE    = 0.2
N_FOLDS      = 5
N_BINS       = 10
ANOTASI_N    = 400
# Desain anotasi: label manual disusun oleh peneliti lalu diperiksa anotator kedua
# sambil melihat label anotator pertama (bukan dua anotator independen).
ANOTASI_INDEPENDEN = False

KANAL_BERITA = {
    'KOMPASTV JAWA TIMUR', 'kumparan', 'Kompas.com', 'METRO TV',
    'Nusantara TV', 'CNN Indonesia', 'Suaradotcom',
}
TFIDF_PARAMS = dict(max_features=5000, ngram_range=(1, 2), min_df=2)
LABEL_MODE = 'klausa'
POLA_FOKUS_KREATOR = (
    r'terima ?kasih|makasih|thanks?|thank you|\bvideo\b|channel|'
    r'konten|subscriber|kreator|penjelasan|edukasi'
)
BUANG_STOPWORD_DARI_KAMUS = True

# =============================================================================
# PARAMETER PELABELAN INSET (ditetapkan a priori)
# =============================================================================
NEGASI_FAKTOR  = -0.74      # faktor pelemahan negasi VADER (Hutto & Gilbert, 2014)
JENDELA_NEGASI = 3          # jumlah token sesudah negasi dalam klausa yang sama
KONTRAS_PRE    = 0.5        # bobot klausa sebelum kata kontras
KONTRAS_POST   = 1.5        # bobot klausa sesudah kata kontras
OVERLAP_RULE   = 'maks_abs' # aturan penyelesaian kata ganda pada kamus positif & negatif

KONTRAS = {'tapi', 'tetapi', 'namun', 'melainkan', 'padahal', 'sayangnya'}

KATA_NEGASI = {
    'tidak', 'bukan', 'belum', 'jangan', 'tanpa', 'kurang',
    'tiada', 'tak', 'gak', 'ga', 'nggak', 'bkn', 'tdk',
}

KATA_SENTIMEN_WHITELIST = {
    'baik', 'bagus', 'tepat', 'yakin', 'benar', 'jelas',
    'cukup', 'hebat', 'mantap', 'keren',
}

STOPWORD_SENTIMEN_TETAP = {
    'masalah', 'persoalan', 'mempersoalkan', 'penting', 'enak', 'keterlaluan',
    'percuma', 'mampu', 'pantas', 'betul', 'baiklah', 'seenaknya',
    'kelamaan', 'sepihak', 'memihak', 'meyakinkan', 'siap',
}

SLANG_DICT = {
    # Negasi
    'gak': 'tidak', 'ga': 'tidak', 'nggak': 'tidak', 'ngga': 'tidak', 'nggk': 'tidak',
    'kagak': 'tidak', 'tdk': 'tidak', 'tak': 'tidak', 'g': 'tidak', 'kaga': 'tidak',
    'gk': 'tidak', 'gx': 'tidak', 'engga': 'tidak', 'enggak': 'tidak', 'ngak': 'tidak',
    'ndak': 'tidak', 'nda': 'tidak', 'tdak': 'tidak',
    'bkn': 'bukan', 'blm': 'belum', 'blum': 'belum',
    'jgn': 'jangan', 'jngn': 'jangan', 'jangn': 'jangan',
    # Positif / Apresiasi
    'bgt': 'banget', 'bener': 'benar', 'betull': 'betul', 'btul': 'betul',
    'mantapp': 'mantap', 'mantabb': 'mantap', 'mantul': 'mantap', 'mantep': 'mantap',
    'kerenn': 'keren', 'kereen': 'keren', 'baguss': 'bagus', 'baguuus': 'bagus',
    'tks': 'terima kasih', 'makasih': 'terima kasih', 'makasi': 'terima kasih',
    'thanks': 'terima kasih', 'thank': 'terima kasih', 'thx': 'terima kasih',
    'trims': 'terima kasih', 'terimakasih': 'terima kasih',
    'jos': 'bagus', 'joss': 'bagus', 'top': 'hebat', 'oke': 'baik', 'ok': 'baik',
    'sip': 'baik', 'sipp': 'baik', 'cuan': 'untung', 'beneran': 'benar', 'juoss': 'bagus',
    # Negatif / Keluhan
    'boncos': 'rugi', 'anjlokk': 'anjlok', 'nyungsep': 'jatuh', 'drop': 'turun',
    'ancur': 'hancur', 'bobrok': 'rusak', 'kaco': 'kacau', 'amblas': 'hilang',
    'bego': 'bodoh', 'tolol': 'bodoh', 'goblok': 'bodoh', 'ngawur': 'salah',
    'korup': 'korupsi', 'koruptor': 'korupsi',
    # Umum
    'tp': 'tapi', 'tpi': 'tapi', 'klo': 'kalau', 'kalo': 'kalau', 'dr': 'dari', 'yg': 'yang',
    'dg': 'dengan', 'dgn': 'dengan', 'krn': 'karena', 'utk': 'untuk', 'sy': 'saya',
    'gw': 'saya', 'gue': 'saya', 'lu': 'kamu', 'loe': 'kamu', 'sdh': 'sudah',
    'udh': 'sudah', 'udah': 'sudah', 'aja': 'saja', 'org': 'orang',
}
