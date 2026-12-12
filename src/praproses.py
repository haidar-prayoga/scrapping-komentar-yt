"""Praproses teks dua tahap untuk pelabelan leksikon dan fitur TF-IDF."""

import re
import unicodedata

from src.config import (
    KATA_NEGASI,
    KATA_SENTIMEN_WHITELIST,
    KONTRAS,
    SLANG_DICT,
)

_RE_LEBAR_NOL   = re.compile('[​‌‍⁠﻿]')
_RE_TAUTAN      = re.compile(r'http\S+|www\.\S+')
_RE_MENTION     = re.compile(r'@[\w.\-]+')
_RE_TAGAR       = re.compile(r'#\w+')
_RE_ANGKA       = re.compile(r'\d+')
_RE_TITIK_SPASI = re.compile(r'(?<=[a-z])\.(?=[a-z])')
_RE_ULANG       = re.compile(r'(.)\1{2,}')


def bersihkan_dasar(text: str) -> str:
    """NFKC, hapus karakter lebar nol/tautan/mention/tagar/angka, lowercase,
    titik di antara huruf jadi spasi, dan reduksi huruf berulang >= 3."""
    t = unicodedata.normalize('NFKC', text)
    t = _RE_LEBAR_NOL.sub('', t).lower()
    t = _RE_TAUTAN.sub(' ', t)
    t = _RE_MENTION.sub(' ', t)
    t = _RE_TAGAR.sub(' ', t)
    t = _RE_ANGKA.sub(' ', t)
    t = _RE_TITIK_SPASI.sub(' ', t)
    t = _RE_ULANG.sub(r'\1', t)
    return t


def tokenize_pra_stem(text: str) -> list:
    """Praproses tahap 1 tanpa batas klausa (untuk TF-IDF & cakupan leksikon)."""
    if not isinstance(text, str):
        return []
    t = re.sub(r'[^\w\s]', ' ', bersihkan_dasar(text))
    flat = []
    for tk in t.split():
        flat.extend(SLANG_DICT.get(tk, tk).split())
    return flat


def parse_klausa(text: str) -> list:
    """Memecah teks menjadi kalimat -> segmen (klausa) -> token.

    Mengembalikan list pasangan `(segmen_list, indeks_segmen_pertama_setelah_kontras | None)`.
    """
    if not isinstance(text, str):
        return []
    t = bersihkan_dasar(text)
    t = re.sub(r'[.!?;\n\r]+', ' __S__ ', t)
    t = re.sub(r'[,:()\[\]"/–—]+', ' __K__ ', t)
    t = re.sub(r'[^\w\s]', ' ', t)

    hasil, segs, kidx = [], [[]], None
    for tk in t.split():
        if tk == '__S__':
            hasil.append((segs, kidx))
            segs, kidx = [[]], None
        elif tk == '__K__':
            if segs[-1]:
                segs.append([])
        else:
            for sub_t in SLANG_DICT.get(tk, tk).split():
                if sub_t in KONTRAS:
                    if segs[-1]:
                        segs.append([])
                    kidx = len(segs) - 1
                else:
                    segs[-1].append(sub_t)
    hasil.append((segs, kidx))
    return [(sg, k) for sg, k in hasil if any(sg)]


def siapkan_stopword(raw_stopwords: set) -> set:
    """Stopword aktif = stopword Sastrawi dikurangi negasi dan whitelist sentimen."""
    return set(raw_stopwords) - KATA_NEGASI - KATA_SENTIMEN_WHITELIST


def clean_post_stem(tokens: list, stop_words: set, stem_fn) -> str:
    """Praproses tahap 2: stopword selektif, panjang >= 4 (kecuali negasi), lalu stemming."""
    kept = [t for t in tokens if (len(t) >= 4 or t in KATA_NEGASI) and t not in stop_words]
    return ' '.join(t if t in KATA_NEGASI else stem_fn(t) for t in kept)


def buat_stemmer_dan_stopword():
    """Menginisialisasi stemmer ECS Sastrawi (dengan cache), stopword selektif, dan fast_stem."""
    from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
    from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

    stemmer = StemmerFactory().create_stemmer()
    raw_stopwords = set(StopWordRemoverFactory().get_stop_words())
    stop_words = siapkan_stopword(raw_stopwords)
    stem_cache = {}

    def fast_stem(word: str) -> str:
        if word in KATA_NEGASI:
            return word
        if word not in stem_cache:
            stem_cache[word] = stemmer.stem(word)
        return stem_cache[word]

    return stemmer, stop_words, fast_stem
