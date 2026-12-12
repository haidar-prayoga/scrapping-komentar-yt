"""Pembagian data latih/uji, ekstraksi fitur TF-IDF, dan pelatihan model NBC & RFC."""

import os
import pickle

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

from src.config import RANDOM_STATE, TEST_SIZE, TFIDF_PARAMS


def muat_atau_buat_split(
    df_clean: pd.DataFrame,
    split_csv: str,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
):
    """Memuat split latih/uji yang dibekukan jika ID cocok, atau membuat split baru."""
    sp = pd.read_csv(split_csv) if os.path.exists(split_csv) else None
    if sp is not None and set(sp['id_komentar']) == set(df_clean['id_komentar']):
        peta = dict(zip(sp['id_komentar'], sp['subset']))
        subset = df_clean['id_komentar'].map(peta)
        idx_train = df_clean.index[subset == 'latih']
        idx_test = df_clean.index[subset == 'uji']
        print(f"Split dipakai ulang dari {split_csv}")
        return idx_train, idx_test

    if sp is not None:
        print("[PERINGATAN] Data berubah -> split dibuat ulang. Sampel anotasi lama "
              "TIDAK valid lagi; buat ulang dan anotasi ulang.")
    idx_train, idx_test = train_test_split(
        df_clean.index, test_size=test_size,
        random_state=random_state, stratify=df_clean['label'],
    )
    pd.DataFrame({
        'id_komentar': df_clean['id_komentar'],
        'subset': np.where(df_clean.index.isin(idx_test), 'uji', 'latih'),
    }).to_csv(split_csv, index=False)
    print(f"Split baru dibuat & disimpan: {split_csv}")
    return idx_train, idx_test


def bangun_fitur_tfidf(X_tr_txt, X_te_txt, tfidf_params: dict = None):
    """Mem-fit TfidfVectorizer hanya pada data latih lalu mentransformasi latih & uji."""
    params = TFIDF_PARAMS if tfidf_params is None else tfidf_params
    tfidf = TfidfVectorizer(**params)
    X_train = tfidf.fit_transform(X_tr_txt)
    X_test = tfidf.transform(X_te_txt)
    return tfidf, X_train, X_test


def latih_semua_model(X_train, y_train, random_state: int = RANDOM_STATE) -> dict:
    """Melatih MultinomialNB (default), RandomForestClassifier, dan MultinomialNB prior seragam."""
    nbc = MultinomialNB()
    nbc.fit(X_train, y_train)

    rfc = RandomForestClassifier(
        n_estimators=100, random_state=random_state,
        n_jobs=-1, class_weight='balanced',
    )
    rfc.fit(X_train, y_train)

    nbc_seragam = MultinomialNB(fit_prior=False)
    nbc_seragam.fit(X_train, y_train)

    return {
        'Naive Bayes': nbc,
        'Random Forest': rfc,
        'Naive Bayes (prior seragam)': nbc_seragam,
    }


def simpan_model(models: dict, tfidf: TfidfVectorizer, dir_output: str):
    """Menyimpan model NBC, RFC, dan TF-IDF vectorizer ke folder output."""
    with open(os.path.join(dir_output, 'model_nbc.pkl'), 'wb') as f:
        pickle.dump(models['Naive Bayes'], f)
    with open(os.path.join(dir_output, 'model_rfc.pkl'), 'wb') as f:
        pickle.dump(models['Random Forest'], f)
    with open(os.path.join(dir_output, 'tfidf_vectorizer.pkl'), 'wb') as f:
        pickle.dump(tfidf, f)
