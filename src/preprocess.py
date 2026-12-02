"""
Veri yükleme, temizleme ve ön işleme adımları.

Bu dosyadaki fonksiyonlar hem train.py hem de Streamlit uygulaması tarafından kullanılır.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Proje kök klasörü (src/ klasörünün bir üstü)
ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = ROOT / "data" / "raw" / "heart.csv"

TARGET = "HeartDisease"

# Sayısal sütunlar
NUMERIC_COLS = ["Age", "RestingBP", "Cholesterol", "FastingBS", "MaxHR", "Oldpeak"]

# Kategorik (metin) sütunlar -> one-hot encoding ile sayıya çevrilecek
CATEGORICAL_COLS = ["Sex", "ChestPainType", "RestingECG", "ExerciseAngina", "ST_Slope"]

# Tıbben 0 olamayacak sütunlar. Veri setinde bu sütunlarda 0 değeri "ölçülmemiş" anlamına gelir.
ZERO_AS_MISSING = ["Cholesterol", "RestingBP"]

RANDOM_STATE = 42


def load_data(path=RAW_DATA_PATH):
    """CSV dosyasını okur. Dosya yoksa ne yapılması gerektiğini söyler."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Veri dosyası bulunamadı: {path}\n"
            "Kaggle'dan 'Heart Failure Prediction' veri setini indirip "
            "data/raw/heart.csv olarak kaydedin."
        )
    return pd.read_csv(path)


def clean_data(df):
    """
    Hatalı değerleri düzeltir:
    - Cholesterol ve RestingBP sütunlarındaki 0 değerleri eksik (NaN) yapılır.
      Bu eksikler daha sonra pipeline içinde medyan ile doldurulur.
    - Tekrar eden satırlar silinir.
    """
    df = df.copy()
    for col in ZERO_AS_MISSING:
        df[col] = df[col].replace(0, np.nan)
    df = df.drop_duplicates().reset_index(drop=True)
    return df


def split_data(df, test_size=0.2):
    """
    Veriyi eğitim (%80) ve test (%20) olarak ayırır.
    stratify=y -> iki kümede de hasta/sağlıklı oranı aynı kalır.
    """
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    return train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=RANDOM_STATE
    )


def build_preprocessor(scale_numeric=False):
    """
    Sütunlara uygulanacak dönüşümleri tanımlar.

    - Sayısal sütunlar: eksik değerler medyan ile doldurulur.
      scale_numeric=True ise ayrıca standartlaştırılır (Lojistik Regresyon için gerekli,
      ağaç tabanlı modeller için gerekmez).
    - Kategorik sütunlar: one-hot encoding (ör. ChestPainType -> 4 ayrı 0/1 sütunu).

    Not: Doldurma değerleri (medyan) sadece EĞİTİM verisinden öğrenilir.
    Bu sayede test verisinden bilgi sızmaz (data leakage önlenir).
    """
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(numeric_steps), NUMERIC_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLS),
        ]
    )
