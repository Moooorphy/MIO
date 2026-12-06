"""Wspólne elementy: ścieżki, wczytywanie obrazów, zapis/odczyt modelu i predykcja.

Uczenie, predykcja i ocena korzystają z tych samych funkcji, żeby obraz był zawsze
przetwarzany tak samo.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError
from sklearn.metrics import pairwise_distances

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
MODEL_PATH = MODELS / "svm_rbf.joblib"
META_PATH = MODELS / "svm_rbf.json"
SPLITS = ("train", "validation", "test")
IMAGE_SIZE = (8, 8)
OOD_FACTOR = 1.25  # próg nietypowości = 1.25 x największa odległość do najbliższego sąsiada w danych uczących


class ImageError(ValueError):
    """Plik nie jest obrazem w formacie wymaganym przez model."""


def load_image(path):
    """Wczytuje PNG 8x8 w 8-bitowej skali szarości i zwraca wektor 64 cech z zakresu 0-1."""
    path = Path(path)
    if not path.is_file():
        raise ImageError("plik nie istnieje lub nie jest plikiem")
    try:
        with Image.open(path) as im:
            if im.format != "PNG":
                raise ImageError(f"oczekiwano PNG, jest {im.format}")
            if im.size != IMAGE_SIZE:
                raise ImageError(f"oczekiwano rozmiaru 8x8, jest {im.size[0]}x{im.size[1]}")
            if im.mode != "L":
                raise ImageError(f"oczekiwano 8-bitowej skali szarości (tryb L), jest tryb {im.mode}")
            pixels = np.asarray(im, dtype=np.float64)
    except UnidentifiedImageError:
        raise ImageError("plik nie jest rozpoznawalnym obrazem") from None
    except (OSError, SyntaxError) as e:
        raise ImageError(f"uszkodzony plik obrazu ({e})") from None
    return pixels.ravel() / 255.0


def read_split(name):
    """Zwraca tabelę image_id, image_path, label dla zbioru train, validation lub test."""
    if name not in SPLITS:
        raise ValueError(f"nieznany zbiór {name!r}, dostępne: {', '.join(SPLITS)}")
    return pd.read_csv(DATA / f"{name}.csv", dtype={"image_id": str, "image_path": str, "label": int})


def load_split(name):
    df = read_split(name)
    X = np.stack([load_image(DATA / p) for p in df.image_path])
    return X, df.label.to_numpy(), df


def ood_threshold(X_train):
    """Próg odległości, powyżej którego obraz uznajemy za niepodobny do danych uczących."""
    d = pairwise_distances(X_train)
    np.fill_diagonal(d, np.inf)
    return float(OOD_FACTOR * d.min(axis=1).max())


def save_model(model, X_train, meta):
    MODELS.mkdir(exist_ok=True)
    joblib.dump({"model": model, "X_train": X_train, "ood_threshold": meta["ood_threshold"]}, MODEL_PATH)
    META_PATH.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"brak modelu {MODEL_PATH} - najpierw uruchom train.py")
    return joblib.load(MODEL_PATH), json.loads(META_PATH.read_text(encoding="utf-8"))


def predict(bundle, X):
    """Zwraca (cyfry, odległość do najbliższego obrazu uczącego, czy obraz jest nietypowy)."""
    digits = bundle["model"].predict(X)
    nn_dist = pairwise_distances(X, bundle["X_train"]).min(axis=1)
    return digits, nn_dist, nn_dist > bundle["ood_threshold"]
