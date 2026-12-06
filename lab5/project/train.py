"""Uczy klasyfikator SVM z jądrem RBF i zapisuje model.

Hiperparametry wybrano w compare_models.py walidacją krzyżową na train: C=10, gamma=0.3.

Użycie:
    python train.py                             # uczenie na train (do oceny na validation)
    python train.py --splits train validation   # model końcowy, przed oceną na test

Wyniki: models/svm_rbf.joblib (model + obrazy uczące do wykrywania nietypowych obrazów),
models/svm_rbf.json (opis: zbiory, parametry, próg nietypowości, wersje).
Zbioru test nie można użyć do uczenia.
"""
import argparse
import hashlib
import sys
from datetime import datetime, timezone

import numpy as np
import sklearn
from sklearn.metrics import accuracy_score
from sklearn.svm import SVC

from digits import DATA, META_PATH, MODEL_PATH, OOD_FACTOR, load_split, ood_threshold, save_model

PARAMS = {"kernel": "rbf", "C": 10, "gamma": 0.3}


def main():
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--splits", nargs="+", default=["train"], choices=["train", "validation"],
                        help="zbiory użyte do uczenia (domyślnie: train)")
    args = parser.parse_args()
    splits = list(dict.fromkeys(args.splits))

    parts = [load_split(s) for s in splits]
    X = np.vstack([p[0] for p in parts])
    y = np.concatenate([p[1] for p in parts])
    print(f"uczenie na: {' + '.join(splits)} ({len(y)} obrazów, {np.bincount(y, minlength=10).tolist()} na klasę)")

    model = SVC(**PARAMS).fit(X, y)
    train_acc = accuracy_score(y, model.predict(X))
    threshold = ood_threshold(X)
    print(f"parametry: {PARAMS}, wektory nośne: {int(model.n_support_.sum())}, "
          f"dokładność na danych uczących: {train_acc:.3f}")
    print(f"próg nietypowości (odległość do najbliższego obrazu uczącego): {threshold:.3f}")

    meta = {
        "model": "sklearn.svm.SVC",
        "params": PARAMS,
        "trained_on": splits,
        "n_samples": int(len(y)),
        "data_sha256": {s: hashlib.sha256((DATA / f"{s}.csv").read_bytes()).hexdigest() for s in splits},
        "preprocessing": "PNG 8x8 L -> 64 wartości / 255 (digits.load_image)",
        "ood_threshold": threshold,
        "ood_rule": f"{OOD_FACTOR} x największa odległość euklidesowa obrazu uczącego do jego najbliższego sąsiada",
        "n_support_vectors": int(model.n_support_.sum()),
        "train_accuracy": train_acc,
        "sklearn_version": sklearn.__version__,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    save_model(model, X, meta)
    print(f"zapisano {MODEL_PATH} i {META_PATH}")


if __name__ == "__main__":
    main()
