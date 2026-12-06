"""Porównanie kilku klasyfikatorów na cyfrach 8x8 z katalogu data/.

Zbiór testowy (test.csv) NIE jest tu wczytywany - służy tylko do końcowej oceny
wybranego modelu. Procedura:
1. Dla każdej metody hiperparametry dobierane są walidacją krzyżową na samym zbiorze
   uczącym (5-krotna, 2 powtórzenia, warstwowana).
2. Model z najlepszymi hiperparametrami jest uczony na całym train.
3. Metody porównywane są na zbiorze walidacyjnym (validation.csv), którego nie użyto
   przy doborze hiperparametrów.

Użycie:
    python compare_models.py
Wyniki: tabela na ekranie, results/wyniki_walidacja.csv, results/macierz_pomylek_walidacja.png
"""
import itertools
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, NearestCentroid
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
SEED = 0


def load_split(name):
    assert name != "test", "zbiór testowy jest zarezerwowany do końcowej oceny"
    df = pd.read_csv(DATA / f"{name}.csv")
    X = np.stack([np.asarray(Image.open(DATA / p), dtype=np.float64).ravel() for p in df.image_path])
    return X / 255.0, df.label.to_numpy()


def grid(**params):
    keys = list(params)
    return [dict(zip(keys, values)) for values in itertools.product(*params.values())]


# nazwa -> (fabryka modelu przyjmująca hiperparametry, siatka hiperparametrów)
MODELS = {
    "Dummy (najczęstsza klasa)": (lambda: DummyClassifier(strategy="most_frequent"), [{}]),
    "Najbliższy centroid": (lambda: NearestCentroid(), [{}]),
    "Gaussian Naive Bayes": (lambda var_smoothing: GaussianNB(var_smoothing=var_smoothing),
                             grid(var_smoothing=[1e-9, 1e-3, 1e-2, 1e-1, 0.3])),
    "k najbliższych sąsiadów": (lambda n_neighbors, weights: KNeighborsClassifier(n_neighbors=n_neighbors, weights=weights),
                                grid(n_neighbors=[1, 3, 5, 7, 9], weights=["uniform", "distance"])),
    "Regresja logistyczna": (lambda C: make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000)),
                             grid(C=[0.01, 0.1, 1, 10, 100])),
    "Las losowy": (lambda n_estimators, max_features: RandomForestClassifier(
                       n_estimators=n_estimators, max_features=max_features, random_state=SEED),
                   grid(n_estimators=[300], max_features=["sqrt", 0.3])),
    "SVM liniowy": (lambda C: make_pipeline(StandardScaler(), SVC(kernel="linear", C=C)),
                    grid(C=[0.001, 0.01, 0.1, 1])),
    "SVM z jądrem RBF": (lambda C, gamma: SVC(kernel="rbf", C=C, gamma=gamma),
                         grid(C=[1, 10, 100], gamma=[0.01, 0.03, 0.1, 0.3, 1.0])),
    "PCA + SVM RBF": (lambda n_components, C, gamma: make_pipeline(
                          PCA(n_components=n_components, whiten=True, random_state=SEED), SVC(kernel="rbf", C=C, gamma=gamma)),
                      grid(n_components=[20, 30, 40], C=[10, 100], gamma=[0.003, 0.01, 0.03, 0.1])),
    "Sieć neuronowa MLP": (lambda hidden, alpha: make_pipeline(StandardScaler(), MLPClassifier(
                               hidden_layer_sizes=hidden, alpha=alpha, max_iter=2000, random_state=SEED)),
                           grid(hidden=[(64,), (128,), (128, 64)], alpha=[1e-4, 1e-2, 1.0])),
}


def bootstrap_ci(y_true, y_pred, n=2000, seed=SEED):
    correct = (y_true == y_pred).astype(float)
    means = np.random.default_rng(seed).choice(correct, size=(n, len(correct)), replace=True).mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def main():
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    warnings.filterwarnings("ignore", message=".*zero standard deviation.*")

    X_tr, y_tr = load_split("train")
    X_va, y_va = load_split("validation")
    print(f"train {X_tr.shape}, validation {X_va.shape} (test nie jest wczytywany)\n")

    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=SEED)
    rows, predictions = [], {}
    for name, (factory, param_grid) in MODELS.items():
        # 1. wybór hiperparametrów walidacją krzyżową na train
        best_params, best_scores = None, None
        for params in param_grid:
            scores = cross_val_score(factory(**params), X_tr, y_tr, cv=cv, n_jobs=-1)
            if best_scores is None or scores.mean() > best_scores.mean():
                best_params, best_scores = params, scores
        # 2. uczenie na całym train, 3. ocena na validation
        model = factory(**best_params)
        start = time.perf_counter()
        model.fit(X_tr, y_tr)
        fit_time = time.perf_counter() - start
        start = time.perf_counter()
        y_pred = model.predict(X_va)
        pred_time = time.perf_counter() - start
        lo, hi = bootstrap_ci(y_va, y_pred)
        predictions[name] = y_pred
        rows.append({
            "metoda": name,
            "hiperparametry": ", ".join(f"{k}={v}" for k, v in best_params.items()) or "-",
            "acc_CV_train": best_scores.mean(),
            "acc_CV_odch": best_scores.std(),
            "acc_walidacja": accuracy_score(y_va, y_pred),
            "walidacja_95%_CI": f"{lo:.3f}-{hi:.3f}",
            "f1_makro_walidacja": f1_score(y_va, y_pred, average="macro"),
            "bledy_walidacja": int((y_pred != y_va).sum()),
            "czas_uczenia_s": fit_time,
            "czas_predykcji_ms": pred_time * 1000,
        })
        r = rows[-1]
        print(f"{name:28s} CV={r['acc_CV_train']:.3f}±{r['acc_CV_odch']:.3f}  "
              f"walidacja={r['acc_walidacja']:.3f}  ({r['hiperparametry']})")

    table = pd.DataFrame(rows).sort_values(["acc_walidacja", "acc_CV_train"], ascending=False)
    RESULTS.mkdir(exist_ok=True)
    table.to_csv(RESULTS / "wyniki_walidacja.csv", index=False, float_format="%.4f")
    print("\n" + table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    best = table.iloc[0]["metoda"]
    cm = confusion_matrix(y_va, predictions[best], labels=range(10))
    print(f"\nMacierz pomyłek na walidacji: {best} (wiersze = prawda, kolumny = predykcja)")
    print(pd.DataFrame(cm, index=range(10), columns=range(10)).to_string())
    errors = [(t, p) for t, p in zip(y_va, predictions[best]) if t != p]
    print("pomyłki (prawda -> predykcja):", ", ".join(f"{t}->{p}" for t, p in errors) or "brak")

    # pary metod: na ilu obrazach walidacyjnych jedna ma rację, a druga nie
    print(f"\nPorównanie parami z {best} (lepszy / gorszy na tych samych obrazach walidacyjnych):")
    ok_best = predictions[best] == y_va
    for name in table.metoda[1:]:
        ok = predictions[name] == y_va
        print(f"  {name:28s} {best} lepszy na {int((ok_best & ~ok).sum()):3d}, gorszy na {int((~ok_best & ok).sum()):3d}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.imshow(cm, cmap="Blues")
    for i in range(10):
        for j in range(10):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set(xticks=range(10), yticks=range(10), xlabel="predykcja", ylabel="prawdziwa cyfra",
           title=f"{best}: zbiór walidacyjny")
    fig.tight_layout()
    fig.savefig(RESULTS / "macierz_pomylek_walidacja.png", dpi=120)
    print(f"\nZapisano {RESULTS / 'wyniki_walidacja.csv'} i {RESULTS / 'macierz_pomylek_walidacja.png'}")


if __name__ == "__main__":
    main()
