"""Sprawdza trafność zapisanego modelu na wybranym zbiorze.

Użycie:
    python evaluate.py                    # zbiór validation (domyślnie)
    python evaluate.py --split test       # tylko raz, do końcowej oceny modelu z train+validation

Skrypt odmawia oceny na zbiorze, na którym model był uczony.
Wyniki:
    results/predykcje_<zbiór>.csv       - każdy obraz: image_id, image_path, label, prediction,
                                          correct, nn_distance, nietypowy
    results/ocena_<zbiór>.md            - podsumowanie, miary dla klas, macierz pomyłek, pomyłki
    results/macierz_pomylek_<zbiór>.png
"""
import argparse
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from digits import DATA, RESULTS, load_model, load_split, predict
from predict import ascii_art


def bootstrap_ci(correct, n=2000, seed=0):
    means = np.random.default_rng(seed).choice(correct, size=(n, len(correct)), replace=True).mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def save_confusion_png(cm, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.imshow(cm, cmap="Blues")
    for i in range(10):
        for j in range(10):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set(xticks=range(10), yticks=range(10), xlabel="predykcja", ylabel="prawdziwa cyfra", title=title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", default="validation", choices=["validation", "test"])
    args = parser.parse_args()

    try:
        bundle, meta = load_model()
    except FileNotFoundError as e:
        sys.exit(str(e))
    trained_on = " + ".join(meta["trained_on"])
    if args.split in meta["trained_on"]:
        sys.exit(f"model był uczony na {trained_on} - ocena na {args.split} nie miałaby sensu")

    X, y, df = load_split(args.split)
    pred, nn_dist, odd = predict(bundle, X)
    ok = pred == y
    acc = accuracy_score(y, pred)
    lo, hi = bootstrap_ci(ok.astype(float))
    cm = confusion_matrix(y, pred, labels=range(10))
    cm_table = pd.DataFrame(cm, index=range(10), columns=range(10))
    report = classification_report(y, pred, digits=3, zero_division=0)

    per_image = df[["image_id", "image_path", "label"]].assign(
        prediction=pred, correct=ok, nn_distance=nn_dist.round(4), nietypowy=odd)
    errors = per_image[~per_image.correct]

    RESULTS.mkdir(exist_ok=True)
    per_image.to_csv(RESULTS / f"predykcje_{args.split}.csv", index=False)
    save_confusion_png(cm, f"SVM RBF: {args.split}", RESULTS / f"macierz_pomylek_{args.split}.png")

    dist_line = (f"mediana {np.median(nn_dist):.2f}, max {nn_dist.max():.2f}; "
                 f"poprawne średnio {nn_dist[ok].mean():.2f}"
                 + (f", błędne średnio {nn_dist[~ok].mean():.2f}" if (~ok).any() else ""))
    summary = [
        f"Model: SVC {meta['params']}, uczony na: {trained_on} ({meta['n_samples']} obrazów)",
        f"Liczba obrazów: {len(y)}",
        f"Dokładność: {acc:.3f} ({int(ok.sum())}/{len(y)}), 95% przedział bootstrap: {lo:.3f}-{hi:.3f}",
        f"Błędy: {len(errors)}",
        f"Obrazy nietypowe (odległość do najbliższego obrazu uczącego > {meta['ood_threshold']:.2f}): {int(odd.sum())}",
        f"Odległość do najbliższego obrazu uczącego: {dist_line}",
    ]

    lines = [f"# Ocena modelu SVM RBF na zbiorze `{args.split}`", ""]
    lines += [f"- {s}" for s in summary]
    lines += [f"- Wynik dla każdego obrazu: `predykcje_{args.split}.csv`", "",
              "## Miary dla klas", "", "```", report.rstrip(), "```", "",
              "## Macierz pomyłek (wiersze = prawda, kolumny = predykcja)", "", "```", cm_table.to_string(), "```", "",
              "## Pomyłki", ""]
    if errors.empty:
        lines.append("Brak.")
    for row in errors.itertuples():
        lines += [f"### {row.image_id}: prawda {row.label}, predykcja {row.prediction}, odległość {row.nn_distance:.2f}",
                  "", "```", ascii_art(DATA / row.image_path), "```", ""]
    (RESULTS / f"ocena_{args.split}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n".join(summary) + "\n")
    print(report)
    print("macierz pomyłek (wiersze = prawda, kolumny = predykcja):")
    print(cm_table.to_string())
    print("\npomyłki:")
    print(errors.to_string(index=False) if not errors.empty else "brak")
    print(f"\nzapisano results/predykcje_{args.split}.csv, results/ocena_{args.split}.md, "
          f"results/macierz_pomylek_{args.split}.png")


if __name__ == "__main__":
    main()
