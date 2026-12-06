"""Zwraca rozpoznaną cyfrę dla obrazów z data/images/, używając zapisanego modelu.

Obraz można podać jako ścieżkę do pliku PNG, nazwę pliku albo identyfikator:
    python predict.py data/images/digit-17a28342e8c0.png
    python predict.py digit-17a28342e8c0 digit-9a55c1f06520
    python predict.py data/images/digit-17a28342e8c0.png --show

Wyjście (TSV): image_id, cyfra, odległość do najbliższego obrazu uczącego, uwagi.
- Plik, którego nie da się użyć (nie PNG, zły rozmiar lub tryb, uszkodzony, brak pliku),
  dostaje cyfrę "-" i opis błędu; pozostałe obrazy są przetwarzane dalej.
- Obraz dalszy od danych uczących niż próg z models/svm_rbf.json dostaje ostrzeżenie
  NIETYPOWY: model zawsze zwraca jakąś cyfrę, ale dla takiego obrazu jest ona niewiarygodna.
Kod wyjścia: 0 - wszystko w porządku, 1 - był błąd pliku, 2 - był obraz nietypowy (bez błędów).
Skrypt nie czyta etykiet.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

from digits import DATA, ImageError, load_image, load_model, predict


def resolve(arg):
    """Zamienia argument (ścieżka, nazwa pliku lub image_id) na ścieżkę do pliku."""
    path = Path(arg)
    if path.exists():
        return path
    name = path.name if path.suffix else f"{path.name}.png"
    candidate = DATA / "images" / name
    return candidate if candidate.exists() else path


def ascii_art(path):
    pixels = (load_image(path).reshape(8, 8) * 255).astype(int)
    shades = " .:-=+*#%@"
    return "\n".join("".join(shades[v * (len(shades) - 1) // 255] * 2 for v in row) for row in pixels)


def main():
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("images", nargs="+", help="ścieżka PNG, nazwa pliku lub image_id")
    parser.add_argument("--show", action="store_true", help="pokaż obraz jako ASCII")
    args = parser.parse_args()

    try:
        bundle, meta = load_model()
    except FileNotFoundError as e:
        sys.exit(str(e))
    print(f"model: SVM RBF uczony na {' + '.join(meta['trained_on'])}, "
          f"próg nietypowości {meta['ood_threshold']:.2f}", file=sys.stderr)

    results = []  # (image_id, ścieżka, wektor lub None, błąd)
    for arg in args.images:
        path = resolve(arg)
        try:
            results.append((path.stem, path, load_image(path), None))
        except ImageError as e:
            results.append((path.stem, path, None, str(e)))

    valid = [r for r in results if r[2] is not None]
    if valid:
        digits, dists, odd = predict(bundle, np.stack([r[2] for r in valid]))
        out = {id(r): (d, dist, o) for r, d, dist, o in zip(valid, digits, dists, odd)}

    print("image_id\tcyfra\todległość\tuwagi")
    any_error = any_odd = False
    for r in results:
        image_id, path, _, error = r
        if error:
            any_error = True
            print(f"{image_id}\t-\t-\tBŁĄD: {error}")
            continue
        digit, dist, o = out[id(r)]
        any_odd |= bool(o)
        note = "NIETYPOWY: obraz niepodobny do danych uczących, wynik niewiarygodny" if o else ""
        print(f"{image_id}\t{digit}\t{dist:.2f}\t{note}")
        if args.show:
            print(ascii_art(path) + "\n")
    return 1 if any_error else 2 if any_odd else 0


if __name__ == "__main__":
    sys.exit(main())
