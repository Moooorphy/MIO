"""Sprawdza zgodność katalogu data/ z opisem w data/README.md i data/manifest.json.

Użycie:
    python verify_data.py                     # pobiera archiwum UCI do katalogu tymczasowego
    python verify_data.py --source DIR        # DIR zawiera optdigits.tra i optdigits.tes
    python verify_data.py --skip-source       # bez porównania z danymi źródłowymi

Skrypt niczego nie zapisuje w data/. Kod wyjścia 0 oznacza brak problemów.
"""
import argparse
import hashlib
import json
import sys
import tempfile
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

SPLITS = ["train", "validation", "test"]
SOURCE_FOR_SPLIT = {"train": "optdigits.tra", "validation": "optdigits.tra", "test": "optdigits.tes"}
ALLOWED_EXTRA_FILES = {"README.md", "manifest.json", "train.csv", "validation.csv", "test.csv"}

issues = []


def problem(msg):
    issues.append(msg)
    print("PROBLEM:", msg)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_csvs(data, man):
    splits = {}
    for name in SPLITS:
        path = data / f"{name}.csv"
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        expected = man["splits"][name]
        if list(df.columns) != ["image_id", "image_path", "label"]:
            problem(f"{name}: kolumny {list(df.columns)}")
        if (df == "").any().any():
            problem(f"{name}: puste wartości")
        if not df.label.str.fullmatch(r"[0-9]").all():
            problem(f"{name}: etykiety spoza 0-9")
            continue
        df["label"] = df.label.astype(int)
        if df.image_id.duplicated().any():
            problem(f"{name}: powtórzone image_id")
        if df.image_path.duplicated().any():
            problem(f"{name}: powtórzone image_path")
        wrong_path = (df.image_path != "images/" + df.image_id + ".png").sum()
        if wrong_path:
            problem(f"{name}: image_path różne od images/<image_id>.png w {wrong_path} wierszach")

        counts = Counter(df.label)
        print(f"[{name}] wiersze={len(df)}, na klasę={dict(sorted(counts.items()))}")
        if len(df) != expected["rows"]:
            problem(f"{name}: {len(df)} wierszy, oczekiwano {expected['rows']}")
        if len(counts) != 10 or set(counts.values()) != {expected["per_class"]}:
            problem(f"{name}: liczności klas różne od {expected['per_class']}")
        if sha256(path) != expected["sha256"]:
            problem(f"{name}: sha256 pliku CSV różni się od manifestu")
        df["split"] = name
        splits[name] = df

    for i, a in enumerate(SPLITS):
        for b in SPLITS[i + 1:]:
            if a in splits and b in splits:
                common = set(splits[a].image_id) & set(splits[b].image_id)
                if common:
                    problem(f"wspólne image_id w {a} i {b}: {len(common)}")
    return pd.concat(splits.values(), ignore_index=True)


def check_files(data, allcsv):
    on_disk = {p.name for p in (data / "images").iterdir()}
    referenced = {Path(p).name for p in allcsv.image_path}
    print(f"PNG na dysku: {len(on_disk)}, w CSV: {len(referenced)}")
    if on_disk - referenced:
        problem(f"pliki w images/ nieużyte w CSV: {sorted(on_disk - referenced)[:5]}")
    if referenced - on_disk:
        problem(f"brakujące pliki PNG: {sorted(referenced - on_disk)[:5]}")
    extra = [p.name for p in data.iterdir() if p.is_file() and p.name not in ALLOWED_EXTRA_FILES]
    extra += [p.name for p in (data / "images").iterdir() if p.suffix != ".png"]
    if extra:
        problem(f"nieoczekiwane pliki w data/: {extra}")


def check_manifest(man, allcsv):
    mi = pd.DataFrame(man["images"])
    print(f"wpisy obrazów w manifeście: {len(mi)}")
    if mi.image_id.duplicated().any():
        problem("manifest: powtórzone image_id")
    if mi.duplicated(["source_file", "source_row"]).any():
        problem("manifest: ten sam rekord źródłowy użyty więcej niż raz")
    merged = allcsv.merge(mi, on="image_id", how="outer", suffixes=("_csv", "_man"), indicator=True)
    if (merged._merge != "both").any():
        problem(f"manifest i CSV mają różne zestawy obrazów: {dict(Counter(merged._merge))}")
        merged = merged[merged._merge == "both"]
    if (merged.label_csv != merged.label_man).any():
        problem(f"etykiety w CSV i manifeście różnią się w {(merged.label_csv != merged.label_man).sum()} wierszach")
    if (merged.split_csv != merged.split_man).any():
        problem(f"przypisanie do zbioru różni się w {(merged.split_csv != merged.split_man).sum()} wierszach")
    wrong_src = (merged.source_file != merged.split_csv.map(SOURCE_FOR_SPLIT)).sum()
    if wrong_src:
        problem(f"{wrong_src} obrazów pochodzi z niewłaściwego pliku źródłowego")
    return merged


def check_images(data, merged):
    modes, sizes = Counter(), Counter()
    images, wrong_hash = {}, 0
    for row in merged.itertuples():
        path = data / row.image_path
        if sha256(path) != row.sha256:
            wrong_hash += 1
        with Image.open(path) as im:
            modes[im.mode] += 1
            sizes[im.size] += 1
            images[row.image_id] = np.asarray(im)
    print(f"tryby PNG: {dict(modes)}, rozmiary: {dict(sizes)}")
    if wrong_hash:
        problem(f"{wrong_hash} plików PNG ma sha256 różne od manifestu")
    if set(modes) != {"L"}:
        problem(f"obrazy nie w trybie L (8-bit szarość): {dict(modes)}")
    if set(sizes) != {(8, 8)}:
        problem(f"obrazy o rozmiarze innym niż 8x8: {dict(sizes)}")

    pixels = np.stack([a for a in images.values() if a.shape == (8, 8)])
    allowed = {round(v * 255 / 16) for v in range(17)}
    values = set(np.unique(pixels).tolist())
    if not values <= allowed:
        problem(f"wartości pikseli spoza round(v*255/16): {sorted(values - allowed)}")
    corners = pixels[:, [0, 0, -1, -1], [0, -1, 0, -1]].mean()
    center = pixels[:, 3:5, 3:5].mean()
    print(f"średnia jasność: narożniki {corners:.1f}, środek {center:.1f}")
    if corners >= center:
        problem("tło nie jest ciemniejsze od znaku")

    groups = {}
    for row in merged.itertuples():
        groups.setdefault(images[row.image_id].tobytes(), []).append((row.split_csv, row.label_csv))
    dups = [g for g in groups.values() if len(g) > 1]
    cross = sum(len({s for s, _ in g}) > 1 for g in dups)
    print(f"grupy identycznych obrazów: {len(dups)}, w tym między zbiorami: {cross}")
    if cross:
        problem(f"{cross} identycznych obrazów występuje w różnych zbiorach")
    return images


def fetch_source(man, workdir):
    archive = workdir / "source.zip"
    print(f"pobieranie {man['source_url']}")
    urllib.request.urlretrieve(man["source_url"], archive)
    if sha256(archive) != man["source_archive_sha256"]:
        problem("sha256 pobranego archiwum różni się od manifestu")
    with zipfile.ZipFile(archive) as zf:
        for name in man["source_files_sha256"]:
            zf.extract(name, workdir)
    return workdir


def check_source(man, merged, images, source_dir):
    source = {}
    for name, expected in man["source_files_sha256"].items():
        path = source_dir / name
        if sha256(path) != expected:
            problem(f"sha256 pliku {name} różni się od manifestu")
        source[name] = np.loadtxt(path, delimiter=",", dtype=int)
    wrong_pixels = wrong_labels = 0
    for row in merged.itertuples():
        records = source[row.source_file]
        idx = row.source_row - 1  # source_row liczony od 1
        if not 0 <= idx < len(records):
            wrong_pixels += 1
            wrong_labels += 1
            continue
        record = records[idx]
        expected = np.round(record[:64] * 255 / 16).astype(int).reshape(8, 8)
        wrong_pixels += not np.array_equal(images[row.image_id].astype(int), expected)
        wrong_labels += record[64] != row.label_csv
    print(f"porównanie ze źródłem: złe piksele={wrong_pixels}, złe etykiety={wrong_labels}")
    if wrong_pixels:
        problem(f"{wrong_pixels} obrazów nie odpowiada rekordom źródłowym")
    if wrong_labels:
        problem(f"{wrong_labels} etykiet nie odpowiada rekordom źródłowym")


def main():
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parent / "data")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--source", type=Path, help="katalog z optdigits.tra i optdigits.tes")
    group.add_argument("--skip-source", action="store_true", help="pomiń porównanie z danymi UCI")
    args = parser.parse_args()

    man = json.loads((args.data / "manifest.json").read_text(encoding="utf-8"))
    allcsv = check_csvs(args.data, man)
    check_files(args.data, allcsv)
    merged = check_manifest(man, allcsv)
    images = check_images(args.data, merged)

    if args.source:
        check_source(man, merged, images, args.source)
    elif not args.skip_source:
        with tempfile.TemporaryDirectory() as tmp:
            check_source(man, merged, images, fetch_source(man, Path(tmp)))

    print()
    if issues:
        print(f"WYNIK: {len(issues)} problem(ów)")
        for msg in issues:
            print(" -", msg)
        return 1
    print("WYNIK: dane zgodne z opisem")
    return 0


if __name__ == "__main__":
    sys.exit(main())
