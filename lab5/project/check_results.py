"""Sprawdza od nowa wyniki projektu i zapisuje raporty w results/.

1. predict.py na modelu końcowym: uruchamia predict.py z modelem z models/ na wszystkich obrazach
   z data/test.csv, zapisuje results/predict_test.tsv i results/predict_test_stderr.txt, porównuje
   wynik z etykietami i z results/predykcje_test.csv (evaluate.py).
   Raport: results/predict_test_sprawdzenie.md
2. Odtwarzalność: kopiuje data/, skrypty *.py i requirements.txt do katalogu tymczasowego, tworzy
   nowy venv, wykonuje kroki z README.md (verify_data, compare_models, train, evaluate, train końcowy,
   evaluate test, predict test) i porównuje wyniki z plikami w repozytorium.
   Raport: results/odtworzenie_sprawdzenie.md

Użycie:
    python check_results.py                  # oba sprawdzenia (krok 2 trwa kilka minut, potrzebny internet)
    python check_results.py --only-predict   # tylko sprawdzenie 1
    python check_results.py --skip-source    # verify_data bez pobierania archiwum UCI
    python check_results.py --keep           # nie usuwaj katalogu z kopią projektu

Skrypt nie zmienia data/, models/ ani skryptów. Kod wyjścia 0 oznacza, że wszystkie sprawdzenia przeszły.
"""
import argparse
import json
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
SCRIPTS = ["digits.py", "verify_data.py", "compare_models.py", "train.py", "evaluate.py", "predict.py", "check_results.py"]
BYTE_IDENTICAL = ["ocena_validation.md", "predykcje_validation.csv", "ocena_test.md", "predykcje_test.csv",
                  "predict_test.tsv", "predict_test_stderr.txt"]
TIME_COLUMNS = ["czas_uczenia_s", "czas_predykcji_ms"]


def venv_python(root):
    return root / ".venv" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")


def run(cmd, cwd):
    """Uruchamia polecenie i zwraca (kod wyjścia, stdout jako bajty, stderr jako tekst)."""
    p = subprocess.run([str(c) for c in cmd], cwd=cwd, capture_output=True)
    return p.returncode, p.stdout, p.stderr.decode("utf-8", errors="replace")


def run_predict(python, root):
    """predict.py na wszystkich obrazach testowych; zapisuje TSV i stderr w root/results."""
    ids = pd.read_csv(root / "data" / "test.csv").image_id.tolist()
    code, out, err = run([python, "predict.py", *ids], root)
    (root / "results").mkdir(exist_ok=True)
    (root / "results" / "predict_test.tsv").write_bytes(out)
    (root / "results" / "predict_test_stderr.txt").write_text(err, encoding="utf-8", newline="")
    return code, out.decode("utf-8"), err


# ---------- 1. predict.py na modelu końcowym ----------

def check_predict():
    meta = json.loads((ROOT / "models" / "svm_rbf.json").read_text(encoding="utf-8"))
    if meta["trained_on"] != ["train", "validation"]:
        return False, [f"- PROBLEM: model w models/ uczony na {' + '.join(meta['trained_on'])}, "
                       "a nie na train + validation; najpierw uruchom train.py --splits train validation"]
    code, _, err = run_predict(sys.executable, ROOT)

    pred = pd.read_csv(RESULTS / "predict_test.tsv", sep="\t", keep_default_na=False)
    pred = pred.rename(columns={"odległość": "odleglosc"})
    test = pd.read_csv(DATA / "test.csv")
    m = test.merge(pred, on="image_id", how="outer", indicator=True)
    complete = len(pred) == len(test) and (m._merge == "both").all() and not pred.image_id.duplicated().any()
    errors_or_odd = int((pred.uwagi != "").sum())
    checks = {"kod wyjścia 0": code == 0, "komplet obrazów": complete, "brak uwag": errors_or_odd == 0}

    lines = [
        "# Sprawdzenie predict.py na modelu końcowym (zbiór test)",
        "",
        f"Wygenerowano: {datetime.now():%Y-%m-%d %H:%M} skryptem `check_results.py`.",
        "",
        "Polecenie: `predict.py <wszystkie image_id z data/test.csv>`, wynik w `results/predict_test.tsv`,",
        "komunikaty w `results/predict_test_stderr.txt`.",
        "",
        f"- {err.strip()}",
        f"- Kod wyjścia: {code} (0 = brak błędów plików i obrazów nietypowych)",
        f"- Obrazów w wyniku: {len(pred)} z {len(test)}; każdy obraz z data/test.csv dokładnie raz: {'tak' if complete else 'NIE'}",
        f"- Wiersze z uwagami (BŁĄD / NIETYPOWY): {errors_or_odd}",
    ]
    if complete and errors_or_odd == 0:
        m["cyfra"] = m["cyfra"].astype(int)
        ok = m.cyfra == m.label
        lines.append(f"- Trafność względem etykiet z data/test.csv: {ok.mean():.3f} ({int(ok.sum())}/{len(m)})")
        ev_path = RESULTS / "predykcje_test.csv"
        if ev_path.exists():
            ev = m.merge(pd.read_csv(ev_path)[["image_id", "prediction", "nn_distance"]], on="image_id")
            same = len(ev) == len(m) and (ev.cyfra == ev.prediction).all()
            diff = (ev.odleglosc.astype(float) - ev.nn_distance).abs()
            same_dist = len(ev) == len(m) and bool((diff <= 0.005 + 1e-9).all())
            checks["cyfry zgodne z evaluate.py"] = same
            checks["odległości zgodne z evaluate.py"] = same_dist
            lines += [
                f"- Cyfry zgodne z evaluate.py (results/predykcje_test.csv): {'tak, dla wszystkich ' + str(len(m)) if same else 'NIE'}",
                f"- Odległości zgodne z evaluate.py: {'tak' if same_dist else 'NIE'} (największa różnica {diff.max():.4f}; "
                "predict.py wypisuje 2 miejsca po przecinku, evaluate.py zapisuje 4)",
            ]
        else:
            checks["istnieje results/predykcje_test.csv"] = False
            lines.append("- PROBLEM: brak results/predykcje_test.csv - uruchom evaluate.py --split test")
        lines += ["", "## Błędne odpowiedzi", "", "| image_id | prawda | predict.py | odległość |", "|---|---|---|---|"]
        lines += [f"| {r.image_id} | {r.label} | {r.cyfra} | {r.odleglosc} |" for r in m[~ok].itertuples()] or ["| brak | | | |"]
    passed = all(checks.values())
    lines += ["", f"Wynik: {'wszystkie sprawdzenia przeszły' if passed else 'NIEZGODNOŚCI: ' + ', '.join(k for k, v in checks.items() if not v)}"]
    return passed, lines


# ---------- 2. odtwarzalność w świeżym venv ----------

def key_lines(text, patterns):
    return "; ".join(re.sub(r"\s+", " ", line.strip()) for line in text.splitlines()
                     if any(re.match(p, line.strip()) for p in patterns))


def reproduce(work, skip_source):
    for name in ["requirements.txt", *[s for s in SCRIPTS if s != "check_results.py"]]:
        shutil.copy2(ROOT / name, work / name)
    shutil.copytree(DATA, work / "data")

    steps = []  # (numer, opis, kod wyjścia, kluczowy wynik)

    code, _, err = run([sys.executable, "-m", "venv", ".venv"], work)
    steps.append(("1", "`python -m venv .venv`", code, "nowe środowisko" if code == 0 else err.strip()[-300:]))
    if code:
        return steps, None
    py = venv_python(work)
    code, _, err = run([py, "-m", "pip", "install", "-q", "-r", "requirements.txt"], work)
    steps.append(("2", "`pip install -r requirements.txt`", code, "instalacja bez błędów" if code == 0 else err.strip()[-300:]))
    if code:
        return steps, None
    _, freeze, _ = run([py, "-m", "pip", "freeze"], work)

    plan = [
        ("3", "verify_data.py" + (" --skip-source" if skip_source else ""),
         [py, "verify_data.py", *(["--skip-source"] if skip_source else [])], [r"WYNIK:"]),
        ("4", "compare_models.py", [py, "compare_models.py"], [r"SVM z jądrem RBF\s+CV="]),
        ("5", "train.py", [py, "train.py"], [r"uczenie na:", r"próg nietypowości"]),
        ("6", "evaluate.py", [py, "evaluate.py"], [r"Dokładność:"]),
        ("7", "train.py --splits train validation", [py, "train.py", "--splits", "train", "validation"],
         [r"uczenie na:", r"próg nietypowości"]),
        ("8", "evaluate.py --split test", [py, "evaluate.py", "--split", "test"], [r"Dokładność:"]),
    ]
    for num, label, cmd, patterns in plan:
        code, out, err = run(cmd, work)
        text = out.decode("utf-8", errors="replace")
        steps.append((num, f"`{label}`", code, key_lines(text, patterns) if code == 0 else (err or text).strip()[-300:]))
        if code:
            return steps, freeze.decode()
    code, out, _ = run_predict(py, work)
    notes = sum(1 for line in out.splitlines()[1:] if line.split("\t")[-1].strip())
    steps.append(("9", "`predict.py` na obrazach z data/test.csv", code,
                  f"{len(out.splitlines()) - 1} obrazów, wiersze z uwagami: {notes}"))
    return steps, freeze.decode()


def compare_with_repo(work):
    rows = []  # (plik, zgodny, opis)
    for name in BYTE_IDENTICAL:
        a, b = RESULTS / name, work / "results" / name
        if not a.exists() or not b.exists():
            rows.append((f"results/{name}", False, "brak pliku w repozytorium" if not a.exists() else "nie powstał"))
        else:
            same = a.read_bytes() == b.read_bytes()
            rows.append((f"results/{name}", same, "identyczny bajt w bajt" if same else "RÓŻNY"))

    a, b = RESULTS / "wyniki_walidacja.csv", work / "results" / "wyniki_walidacja.csv"
    if a.exists() and b.exists():
        da, db = (pd.read_csv(p).drop(columns=TIME_COLUMNS, errors="ignore") for p in (a, b))
        same = da.equals(db)
        rows.append(("results/wyniki_walidacja.csv", same,
                     f"{'identyczny' if same else 'RÓŻNY'} poza kolumnami {', '.join(TIME_COLUMNS)} (pomiar czasu)"))
    else:
        rows.append(("results/wyniki_walidacja.csv", False, "brak pliku"))

    a, b = ROOT / "models" / "svm_rbf.json", work / "models" / "svm_rbf.json"
    ja, jb = (json.loads(p.read_text(encoding="utf-8")) for p in (a, b))
    for j in (ja, jb):
        j.pop("created_utc", None)
    rows.append(("models/svm_rbf.json", ja == jb, f"{'identyczny' if ja == jb else 'RÓŻNY'} poza polem created_utc (data)"))

    ma, mb = joblib.load(ROOT / "models" / "svm_rbf.joblib"), joblib.load(work / "models" / "svm_rbf.joblib")
    same = (np.array_equal(ma["model"].support_vectors_, mb["model"].support_vectors_)
            and np.array_equal(ma["model"].dual_coef_, mb["model"].dual_coef_)
            and np.array_equal(ma["model"].intercept_, mb["model"].intercept_)
            and np.array_equal(ma["X_train"], mb["X_train"]) and ma["ood_threshold"] == mb["ood_threshold"])
    rows.append(("models/svm_rbf.joblib", same,
                 f"{'te same' if same else 'RÓŻNE'} wektory nośne, współczynniki, przesunięcia, obrazy uczące i próg"))
    return rows


def check_reproduction(skip_source, keep):
    tmp = Path(tempfile.mkdtemp(prefix="lab5_odtworzenie_"))
    work = tmp / "project"
    work.mkdir()
    try:
        steps, freeze = reproduce(work, skip_source)
        all_steps_ok = len(steps) == 9 and all(code == 0 for _, _, code, _ in steps)
        rows = compare_with_repo(work) if all_steps_ok else []
    finally:
        if not keep:
            shutil.rmtree(tmp, ignore_errors=True)

    passed = all_steps_ok and all(ok for _, ok, _ in rows)
    lines = [
        "# Sprawdzenie odtwarzalności projektu (świeży venv)",
        "",
        f"Wygenerowano: {datetime.now():%Y-%m-%d %H:%M} skryptem `check_results.py`.",
        "",
        "Na kopii projektu w katalogu tymczasowym (skopiowano `data/`, skrypty `*.py` i `requirements.txt`, bez",
        "`.venv/`, `models/`, `results/`) utworzono nowy venv i wykonano kroki 1-9 z `README.md`.",
        f"Python {platform.python_version()}, {platform.system()} {platform.release()}."
        + (" Krok 3 bez porównania ze źródłem UCI (`--skip-source`)." if skip_source else ""),
        "",
        "## Kroki i kody wyjścia",
        "",
        "| Krok | Polecenie | Kod wyjścia | Wynik |",
        "|---|---|---|---|",
    ] + [f"| {n} | {label} | {code} | {info.replace('|', '/')} |" for n, label, code, info in steps]
    if not all_steps_ok:
        lines += ["", "Odtwarzanie przerwane - kolejne kroki i porównanie z repozytorium nie zostały wykonane."]
    else:
        lines += ["", "## Porównanie z plikami w repozytorium", "", "| Plik | Zgodny | Opis |", "|---|---|---|"]
        lines += [f"| `{f}` | {'tak' if ok else 'NIE'} | {d} |" for f, ok, d in rows]
        lines += ["", "Pliki PNG (macierze pomyłek) nie są porównywane bajtowo; wynikają z porównanych predykcji."]
    if freeze:
        lines += ["", "## Zainstalowane pakiety w nowym venv", "", "```", freeze.strip(), "```"]
    lines += ["", f"Wynik: {'stan projektu odtworzony' if passed else 'NIEZGODNOŚCI - patrz tabele powyżej'}"]
    if keep:
        lines.append(f"\nKopia projektu zachowana w: {work}")
    return passed, lines


def main():
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only-predict", action="store_true", help="tylko sprawdzenie predict.py")
    parser.add_argument("--skip-source", action="store_true", help="verify_data.py bez pobierania archiwum UCI")
    parser.add_argument("--keep", action="store_true", help="nie usuwaj kopii projektu po sprawdzeniu")
    args = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)

    print("1/2 predict.py na modelu końcowym...")
    ok_predict, lines = check_predict()
    (RESULTS / "predict_test_sprawdzenie.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[6:]) + "\n")

    ok_repro = True
    if not args.only_predict:
        print("2/2 odtworzenie w świeżym venv (kilka minut)...")
        ok_repro, lines = check_reproduction(args.skip_source, args.keep)
        (RESULTS / "odtworzenie_sprawdzenie.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("\n".join(line for line in lines if line.startswith(("|", "Wynik", "Kopia", "Odtwarzanie"))) + "\n")

    written = ["results/predict_test_sprawdzenie.md"] + ([] if args.only_predict else ["results/odtworzenie_sprawdzenie.md"])
    print("zapisano " + ", ".join(written))
    return 0 if ok_predict and ok_repro else 1


if __name__ == "__main__":
    sys.exit(main())
