"""Krok 6 planu: klasyfikacja walidacji zapisanym modelem, bez ponownego dopasowania.

Z pliku walidacyjnego wczytywane są wyłącznie kolumny message_id i text (bez etykiet).
Wynik: results/predictions.csv (message_id, prediction) w kolejności pliku wejściowego.
Na ekran: krótkie podsumowanie (bez etykiet) – rozkład przewidywań, słowa spoza słownika, pewność decyzji.
"""
import csv
import sys
from pathlib import Path

import joblib
import numpy as np

from pl_format import pl

ROOT = Path(__file__).resolve().parent.parent
INPUT = ROOT / "data" / "validation.csv"
MODEL = ROOT / "models" / "model.joblib"
OUT = ROOT / "results" / "predictions.csv"
USED_COLUMNS = ("message_id", "text")


def load_input() -> tuple[list[str], list[str]]:
    """Zwraca (message_id, text); pozostałe kolumny są pomijane przy odczycie."""
    with open(INPUT, encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        idx = [header.index(c) for c in USED_COLUMNS]
        rows = [[r[i] for i in idx] for r in reader]
    return [r[0] for r in rows], [r[1] for r in rows]


def main() -> int:
    ids, texts = load_input()
    model = joblib.load(MODEL)  # tylko odczyt – bez fit
    pred = model.predict(texts)

    OUT.parent.mkdir(exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["message_id", "prediction"])
        w.writerows(zip(ids, pred))

    # ---- kontrola formatu (warunki zakończenia Z3) ----
    with open(OUT, encoding="utf-8", newline="") as f:
        out = list(csv.DictReader(f))
    checks = {
        "liczba wierszy = 60": len(out) == 60,
        "message_id bez powtórzeń": len({r["message_id"] for r in out}) == len(out),
        "message_id identyczne z wejściem": [r["message_id"] for r in out] == ids,
        "wartości tylko spam/ham": {r["prediction"] for r in out} <= {"spam", "ham"},
    }

    # ---- podsumowanie bez etykiet ----
    vec, nb = model.named_steps["vec"], model.named_steps["nb"]
    analyzer = vec.build_analyzer()
    vocab = vec.vocabulary_
    toks = [analyzer(t) for t in texts]
    n_tok = sum(len(t) for t in toks)
    n_oov = sum(1 for t in toks for w in t if w not in vocab)
    known = [sum(1 for w in t if w in vocab) for t in toks]
    jll = nb.predict_joint_log_proba(vec.transform(texts))
    ci = {c: i for i, c in enumerate(nb.classes_)}
    margin = np.abs(jll[:, ci["spam"]] - jll[:, ci["ham"]])

    print(f"Zapisano {OUT.relative_to(ROOT)}")
    for name, ok in checks.items():
        print(f"  [{'OK' if ok else 'PROBLEM'}] {name}")
    print(f"Przewidywania: spam {int((pred == 'spam').sum())}, ham {int((pred == 'ham').sum())}")
    print(f"Tokeny spoza słownika train: {n_oov}/{n_tok} ({pl(n_oov / n_tok, '.1%')}); "
          f"wiadomości bez żadnego znanego słowa: {sum(k == 0 for k in known)}; "
          f"najmniej znanych słów w wiadomości: {min(known)}")
    print(f"|margines decyzji|: min {pl(margin.min(), '.2f')}, mediana {pl(np.median(margin), '.1f')}; "
          f"poniżej log 2 = {pl(np.log(2), '.2f')} (decyzja zależna od proporcji klas): {int((margin < np.log(2)).sum())}")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
