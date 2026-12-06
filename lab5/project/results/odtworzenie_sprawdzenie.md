# Sprawdzenie odtwarzalności projektu (świeży venv)

Wygenerowano: 2026-12-06 22:07 skryptem `check_results.py`.

Na kopii projektu w katalogu tymczasowym (skopiowano `data/`, skrypty `*.py` i `requirements.txt`, bez
`.venv/`, `models/`, `results/`) utworzono nowy venv i wykonano kroki 1-9 z `README.md`.
Python 3.13.1, Windows 11.

## Kroki i kody wyjścia

| Krok | Polecenie | Kod wyjścia | Wynik |
|---|---|---|---|
| 1 | `python -m venv .venv` | 0 | nowe środowisko |
| 2 | `pip install -r requirements.txt` | 0 | instalacja bez błędów |
| 3 | `verify_data.py` | 0 | WYNIK: dane zgodne z opisem |
| 4 | `compare_models.py` | 0 | SVM z jądrem RBF CV=0.968±0.013 walidacja=0.980 (C=10, gamma=0.3) |
| 5 | `train.py` | 0 | uczenie na: train (600 obrazów, [60, 60, 60, 60, 60, 60, 60, 60, 60, 60] na klasę); próg nietypowości (odległość do najbliższego obrazu uczącego): 2.620 |
| 6 | `evaluate.py` | 0 | Dokładność: 0.980 (196/200), 95% przedział bootstrap: 0.960-0.995 |
| 7 | `train.py --splits train validation` | 0 | uczenie na: train + validation (800 obrazów, [80, 80, 80, 80, 80, 80, 80, 80, 80, 80] na klasę); próg nietypowości (odległość do najbliższego obrazu uczącego): 2.966 |
| 8 | `evaluate.py --split test` | 0 | Dokładność: 0.990 (198/200), 95% przedział bootstrap: 0.975-1.000 |
| 9 | `predict.py` na obrazach z data/test.csv | 0 | 200 obrazów, wiersze z uwagami: 0 |

## Porównanie z plikami w repozytorium

| Plik | Zgodny | Opis |
|---|---|---|
| `results/ocena_validation.md` | tak | identyczny bajt w bajt |
| `results/predykcje_validation.csv` | tak | identyczny bajt w bajt |
| `results/ocena_test.md` | tak | identyczny bajt w bajt |
| `results/predykcje_test.csv` | tak | identyczny bajt w bajt |
| `results/predict_test.tsv` | tak | identyczny bajt w bajt |
| `results/predict_test_stderr.txt` | tak | identyczny bajt w bajt |
| `results/wyniki_walidacja.csv` | tak | identyczny poza kolumnami czas_uczenia_s, czas_predykcji_ms (pomiar czasu) |
| `models/svm_rbf.json` | tak | identyczny poza polem created_utc (data) |
| `models/svm_rbf.joblib` | tak | te same wektory nośne, współczynniki, przesunięcia, obrazy uczące i próg |

Pliki PNG (macierze pomyłek) nie są porównywane bajtowo; wynikają z porównanych predykcji.

## Zainstalowane pakiety w nowym venv

```
cloudpickle==3.1.3
contourpy==1.4.0
cycler==0.12.1
fonttools==4.69.1
joblib==1.6.0
kiwisolver==1.5.1
matplotlib==3.11.2
narwhals==2.30.0
numpy==2.5.5
packaging==26.4
pandas==3.1.2
pillow==13.0.0
pyparsing==3.3.3
python-dateutil==4.0.0
scikit-learn==1.9.1
scipy==1.18.1
threadpoolctl==3.8.0
tzdata==2026.6
```

Wynik: stan projektu odtworzony
