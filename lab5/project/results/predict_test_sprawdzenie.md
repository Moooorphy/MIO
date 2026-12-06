# Sprawdzenie predict.py na modelu końcowym (zbiór test)

Wygenerowano: 2026-12-06 22:06 skryptem `check_results.py`.

Polecenie: `predict.py <wszystkie image_id z data/test.csv>`, wynik w `results/predict_test.tsv`,
komunikaty w `results/predict_test_stderr.txt`.

- model: SVM RBF uczony na train + validation, próg nietypowości 2.97
- Kod wyjścia: 0 (0 = brak błędów plików i obrazów nietypowych)
- Obrazów w wyniku: 200 z 200; każdy obraz z data/test.csv dokładnie raz: tak
- Wiersze z uwagami (BŁĄD / NIETYPOWY): 0
- Trafność względem etykiet z data/test.csv: 0.990 (198/200)
- Cyfry zgodne z evaluate.py (results/predykcje_test.csv): tak, dla wszystkich 200
- Odległości zgodne z evaluate.py: tak (największa różnica 0.0050; predict.py wypisuje 2 miejsca po przecinku, evaluate.py zapisuje 4)

## Błędne odpowiedzi

| image_id | prawda | predict.py | odległość |
|---|---|---|---|
| digit-09e2a05d6bd2 | 7 | 9 | 1.78 |
| digit-4c5c0534e4b8 | 3 | 9 | 1.94 |

Wynik: wszystkie sprawdzenia przeszły
