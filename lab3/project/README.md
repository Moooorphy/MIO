# Prototyp rozpoznawania spamu (Laboratorium 3)

Lokalny prototyp, który na podstawie tekstu wiadomości (temat i treść) zwraca `spam` albo `ham`. Reprezentacja to zliczenia słów ze słownikiem dopasowanym na `train.csv`, a model to wielomianowy naiwny Bayes z ustawieniami domyślnymi. Plan rozwiązania jest w `plan.md`, a podział pracy i decyzje podjęte przed implementacją – w `plan_implementacji.md`.

## Dane

- `data/train.csv` — 180 wiadomości do uczenia (120 ham, 60 spam).
- `data/validation.csv` — 60 osobnych wiadomości do jednorazowej oceny (40 ham, 20 spam).
- `data/README.md` — opis kolumn, przygotowania danych i ograniczeń zbioru.
- `data/manifest.json` — pochodzenie wiadomości i sumy kontrolne plików.

Pliki w `data/` i podział danych pozostają bez zmian. To mały, historyczny podzbiór korpusu Apache SpamAssassin (2002), więc wynik nie przenosi się na współczesną pocztę.

## Wynik

Ocena na walidacji (`results/evaluation.md`):

| Wariant | Recall spamu | Fałszywe alarmy |
|---|---|---|
| cała walidacja (60 wiad.) | 19/20 (95,0%) | 1/40 (2,5%) |
| bez 6 niemal kopii spamu z train (54 wiad.) | 13/14 (92,9%) | 1/40 (2,5%) |
| „zawsze ham” (dla porównania) | 0% | 0% |

Odstępstwa od planu, ograniczenia i analiza obu pomyłek są w `results/evaluation.md` (§7–8). Walidacja została już wykorzystana, więc kolejne zmiany modelu trzeba sprawdzać na nowym zbiorze testowym.

## Uruchomienie

Wymagania: Python 3.13 (Windows, PowerShell). Polecenia uruchamiać w folderze `project/`.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

.\.venv\Scripts\python.exe src\check_data.py   # kroki 1–2 -> results/data_check.md
.\.venv\Scripts\python.exe src\train.py        # kroki 3–5 -> models/model.joblib, results/train_report.md
.\.venv\Scripts\python.exe src\predict.py      # krok 6    -> results/predictions.csv (bez etykiet)
.\.venv\Scripts\python.exe src\evaluate.py     # kroki 7–8 -> results/evaluation.md, results/errors.csv
```

Kolejność ma znaczenie: każdy skrypt korzysta z wyniku poprzedniego. Foldery `models/` i `results/` są tworzone, jeśli ich brakuje. `data/` i `plan.md` nie są modyfikowane.

| Plik | Zawartość |
|---|---|
| `results/data_check.md` | kontrola danych z manifestem i reguł przetwarzania na train |
| `results/train_report.md` | słownik, najsilniejsze słowa obu klas, eksperyment z proporcją klas (na train) |
| `results/predictions.csv` | przewidywania dla walidacji (`message_id`, `prediction`) |
| `results/evaluation.md` | macierze pomyłek, miary, analiza pomyłek, odstępstwa i ograniczenia |
| `results/errors.csv` | lista błędnie ocenionych wiadomości |
| `models/model.joblib` | zapisany pipeline: przetwarzanie + zliczenia słów + naiwny Bayes |
| `src/preprocess.py` | przetwarzanie tekstu i tokenizacja (wspólne dla uczenia i klasyfikacji) |
| `src/pl_format.py` | polski zapis liczb w raportach |
| `near_duplicates.csv` | 6 spamów walidacyjnych prawie identycznych z treningowymi |
| `plan_implementacji.md` | podział na zlecenia i decyzje podjęte przed implementacją |
