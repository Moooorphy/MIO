# Dane do Laboratorium 2

Paczka służy do rozpoznania problemu klasyfikacji spamu i przygotowania planu rozwiązania. Zawiera dane oraz opis ich pochodzenia. Nie zawiera kodu, gotowych cech, modelu ani testów.

## Zawartość

- `data/train.csv` — wiadomości przeznaczone do uczenia.
- `data/validation.csv` — osobne wiadomości przeznaczone do oceny.
- `data/README.md` — opis kolumn, przygotowania danych i ograniczeń zbioru.
- `data/manifest.json` — informacje o pochodzeniu wiadomości i sumy kontrolne plików.

## Początek pracy

Otwórz folder `project/` w aplikacji agenta. Zapoznaj się z [opisem danych](data/README.md) i zleć agentowi odczyt plików CSV. Ustal, co zawierają i jakie obserwacje mają znaczenie dla planu.

Do odczytu danych nie trzeba instalować bibliotek ML. Wybór sposobu reprezentacji tekstu, modelu i miar oceny należy do zadania. Nie trzeba teraz implementować całego rozwiązania ani trenować końcowego modelu.

Zachowaj dostarczone pliki i podział danych. Jeśli wykonujesz małą próbę pomocną w podjęciu decyzji, zapisuj jej pliki osobno.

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

Kolejność ma znaczenie: każdy skrypt korzysta z wyniku poprzedniego. `data/` i `plan.md` nie są modyfikowane.

| Plik | Zawartość |
|---|---|
| `src/preprocess.py` | przetwarzanie tekstu i tokenizacja (wspólne dla uczenia i klasyfikacji) |
| `src/pl_format.py` | polski zapis liczb w raportach |
| `near_duplicates.csv` | 6 spamów walidacyjnych prawie identycznych z treningowymi |
| `plan_implementacji.md` | podział na zlecenia i decyzje podjęte przed implementacją |
