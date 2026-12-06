# Test projektu z Lab 3 według README – przewidywania i stan faktyczny

**Przedmiot:** `lab3/project` po poprawkach B1 (tworzenie folderów wyników w `check_data.py`, `train.py`, `evaluate.py`) i B2 (nowy wstęp `README.md`). Zmiany nie są jeszcze zatwierdzone w gicie.
**Procedura:** usunięcie folderów `models/` i `results/`, a następnie polecenia z sekcji „Uruchomienie” w `README.md`, wykonane w PowerShell w folderze `project/`.
**Stan wyjściowy:** sumy SHA-256 plików przed usunięciem (zgodne ze sprawdzeniem Z5 z sesji Lab 3):

| Plik | SHA-256 (16 znaków) |
|---|---|
| `models/model.joblib` | `04B8020576A0E257` |
| `results/data_check.md` | `6838135A0AA923B9` |
| `results/train_report.md` | `CA95CD401EC4C7A6` |
| `results/predictions.csv` | `15CD42816B6C5554` |
| `results/evaluation.md` | `8784EB1E79EA7C91` |
| `results/errors.csv` | `C646D061FED5AFF1` |

Kopia plików sprzed testu jest w katalogu tymczasowym sesji i służy wyłącznie do porównania.

## 1. Przewidywania (zapisane przed uruchomieniem)

| # | Krok | Przewidywanie | Podstawa |
|---|---|---|---|
| 1 | `python -m venv .venv` | Kończy się bez błędu. Istniejące `.venv` zostaje użyte, bez reinstalacji pakietów | `.venv` istnieje (Python 3.13.1) |
| 2 | `pip install -r requirements.txt` | Nic nie instaluje, wszystkie wymagania są już spełnione | `pip freeze` w `.venv` = `requirements.txt` (przegląd, §5 wiersz 14) |
| 3 | `check_data.py` bez folderu `results/` | Kod 0, tworzy `results/`, wypisuje „problemy: 0” | poprawka B1; wcześniej `FileNotFoundError` |
| 4 | `train.py` bez folderów `models/` i `results/` | Kod 0, słownik 7 748, train 60/60 i 0/120, „odczyt zgodny: True” | poprawka B1; `train_report.md` §1–2 |
| 5 | `predict.py` | Kod 0, 4× `[OK]`, spam 20 / ham 40, słowa spoza słownika 3 090/20 004 (15,4%), min. \|margines\| 8,24 | wyjście Z3 z sesji Lab 3 |
| 6 | `evaluate.py` | Kod 0, 4× `[OK]` | `evaluation.md` §1 |
| 7 | Pięć plików w `results/` | Bajtowo identyczne z plikami sprzed testu (te same sumy SHA-256) | powtórzenie na kopii po poprawce B1: 5/5 identycznych |
| 8 | `models/model.joblib` | Merytorycznie identyczny (słownik, zliczenia, prawdopodobieństwa). Suma SHA-256 **może się różnić** | przegląd U2: różni się tylko `_stop_words_id`, czyli wartość `id()`; na kopii projektu suma była inna |
| 9 | Wynik oceny | 19/20 (95,0%), 1/40 (2,5%); bez niemal kopii 13/14 (92,9%), 1/40 | `evaluation.md` §4 |
| 10 | Stan gita po teście | Zmienione tylko 4 pliki z poprawek B1/B2 i, jeśli pkt 8 się sprawdzi, `models/model.joblib` | pkt 7–8 |

## 2. Stan faktyczny

Wykonane polecenia (PowerShell, `lab3/project`, Python 3.13.1):

```powershell
Remove-Item -Recurse -Force models, results      # -> models istnieje: False; results istnieje: False
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src\check_data.py
.\.venv\Scripts\python.exe src\train.py
.\.venv\Scripts\python.exe src\predict.py
.\.venv\Scripts\python.exe src\evaluate.py
```

| # | Krok | Stan faktyczny | Zgodność z przewidywaniem |
|---|---|---|---|
| 1 | `python -m venv .venv` | Kod 0 | ✔ |
| 2 | `pip install` | 7× „Requirement already satisfied” (cloudpickle 3.1.3, joblib 1.6.0, narwhals 2.30.0, numpy 2.5.5, scikit-learn 1.9.1, scipy 1.18.1, threadpoolctl 3.8.0), kod 0 | ✔ |
| 3 | `check_data.py` | „Zapisano results\data_check.md; problemy: 0”, kod 0; folder `results/` utworzony | ✔ (B1 poprawione) |
| 4 | `train.py` | „słownik 7748, train: spam 60/60, ham jako spam 0/120, odczyt zgodny: True”, kod 0; folder `models/` utworzony | ✔ |
| 5 | `predict.py` | 4× `[OK]`; spam 20, ham 40; spoza słownika 3090/20004 (15,4%); \|margines\| min 8,24, mediana 64,6; poniżej log 2: 0; kod 0 | ✔ |
| 6 | `evaluate.py` | 4× `[OK]` (przewidywania dla wszystkich, 6 niemal kopii, etykiety spam, sumy 60 i 54), kod 0 | ✔ |
| 7 | Pliki w `results/` | 5/5 bajtowo identycznych z plikami sprzed testu (tabela niżej) | ✔ |
| 8 | `models/model.joblib` | Suma inna (`7F1226594244F749` zamiast `04B8020576A0E257`). Porównanie obiektów: słownik 7 748, `feature_count_`, `feature_log_prob_`, `class_log_prior_` i parametry identyczne; różni się tylko `_stop_words_id` | ✔ (przewidziana możliwa różnica bajtowa) |
| 9 | Wynik oceny | 19/20 (95,0%), 1/40 (2,5%); 13/14 (92,9%), 1/40 (2,5%); różnica +2,1 pp | ✔ |
| 10 | `git status lab3` | `M README.md`, `M src/check_data.py`, `M src/evaluate.py`, `M src/train.py`, `M models/model.joblib` | ✔ |

Sumy SHA-256 (16 znaków) przed testem i po nim:

| Plik | Przed | Po | Wynik |
|---|---|---|---|
| `results/data_check.md` | `6838135A0AA923B9` | `6838135A0AA923B9` | identyczny |
| `results/train_report.md` | `CA95CD401EC4C7A6` | `CA95CD401EC4C7A6` | identyczny |
| `results/predictions.csv` | `15CD42816B6C5554` | `15CD42816B6C5554` | identyczny |
| `results/evaluation.md` | `8784EB1E79EA7C91` | `8784EB1E79EA7C91` | identyczny |
| `results/errors.csv` | `C646D061FED5AFF1` | `C646D061FED5AFF1` | identyczny |
| `models/model.joblib` | `04B8020576A0E257` | `7F1226594244F749` | różny bajtowo, merytorycznie identyczny |

## 3. Wnioski

- **Procedura z README działa od zera.** Po usunięciu `models/` i `results/` cztery skrypty kończą się kodem 0. Przed poprawką B1 `check_data.py` i `train.py` kończyły się `FileNotFoundError`. Kryterium zakończenia Z5 jest teraz spełnione dla wyników w `results/`.
- **Wyniki są odtwarzalne.** Przewidywania, miary, raporty i lista pomyłek są bajtowo takie same jak w Lab 3, więc poprawki B1 i B2 nie zmieniły działania prototypu.
- **Model nie jest bajtowo powtarzalny** (przegląd U2): scikit-learn zapisuje w nim wartość `id()`. Merytorycznie model jest identyczny, ale git widzi teraz `models/model.joblib` jako zmieniony. Do wyboru: zatwierdzić nowy plik albo przywrócić wersję z repozytorium (`git checkout -- lab3/project/models/model.joblib`). Obie wersje dają te same przewidywania.
- **Czego test nie obejmuje:** utworzenia `.venv` od zera na czystej maszynie (użyto istniejącego `.venv`; `pip` niczego nie instalował), wczytania modelu poza skryptami z `src/` (P1) ani pozostałych ustaleń przeglądu (B3, B4, P2–P5, U1, U3), które nie były poprawiane.
