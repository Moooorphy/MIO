# Lab 5: rozpoznawanie odręcznie zapisanych cyfr 8×8

Klasyfikator cyfr 0–9 z obrazów PNG 8×8 w skali szarości. Opis danych, ich pochodzenie i licencja: [`data/README.md`](data/README.md).

Wybrany model: **SVM z jądrem RBF** (C=10, γ=0.3), uczony na train + validation (800 obrazów).
Wynik końcowy na zbiorze testowym: **99,0% (198/200)**, 95% przedział ufności 97,5–100%.

## Struktura

```
project/
├── data/                    dane (tylko do odczytu, nie są zmieniane przez żaden skrypt)
├── requirements.txt         zależności (wersje przypięte)
├── verify_data.py           sprawdzenie danych z opisem i ze źródłem UCI
├── compare_models.py        porównanie 10 metod klasyfikacji (train + validation, bez test)
├── digits.py                wspólny moduł: wczytywanie obrazów, zapis/odczyt modelu, predykcja
├── train.py                 uczenie SVM RBF i zapis modelu
├── evaluate.py              ocena trafności zapisanego modelu
├── predict.py               rozpoznawanie cyfry dla podanych obrazów
├── check_results.py         ponowne sprawdzenie predict.py i odtwarzalności, raporty w results/
├── models/                  zapisany model końcowy (svm_rbf.joblib + opis svm_rbf.json)
└── results/                 wyniki porównań, ocen i sprawdzeń
```

## Skrypty

### `verify_data.py`
Sprawdza, czy `data/` zgadza się z `data/README.md` i `data/manifest.json`: kolumny i wartości CSV, liczności
zbiorów i klas (600/200/200, po 60/20/20 na cyfrę), brak powtórzeń identyfikatorów i obrazów między zbiorami,
format PNG (8×8, tryb L), sumy SHA-256 plików. Domyślnie pobiera oryginalne archiwum UCI do katalogu
tymczasowego, sprawdza jego sumę i porównuje każdy obraz i etykietę z rekordem źródłowym.
Opcje: `--source DIR` (lokalne `optdigits.tra`/`optdigits.tes`), `--skip-source` (bez porównania ze źródłem).
Kod wyjścia 0 oznacza zgodność.

### `compare_models.py`
Porównuje 10 metod: Dummy, najbliższy centroid, Gaussian Naive Bayes, kNN, regresja logistyczna, las losowy,
SVM liniowy, SVM RBF, PCA + SVM RBF, sieć MLP. **Nie wczytuje `test.csv`.** Hiperparametry każdej metody
wybiera 5-krotna walidacja krzyżowa (2 powtórzenia) na samym `train`; potem model uczony na `train` jest
oceniany na `validation`. Zapisuje `results/wyniki_walidacja.csv` i `results/macierz_pomylek_walidacja.png`.

### `digits.py`
Moduł wspólny dla `train.py`, `predict.py` i `evaluate.py`, żeby obraz był zawsze przetwarzany tak samo:
PNG 8×8 w trybie L → 64 wartości podzielone przez 255. Odrzuca pliki w innym formacie, rozmiarze lub trybie
z czytelnym komunikatem. Zawiera też wykrywanie obrazów nietypowych (patrz niżej).

### `train.py`
Uczy SVC(kernel="rbf", C=10, gamma=0.3). Domyślnie na `train`; `--splits train validation` tworzy model końcowy.
Zbioru `test` nie da się użyć do uczenia. Zapisuje:
- `models/svm_rbf.joblib`: model, obrazy uczące i próg nietypowości,
- `models/svm_rbf.json`: zbiory użyte do uczenia, parametry, sumy SHA-256 danych, próg, wersję scikit-learn.

**Próg nietypowości** = 1,25 × największa odległość euklidesowa obrazu uczącego do jego najbliższego sąsiada
w danych uczących. Obraz dalszy od wszystkich obrazów uczących jest oznaczany jako nietypowy.

### `evaluate.py`
Ocenia zapisany model na `validation` (domyślnie) albo `--split test`. Odmawia oceny na zbiorze, na którym model
był uczony. Zapisuje:
- `results/predykcje_<zbiór>.csv`: każdy obraz: `image_id, image_path, label, prediction, correct, nn_distance, nietypowy`,
- `results/ocena_<zbiór>.md`: dokładność z przedziałem bootstrap, miary dla klas, macierz pomyłek, podgląd błędnych obrazów,
- `results/macierz_pomylek_<zbiór>.png`.

### `predict.py`
Zwraca cyfrę dla obrazów podanych jako ścieżka, nazwa pliku lub `image_id` (szuka w `data/images/`).
Nie czyta etykiet. Wyjście (TSV): `image_id, cyfra, odległość, uwagi`. Opcja `--show` rysuje obraz w ASCII.

```
.venv\Scripts\python predict.py digit-6380a7d3f106
.venv\Scripts\python predict.py data\images\digit-6380a7d3f106.png --show
```

Zachowanie przy złym obrazie:
- plik nie-PNG, inny rozmiar niż 8×8, tryb inny niż 8-bitowa szarość (RGB, RGBA, paleta, 16 bit), plik pusty,
  uszkodzony lub nieistniejący → cyfra `-` i `BŁĄD: <opis>`; pozostałe obrazy z listy są przetwarzane dalej,
- obraz poprawny technicznie, ale niepodobny do cyfr (np. cały czarny, biały, odwrócone kolory, szum) →
  cyfra jest wypisana z uwagą `NIETYPOWY: ... wynik niewiarygodny`. Bez tego ostrzeżenia model zwracałby
  dla takich obrazów zawsze „9”.

Kod wyjścia: 0 – wszystko w porządku, 1 – co najmniej jeden błąd pliku, 2 – obraz nietypowy (bez błędów).

### `check_results.py`
Sprawdza od nowa wyniki projektu i zapisuje raporty w `results/`. Nie zmienia `data/`, `models/` ani skryptów.
1. **predict.py na modelu końcowym**: uruchamia `predict.py` z modelem z `models/` (musi być uczony na
   train + validation) na wszystkich obrazach z `data/test.csv`, zapisuje `results/predict_test.tsv`
   i `results/predict_test_stderr.txt`, porównuje wynik z etykietami i z `results/predykcje_test.csv`.
   Raport: `results/predict_test_sprawdzenie.md`.
2. **Odtwarzalność**: kopiuje `data/`, skrypty i `requirements.txt` do katalogu tymczasowego, tworzy nowy venv,
   wykonuje kroki 2–9 z sekcji poniżej i porównuje powstałe pliki z plikami w repozytorium (wyniki bajt w bajt,
   pomijając pomiary czasu i datę utworzenia modelu; model porównywany po wektorach nośnych i współczynnikach).
   Raport: `results/odtworzenie_sprawdzenie.md`.

Opcje: `--only-predict` (tylko sprawdzenie 1), `--skip-source` (verify_data bez pobierania archiwum UCI),
`--keep` (zachowaj kopię projektu). Sprawdzenie 2 trwa kilka minut. Kod wyjścia 0 oznacza, że wszystko przeszło.

## Uruchomienie od zera i odtworzenie wyników

Wymagania: Python 3.13 (sprawdzone na 3.13.1), Windows, **PowerShell 7** (`pwsh`). Krok 3 potrzebuje
internetu (pobiera archiwum UCI); bez internetu można go pominąć lub użyć `--skip-source`.

```powershell
# 1. katalog projektu
cd lab5\project

# 2. nowe środowisko i zależności
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt

# 3. sprawdzenie danych
.venv\Scripts\python verify_data.py

# 4. porównanie metod (train + validation)
.venv\Scripts\python compare_models.py

# 5. model uczony na train
.venv\Scripts\python train.py

# 6. ocena tego modelu na validation
.venv\Scripts\python evaluate.py

# 7. model końcowy uczony na train + validation (nadpisuje model z kroku 5)
.venv\Scripts\python train.py --splits train validation

# 8. jednorazowa ocena końcowa na test
.venv\Scripts\python evaluate.py --split test

# 9. predict.py z modelem końcowym na wszystkich obrazach testowych
.venv\Scripts\python predict.py (Import-Csv data\test.csv).image_id > results\predict_test.tsv 2> results\predict_test_stderr.txt

# 10. sprawdzenie predict.py i odtwarzalności (raporty w results/, kilka minut)
.venv\Scripts\python check_results.py
```

Uwagi:
- Kolejność kroków 5–8 ma znaczenie: `evaluate.py` na `validation` działa tylko z modelem z kroku 5.
  Po kroku 7 w `models/` zostaje model końcowy, a ocena na `validation` jest odrzucana.
- W krokach 4–8 wyniki są deterministyczne; różnią się tylko pomiary czasu w `wyniki_walidacja.csv`
  i data w `svm_rbf.json`. Odtworzenie w świeżym venv zostało sprawdzone: [`results/odtworzenie_sprawdzenie.md`](results/odtworzenie_sprawdzenie.md).
- Krok 9 w Windows PowerShell 5.1 zapisze plik w UTF-16 (operator `>`); należy użyć PowerShell 7.
  W Git Bash: `.venv/Scripts/python predict.py $(tail -n +2 data/test.csv | cut -d, -f1) > results/predict_test.tsv 2> results/predict_test_stderr.txt`.
  Krok 10 sam uruchamia `predict.py` i zapisuje te same dwa pliki (bez pośrednictwa powłoki), więc krok 9
  można pominąć, a krok 10 działa także w PowerShell 5.1.
- Krok 10 tworzy `results/predict_test_sprawdzenie.md` (porównanie wyniku `predict.py` z etykietami
  i z `evaluate.py`) oraz `results/odtworzenie_sprawdzenie.md` (kroki 2–9 w nowym venv i porównanie z repozytorium).

## Wyniki

### Dane
`verify_data.py`: wszystko zgodne z opisem. Sumy archiwum i plików źródłowych UCI zgadzają się z manifestem,
wszystkie 1000 obrazów i etykiet odpowiadają rekordom źródłowym (`source_row` liczony od 1), brak powtórzeń
między zbiorami.

### Porównanie metod (`results/wyniki_walidacja.csv`)

| Metoda | CV na train | Validation | Błędy (na 200) |
|---|---|---|---|
| **SVM RBF** (C=10, γ=0.3) | **0.968 ± 0.013** | **0.980** | 4 |
| PCA(20) + SVM RBF | 0.958 ± 0.010 | 0.975 | 5 |
| SVM liniowy | 0.960 ± 0.010 | 0.965 | 7 |
| MLP (128) | 0.952 ± 0.017 | 0.965 | 7 |
| kNN (k=5, wagi odległości) | 0.963 ± 0.013 | 0.960 | 8 |
| Regresja logistyczna | 0.938 ± 0.022 | 0.950 | 10 |
| Las losowy | 0.944 ± 0.019 | 0.935 | 13 |
| Gaussian Naive Bayes | 0.915 ± 0.023 | 0.895 | 21 |
| Najbliższy centroid | 0.906 ± 0.020 | 0.890 | 22 |
| Dummy | 0.100 | 0.100 | 180 |

SVM RBF wygrał w obu ocenach i na żadnym obrazie walidacyjnym nie był gorszy od innej metody.
Łączy klasyfikację według podobieństwa do przykładów (jak kNN) z nieliniowymi granicami i maksymalizacją
marginesu, co dobrze sprawdza się przy małym zbiorze. Przy 200 obrazach 1 błąd = 0,5 pp., więc różnice
między czołowymi metodami są niewielkie.

### Model uczony na train → validation (`results/ocena_validation.md`)
Dokładność **0.980** (196/200), 95% CI 0.960–0.995. Błędy: 1→9, 2→9, 5→9, 4→6. Żaden obraz nietypowy.

### Model końcowy (train + validation) → test (`results/ocena_test.md`)
Dokładność **0.990** (198/200), 95% CI 0.975–1.000, F1 makro 0.990. Cyfry 0, 1, 2, 4, 5, 6, 8, 9 bez błędów.
Żaden obraz nietypowy (największa odległość 2,02 przy progu 2,97). Zbiór testowy pochodzi od innych autorów
pisma niż uczący, a wynik nie spadł względem walidacji.

Błędy na teście:
- `digit-09e2a05d6bd2`: 7 → 9. Górna część siódemki jest zawinięta w zamkniętą pętlę z pionową nogą, czyli
  kształt typowej 9. Wśród 7 najbliższych obrazów uczących jest 5 dziewiątek; błąd zrozumiały, obraz dwuznaczny.
- `digit-4c5c0534e4b8`: 3 → 9. Nietypowa trójka (98. percentyl odległości od danych uczących) z prawie
  domkniętym górnym łukiem. Najbliżsi sąsiedzi wskazywali raczej 3, a SVM wybrał 9.

### `predict.py` na modelu końcowym (`results/predict_test.tsv`, `results/predict_test_sprawdzenie.md`)
200 obrazów testowych, kod wyjścia 0, brak błędów i ostrzeżeń. Trafność 0.990 (198/200), cyfry identyczne
z `evaluate.py` dla wszystkich 200 obrazów.

## Ograniczenia
- Model ma skłonność do odpowiedzi „9” przy obrazach mniej typowych: 3 z 4 błędów na walidacji i oba błędy
  na teście to fałszywe 9. Dla obrazu dalekiego od wszystkich przykładów jądro RBF daje wartości bliskie zeru
  i decyduje samo przesunięcie modelu, które faworyzuje 9.
- Ostrzeżenie `NIETYPOWY` wykrywa obrazy wyraźnie inne niż cyfry; obraz przypominający cyfrę (np. litera
  o podobnym kształcie) może przejść bez ostrzeżenia.
- Zbiór testowy został już użyty do oceny końcowej; dalsze zmiany modelu należy oceniać na walidacji.
- Wynik dotyczy przygotowanych obrazów 8×8 z tego zbioru, nie zdjęć ani skanów całych formularzy (patrz `data/README.md`).
