# Code review – projekt z Lab 3 (klasyfikator spam/ham)

**Przedmiot:** `lab3/project` w stanie z commita `d640cb5 lab 3`: kod `src/`, model `models/model.joblib`, `README.md`, przewidywania i raporty w `results/`.
**Punkt odniesienia:** plan z `lab2/sprawozdanie.md` (identyczny z `lab3/project/plan.md`), delegacja z `lab3/sprawozdanie.md` i `lab3/project/plan_implementacji.md`, wraz ze zmianami uzgodnionymi w trakcie: zliczenia zamiast TF-IDF, `_` rozdziela słowa, z `<…>` usuwane są tylko znaczniki HTML, analiza pomyłek po Z4 bez zmiany modelu, instrukcja w README.
**Metoda:** czytanie kodu i raportów; uruchomienia na kopii projektu w katalogu tymczasowym, z `.venv` projektu (Python 3.13.1, scikit-learn 1.9.1); porównanie z wynikami zapisanymi w sesji `lab3/sesje/sesja-1.jsonl`. Projekt nie był zmieniany.

**Klasyfikacja ustaleń**
- **Błąd** – potwierdzony reprodukcją albo treścią pliku i naruszający wymaganie lub deklarację z planu, delegacji czy README.
- **Podejrzenie** – mechanizm wykazany w kodzie lub teście na sztucznym przykładzie, ale bez skutku zaobserwowanego na danych projektu albo z naruszeniem zależnym od interpretacji wymagania.
- **Uwaga** – fakt potwierdzony, ale bez wpływu na wymagane działanie.

## 1. Podsumowanie

Merytorycznie projekt realizuje cel: lokalny prototyp, który z tekstu wiadomości zwraca spam/ham, z oceną zgodną z planem. Nie znalazłem błędu, który zmieniałby przewidywania albo miary. Wszystkie 6 artefaktów w repozytorium ma te same sumy SHA-256 co w sprawdzeniu Z5 z sesji Lab 3. Jedyny błąd o wysokiej wadze dotyczy uruchomienia od zera (B1).

| ID | Rodzaj | Waga | Ustalenie | Skutek |
|---|---|---|---|---|
| B1 | Błąd | **Wysoka** | Bez folderu `results/` skrypty `check_data.py` i `train.py` kończą się wyjątkiem | Uruchomienie od zera (README, kryterium Z5) się nie udaje; zostaje częściowy stan |
| B2 | Błąd | Średnia | `README.md` w dużej części pochodzi z Lab 2 | Opis sprzeczny ze stanem projektu |
| B3 | Błąd | Niska | URL-e z atrybutów HTML (`href`) są usuwane ze znacznikami, a nie ma tego w odstępstwach | Niezgłoszony skutek reguły: 2 wiadomości w train, 3 w walidacji |
| B4 | Błąd (formalny) | Niska | `check_data.py` i `predict.py` parsują całe wiersze walidacji | Kryteria Z1 i Z3 nie są spełnione dosłownie; brak przecieku |
| P1 | Podejrzenie | Średnia | Model wczytuje się tylko z `src/` na `sys.path` | Model nie jest samodzielnym artefaktem |
| P2 | Podejrzenie | Niska | Wzorzec znaczników może objąć kilka linii | Ryzyko utraty tekstu na nowych danych |
| P3 | Podejrzenie | Niska | Część wniosków w raportach jest wpisana na sztywno | Po zmianie danych raport byłby wewnętrznie sprzeczny |
| P4 | Podejrzenie | Niska | `evaluate.py` łączy dane bez zabezpieczeń | Traceback zamiast raportu; ciche błędy przy uszkodzonym wejściu |
| P5 | Podejrzenie | Drobna | Kontrole `$`/`!` są tautologiczne; brak normalizacji Unicode | Kontrola słabsza, niż deklaruje raport |
| U1 | Uwaga | Drobna | Dwie różne miary słów spoza słownika (15,4% i 12,3%) | Możliwa błędna interpretacja |
| U2 | Uwaga | Drobna | `model.joblib` nie jest bajtowo powtarzalny między środowiskami | Porównywanie skrótu pliku modelu jest kruche |
| U3 | Uwaga | Drobna | Eksperyment uzasadniający odstępstwo od TF-IDF nie jest utrwalony w projekcie | Odstępstwa nie da się odtworzyć z projektu |

---

## 2. Błędy

### B1. [Wysoka] Uruchomienie od zera bez `results/` kończy się wyjątkiem

**Skutek.** Procedura z README nie działa, gdy nie ma folderu `results/`, np. po jego usunięciu zgodnie z kryterium Z5. `train.py` zapisuje model przed awarią, więc zostaje nowy model bez `train_report.md`. Polecenia z README nie przerywają się po błędzie, dlatego `predict.py` i `evaluate.py` kończą się kodem 0 i brak dwóch raportów łatwo przeoczyć.

**Podstawa – kod.** Folder wyników tworzy tylko `predict.py`:

```python
# src/predict.py:38
OUT.parent.mkdir(exist_ok=True)
# src/train.py:82-83 – tworzy tylko models/
MODEL.parent.mkdir(exist_ok=True)
joblib.dump(model, MODEL)
# src/train.py:212 – brak mkdir dla results/
REPORT.write_text("\n".join(L), encoding="utf-8")
# src/check_data.py:255 – brak mkdir
OUT.write_text("\n".join(L), encoding="utf-8")
# src/evaluate.py:172 – działa tylko dlatego, że predict.py utworzył results/
with open(ERRORS, "w", encoding="utf-8", newline="") as f:
```

**Podstawa – wynik sprawdzenia** (kopia projektu bez `models/` i `results/`, kolejność z README):

```
== check_data  FileNotFoundError: ...\results\data_check.md     exit 1
== train       FileNotFoundError: ...\results\train_report.md   exit 1
== predict     [OK] ×4                                          exit 0
== evaluate    [OK] ×4                                          exit 0
```

**Dlaczego Lab 3 tego nie wykrył** (na podstawie sesji Lab 3):
- Foldery `models/` i `results/` istniały od Z0 (rusztowanie z `.gitkeep`), więc w Z1–Z4 brak `mkdir` nie mógł się ujawnić.
- Test Z5 wykonano poleceniem `Get-ChildItem models, results -File | Remove-Item`, które usuwa same pliki, a foldery zostawia.
- Raport Z5 opisał zamiar („usunąłem `models/` i `results/`”), a nie wykonane polecenie. Brak kontroli w rodzaju `Test-Path results`.
- Porównanie skrótów dwóch przebiegów sprawdzało deterministyczność, a nie start od zera, bo oba przebiegi miały ten sam stan wyjściowy.

**Wniosek:** kryterium musi mieć sprawdzalny warunek wstępny, a test „od zera” najlepiej wykonać na czystej kopii projektu.

Klon repozytorium działał tylko dlatego, że w gicie są pliki z `results/`.

**Status:** poprawione po przeglądzie (zob. `test_readme.md`).

**Naruszone wymaganie:** kryterium zakończenia Z5 („po usunięciu `models/` i `results/` i uruchomieniu skryptów od zera pliki wynikowe są identyczne”) oraz deklaracja z `lab3/sprawozdanie.md` §2 („czy po uruchomieniu wszystkiego od nowa wychodzi to samo”).

**Poprawka** (kategoria „poprawiam sam”, bez zmiany metody): `OUT.parent.mkdir(parents=True, exist_ok=True)` w `check_data.py`, `REPORT.parent.mkdir(...)` w `train.py` i `ERRORS.parent.mkdir(...)` w `evaluate.py`. Następnie powtórzyć Z5, usuwając całe foldery.

### B2. [Średnia] README nieaktualne

**Skutek.** Odbiorca dostaje opis sprzeczny ze stanem projektu, a README to dokument wejściowy do projektu.

**Podstawa – treść pliku** (`lab3/project/README.md:1-18`):

> `# Dane do Laboratorium 2` … „Nie zawiera kodu, gotowych cech, modelu ani testów.” … „Nie trzeba teraz implementować całego rozwiązania ani trenować końcowego modelu.”

W Lab 3 dopisano tylko sekcję „Uruchomienie” (zgodnie z uzgodnieniem: instrukcja przeniesiona do README), a reszta pliku pochodzi z Lab 2. Wymaganie z Z5, krótka instrukcja uruchomienia, jest spełnione. Błąd dotyczy pozostałej treści.

**Poprawka:** przepisać wstęp pod gotowy prototyp (cel, wynik, odesłanie do `results/evaluation.md`) i opisać sposób uruchamiania (zob. B1, P1).

**Status:** poprawione po przeglądzie (nowy wstęp, dane, wynik, opis plików wynikowych; P1 celowo pominięte).

### B3. [Niska] URL-e z atrybutów HTML znikają, a nie opisano tego jako odstępstwa

**Skutek.** Słowa z adresów w `href` nie trafiają do reprezentacji. Dotyczy to 2 spamów w train (5 URL-i) i 3 wiadomości w walidacji. Na tych danych skutek dla wyniku jest niewielki. Raporty sugerują jednak, że wszystkie adresy zostają.

**Podstawa – kod i test.** `src/preprocess.py:24` dopasowuje cały znacznik razem z atrybutami: `</?[a-z][a-z0-9]*(?:[\s/][^<>]*)?>`.

```
tokenize('<a href="http://evil.example/buy">click</a>')  ->  ['click']
URL-e wewnątrz usuwanych znaczników: train 2 wiad. (5 URL, oba spam), validation 3 wiad. (3 URL)
```

**Naruszone wymaganie:** plan §2 mówi „słowa z adresów zostają jako zwykłe słowa”. Uzgodnione doprecyzowanie objęło adresy w `<…>` (sprawdzone 38/38, `data_check.md` §3). Odstępstwo nr 3 w `evaluation.md` §8 brzmi: „adresy `<jan@host>` i `<http://…>` zostają jako słowa”. O adresach w atrybutach nie ma tam nic. To błąd opisu, a nie kodu. Reguła „znaczniki usuwane” też wynika z planu, ale konflikt między tymi dwiema regułami nie został zgłoszony.

**Poprawka:** dopisać do ograniczeń. Zmiana reguły po ocenie byłaby strojeniem.

### B4. [Niska, formalna] Granica danych spełniona w praktyce, ale nie dosłownie

**Skutek.** Brak przecieku: tekst i etykiety walidacji nie są analizowane przed Z4. Kryteria Z1 i Z3 są jednak sformułowane jako „nie czyta” i „wczytuje wyłącznie”, a kod tego nie gwarantuje.

**Podstawa – kod.**

```python
# src/check_data.py:36-39, 77, 87 – całe wiersze walidacji (z text i label) trafiają do pamięci
return list(reader.fieldnames or []), list(reader)
val_cols, val = read_rows(DATA / "validation.csv")
del val  # dalej walidacja nie jest używana
# src/predict.py:26-29 – csv.reader parsuje cały wiersz, potem wybiera 2 kolumny
idx = [header.index(c) for c in USED_COLUMNS]
rows = [[r[i] for i in idx] for r in reader]
```

**Naruszone wymaganie:** Z1 („`check_data.py` nie czyta tekstu ani etykiet walidacji, tylko sumę i liczbę wierszy”), Z3 („wczytuje wyłącznie kolumny `message_id` i `text`”). W Lab 3 kryterium Z3 sprawdzono wyszukiwaniem odwołań do etykiet i `fit` w `predict.py` (wynik pusty). To potwierdza brak użycia etykiet, ale nie brak ich wczytania.

**Poprawka:** w `check_data.py` liczyć wiersze bez zatrzymywania pól (`sum(1 for _ in csv.reader(f)) - 1`); w `predict.py` złagodzić komentarz albo pomijać kolumnę przy parsowaniu.

---

## 3. Podejrzenia

### P1. [Średnia] Model wczytuje się tylko z `src/` na ścieżce importu

**Skutek.** Modelu nie da się użyć poza skryptami z `src/`: ani z innego skryptu, ani z notatnika, ani przez `python -m`.

**Podstawa – wynik sprawdzenia** (w katalogu projektu):

```
python -I -c "import joblib; joblib.load('models/model.joblib')"
ModuleNotFoundError: No module named 'preprocess'
```

Pipeline zapisuje w pickle referencję `preprocess.preprocess`, czyli moduł najwyższego poziomu (`src/preprocess.py:46-50`, `preprocessor=preprocess`).

**Dlaczego to podejrzenie.** Mechanizm jest potwierdzony, ale żadne wymaganie nie mówi wprost, że model ma się wczytywać poza `predict.py`. Plan §3 krok 5 wymaga zapisu modelu „potrzebnego do klasyfikacji tą samą reprezentacją” i to przy procedurze z README działa.

**Poprawka:** co najmniej opis w README. Pełniejsza: pakiet `src` i ponowny zapis modelu, co jest poprawką techniczną bez zmiany metody.

### P2. [Niska] Wzorzec znaczników może objąć kilka linii

**Skutek (potencjalny).** Utrata zwykłego tekstu między `<słowo` a najbliższym `>`. W poczcie `>` zaczyna linie cytatów.

**Podstawa – test na sztucznych przykładach** (`src/preprocess.py:24`, `[\s/][^<>]*` dopuszcza znak nowej linii):

| Wejście | Tokeny |
|---|---|
| `x <foo⏎bar baz⏎> quoted reply` | `x · quoted · reply` (zniknęło `bar baz`) |
| `if a<b and c>d then` | `if · a · d · then` |
| `Joe <joe at example dot com> wrote:` | `joe · wrote` |

**Dlaczego to podejrzenie.** Na danych projektu skutek nie wystąpił. Wszystkie dopasowania spoza listy znaczników HTML to w train `<wink>`, `<snip>`, `<observation …>` i poprawne `<a⏎href=…>`, a w walidacji `<stdin>` (ta sama klasa co opisany `<wink>`).

**Poprawka:** dopisać do ograniczeń przetwarzania.

### P3. [Niska] Wnioski w raportach wpisane na sztywno

**Skutek (potencjalny).** Raporty mają nagłówek „Wygenerowano przez `src/…`”. Po zmianie danych lub modelu, np. przy nowym zbiorze testowym zalecanym we wnioskach, wypisałyby zdania sprzeczne z liczbami obok.

**Podstawa – kod.**

```python
# src/evaluate.py:205-208 – nie zależy od near_hit ani od diff
f"- **Interpretacja:** różnica wynika z niemal kopii wykrytych w komplecie ({near_hit}/{len(near_rows)}) "
f"i jest niewielka; ..."
# src/evaluate.py:250-252 – nie zależy od s['below_shift']
"tylko decyzja; proporcja klas 1/3 vs 1/2 nie zmieniłaby żadnej odpowiedzi;"
```

Podobnie: `evaluate.py:93` („log(1/3) − log(2/3)”), `:242-249` i `:263` (słowa `freshrpms`, `floppy` i inne, „spam po francusku”), `train.py:157` („60/60 i 0/120”), `train.py:207` (`[zzzzteana]`).

**Dlaczego to podejrzenie.** Na obecnych danych każde z tych zdań jest prawdziwe: sprawdziłem je z liczbami w `evaluation.md` i `train_report.md`. Dobry wzór jest w samym projekcie: `train.py` §5 dobiera wniosek warunkiem (`"założenie potwierdzone" if ... else ...`).

### P4. [Niska] `evaluate.py` łączy dane bez zabezpieczeń

**Skutek (potencjalny).** Przy uszkodzonym `predictions.csv` użytkownik dostaje traceback zamiast raportu albo cichy błąd.

**Podstawa – kod.**
- `evaluate.py:158`: `pred[r["message_id"]]` rzuca `KeyError`, zanim zostanie wypisana kontrola z linii 154 („każda wiadomość walidacji ma przewidywanie”).
- `evaluate.py:146`: `{r["message_id"]: r["prediction"] ...}` scala powtórzone `message_id`, a kontrola porównuje tylko zbiory.
- `evaluate.py:40`: wartość inna niż `spam`/`ham` daje `KeyError`.
- Analiza pomyłek (`:149`, `:216`) używa `model.joblib`, a macierze używają `predictions.csv`. Nic nie sprawdza, że przewidywania pochodzą z tego modelu. Asercja w `:104` sprawdza tylko rozkład marginesu.

**Dlaczego to podejrzenie.** Na obecnych plikach nic takiego nie występuje. `predict.py` sprawdza duplikaty i wartości po swojej stronie, a plik wynikowy jest zgodny ze stanem z Z5.

### P5. [Drobna] Słabe kontrole i brak normalizacji Unicode

**Podstawa.** `check_data.py:128-135` porównuje liczbę `$`/`!` w tekście po `preprocess` z liczbą tokenów. Przy `TOKEN_PATTERN = r"[^\W_]+|!|\$"` to porównanie jest zawsze prawdziwe i nie wykryłoby zgubienia `$` przez `preprocess`. Test: `café` zapisane ze znakiem łączącym daje `['cafe']`; `ﬁnance` daje `['ﬁnance']` (brak NFC).
**Skutek.** Werdykt „OK” dla tych reguł w `data_check.md` §3 znaczy mniej, niż sugeruje. Na train jest 0 znaków łączących (`data_check.md` §3), więc wynik się nie zmienia.

---

## 4. Uwagi

**U1. Dwie miary słów spoza słownika.** `evaluation.md` §7 podaje „średnio 12,3%, mediana 11,9%” (średnia udziałów w wiadomościach), a §8 i `lab3/sprawozdanie.md` podają „15,4%” (udział w puli tokenów: 3 090/20 004 z wyjścia `predict.py`). Liczbę z puli zawyża francuski spam, który ma 1 037 tokenów spoza słownika. Bez niego wychodzi 2 053/18 273 ≈ 11,2%. Obie liczby są poprawne, ale nazwane prawie tak samo.

**U2. Powtarzalność bajtowa modelu.** Model wyuczony w mojej kopii różnił się bajtowo od zapisanego. Porównanie obiektów: słownik (7 748), `feature_count_`, `feature_log_prob_`, `class_log_prior_` i parametry są identyczne. Różni się tylko `CountVectorizer._stop_words_id`, czyli wartość `id()`. W Z5 skrót modelu wyszedł identyczny (`04B8020576A0E257`), bo oba przebiegi odbyły się w tym samym środowisku. Porównywanie skrótu pliku modelu nie jest więc wiarygodnym testem powtarzalności.

**U3. Eksperyment z TF-IDF nie jest utrwalony.** Odstępstwo „zliczenia zamiast TF-IDF” uzasadnia próba na train: 52/60 spamu i ok. 93% mianownika z wygładzania. Wynik tej próby jest tylko w sesji (`lab3/sesje/sesja-1.jsonl`, przy innym słowniku, V = 7 770). W projekcie nie ma skryptu ani raportu tej próby. Decyzja jest opisana i podjęta przed oceną (`plan_implementacji.md`), ale nie da się jej odtworzyć z samego projektu.

---

## 5. Zgodność z celem i dowody

**Cel** (plan §1): lokalny prototyp, który z tekstu wiadomości (temat i treść) zwraca spam albo ham, z uczeniem na train i jednorazową oceną na walidacji (60 i 54 wiadomości).
**Ocena zgodności:** cel jest osiągnięty. Każde wymaganie poniżej ma wynik sprawdzenia z Lab 3. Luki w dowodach dotyczą uruchomienia od zera (B1), zakresu reguł przetwarzania (B3, P2) i utrwalenia części sprawdzeń (U3, wiersze 6 i 9).

| # | Wymagane zachowanie (źródło) | Wynik sprawdzenia z Lab 3 | Co potwierdza | Czego nie obejmuje |
|---|---|---|---|---|
| 1 | Dane zgodne z dostarczonymi, podział bez zmian (plan §1, §3 krok 1; Z1) | `data_check.md` §1: train 180 (180), validation 60 (60), SHA-256 zgodne, nagłówki poprawne → **OK** | Pliki są nienaruszone i zgodne z manifestem | Treści walidacji (z założenia) |
| 2 | Brak pustych pól i duplikatów, etykiety tylko spam/ham (plan §2) | `data_check.md` §2: puste 0, powtórzone id/treści 0, ham 120 / spam 60, etykiety zgodne ze źródłem → **OK** | Jakość train | Podobieństwa train–walidacja poza 6 spamami; w sesji Lab 2 wykryto 7 wspólnych wątków, w ocenie nieuwzględnionych |
| 3 | Reguły tokenizacji: `$`, `!!!` = 3 tokeny, encje, znaczniki usuwane, adresy zostają, litery spoza ASCII, `_` rozdziela (plan §2, decyzje Z1) | `data_check.md` §3: 7 reguł → **OK**, adresy w `<…>` 38/38 (prosta reguła dawałaby 15/38), tokeny z `_`: 0; przykłady w §4 | Reguły działają na train; wektoryzator daje te same tokeny co `tokenize()` | URL-i w atrybutach HTML (B3), dopasowań przez kilka linii (P2), danych spoza train; kontrole `$`/`!` są tautologiczne (P5) |
| 4 | Słownik i model dopasowane tylko na train; zliczenia + `MultinomialNB` z ustawieniami domyślnymi (plan §2 z uzgodnionym odstępstwem) | `train_report.md` §1: słownik 7 748, alpha = 1, proporcja 0,667/0,333; §2: train 60/60 i 0/120 | Parametry i poprawność uczenia (kontrolnie) | Odtworzenia próby z TF-IDF (U3); wynik na train nie jest oceną |
| 5 | Zapis modelu i klasyfikacja tą samą reprezentacją (plan §3 krok 5; Z2) | `train_report.md` §1: „po ponownym wczytaniu przewidywania na train identyczne: **tak**” | Zapis i odczyt w tym samym środowisku, z `src/` na ścieżce | Wczytania poza `src/` (P1) i powtarzalności bajtowej (U2) |
| 6 | Klasyfikacja walidacji bez etykiet i bez `fit`; 60 wierszy, `message_id` zgodne (plan §3 krok 6; Z3) | `predictions.csv` (60 wierszy); wyjście `predict.py` w sesji: 4× `[OK]` (60 wierszy, bez powtórzeń, id zgodne z wejściem, tylko spam/ham), spam 20 / ham 40; wyszukiwanie etykiet/`fit` w `predict.py`: brak | Format i kompletność przewidywań; brak użycia etykiet | Kontrole są tylko w konsoli i nie zapisano ich do pliku; etykieta jest parsowana (B4) |
| 7 | Niewiadome z planu §5: tagi/adresy, rzadkie słowa, proporcja klas | `train_report.md` §5–7: adres/URL w top 20: 3 + 5, rzadkie 1 + 4, przy równej proporcji 0 zmian; min. \|margines\| 2,21; na walidacji min. 8,24 (`evaluation.md` §8) | Każda niewiadoma została sprawdzona i opisana jako ograniczenie zgodnie z planem | Sprawdzenie proporcji klas jest słabe (marginesy daleko od granicy), co raport sam przyznaje |
| 8 | Macierze pomyłek 60 i 54, recall spamu i odsetek fałszywych alarmów z liczbami, „zawsze ham” (plan §4; Z4) | `evaluation.md` §1: sumy 60/54 → **OK**; §2–4: 19/20 (95,0%), 1/40 (2,5%); 13/14 (92,9%), 1/40; baseline 0/0 | Miary są zgodne z macierzami i z planem | Precyzji oszacowań (1 wiadomość = 5–7,1 pp, opisane w §8) |
| 9 | Lista pomyłek po `message_id` (plan §3 krok 7; Z4) | `errors.csv`: 2 wiersze z kolumnami wymaganymi w Z4; `evaluation.md` §6–7 | Lista jest kompletna wobec macierzy (1 + 1) | Kontroli, że analiza w §7 opisuje model, który dał przewidywania (P4) |
| 10 | 6 niemal kopii osobno, wpływ na recall (plan §2, §5) | `near_duplicates.csv` (6 id, cosinus 0,87–0,98); `evaluation.md` §1: obecne w walidacji i ze spamu → **OK**; §5: wykryte 6/6, różnica +2,1 pp | Wynik bez niemal kopii jest podany i zinterpretowany | Kryterium wyboru (cosinus ≥ 0,8) pochodzi z sesji Lab 2, nie z kodu projektu |
| 11 | Ocena jednorazowa, bez strojenia (plan §3) | `evaluation.md` nagłówek i §8; `lab3/sprawozdanie.md` §1 (analiza pomyłek po Z4 bez zmiany modelu); skróty z Z5 = skróty w repozytorium | Model i przewidywania nie zmieniły się od Z5 | Dowodu, że przed Z5 nie było wcześniejszych ocen; świadczy o tym tylko przebieg sesji |
| 12 | Odstępstwa i ograniczenia opisane (Z5) | `evaluation.md` §8: 5 odstępstw, ograniczenia przetwarzania, modelu i danych | Opis jest zgodny z decyzjami w `plan_implementacji.md` | Usuwania URL-i z `href` (B3), dopasowań przez kilka linii (P2) |
| 13 | Odtwarzalność od zera (Z5) | Sesja Lab 3: dwa przebiegi, 6/6 plików „identyczne” (np. `predictions.csv` `15CD42816B6C5554`, `evaluation.md` `8784EB1E79EA7C91`); moje powtórzenie: 5/5 plików w `results/` bajtowo identycznych | Deterministyczność wyników przy istniejących folderach | Braku folderów `models/` i `results/`: wtedy błąd (B1); model tylko merytorycznie identyczny (U2) |
| 14 | Instrukcja uruchomienia (Z5, uzgodnienie: w README) | `README.md` „Uruchomienie”: 4 skrypty w kolejności, z plikami wynikowymi | Kolejność i ścieżki są poprawne | Reszta README jest nieaktualna (B2) |

## 6. Wyniki z Lab 3 – linki

| Wynik | Kluczowa zawartość | Wymagania (§5) |
|---|---|---|
| [results/data_check.md](../lab3/project/results/data_check.md) | Manifest, jakość train, 7 reguł tokenizacji → OK | 1, 2, 3 |
| [results/train_report.md](../lab3/project/results/train_report.md) | Słownik 7 748, train 60/60 i 0/120, odczyt zgodny, top 20 słów, proporcja klas | 4, 5, 7 |
| [results/predictions.csv](../lab3/project/results/predictions.csv) | 60 przewidywań (spam 20, ham 40) | 6 |
| [results/evaluation.md](../lab3/project/results/evaluation.md) | Macierze 60/54, 19/20, 1/40, 13/14, niemal kopie 6/6, analiza pomyłek, odstępstwa | 8–12 |
| [results/errors.csv](../lab3/project/results/errors.csv) | 2 pomyłki z tematem i flagą niemal kopii | 9 |
| [near_duplicates.csv](../lab3/project/near_duplicates.csv) | 6 niemal kopii z podobieństwem | 10 |
| [models/model.joblib](../lab3/project/models/model.joblib) | Pipeline: przetwarzanie + `CountVectorizer` + `MultinomialNB` | 4, 5 |
| [sesje/sesja-1.jsonl](../lab3/sesje/sesja-1.jsonl) | Wyjście `predict.py` (kontrole Z3), skróty z Z5, próba z TF-IDF | 6, 13, U3 |
| [sprawozdanie.md](../lab3/sprawozdanie.md) | Delegacja, uzgodnione zmiany, wynik i ograniczenia | 11 |

## 7. Zalecane działania

1. **B1:** dodać tworzenie folderów wyników w trzech skryptach i powtórzyć Z5, usuwając całe foldery. Porównywać `results/` i przewidywania, a nie skrót modelu (U2).
2. **B2, P1:** przepisać wstęp README i opisać uruchamianie oraz wczytywanie modelu.
3. **B3, P2:** uzupełnić ograniczenia w `evaluation.md`, bez zmiany reguł, bo walidacja jest już wykorzystana.
4. **P3, U1:** wnioski zależne od wyników liczyć w kodzie; jednoznacznie nazwać miary słów spoza słownika.
5. **Opcjonalnie B4, P4, U3:** dosłowna granica danych, zabezpieczenia w `evaluate.py`, skrypt z próbą TF-IDF.

Żadna z tych poprawek nie zmienia przewidywań ani miar i nie wymaga ponownej oceny na walidacji.
