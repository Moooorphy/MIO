# Plan implementacji – podział na zlecenia

Podstawa: `plan.md` (bez zmian) + decyzje podjęte przed implementacją.

## Decyzje przyjęte przed implementacją

| Temat | Decyzja |
|---|---|
| Środowisko | `.venv` (Python 3.13.1), scikit-learn 1.9.1, numpy 2.5.5, scipy 1.18.1, joblib 1.6.0 |
| Reprezentacja | **zliczenia słów (`CountVectorizer`) zamiast TF-IDF** – odstępstwo od `plan.md` §2. Powód: przy TF-IDF z normalizacją i `alpha=1` wygładzanie stanowi ~93% mianownika w klasie spam (próba na train: 52/60 spamu wykryte nawet na danych uczących). Decyzja podjęta przed jakąkolwiek oceną na walidacji. |
| Słownik | wszystkie słowa z train, bez słów stop, bez limitu, tokeny jednoznakowe zostają |
| Tokenizacja | małe litery, encje HTML → znaki, znaczniki `<…>` usuwane, `!` i `$` jako tokeny, `!!!` = 3 tokeny `!`, słowa z adresów jako zwykłe słowa |
| Podkreślenie `_` (decyzja w Z1, przed uczeniem) | `_` rozdziela słowa: słowo = ciąg liter i cyfr (`[^\W_]+`), więc `_Ian` → `ian`, `perl_programmers` → `perl` · `programmers` |
| Usuwanie `<…>` (szczegół wykonania, Z1) | usuwane tylko znaczniki HTML (`<nazwa …>`, `</nazwa>`, `<!…>`, komentarze); adresy `<jan@host>` i `<http://…>` zostają (38/38 na train) |
| Model | `MultinomialNB` z ustawieniami domyślnymi (`alpha=1`, proporcja klas z train) |
| Niemal kopie | `near_duplicates.csv` (6 `message_id`, wyznaczone w lab2) |
| Wyniki | `models/`, `results/`; komentarze i raporty po polsku |
| Git | commity robi użytkownik |

## Zasady wspólne dla wszystkich zleceń

**Poprawiam sam** – błędy techniczne, gdy poprawne zachowanie wynika jednoznacznie z planu i decyzji powyżej: wyjątki, zły odczyt CSV, literówki, regex niezgodny z ustaloną regułą, zły format pliku wynikowego, rozjazd sum w tabelach.

**Konsultuję** – wszystko, co zmienia metodę, dane lub ustalenia: zmiana reguły tokenizacji lub parametru modelu, niezgodność danych z manifestem, wynik sprzeczny z oczekiwaniem z planu, każda chęć poprawienia czegokolwiek po zobaczeniu wyników walidacji (to byłoby strojenie – plan §3).

**Po każdym zleceniu zatrzymuję się**: pokazuję rezultat i czekam na akceptację przed kolejnym zleceniem.

**Granica danych**: zlecenia Z1–Z2 nie czytają tekstu ani etykiet z `validation.csv`. Z3 czyta z walidacji tylko `message_id` i `text`. Etykiety walidacji pojawiają się dopiero w Z4.

---

## Z0. Szkielet projektu

- **Rezultat:** `requirements.txt` z przypiętymi wersjami, puste foldery `src/`, `models/`, `results/`.
- **Poprawiam sam:** brakujące lub niezgodne wersje w `requirements.txt`.
- **Konsultuję:** konflikt wersji wymagający innej wersji Pythona lub biblioteki.
- **Zakończenie:** `pip install -r requirements.txt` w `.venv` nic nie zmienia, import `sklearn` działa, foldery istnieją.

## Z1. Przetwarzanie tekstu i kontrola danych (kroki 1–2)

- **Rezultat:** `src/preprocess.py` (funkcja przetwarzania + wzorzec tokenów, na poziomie modułu, żeby model dało się zapisać), `src/check_data.py`, `results/data_check.md`.
- **Zawartość raportu:** sumy SHA-256 i liczebności obu plików vs `manifest.json`; puste pola, duplikaty, etykiety (train); dla każdej reguły tokenizacji przykłady z train „przed → po” i werdykt OK/problem: `$`, `!!!` → 3 tokeny, `<…>` vs adresy w `<user@host>`, encje HTML, litery spoza ASCII.
- **Poprawiam sam:** regex lub kolejność operacji, gdy wynik łamie ustaloną regułę w oczywisty sposób (np. `!!!` daje 1 token, `$` znika).
- **Konsultuję:** niezgodność sum/liczebności z manifestem; reguła, której nie da się spełnić bez kompromisu (np. usuwanie `<…>` kasuje adresy, a ich ochrona wymaga nowej reguły); nieoczekiwane zjawiska w tekście (inne kodowania, rozpadające się litery).
- **Zakończenie:** skrypt działa bez błędów, każda reguła ma werdykt OK albo skonsultowane rozwiązanie, `check_data.py` nie czyta tekstu ani etykiet walidacji (tylko sumę i liczbę wierszy).

## Z2. Uczenie i zapis modelu (kroki 3–5)

- **Rezultat:** `src/train.py`, `models/model.joblib` (pipeline: przetwarzanie + `CountVectorizer` + `MultinomialNB`), `results/train_report.md`.
- **Zawartość raportu:** rozmiar słownika; top 20 słów spamu i top 20 słów hamu wg log P(w|spam) − log P(w|ham), z liczbą wiadomości spam/ham z train zawierających słowo i oznaczeniem „tag listy / fragment adresu”; eksperyment na train: ile decyzji zmienia się przy równej proporcji klas i w którą stronę; trafność na train (kontrolnie).
- **Poprawiam sam:** błędy zapisu/odczytu modelu, błędne liczenie rankingu lub liczności słów.
- **Konsultuję:** wynik na train wyraźnie inny niż w próbie (60/60 spam, 0/120 ham) – może oznaczać błąd przetwarzania; dominacja tagów list/adresów/rzadkich słów – zgodnie z planem nie zmieniam modelu, ale uzgadniamy opis ograniczenia.
- **Zakończenie:** model zapisany; po ponownym wczytaniu daje identyczne przewidywania na train; raport kompletny; `train.py` nie odwołuje się do `validation.csv`.

## Z3. Klasyfikacja walidacji (krok 6)

- **Rezultat:** `src/predict.py`, `results/predictions.csv` (`message_id`, `prediction`).
- **Poprawiam sam:** format pliku, kolejność kolumn, kodowanie.
- **Konsultuję:** brakujące lub zdublowane `message_id`, błąd wczytania modelu wymagający ponownego uczenia.
- **Zakończenie:** 60 wierszy, zbiór `message_id` identyczny z walidacją, wartości tylko `spam`/`ham`; skrypt wczytuje wyłącznie kolumny `message_id` i `text`, wywołuje tylko `predict` (bez `fit`).

## Z4. Ocena (kroki 7–8)

- **Rezultat:** `src/evaluate.py`, `results/evaluation.md`, `results/errors.csv`.
- **Zawartość raportu:** macierz pomyłek dla 60 i 54 wiadomości; recall spamu „x/20 (y%)” i „x/14 (y%)”; odsetek fałszywych alarmów „x/40 (y%)” w obu wariantach; wynik „zawsze ham”; różnica recall 60 vs 54 z komentarzem; odwołanie do tabeli niewiadomych z `plan.md` §5. `errors.csv`: `message_id`, etykieta, przewidywanie, temat, czy niemal kopia.
- **Poprawiam sam:** błędy rachunkowe w samej ocenie (macierze nie sumują się do 60/54, miary niezgodne z macierzą, zły baseline).
- **Konsultuję:** **każdy** problem wskazujący na błąd w Z1–Z3 (np. wszystkie przewidywania = ham) – poprawka po zobaczeniu wyniku musi być decyzją użytkownika i zostać opisana; interpretację wyników w komentarzu.
- **Zakończenie:** sumy macierzy = 60 i 54, miary zgodne z macierzami, wszystkie 6 niemal kopii znalezione w walidacji, ocena wykonana raz.

## Z5. Odtworzenie i podsumowanie

- **Rezultat:** potwierdzenie odtwarzalności, sekcja „Odstępstwa od planu i ograniczenia” na końcu `results/evaluation.md`, krótka instrukcja uruchomienia (kolejność 4 skryptów).
- **Ograniczenia zaakceptowane do tej sekcji:**
  - z Z1 (`results/data_check.md` §6): `<wink>` itp. usuwane jak znaczniki; tekst japoński jako całe frazy; znaki U+0080–U+009F; symbole spoza ASCII nie są tokenami; długie losowe ciągi w słowniku;
  - z Z2 (`results/train_report.md` §7): słowa z adresów/URL wśród najsilniejszych; ślad anonimizacji `zzzz@spamassassin.taint.org` (6 spamów, 0 hamów w train); rzadkie słowa wśród najsilniejszych (skutek zliczeń); słabe sprawdzenie proporcji klas na train;
  - z Z3 (podsumowanie `predict.py`): 15,4% tokenów walidacji spoza słownika train jest pomijanych; decyzje bardzo pewne (min. |margines| 8,24), ale prawdopodobieństwa Bayesa przesadzone – oceniana tylko decyzja; proporcja klas nie zmienia żadnej decyzji także na walidacji (żaden |margines| < log 2).
- **Poprawiam sam:** brakującą kolejność/ścieżki w instrukcji.
- **Konsultuję:** jakąkolwiek różnicę wyników przy ponownym uruchomieniu.
- **Zakończenie:** po usunięciu `models/` i `results/` i uruchomieniu skryptów od zera pliki wynikowe są identyczne; projekt gotowy do commita przez użytkownika.

---

## Uzasadnienie wielkości zleceń

- **Jedno zlecenie = jeden skrypt + jeden sprawdzalny plik wynikowy.** Wynik (raport/CSV) da się przejrzeć w kilka minut i ocenić bez czytania całego kodu. Skrypty mają po kilkadziesiąt–150 linii.
- **Granice zleceń pokrywają się z krokami planu i granicą danych.** Z1–Z2 używają tylko train, więc błędy można tam poprawiać swobodnie. Z3 i Z4 są rozdzielone, żeby było widać, że klasyfikacja odbyła się bez etykiet, a ocena jest jednorazowa.
- **Większe zlecenia** (np. Z1+Z2 albo Z3+Z4) utrudniłyby przegląd i pozwoliłyby błędowi przetwarzania przejść niezauważony aż do oceny – wtedy poprawka byłaby już strojeniem.
- **Mniejsze zlecenia** (np. samo `preprocess.py` bez `check_data.py`) nie miałyby własnego sprawdzalnego rezultatu – przetwarzanie weryfikuje dopiero raport z Z1 – a każde zatrzymanie i akceptacja to dodatkowy koszt.
- **Z0 i Z5 są celowo małe:** Z0 ustala środowisko, zanim powstanie kod, a Z5 sprawdza całość dopiero, gdy wszystkie części są zaakceptowane.
