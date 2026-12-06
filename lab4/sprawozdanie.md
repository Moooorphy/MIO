# Lab 4 – Przegląd i odbiór rozwiązania

Repozytorium: https://github.com/Moooorphy/MIO/tree/master/lab4

Claude Code Opus 5.5 with high effort.

Sesja: [sesje/sesja-1.jsonl](sesje/sesja-1.jsonl)

## 1. Cel i oceniany rezultat

Oceniany jest prototyp z Lab 3: lokalny klasyfikator, który z tekstu wiadomości zwraca spam albo ham. Plan: [lab2/sprawozdanie.md](../lab2/sprawozdanie.md), delegacja: [lab3/sprawozdanie.md](../lab3/sprawozdanie.md) i [plan_implementacji.md](../lab3/project/plan_implementacji.md), projekt: [lab3/project](../lab3/project/).

Najważniejsze uzgodnione zachowania:
- słownik i model uczone tylko na train, walidacja tylko do jednorazowej oceny,
- zapisany model używany do przewidywania bez ponownego uczenia,
- przewidywania porównywane z etykietami tych samych wiadomości (po `message_id`), miary dla 60 i 54 wiadomości,
- cały przebieg uruchamia się według README.

## 2. Ustalenia code review

Pełny przegląd: [code_review.md](code_review.md). Nie znaleziono błędu, który zmieniałby przewidywania albo miary.

**Błędy:**
- **B1 (wysoka waga):** bez folderu `results/` skrypty `check_data.py` i `train.py` kończyły się `FileNotFoundError`. Folder tworzył tylko `predict.py` (`OUT.parent.mkdir`). Agent odtworzył błąd na kopii projektu bez folderów. W Lab 3 tego nie wykryto, bo folder istniał od Z0, a test „od zera” w Z5 usuwał tylko pliki (`Get-ChildItem ... -File | Remove-Item`), a raport opisał to jako usunięcie folderów.
- **B2:** wstęp README pochodził z Lab 2 („nie zawiera kodu, modelu…”).
- **B3:** adresy z linków HTML (`href`) znikają razem ze znacznikami, czego nie opisano w odstępstwach (2 wiadomości w train, 3 w walidacji).
- **B4 (formalny):** `check_data.py` i `predict.py` wczytują całe wiersze walidacji, choć z etykiet nie korzystają – brak przecieku.

**Podejrzenia (bez skutku na danych projektu):** model wczytuje się tylko przez skrypty z `src/` (P1), reguła znaczników może objąć kilka linii (P2), część wniosków w raportach wpisana na sztywno (P3), brak zabezpieczeń w `evaluate.py` (P4), słabe kontrole `$`/`!` (P5).

## 3. Zgodność z celem i dowody

| Wymagane zachowanie | Wynik z Lab 3 | Co potwierdza | Czego nie obejmuje |
|---|---|---|---|
| Dane bez zmian, podział zachowany | [data_check.md](../lab3/project/results/data_check.md) §1: SHA-256 i liczebności zgodne z manifestem | pliki są nienaruszone | – |
| Uczenie tylko na train | [train_report.md](../lab3/project/results/train_report.md) §1: słownik 7 748 z train; `train.py` nie odwołuje się do walidacji | brak udziału walidacji w uczeniu | ślad anonimizacji `zzzz` i adresy w słowach (ograniczenie) |
| Zapisany model bez ponownego uczenia | `train_report.md` §1: „po ponownym wczytaniu przewidywania identyczne: tak”; [predictions.csv](../lab3/project/results/predictions.csv): 60 przewidywań z `predict.py` (tylko `joblib.load` + `predict`) | model z pliku daje te same odpowiedzi | wczytanie poza skryptami z `src/` (P1) |
| Porównanie po `message_id`, miary 60/54 | [evaluation.md](../lab3/project/results/evaluation.md) §1–4: macierze sumują się do 60 i 54; 19/20, 1/40; 13/14, 1/40 | miary zgodne z planem i macierzami | precyzja przy małej próbce (1 pomyłka = 5–7 pp) |
| Uruchomienie według README | sprawdzenie z Lab 3 (Z5) przy istniejących folderach | powtarzalność wyników | uruchomienie bez folderów – tu wyszedł błąd B1 |

**Kluczowy dowód – użycie zapisanego modelu bez uczenia.** `predict.py` tylko wczytuje `models/model.joblib` i wywołuje `predict`, bez `fit`. Po ponownym wczytaniu model daje na train dokładnie te same odpowiedzi, a po poprawce B1 świeże uruchomienie dało `predictions.csv` identyczny co do bajtu. Skoro model wczytany z pliku daje te same przewidywania, to klasyfikacja korzysta z zapisanego modelu i nie trzeba go uczyć od nowa. Wymaganie uznaję za spełnione w zakresie uruchamiania według README; użycia modelu z innego miejsca niż `src/` ten dowód nie obejmuje.

## 4. Decyzja

**Poprawka przed przyjęciem, potem przyjęcie w uzgodnionym zakresie.** B1 łamał kryterium z delegacji („uruchomienie od zera daje to samo”), więc zleciłem poprawkę B1 i przy okazji B2. Poprawka nie zmienia metody: skrypty tworzą folder wyników, jeśli go brakuje.

Skutek poprawki sprawdzono w [test_readme.md](test_readme.md): przewidywania zapisane przed uruchomieniem, potem usunięcie `models/` i `results/` i polecenia z README. Wszystkie 4 skrypty kończą się kodem 0, 5 plików w `results/` jest identycznych co do bajtu z Lab 3, sprawdziło się 10/10 przewidywań. Nowy `model.joblib` różnił się bajtowo (pole `_stop_words_id`), ale merytorycznie był identyczny, więc przywróciłem oryginał z gita.

**Pozostające ograniczenia:**
- B3, B4 i podejrzenia P1–P5 nie zostały poprawione, opisane jako ograniczenia,
- test korzystał z istniejącego `.venv`, instalacji na czystej maszynie nie sprawdzono; brak testów automatycznych,
- porównywanie sumy kontrolnej pliku modelu nie dowodzi powtarzalności – trzeba porównywać przewidywania,
- zbiór jest mały i historyczny, walidacja jest już wykorzystana, więc przyjęcie prototypu nie oznacza gotowości do obsługi prawdziwej poczty.
