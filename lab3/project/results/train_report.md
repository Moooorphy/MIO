# Raport z uczenia (kroki 3–5)

Wygenerowano przez `src/train.py`. Wszystko liczone wyłącznie na `train.csv` (180 wiad.: 120 ham, 60 spam).

## 1. Model

- Reprezentacja: zliczenia słów (`CountVectorizer`, przetwarzanie z `src/preprocess.py`), słownik: **7 748 słów** (wszystkie słowa z train).
- Model: `MultinomialNB` z ustawieniami domyślnymi: alpha = 1, proporcja klas z train: ham 0,667, spam 0,333.
- Zapis: `models/model.joblib` (scikit-learn 1.9.1); po ponownym wczytaniu przewidywania na train identyczne: **tak**.

## 2. Kontrolnie: wynik na danych uczących

To nie jest ocena modelu (model widział te wiadomości) – sprawdza tylko, czy uczenie przebiegło poprawnie.

| | przewidziany spam | przewidziany ham |
|---|---|---|
| spam (60) | 60 | 0 |
| ham (120) | 0 | 120 |

Spam wykryty: 60/60, ham oznaczony jako spam: 0/120 (próba przed implementacją, z nieco innymi regułami: 60/60 i 0/120).

## 3. Top 20 słów wskazujących na spam

Miara: log P(w|spam) − log P(w|ham) z wyuczonego modelu (dodatnia = słowo typowe dla spamu). „Ile razy bardziej” = exp(|miara|). Kolumny „z tym słowem” = liczba wiadomości train zawierających słowo. Uwagi: *tag listy* – słowo z tagu w nawiasach w temacie (np. `[ILUG]`); *adres/URL* – ≥50% wystąpień słowa w train pochodzi z adresów e-mail lub URL; *rzadkie* – słowo w ≤2 wiadomościach.

| # | Słowo | log P(w\|spam) − log P(w\|ham) | Ile razy bardziej | Spam z tym słowem (/60) | Ham z tym słowem (/120) | % wystąpień w adresach/URL | Uwagi |
|---|---|---|---|---|---|---|---|
| 1 | `membership` | +4,27 | 71,5× | 9 | 0 | 0% | – |
| 2 | `q` | +3,87 | 48,1× | 7 | 0 | 0% | – |
| 3 | `receive` | +3,67 | 39,1× | 15 | 0 | 0% | – |
| 4 | `drive` | +3,67 | 39,1× | 4 | 0 | 0% | – |
| 5 | `domain` | +3,61 | 36,9× | 3 | 0 | 9% | – |
| 6 | `bulk` | +3,41 | 30,2× | 3 | 0 | 0% | – |
| 7 | `lifetime` | +3,37 | 29,1× | 5 | 0 | 0% | – |
| 8 | `dollars` | +3,37 | 29,1× | 10 | 0 | 0% | – |
| 9 | `report` | +3,33 | 27,9× | 5 | 1 | 0% | – |
| 10 | `trading` | +3,25 | 25,7× | 3 | 0 | 0% | – |
| 11 | `names` | +3,20 | 24,6× | 6 | 0 | 0% | – |
| 12 | `cd` | +3,20 | 24,6× | 3 | 0 | 5% | – |
| 13 | `80` | +3,20 | 24,6× | 4 | 0 | 95% | adres/URL |
| 14 | `removal` | +3,16 | 23,5× | 10 | 0 | 0% | – |
| 15 | `sites` | +3,11 | 22,4× | 9 | 1 | 8% | – |
| 16 | `cash` | +3,11 | 22,4× | 7 | 0 | 5% | – |
| 17 | `da` | +3,06 | 21,2× | 1 | 0 | 0% | rzadkie (≤2 wiad.) |
| 18 | `zzzz` | +3,00 | 20,1× | 9 | 0 | 88% | adres/URL |
| 19 | `aid` | +3,00 | 20,1× | 3 | 0 | 100% | adres/URL |
| 20 | `special` | +2,94 | 19,0× | 13 | 1 | 0% | – |

## 4. Top 20 słów wskazujących na ham

Miara ujemna = słowo typowe dla hamu.

| # | Słowo | log P(w\|spam) − log P(w\|ham) | Ile razy bardziej | Spam z tym słowem (/60) | Ham z tym słowem (/120) | % wystąpień w adresach/URL | Uwagi |
|---|---|---|---|---|---|---|---|
| 1 | `xml` | -3,93 | 51,0× | 0 | 1 | 0% | rzadkie (≤2 wiad.) |
| 2 | `rpm` | -3,90 | 49,2× | 0 | 11 | 43% | – |
| 3 | `datapower` | -3,74 | 42,0× | 0 | 1 | 4% | rzadkie (≤2 wiad.) |
| 4 | `wrote` | -3,67 | 39,4× | 0 | 37 | 0% | – |
| 5 | `exmh` | -3,50 | 33,1× | 0 | 7 | 39% | – |
| 6 | `cvs` | -3,18 | 24,2× | 0 | 3 | 8% | – |
| 7 | `freshrpms` | -3,07 | 21,5× | 0 | 10 | 96% | adres/URL |
| 8 | `window` | -3,07 | 21,5× | 0 | 3 | 0% | – |
| 9 | `trying` | -3,02 | 20,6× | 0 | 13 | 0% | – |
| 10 | `sep` | -2,98 | 19,7× | 0 | 17 | 0% | – |
| 11 | `setup` | -2,98 | 19,7× | 0 | 5 | 0% | – |
| 12 | `newsisfree` | -2,93 | 18,8× | 0 | 19 | 100% | adres/URL |
| 13 | `clues` | -2,88 | 17,9× | 0 | 2 | 0% | rzadkie (≤2 wiad.) |
| 14 | `networks` | -2,88 | 17,9× | 0 | 3 | 0% | – |
| 15 | `redhat` | -2,88 | 17,9× | 0 | 12 | 79% | adres/URL |
| 16 | `sourceforge` | -2,88 | 17,9× | 0 | 9 | 95% | adres/URL |
| 17 | `https` | -2,83 | 17,0× | 0 | 14 | 100% | adres/URL |
| 18 | `py` | -2,78 | 16,1× | 0 | 5 | 0% | – |
| 19 | `kelly` | -2,72 | 15,2× | 0 | 1 | 0% | rzadkie (≤2 wiad.) |
| 20 | `man` | -2,72 | 15,2× | 0 | 11 | 0% | – |

## 5. Odniesienie do niewiadomych z planu (§5)

| Założenie | Wynik na train | Wniosek |
|---|---|---|
| Model nie opiera się na tagach list / adresach | top 20 spam: tag listy 0, adres/URL 3; top 20 ham: tag listy 0, adres/URL 5 | model częściowo opiera się na tagach/adresach – zgodnie z planem zostają, opisane jako ograniczenie |
| Rzadkie słowa nie dominują | rzadkie (≤2 wiad.) w top 20 spam: 1, w top 20 ham: 4 | rzadkie słowa występują wśród najsilniejszych – słownik zostaje pełny, opisane jako ograniczenie |
| Proporcja klas 1/3 nie zaniża recall | przy równej proporcji zmienia się 0 decyzji (ham→spam: 0, w tym prawdziwy spam: 0; spam→ham: 0) | na train proporcja klas nie wpływa na decyzje |

## 6. Eksperyment: równa proporcja klas (tylko train)

Ten sam model z `class_prior = [0.5, 0.5]` zamiast proporcji z train. Wynik służy tylko do opisu; zapisany model pozostaje bez zmian.

| | proporcja z train (1/3 spam) | równa proporcja |
|---|---|---|
| spam wykryty (/60) | 60 | 60 |
| ham jako spam (/120) | 0 | 0 |
| zmienione decyzje | – | 0 (ham→spam: 0, spam→ham: 0) |

Zmiana proporcji z 1/3 na 1/2 przesuwa margines decyzji (log P(spam|x) − log P(ham|x)) o log 2 = 0,69. Najmniejszy |margines| na train wynosi 2,21, mediana 94,7. Na danych uczących decyzje są tak pewne, że przesunięcie nie może niczego zmienić – sprawdzenie jest więc słabe: na nowych wiadomościach marginesy mogą być mniejsze.

## 7. Ograniczenia (bez zmian modelu, zgodnie z planem)

- **Słowa z adresów/URL wśród najsilniejszych:** `80`, `zzzz`, `aid`, `freshrpms`, `newsisfree`, `redhat`, `sourceforge`, `https`. Model rozpoznaje częściowo źródło wiadomości (serwery list i serwisów, z których pochodzi easy_ham), a nie tylko treść.
- **Anonimizacja korpusu:** adres `zzzz@spamassassin.taint.org` (odbiorca zanonimizowany przez autora korpusu) występuje w treści 6 spamów i 0 hamów z train, więc słowo `zzzz` niesie informację o sposobie przygotowania korpusu, a nie o spamie (w hamie `zzzz` pojawia się tylko w tagu `[zzzzteana]`, który daje inne słowo).
- **Rzadkie słowa wśród najsilniejszych:** `da`, `xml`, `datapower`, `clues`, `kelly`. Przy zliczeniach słowo powtórzone wiele razy w jednej wiadomości (np. temat jednego wątku) dostaje dużą wagę.
- **Sprawdzenie proporcji klas jest słabe:** na danych uczących wszystkie decyzje są daleko od granicy (§6).
