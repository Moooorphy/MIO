# Ocena na walidacji (kroki 7–8)

Wygenerowano przez `src/evaluate.py` z `results/predictions.csv` (model z `models/model.joblib`, uczony wyłącznie na train). Ocena jednorazowa – model nie jest zmieniany po zobaczeniu wyników.

## 1. Kontrola połączenia

| Sprawdzenie | Wynik |
|---|---|
| każda wiadomość walidacji ma przewidywanie | **OK** |
| 6 niemal kopii jest w walidacji | **OK** |
| niemal kopie mają etykietę spam | **OK** |
| macierze sumują się do 60 i 54 | **OK** |

## 2. Macierz pomyłek – cała walidacja (60 wiadomości)

| etykieta \ przewidywanie | spam | ham | razem |
|---|---|---|---|
| spam | 19 | 1 | 20 |
| ham | 1 | 39 | 40 |

## 3. Macierz pomyłek – bez 6 niemal kopii (54 wiadomości)

| etykieta \ przewidywanie | spam | ham | razem |
|---|---|---|---|
| spam | 13 | 1 | 14 |
| ham | 1 | 39 | 40 |

## 4. Miary

*Recall spamu* = część spamu wykryta przez model; *odsetek fałszywych alarmów* = część hamu oznaczona jako spam. Obie nie zależą od proporcji klas.

| Wariant | Rozwiązanie | Recall spamu | Fałszywe alarmy |
|---|---|---|---|
| 60 wiad. | model | 19/20 (95,0%) | 1/40 (2,5%) |
| 60 wiad. | „zawsze ham” | 0/20 (0,0%) | 0/40 (0,0%) |
| 54 wiad. | model | 13/14 (92,9%) | 1/40 (2,5%) |
| 54 wiad. | „zawsze ham” | 0/14 (0,0%) | 0/40 (0,0%) |

## 5. Wpływ niemal kopii

- Recall spamu: 60 wiad. 95,0% vs 54 wiad. 92,9% – różnica +2,1 pp.
- Same niemal kopie: wykryte 6/6 (100,0%); pozostały spam: wykryty 13/14 (92,9%).
- Plan §5: duża różnica oznaczałaby, że wynik na całej walidacji jest zawyżony przez wiadomości prawie identyczne z treningowymi.
- **Interpretacja:** różnica wynika z niemal kopii wykrytych w komplecie (6/6) i jest niewielka; przy 14 spamach jedna wiadomość zmienia recall o 7,1 pp, więc precyzja obu liczb jest niska. Rzetelny opis: model wykrył 13 z 14 spamów niebędących kopiami treningowych.

## 6. Lista pomyłek

Pomyłek: 2 (pełna lista: `results/errors.csv`).

| message_id | etykieta | przewidywanie | temat | niemal kopia |
|---|---|---|---|---|
| 017f0817d4c92951 | spam | ham | Newsletter Coach'Invest - Septembre 2002 | nie |
| 34cde469d0c4292e | ham | spam | [ILUG] Got me a crappy laptop | nie |

## 7. Analiza pomyłek (bez zmian modelu i przewidywań)

Margines = log P(spam|x) − log P(ham|x): dodatni → spam. Składa się z wpływu proporcji klas (log(1/3) − log(2/3) = -0,69) i sumy wkładów słów: liczba wystąpień × [log P(w|spam) − log P(w|ham)]. Słowa spoza słownika train nie mają wkładu.

Udział tokenów spoza słownika w wiadomościach walidacji: średnio 12,3%, mediana 11,9%.

### 017f0817d4c92951 – etykieta spam, model ham

Temat: Newsletter Coach'Invest - Septembre 2002

- Tokenów: 1731, spoza słownika: 1037 (59,9%); znanych różnych słów: 163.
- Margines: -63,05 (proporcja klas -0,69, słowa za spamem +238,08, słowa za hamem -300,44).
- Najczęstsze słowa spoza słownika: `en` ×36, `des` ×33, `le` ×28, `pour` ×26, `à` ×22, `vous` ×17, `coach` ×16, `sur` ×16, `coachinvest` ×15, `une` ×12, `ou` ×11, `savoir` ×11.
- Słowa najmocniej za spamem: `et` ×37 (+29,77), `contact` ×11 (+25,99), `invest` ×15 (+18,15), `plus` ×12 (+15,79), `e` ×10 (+14,37), `mail` ×12 (+12,60), `un` ×16 (+10,53), `est` ×12 (+9,66), `sites` ×3 (+9,32), `internet` ×8 (+6,92).
- Słowa najmocniej za hamem: `la` ×29 (-43,44), `d` ×34 (-40,00), `l` ×40 (-32,19), `de` ×102 (-17,97), `les` ×28 (-16,29), `html` ×8 (-14,23), `01` ×6 (-11,81), `com` ×21 (-10,77), `2002` ×4 (-6,04), `entrepreneur` ×5 (-4,94).
- **Wniosek:** udział słów spoza słownika jest 4,9× wyższy niż średnio – model widzi tylko niewielką część tekstu, a decyzję podejmują słowa znane przypadkiem.

### 34cde469d0c4292e – etykieta ham, model spam

Temat: [ILUG] Got me a crappy laptop

- Tokenów: 140, spoza słownika: 26 (18,6%); znanych różnych słów: 75.
- Margines: +13,01 (proporcja klas -0,69, słowa za spamem +38,33, słowa za hamem -24,63).
- Najczęstsze słowa spoza słownika: `winblows` ×4, `nix` ×2, `connecting` ×2, `pier` ×2, `crappy` ×1, `cs100` ×1, `earliest` ×1, `400mb` ×1, `hd` ×1, `win3` ×1, `funny` ×1, `gonna` ×1.
- Słowa najmocniej za spamem: `floppy` ×2 (+5,02), `drive` ×1 (+3,67), `pentium` ×1 (+2,31), `transfer` ×1 (+2,06), `this` ×3 (+1,82), `laptop` ×1 (+1,82), `for` ×4 (+1,61), `ie` ×3 (+1,50), `easy` ×1 (+1,26), `serial` ×1 (+1,21).
- Słowa najmocniej za hamem: `but` ×3 (-2,56), `got` ×2 (-2,22), `it` ×4 (-1,84), `was` ×2 (-1,71), `i` ×6 (-1,55), `hey` ×1 (-1,27), `that` ×2 (-1,22), `its` ×1 (-0,95), `what` ×2 (-0,94), `would` ×1 (-0,89).
- Słowo z tagu listy w temacie: `ilug` ×3, wkład +1,13 (miejsce 11 z 75 w kolejności „za spamem”; margines bez niego: +11,88).
- **Wniosek:** słowa z tagu listy **nie przesądzają** o decyzji (bez nich wynik ten sam).

## 8. Odstępstwa od planu i ograniczenia

### Odstępstwa od `plan.md` (wszystkie przyjęte przed oceną na walidacji)

1. **Zliczenia słów zamiast TF-IDF.** Przy znormalizowanym TF-IDF i domyślnym wygładzaniu (alpha = 1) wygładzanie stanowiło ok. 93% mianownika w klasie spam (próba na train: tylko 52/60 spamu wykryte na danych uczących). Słownik nadal dopasowany wyłącznie na train.
2. **Podkreślenie `_` rozdziela słowa** (decyzja w Z1, przed uczeniem): `_Ian` → `ian`, `perl_programmers` → `perl` · `programmers`.
3. **Usuwanie `<…>` obejmuje tylko znaczniki HTML** (szczegół wykonania reguły): adresy `<jan@host>` i `<http://…>` zostają jako słowa (`results/data_check.md` §3).
4. **Lista 6 niemal kopii** (`near_duplicates.csv`, poza `data/`) przeniesiona z analizy z etapu planowania: spamy walidacyjne o podobieństwie cosinusowym TF-IDF ≥ 0,8 do spamu z train.
5. **Analizy dodatkowe bez wpływu na model:** marginesy decyzji (train i walidacja) oraz analiza pomyłek (§7).

### Ograniczenia

*Przetwarzanie tekstu* (szczegóły: `results/data_check.md` §6):
- wstawki typu `<wink>` usuwane jak znaczniki HTML;
- tekst japoński bez spacji daje całe frazy jako jeden token;
- znaki U+0080–U+009F (źle odkodowane apostrofy) – wpływ pomijalny;
- symbole spoza ASCII (`☆`, `£`, `！`) nie są tokenami;
- długie losowe ciągi ze spamu trafiają do słownika jako jednorazowe słowa.

*Model* (szczegóły: `results/train_report.md` §7):
- słowa z adresów/URL (np. `freshrpms`, `sourceforge`, `newsisfree`) są wśród najsilniejszych – model częściowo rozpoznaje źródło wiadomości, a nie treść;
- ślad anonimizacji korpusu: adres `zzzz@spamassassin.taint.org` występuje tylko w spamie z train;
- rzadkie słowa wśród najsilniejszych – skutek zliczeń (słowo powtórzone w jednej wiadomości dostaje dużą wagę);
- sprawdzenie proporcji klas na train jest słabe – decyzje na danych uczących są daleko od granicy.

*Walidacja i dane*:
- 15,4% tokenów walidacji nie występuje w słowniku train i nie wpływa na decyzję (dla spamu po francusku znacznie więcej, §7);
- decyzje są bardzo pewne (najmniejszy |margines| 8,24; poniżej log 2 = 0,69: 0), ale prawdopodobieństwa Bayesa są przesadzone – oceniana jest tylko decyzja; proporcja klas 1/3 vs 1/2 nie zmieniłaby żadnej odpowiedzi;
- mała próbka: jedna wiadomość to 5,0 pp recall (60 wiad.), 7,1 pp (54 wiad.) i 2,5 pp fałszywych alarmów;
- ham pochodzi wyłącznie z `easy_ham` – wynik dla hamu może być optymistyczny;
- mały, historyczny zbiór (2002) – wynik nie przenosi się na współczesną pocztę (plan §1).

### Wnioski na przyszłość (niezastosowane – walidacja jest już wykorzystana)

1. Każdą zmianę modelu sprawdzać na **nowym, nieużywanym zbiorze testowym** – walidacja została już obejrzana, więc dalsze poprawki na niej byłyby strojeniem.
2. Wiadomości z dużym udziałem słów spoza słownika (np. w innym języku) oznaczać jako **niepewne** zamiast rozstrzygać – decyzja zapada wtedy na przypadkowo znanych słowach (przykład: spam po francusku, §7).
3. **Więcej danych uczących**, także trudniejszego hamu i wiadomości nieangielskich – przy 60 spamach słowa tematyczne (np. sprzęt: `floppy`, `drive`, `pentium`) przypadkowo wiążą się ze spamem (fałszywy alarm, §7).
4. Usunąć ślady przygotowania korpusu (`zzzz@spamassassin.taint.org`) i rozważyć pominięcie nazw serwerów w adresach, żeby model uczył się treści, a nie źródła wiadomości.
