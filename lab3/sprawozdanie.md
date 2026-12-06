# Lab 3 – Od planu do działającej implementacji

Repozytorium: https://github.com/Moooorphy/MIO/tree/master/lab3

Claude Code Opus 5.5 with high effort.

Sesja: [sesje/sesja-1.jsonl](sesje/sesja-1.jsonl)

## 1. Delegacja

Przed implementacją agent zaproponował podział na zlecenia Z0–Z5 z zasadami (co poprawia sam, kiedy pyta, kiedy kończy). Zapisał to w plan_implementacji.md, a ja zaakceptowałem. Główne zlecenie:

> Plan implementacji jest ok. Zacznij od Z0. Pamiętaj że data/ i plan.md jest nieedytowalne. Jeżeli coś będzie wymagało zmiany planu zapytaj mnie.

Korekty w trakcie: decyzja o `_` w Z1, analiza pomyłek po Z4 (bez zmiany modelu), instrukcja uruchomienia przeniesiona do README.

## 2. Organizacja pracy

**Podział:** jedno zlecenie jeden skrypt i jeden raport do przejrzenia. Z1–Z2 używają tylko train, Z3 czyta z walidacji sam tekst, etykiety pojawiają się dopiero w Z4. Błędy wychodzą więc przed oceną, kiedy ich poprawienie nie jest strojeniem.

**Feedback:** w projekcie nie było testów, więc agent po każdej zmianie uruchamiał skrypt i sprawdzał wynik. 
- czy dane się zgadzają,
- czy model po zapisaniu i ponownym wczytaniu daje te same odpowiedzi,
- czy jest 60 przewidywań, a tabele pomyłek sumują się do 60 i 54,
- czy po uruchomieniu wszystkiego od nowa wychodzi to samo.

## 3. Moment wykorzystania feedbacku

W Z1 raport z check_data.py pokazał 91 tokenów z podkreśleniem (np. _ian, perl_programmers_are_so_cute), czyli ian i _ian byłyby różnymi słowami. Agent nie zmienił reguły sam, tylko zapytał. Wybrałem rozdzielanie słów na `_`. Po ponownym uruchomieniu tokenów z `_` było 0, a słownik zmalał z 7 818 do 7 748 słów. Decyzja zapadła przed uczeniem.

## 4. Rezultat i ograniczenia

| Plik | Za co odpowiada |
|---|---|
| src/preprocess.py | czyszczenie tekstu (HTML, encje, małe litery) i tokenizacja |
| src/check_data.py | kontrola danych z manifestem i reguł tokenizacji na train |
| src/train.py | uczenie (zliczenia słów + naiwny Bayes), zapis do models/model.joblib |
| src/predict.py | klasyfikacja walidacji bez etykiet - results/predictions.csv |
| src/evaluate.py | miary, analiza pomyłek, ograniczenia - results/evaluation.md |
| near_duplicates.csv | 6 spamów walidacyjnych prawie identycznych z treningowymi |
| README.md | instrukcja uruchomienia i lokalizacje wyników |

**Wynik** evaluation.md: recall spamu 19/20 (95%), fałszywe alarmy 1/40 (2,5%); bez niemal kopii 13/14 (92,9%); „zawsze ham”: 0% i 0%. Przepuszczony spam jest po francusku (model zna mniej niż połowę słów), fałszywy alarm to mail o sprzęcie (floppy, drive kojarzą się w train ze spamem).

**Odstępstwa od planu** (przed oceną):
- zliczenia słów zamiast TF-IDF, bo przy TF-IDF wygładzanie zagłuszało dane (na train tylko 52/60 spamów),
- `_` rozdziela słowa,
- z <…> usuwane są tylko znaczniki HTML, adresy zostają.

**Ograniczenia** 
- Wśród najsilniejszych słów są słowa z adresów i URL-i (freshrpms, sourceforge, newsisfree). Model częściowo rozpoznaje więc źródło wiadomości, a nie tylko treść.
- Został ślad anonimizacji korpusu: adres zzzz@spamassassin.taint.org występuje tylko w spamie.
- 15,4% słów walidacji nie występuje w słowniku train, więc nie wpływa na decyzję. W spamie po francusku takich słów jest prawie 60%.
- Próbka jest mała: jedna wiadomość zmienia recall o 5 pp (60 wiadomości) lub o 7,1 pp (54 wiadomości), a odsetek fałszywych alarmów o 2,5 pp.
- Ham pochodzi tylko z easy_ham, więc wynik dla hamu może być optymistyczny.
- Zbiór jest mały i historyczny (2002), więc wyniku nie można przenieść na współczesną pocztę.
- Walidacja jest już wykorzystana, więc kolejne zmiany modelu trzeba sprawdzać na nowym zbiorze testowym.