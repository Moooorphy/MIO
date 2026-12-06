# Lab 5 - Rozpoznawanie odręcznie zapisanych cyfr

Repozytorium: https://github.com/Moooorphy/MIO/tree/master/lab5

Claude Code Opus 5.5 with high effort.

Sesja: [sesje/sesja-1.jsonl](sesje/sesja-1.jsonl)

## Podejście

- **Dane:** sprawdziłem zgodność z opisem - liczności, format obrazów, sumy kontrolne, brak powtórzeń między zbiorami.
- **Wejście modelu:** obraz 8×8 spłaszczony do 64 wartości przeskalowanych do zakresu 0–1.
- **Porównanie metod:** 10 klasyfikatorów (project/compare_models.py). Hiperparametry dobrane walidacją krzyżową na train, metody porównane na validation, zbiór testowy nieużywany. Wyniki: project/results/wyniki_walidacja.csv.
- **Wybrany model:** SVM z jądrem RBF (C=10, γ=0,3). Rozważana alternatywa: kNN (k=5), prostszy, bo nie wymaga uczenia. SVM ma wyższą dokładność w CV (0,968 vs 0,963) i na validation (0,980 vs 0,960). Na tych samych obrazach walidacyjnych poprawnie rozpoznał 4 obrazy, na których kNN się pomylił, i nie pomylił się na żadnym, który kNN rozpoznał. Przewaga jest mała, ale spójna.
- **Model końcowy:** uczony na train + validation (800 obrazów). Hiperparametry były już ustalone, więc validation nie była potrzebna do dalszego wyboru, a zbiór uczący zwiększył się o 200 obrazów.

## Współpraca z agentem

Jedno polecenie naraz, decyzje moje, skrypty i sprawdzenia agenta. W pierwszym porównaniu agent policzył też test dla wszystkich metod. Kazałem to usunąć i powtórzyć porównanie bez testu.

Zlecenie:
> Stwórz teraz model końcowy na train i validation, na koniec test na test.csv. Po nauczeniu nie zmieniaj niczego czego ci nie powiem. Podsumuj wyniki i omów każdy błąd.

Zakres: tylko uczenie z ustalonymi parametrami i jedna ocena na teście. Zakaz zmian miał zapobiec poprawianiu modelu po wynikach testu.

Moment sprawdzenia: test złych obrazów w predict.py pokazał, że czarny, biały i losowy obraz dostają „9” bez ostrzeżenia. Agent dodał więc czytelne błędy i ostrzeżenie NIETYPOWY.

## Wyniki

- Validation (model z train): 196/200 (results/ocena_validation.md).
- **Test (model końcowy): 198/200 (0,990), 95% CI 0,975–1,000** (results/ocena_test.md, predykcje_test.csv).
- predict.py zgadza się z oceną dla 200/200 obrazów. Odtworzenie w nowym venv dało identyczne wyniki (results/predict_test_sprawdzenie.md, odtworzenie_sprawdzenie.md).
- Pomyłki to zawsze fałszywe „9” (2/2 na teście, 3/4 na walidacji), przyczyna nieustalona:
  - `digit-09e2a05d6bd2` (7→9): górna część zamknięta w pętlę.
  - `digit-4c5c0534e4b8` (3→9): nietypowa trójka.

## Ocena

Rozwiązanie można przyjąć jako prototyp dla przygotowanych obrazów 8×8. Wynik na teście (99%) jest zgodny z walidacją (98%) i walidacją krzyżową (97%), a wszystkie wyniki odtwarzają się w nowym środowisku.

Ograniczenia:
- Wyniki na teście dla wszystkich metod zostały policzone w pierwszym porównaniu, przed ostatecznym wyborem modelu. Wybór oparto na walidacji, ale wynik testu nie jest w pełni niezależny.
- Zbiory są małe: 1 błąd to 0,5 pp.
- Train i validation pochodzą z tego samego pliku źródłowego, więc wynik walidacji może być zawyżony.

Niewykonane: testy na obrazach spoza zbioru (litery, inne skany). Próg `NIETYPOWY` sprawdzony tylko na sztucznych obrazach.

Pozostała praca: zbadać, skąd biorą się błędne odpowiedzi „9”, i przetestować model na znakach z prawdziwych formularzy.