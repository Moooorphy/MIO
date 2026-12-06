# Ocena modelu SVM RBF na zbiorze `test`

- Model: SVC {'kernel': 'rbf', 'C': 10, 'gamma': 0.3}, uczony na: train + validation (800 obrazów)
- Liczba obrazów: 200
- Dokładność: 0.990 (198/200), 95% przedział bootstrap: 0.975-1.000
- Błędy: 2
- Obrazy nietypowe (odległość do najbliższego obrazu uczącego > 2.97): 0
- Odległość do najbliższego obrazu uczącego: mediana 1.25, max 2.02; poprawne średnio 1.24, błędne średnio 1.86
- Wynik dla każdego obrazu: `predykcje_test.csv`

## Miary dla klas

```
              precision    recall  f1-score   support

           0      1.000     1.000     1.000        20
           1      1.000     1.000     1.000        20
           2      1.000     1.000     1.000        20
           3      1.000     0.950     0.974        20
           4      1.000     1.000     1.000        20
           5      1.000     1.000     1.000        20
           6      1.000     1.000     1.000        20
           7      1.000     0.950     0.974        20
           8      1.000     1.000     1.000        20
           9      0.909     1.000     0.952        20

    accuracy                          0.990       200
   macro avg      0.991     0.990     0.990       200
weighted avg      0.991     0.990     0.990       200
```

## Macierz pomyłek (wiersze = prawda, kolumny = predykcja)

```
    0   1   2   3   4   5   6   7   8   9
0  20   0   0   0   0   0   0   0   0   0
1   0  20   0   0   0   0   0   0   0   0
2   0   0  20   0   0   0   0   0   0   0
3   0   0   0  19   0   0   0   0   0   1
4   0   0   0   0  20   0   0   0   0   0
5   0   0   0   0   0  20   0   0   0   0
6   0   0   0   0   0   0  20   0   0   0
7   0   0   0   0   0   0   0  19   0   1
8   0   0   0   0   0   0   0   0  20   0
9   0   0   0   0   0   0   0   0   0  20
```

## Pomyłki

### digit-09e2a05d6bd2: prawda 7, predykcja 9, odległość 1.78

```
      ==**##%%..
    --@@++++@@::
    ##..  ++##  
  ..%%  ..%%::  
  ::==  ++**    
      ..%%::    
      ==##      
      ##--      
```

### digit-4c5c0534e4b8: prawda 3, predykcja 9, odległość 1.94

```
      --%%**    
  ::**@@**@@..  
  %%@@--::@@..  
  ::::  %%**    
      --@@++    
    ....::%%--  
    **%%==**##  
      ==%%@@**  
```

