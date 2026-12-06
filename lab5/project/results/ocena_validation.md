# Ocena modelu SVM RBF na zbiorze `validation`

- Model: SVC {'kernel': 'rbf', 'C': 10, 'gamma': 0.3}, uczony na: train (600 obrazów)
- Liczba obrazów: 200
- Dokładność: 0.980 (196/200), 95% przedział bootstrap: 0.960-0.995
- Błędy: 4
- Obrazy nietypowe (odległość do najbliższego obrazu uczącego > 2.62): 0
- Odległość do najbliższego obrazu uczącego: mediana 1.15, max 2.37; poprawne średnio 1.18, błędne średnio 1.64
- Wynik dla każdego obrazu: `predykcje_validation.csv`

## Miary dla klas

```
              precision    recall  f1-score   support

           0      1.000     1.000     1.000        20
           1      1.000     0.950     0.974        20
           2      1.000     0.950     0.974        20
           3      1.000     1.000     1.000        20
           4      1.000     0.950     0.974        20
           5      1.000     0.950     0.974        20
           6      0.952     1.000     0.976        20
           7      1.000     1.000     1.000        20
           8      1.000     1.000     1.000        20
           9      0.870     1.000     0.930        20

    accuracy                          0.980       200
   macro avg      0.982     0.980     0.980       200
weighted avg      0.982     0.980     0.980       200
```

## Macierz pomyłek (wiersze = prawda, kolumny = predykcja)

```
    0   1   2   3   4   5   6   7   8   9
0  20   0   0   0   0   0   0   0   0   0
1   0  19   0   0   0   0   0   0   0   1
2   0   0  19   0   0   0   0   0   0   1
3   0   0   0  20   0   0   0   0   0   0
4   0   0   0   0  19   0   1   0   0   0
5   0   0   0   0   0  19   0   0   0   1
6   0   0   0   0   0   0  20   0   0   0
7   0   0   0   0   0   0   0  20   0   0
8   0   0   0   0   0   0   0   0  20   0
9   0   0   0   0   0   0   0   0   0  20
```

## Pomyłki

### digit-09435dfabf79: prawda 1, predykcja 9, odległość 1.59

```
    ..@@++      
    ==@@%%      
  --@@@@%%      
      ::@@==    
        ####    
        ..@@--  
      ::--@@##  
      **@@@@%%  
```

### digit-482b447dae2f: prawda 2, predykcja 9, odległość 1.80

```
    --@@##..    
    ####++##    
    **++  ##::  
    ::##  **++  
          **==  
        ::@@::  
    ..==##%%    
    ==@@@@@@@@::
```

### digit-8f06f1bfc4f7: prawda 5, predykcja 9, odległość 1.55

```
      **##**--  
    ++##--::..  
    @@**@@%%..  
  ::@@++::**--  
          ++::  
        ::++    
      ==%%..    
      ##::      
```

### digit-542e2b56f1d7: prawda 4, predykcja 6, odległość 1.62

```
    ##::        
    ##==        
    @@--        
    %%==        
  ..@@::%%..    
  ..@@++##**    
  --@@@@@@@@%%  
    ==::--@@==  
```

