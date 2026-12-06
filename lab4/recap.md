# Lab 4 – recap: code review projektu z Lab 3

## Co zostało zrobione

1. **Code review projektu `lab3/project`** wobec planu z Lab 2, delegacji z Lab 3 (`plan_implementacji.md`) i zmian uzgodnionych podczas implementacji. Przegląd objął kod, model, README, przewidywania i wyniki sprawdzeń. Projekt nie był wtedy zmieniany, a uruchomienia odbywały się na kopii w katalogu tymczasowym.
2. **Uzupełnienie przeglądu.** Przy każdym ustaleniu jest skutek i podstawa: fragment kodu albo wynik sprawdzenia. Ustalenia są podzielone na:
   - 4 błędy (B1–B4),
   - 5 podejrzeń (P1–P5),
   - 3 uwagi (U1–U3).
   Do tego tabela zgodności z celem (14 wymagań: wynik z Lab 3 → co potwierdza → czego nie obejmuje) i tabela linków do wyników Lab 3.
3. **Poprawki B1 i B2 w `lab3/project`** (na polecenie, tylko te dwie):
   - **B1:** `check_data.py`, `train.py` i `evaluate.py` tworzą folder wyników, jeśli go brakuje;
   - **B2:** nowy wstęp `README.md` (cel, dane, wynik, opis plików wynikowych) w miejsce treści z Lab 2.
4. **Test według README.** Przewidywania zapisane przed uruchomieniem, potem usunięcie `models/` i `results/` i polecenia z README. Sprawdziło się 10/10 przewidywań:
   - 4 skrypty kończą się kodem 0;
   - 5 plików w `results/` jest bajtowo identycznych z Lab 3;
   - model różni się bajtowo, ale merytorycznie jest identyczny.
5. **Analiza, dlaczego Lab 3 nie wykrył B1.** Foldery istniały od Z0. Test Z5 usuwał tylko pliki, a raport opisał zamiar zamiast wykonanego polecenia. Analiza jest dopisana do B1 w `code_review.md`.

## Główne wyniki

- **Zgodność z celem.** Prototyp spełnia cel i plan. Nie znaleziono błędu, który zmieniałby przewidywania lub miary: 19/20 (95,0%), 1/40 (2,5%); bez niemal kopii 13/14 (92,9%).
- **B1 (wysoka waga).** Uruchomienie od zera kończyło się `FileNotFoundError`. Poprawione i potwierdzone testem.
- **B2.** Nieaktualne README. Poprawione.
- **Pozostałe ustalenia** (B3, B4, P1–P5, U1–U3) są opisane w przeglądzie i nie były poprawiane.

## Ograniczenia

- **Zakres testów.** Przegląd opiera się na czytaniu kodu, uruchomieniach na kopii i zapisie sesji Lab 3. W projekcie nie ma testów automatycznych i nie zostały dodane.
- **Środowisko.** Test według README użył istniejącego `.venv` (`pip` niczego nie instalował). Instalacji na czystej maszynie nie sprawdzono.
- **Analiza danych walidacyjnych.** Tekst walidacji był czytany wyłącznie w celach diagnostycznych (P2, B3). Nic nie zostało na tej podstawie zmienione w modelu ani w regułach, bo walidacja jest już wykorzystana.
- **Podejrzenia.** P2–P4 wykazano tylko na sztucznych przykładach albo w kodzie. Na danych projektu nie miały skutku.
- **Model po teście.** `models/model.joblib` po teście różni się bajtowo od wersji w repozytorium (pole `_stop_words_id`). Przywrócenie wersji z repozytorium zostawiono użytkownikowi.
- **Commit.** Poprawki B1 i B2 nie są zatwierdzone w gicie, commit wykonuje użytkownik.

## Struktura plików

```
lab4/
├── code_review.md   – przegląd: błędy, podejrzenia, uwagi; zgodność z celem i dowody; linki do wyników Lab 3; status B1/B2
├── test_readme.md   – test według README: przewidywania przed uruchomieniem, stan faktyczny, sumy SHA-256, wnioski
├── recap.md         – ten plik
└── sesje/           – miejsce na zapis sesji (obecnie puste)
```

Pliki zmienione poza `lab4/` (tylko poprawki B1 i B2):

```
lab3/project/README.md
lab3/project/src/check_data.py
lab3/project/src/train.py
lab3/project/src/evaluate.py
```
