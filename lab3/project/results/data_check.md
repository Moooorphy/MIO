# Kontrola danych i reguł przetwarzania (kroki 1–2)

Wygenerowano przez `src/check_data.py`. Reguły sprawdzane wyłącznie na `train.csv`; z `validation.csv` tylko suma kontrolna, nagłówek i liczba wierszy.

## 1. Pliki a manifest

| Plik | SHA-256 zgodne | Nagłówek | Wiersze (manifest) | Wynik |
|---|---|---|---|---|
| train.csv | tak | message_id, text, label | 180 (180) | **OK** |
| validation.csv | tak | message_id, text, label | 60 (60) | **OK** |

## 2. Zawartość train.csv

| Sprawdzenie | Wartość | Wynik |
|---|---|---|
| Etykiety tylko spam/ham | ham: 120, spam: 60 | **OK** |
| Liczebność klas zgodna z manifestem | ham 120, spam 60 | **OK** |
| Puste pola | 0 | **OK** |
| Powtórzone message_id | 0 | **OK** |
| Powtórzone treści (dokładnie) | 0 | **OK** |
| Powtórzone treści (małe litery, scalone odstępy) | 0 | **OK** |
| message_id = lista train w manifeście | tak | **OK** |
| Etykieta zgodna ze źródłem w manifeście (spam / easy_ham) | tak | **OK** |

## 3. Reguły przetwarzania (train)

Tokenizacja w wektoryzatorze (`CountVectorizer`) identyczna z `tokenize()`: **OK**

| Reguła | Na train | Wynik |
|---|---|---|
| `$` jako osobny token | 43 wiadomości z `$`; liczba `$` w tekście = liczba tokenów `$` | **OK** |
| `!` jako token, `!!!` = 3 tokeny | 75 wiadomości z `!`, w tym 21 z `!!` lub dłuższym | **OK** |
| Encje HTML → znaki | 3 wiadomości z encjami; po przetworzeniu encje zostały w 0 | **OK** |
| Znaczniki HTML usuwane | 9 wiadomości ze znacznikami, 44 znaczników | **OK** |
| Adresy w `<…>` nie są usuwane | 38 adresów w `<…>`; słowa zachowane: 38/38 (przy prostym usuwaniu `<[^>]+>` byłoby 15/38) | **OK** |
| Litery spoza ASCII nie rozpadają się | 14 wiadomości ze znakami spoza ASCII, 2 z literami spoza ASCII; znaki łączące (Mn): 0; litery zgubione przez tokenizację: 0 wiad. | **OK** |
| `_` rozdziela słowa (`_ian` → `ian`) | 57 wiadomości z `_`; tokeny zawierające `_`: w 0 wiad. | **OK** |

## 4. Przykłady „przed → po” (fragmenty)

PRZED = surowy fragment, PO = po usunięciu HTML, encji i zmianie na małe litery, TOKENY = wynik tokenizacji tego fragmentu (rozdzielone ` · `). ⏎ = nowa linia.

*`$` przy kwotach*

```text
PRZED:   s delivered. Although the company has raised just $2 million in the two years it has been developing i
PO:      s delivered. although the company has raised just $2 million in the two years it has been developing i
TOKENY:  s · delivered · although · the · company · has · raised · just · $ · 2 · million · in · the · two · years · it · has · been · developing · i
```

*wielokrotny `!`*

```text
PRZED:   : Better Sex for $2.99 until 08/26/2002 !!!!⏎ ⏎ Note: ⏎ This is NOT SPAM!! This is NOT 
PO:      : better sex for $2.99 until 08/26/2002 !!!!⏎ ⏎ note: ⏎ this is not spam!! this is not 
TOKENY:  better · sex · for · $ · 2 · 99 · until · 08 · 26 · 2002 · ! · ! · ! · ! · note · this · is · not · spam · ! · ! · this · is · not
```

*encje HTML*

```text
PRZED:   22-05:00⏎ ⏎ _Ian Hickson_: #include web-log.txt[1]. &#8220;I used some of Perl's niftier ⏎ features, such as u
PO:      22-05:00⏎ ⏎ _ian hickson_: #include web-log.txt[1]. “i used some of perl's niftier ⏎ features, such as u
TOKENY:  22 · 05 · 00 · ian · hickson · include · web · log · txt · 1 · i · used · some · of · perl · s · niftier · features · such · as · u
```

*znaczniki HTML*

```text
PRZED:   <br>" appearing.  By treating them as independent, naive Bayes⏎ grossly misjudges the probability that both appear, and the only thing you⏎ get in return is something that can actually be computed <wink>.⏎ ⏎ Read the "What a
PO:       " appearing.  by treating them as independent, naive bayes⏎ grossly misjudges the probability that both appear, and the only thing you⏎ get in return is something that can actually be computed  .⏎ ⏎ read the "what a
TOKENY:  appearing · by · treating · them · as · independent · naive · bayes · grossly · misjudges · the · probability · that · both · appear · and · the · only · thing · you · get · in · return · is · something · that · can · actually · be · computed · read · the · what · a
```

*adres w `<…>` (zostaje jako słowa)*

```text
PRZED:   , 08 Oct 2002 23:15:07 -0700⏎ Ben Liblit <liblit@eecs.berkeley.edu> wrote:⏎ ⏎ > Ick.  Perhaps this is why Red
PO:      , 08 oct 2002 23:15:07 -0700⏎ ben liblit <liblit@eecs.berkeley.edu> wrote:⏎ ⏎ > ick.  perhaps this is why red
TOKENY:  08 · oct · 2002 · 23 · 15 · 07 · 0700 · ben · liblit · liblit · eecs · berkeley · edu · wrote · ick · perhaps · this · is · why · red
```

*adres URL w tekście*

```text
PRZED:   http://diveintomark.org/archives/2002/10/05.html#perl_programmers_are_so_cute
PO:      http://diveintomark.org/archives/2002/10/05.html#perl_programmers_are_so_cute
TOKENY:  http · diveintomark · org · archives · 2002 · 10 · 05 · html · perl · programmers · are · so · cute
```

*podkreślenia rozdzielają słowa*

```text
PRZED:   -05T21:33:22-05:00⏎ ⏎ _Ian Hickson_: #include web-log.t
PO:      -05t21:33:22-05:00⏎ ⏎ _ian hickson_: #include web-log.t
TOKENY:  05t21 · 33 · 22 · 05 · 00 · ian · hickson · include · web · log · t
```

*litery spoza ASCII*

```text
PRZED:   Subject: 未承諾広告※灼熱！出会いの広場⏎ ⏎ <事業者>⏎ 氏名:Vip-mail⏎ 突然のメール
PO:      subject: 未承諾広告※灼熱！出会いの広場⏎ ⏎ <事業者>⏎ 氏名:vip-mail⏎ 突然のメール
TOKENY:  subject · 未承諾広告 · 灼熱 · 出会いの広場 · 事業者 · 氏名 · vip · mail · 突然のメール
```

## 5. Obserwacje o tokenach (bez zmian reguł)

- Tokenów łącznie: 50 987; różnych słów (przyszły rozmiar słownika): 7 748.
- Tokeny jednoznakowe (różne): 38; same cyfry: 403.
- Najdłuższe tokeny: `rpmmumwnzvrmtuqepbremaddardmkkksfpipttmsdocbmnbkghfqauxdoitv…` (123 zn.), `awubpy511cpxh8jf3ohaeqlasgcfzhsqmsvuy6gqj5wgl52dwzkpihmanrur` (60 zn.), `8c43fd25cb6f949944ee12c379e50028` (32 zn.).
- Najczęstsze tokeny z literami spoza ASCII: `までお送り下さい` (2), `未承諾広告` (1), `灼熱` (1), `出会いの広場` (1), `事業者` (1), `氏名` (1), `突然のメール失礼いたします` (1), `今後この広告がご不要な方はその旨を` (1), `リッチな出会いはvip` (1), `mailで` (1).
- Symbole spoza ASCII niebędące literami/cyframi (nie są tokenami): `☆` U+2606 (28), `★` U+2605 (24), `·` U+00B7 (18), `’` U+2019 (15), `↓` U+2193 (14), `` U+0092 (12), `£` U+00A3 (9), `“` U+201C (5), `”` U+201D (5), `` U+0093 (4).
- Możliwe ślady złego kodowania: `Ã` w 0 wiad., `â€` w 0 wiad., `Â` w 0 wiad.; znaki sterujące U+0080–U+009F (np. apostrof z Windows-1252) w 5 wiad.

## 6. Ograniczenia przetwarzania (świadomie bez zmian)

- Wstawki w nawiasach ostrych wyglądające jak znacznik HTML (np. `<wink>`) są usuwane razem ze znacznikami – reguła nie odróżnia nazw prawdziwych znaczników od dowolnego słowa.
- Tekst japoński (2 wiad. z literami spoza ASCII; etykiety: spam: 2) nie ma spacji, więc całe frazy stają się jednym tokenem (np. `突然のメール失礼いたします`); takie tokeny praktycznie się nie powtarzają.
- W 5 wiad. występują znaki sterujące U+0080–U+009F (apostrofy/cudzysłowy z Windows-1252 źle odkodowane w korpusie). Rozdzielają słowa tak samo jak zwykły apostrof (`perl's` → `perl` · `s`), więc wpływ na reprezentację jest pomijalny.
- Symbole spoza ASCII niebędące literami (np. `☆`, `£`, `！` pełnej szerokości) nie są tokenami – tylko `!` i `$` z ASCII są sygnałami interpunkcyjnymi.
- Zdarzają się długie losowe ciągi liter ze spamu (najdłuższy powyżej); każdy jest osobnym, jednorazowym słowem w słowniku.

## Podsumowanie

Wszystkie sprawdzenia: **OK**
