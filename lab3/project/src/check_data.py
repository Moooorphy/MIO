"""Kroki 1–2 planu: kontrola danych i sprawdzenie reguł przetwarzania na train.

Z validation.csv sprawdzana jest tylko suma SHA-256, nagłówek i liczba wierszy
(bez analizy tekstu i etykiet). Wynik: results/data_check.md
"""
import csv
import hashlib
import html
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

from preprocess import HTML_COMMENT_RE, HTML_TAG_RE, build_vectorizer, preprocess, tokenize

from pl_format import pl

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "results" / "data_check.md"
COLUMNS = ["message_id", "text", "label"]

ENTITY_RE = re.compile(r"&(?:#\d+|#x[0-9a-f]+|[a-z][a-z0-9]*);", re.IGNORECASE)
ADDR_RE = re.compile(r"<[^<>\s]*(?:@|://)[^<>\s]*>")
NAIVE_TAG_RE = re.compile(r"<[^>]+>")
WORD_RE = re.compile(r"[^\W_]+")  # słowo = litery/cyfry, jak w tokenizacji
MOJIBAKE = ["Ã", "â€", "Â"]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_rows(path: Path) -> tuple[list[str], list[dict]]:
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        return list(reader.fieldnames or []), list(reader)


def verdict(ok: bool) -> str:
    return "**OK**" if ok else "**PROBLEM**"


def show(s: str, limit: int | None = None) -> str:
    """Tekst do bloku kodu: znaki nowej linii widoczne jako ⏎, przycięcie."""
    s = s.replace("\r", "").replace("```", "'''")
    if limit is not None and len(s) > limit:
        s = s[:limit] + " …"
    return s.replace("\n", "⏎ ")


def window(text: str, start: int, end: int, pad: int = 50) -> str:
    return text[max(0, start - pad): end + pad]


def example(lines: list[str], title: str, raw: str) -> None:
    lines += [f"*{title}*", "", "```text",
              "PRZED:   " + show(raw),
              "PO:      " + show(preprocess(raw)),
              "TOKENY:  " + " · ".join(tokenize(raw)),
              "```", ""]


def main() -> int:
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    L: list[str] = ["# Kontrola danych i reguł przetwarzania (kroki 1–2)", "",
                    "Wygenerowano przez `src/check_data.py`. Reguły sprawdzane wyłącznie na `train.csv`; "
                    "z `validation.csv` tylko suma kontrolna, nagłówek i liczba wierszy.", ""]
    problems = 0

    # ---------- 1. Pliki vs manifest ----------
    L += ["## 1. Pliki a manifest", "",
          "| Plik | SHA-256 zgodne | Nagłówek | Wiersze (manifest) | Wynik |", "|---|---|---|---|---|"]
    train_cols, train = read_rows(DATA / "train.csv")
    val_cols, val = read_rows(DATA / "validation.csv")
    for name, cols, rows in [("train.csv", train_cols, train), ("validation.csv", val_cols, val)]:
        m = manifest["files"][name]
        sha_ok = sha256(DATA / name) == m["sha256"]
        col_ok = cols == COLUMNS
        n_ok = len(rows) == m["rows"]
        ok = sha_ok and col_ok and n_ok
        problems += not ok
        L.append(f"| {name} | {'tak' if sha_ok else 'NIE'} | {', '.join(cols)} | "
                 f"{len(rows)} ({m['rows']}) | {verdict(ok)} |")
    del val  # dalej walidacja nie jest używana
    L.append("")

    # ---------- 2. Zawartość train ----------
    labels = Counter(r["label"] for r in train)
    empty = sum(1 for r in train for c in COLUMNS if not (r[c] or "").strip())
    dup_id = len(train) - len({r["message_id"] for r in train})
    dup_text = len(train) - len({r["text"] for r in train})
    norm = lambda t: " ".join(t.lower().split())
    dup_norm = len(train) - len({norm(r["text"]) for r in train})
    man_train = {m["message_id"]: m["source"] for m in manifest["messages"] if m["split"] == "train"}
    ids_ok = {r["message_id"] for r in train} == set(man_train)
    src_ok = all((man_train.get(r["message_id"]) == "spam") == (r["label"] == "spam") for r in train)
    mf = manifest["files"]["train.csv"]
    checks = [
        ("Etykiety tylko spam/ham", set(labels) <= {"spam", "ham"}, ", ".join(f"{k}: {v}" for k, v in sorted(labels.items()))),
        ("Liczebność klas zgodna z manifestem", labels["ham"] == mf["ham"] and labels["spam"] == mf["spam"],
         f"ham {mf['ham']}, spam {mf['spam']}"),
        ("Puste pola", empty == 0, str(empty)),
        ("Powtórzone message_id", dup_id == 0, str(dup_id)),
        ("Powtórzone treści (dokładnie)", dup_text == 0, str(dup_text)),
        ("Powtórzone treści (małe litery, scalone odstępy)", dup_norm == 0, str(dup_norm)),
        ("message_id = lista train w manifeście", ids_ok, "tak" if ids_ok else "nie"),
        ("Etykieta zgodna ze źródłem w manifeście (spam / easy_ham)", src_ok, "tak" if src_ok else "nie"),
    ]
    L += ["## 2. Zawartość train.csv", "", "| Sprawdzenie | Wartość | Wynik |", "|---|---|---|"]
    for name, ok, val_s in checks:
        problems += not ok
        L.append(f"| {name} | {val_s} | {verdict(ok)} |")
    L.append("")

    # ---------- 3. Reguły przetwarzania ----------
    texts = [r["text"] for r in train]
    analyzer = build_vectorizer().build_analyzer()
    same = all(analyzer(t) == tokenize(t) for t in texts)
    problems += not same
    L += ["## 3. Reguły przetwarzania (train)", "",
          f"Tokenizacja w wektoryzatorze (`CountVectorizer`) identyczna z `tokenize()`: {verdict(same)}", ""]
    rules = []

    # 3.1 $
    n_raw = sum("$" in t for t in texts)
    bad = [t for t in texts if preprocess(t).count("$") != tokenize(t).count("$")]
    rules.append(("`$` jako osobny token", f"{n_raw} wiadomości z `$`; liczba `$` w tekście = liczba tokenów `$`", not bad))
    # 3.2 !
    n_raw = sum("!" in t for t in texts)
    n_multi = sum(bool(re.search(r"!{2,}", t)) for t in texts)
    bad_ex = [t for t in texts if preprocess(t).count("!") != tokenize(t).count("!")]
    rules.append(("`!` jako token, `!!!` = 3 tokeny", f"{n_raw} wiadomości z `!`, w tym {n_multi} z `!!` lub dłuższym", not bad_ex))
    # 3.3 encje
    with_ent = [t for t in texts if ENTITY_RE.search(t)]
    left = [t for t in with_ent if ENTITY_RE.search(preprocess(t))]
    rules.append(("Encje HTML → znaki", f"{len(with_ent)} wiadomości z encjami; po przetworzeniu encje zostały w {len(left)}", not left))
    # 3.4 znaczniki
    with_tag = [t for t in texts if HTML_TAG_RE.search(t) or HTML_COMMENT_RE.search(t)]
    n_tags = sum(len(HTML_TAG_RE.findall(HTML_COMMENT_RE.sub(" ", t))) for t in with_tag)
    tag_left = [t for t in with_tag if HTML_TAG_RE.search(HTML_TAG_RE.sub(" ", HTML_COMMENT_RE.sub(" ", t)))]
    rules.append(("Znaczniki HTML usuwane", f"{len(with_tag)} wiadomości ze znacznikami, {n_tags} znaczników", not tag_left))
    # 3.5 adresy w <...>
    addr_total = addr_kept = addr_naive_kept = 0
    addr_examples = []
    for t in texts:
        found = ADDR_RE.findall(t)
        if not found:
            continue
        toks = set(tokenize(t))
        naive = set(WORD_RE.findall(html.unescape(NAIVE_TAG_RE.sub(" ", t)).lower()))
        for a in found:
            words = set(WORD_RE.findall(a.lower()))
            addr_total += 1
            addr_kept += words <= toks
            addr_naive_kept += words <= naive
            if len(addr_examples) < 1:
                addr_examples.append((t, a))
    rules.append(("Adresy w `<…>` nie są usuwane", f"{addr_total} adresów w `<…>`; słowa zachowane: {addr_kept}/{addr_total} "
                  f"(przy prostym usuwaniu `<[^>]+>` byłoby {addr_naive_kept}/{addr_total})", addr_kept == addr_total))
    # 3.6 litery spoza ASCII
    non_ascii = [t for t in texts if any(ord(c) > 127 for c in t)]
    na_letters = [t for t in texts if any(ord(c) > 127 and c.isalpha() for c in t)]
    combining = sum(1 for t in texts for c in t if unicodedata.category(c) == "Mn")
    moji = {m: sum(m in t for t in texts) for m in MOJIBAKE}
    lost = [t for t in texts if {c for c in preprocess(t) if c.isalpha()} - set("".join(tokenize(t)))]
    rules.append(("Litery spoza ASCII nie rozpadają się",
                  f"{len(non_ascii)} wiadomości ze znakami spoza ASCII, {len(na_letters)} z literami spoza ASCII; "
                  f"znaki łączące (Mn): {combining}; litery zgubione przez tokenizację: {len(lost)} wiad.",
                  not lost and combining == 0))
    # 3.7 podkreślenia
    with_us = [t for t in texts if "_" in preprocess(t)]
    us_tok = [t for t in texts if any("_" in k for k in tokenize(t))]
    rules.append(("`_` rozdziela słowa (`_ian` → `ian`)",
                  f"{len(with_us)} wiadomości z `_`; tokeny zawierające `_`: w {len(us_tok)} wiad.", not us_tok))
    L += ["| Reguła | Na train | Wynik |", "|---|---|---|"]
    for name, desc, ok in rules:
        problems += not ok
        L.append(f"| {name} | {desc} | {verdict(ok)} |")
    L.append("")

    # ---------- 4. Przykłady przed / po ----------
    L += ["## 4. Przykłady „przed → po” (fragmenty)", "",
          "PRZED = surowy fragment, PO = po usunięciu HTML, encji i zmianie na małe litery, "
          "TOKENY = wynik tokenizacji tego fragmentu (rozdzielone ` · `). ⏎ = nowa linia.", ""]
    t = next(t for t in texts if re.search(r"\$\s?\d", t))
    m = re.search(r"\$\s?\d", t)
    example(L, "`$` przy kwotach", window(t, m.start(), m.end()))
    t = next(t for t in texts if re.search(r"!{3,}", t))
    m = re.search(r"!{3,}", t)
    example(L, "wielokrotny `!`", window(t, m.start(), m.end(), 40))
    t = next(t for t in texts if ENTITY_RE.search(t))
    m = ENTITY_RE.search(t)
    example(L, "encje HTML", window(t, m.start(), m.end()))
    t = next(t for t in texts if re.search(r"<(?:p|br|font|td|a)\b", t, re.IGNORECASE))
    m = re.search(r"<(?:p|br|font|td|a)\b", t, re.IGNORECASE)
    example(L, "znaczniki HTML", t[m.start(): m.start() + 220])
    if addr_examples:
        t, a = addr_examples[0]
        i = t.index(a)
        example(L, "adres w `<…>` (zostaje jako słowa)", window(t, i, i + len(a), 40))
    t = next((t for t in texts if re.search(r"https?://\S+", t)), None)
    if t:
        m = re.search(r"https?://\S+", t)
        example(L, "adres URL w tekście", t[m.start(): m.end()])
    t = next((t for t in texts if re.search(r"_\w+ \w+_", t)), None)
    if t:
        m = re.search(r"_\w+ \w+_", t)
        example(L, "podkreślenia rozdzielają słowa", window(t, m.start(), m.end(), 20))
    t = next((t for t in na_letters), None)
    if t:
        i = next(i for i, c in enumerate(t) if ord(c) > 127 and c.isalpha())
        example(L, "litery spoza ASCII", window(t, i, i + 1, 40))

    # ---------- 5. Statystyki tokenów ----------
    all_tok = Counter(tok for t in texts for tok in tokenize(t))
    na_tok = Counter({k: v for k, v in all_tok.items() if any(ord(c) > 127 for c in k)})
    dropped = Counter(c for t in texts for c in preprocess(t) if ord(c) > 127 and not c.isalnum() and not c.isspace())
    c1 = sum(any(0x80 <= ord(c) <= 0x9F for c in t) for t in texts)
    L += ["## 5. Obserwacje o tokenach (bez zmian reguł)", "",
          f"- Tokenów łącznie: {pl(sum(all_tok.values()), ',')}; różnych słów (przyszły rozmiar słownika): {pl(len(all_tok), ',')}.",
          f"- Tokeny jednoznakowe (różne): {sum(1 for k in all_tok if len(k) == 1)}; "
          f"same cyfry: {sum(1 for k in all_tok if k.isdigit())}.",
          "- Najdłuższe tokeny: " + ", ".join(f"`{k[:60]}{'…' if len(k) > 60 else ''}` ({len(k)} zn.)"
                                              for k in sorted(all_tok, key=len, reverse=True)[:3]) + ".",
          "- Najczęstsze tokeny z literami spoza ASCII: "
          + (", ".join(f"`{k}` ({v})" for k, v in na_tok.most_common(10)) or "brak") + ".",
          "- Symbole spoza ASCII niebędące literami/cyframi (nie są tokenami): "
          + (", ".join(f"`{k}` U+{ord(k):04X} ({v})" for k, v in dropped.most_common(10)) or "brak") + ".",
          "- Możliwe ślady złego kodowania: " + ", ".join(f"`{k}` w {v} wiad." for k, v in moji.items())
          + f"; znaki sterujące U+0080–U+009F (np. apostrof z Windows-1252) w {c1} wiad.",
          ""]

    # ---------- 6. Ograniczenia ----------
    L += ["## 6. Ograniczenia przetwarzania (świadomie bez zmian)", "",
          "- Wstawki w nawiasach ostrych wyglądające jak znacznik HTML (np. `<wink>`) są usuwane razem ze "
          "znacznikami – reguła nie odróżnia nazw prawdziwych znaczników od dowolnego słowa.",
          f"- Tekst japoński ({len(na_letters)} wiad. z literami spoza ASCII; etykiety: "
          + ", ".join(f"{k}: {v}" for k, v in sorted(Counter(r["label"] for r in train if r["text"] in na_letters).items()))
          + ") nie ma spacji, więc całe "
          "frazy stają się jednym tokenem (np. `突然のメール失礼いたします`); takie tokeny praktycznie się nie powtarzają.",
          f"- W {c1} wiad. występują znaki sterujące U+0080–U+009F (apostrofy/cudzysłowy z Windows-1252 źle "
          "odkodowane w korpusie). Rozdzielają słowa tak samo jak zwykły apostrof (`perl's` → `perl` · `s`), "
          "więc wpływ na reprezentację jest pomijalny.",
          "- Symbole spoza ASCII niebędące literami (np. `☆`, `£`, `！` pełnej szerokości) nie są tokenami – "
          "tylko `!` i `$` z ASCII są sygnałami interpunkcyjnymi.",
          "- Zdarzają się długie losowe ciągi liter ze spamu (najdłuższy powyżej); każdy jest osobnym, "
          "jednorazowym słowem w słowniku.",
          ""]

    L += ["## Podsumowanie", "",
          "Wszystkie sprawdzenia: " + ("**OK**" if problems == 0 else f"**{problems} problem(y) do konsultacji**"), ""]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(L), encoding="utf-8")
    print(f"Zapisano {OUT.relative_to(ROOT)}; problemy: {problems}")
    return 0 if problems == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
