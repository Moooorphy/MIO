"""Kroki 7–8 planu: porównanie przewidywań z etykietami walidacji (po message_id) i miary.

Wejście: results/predictions.csv, data/validation.csv (message_id, text, label), near_duplicates.csv.
Wyniki:  results/evaluation.md, results/errors.csv (lista pomyłek).
Miary: recall spamu i odsetek fałszywych alarmów, z liczbami; warianty 60 i 54 wiadomości; wynik „zawsze ham”.
"""
import csv
import re
import sys
from collections import Counter
from pathlib import Path

import joblib
import numpy as np

from pl_format import pl

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "models" / "model.joblib"
PRED = ROOT / "results" / "predictions.csv"
VAL = ROOT / "data" / "validation.csv"
NEAR = ROOT / "near_duplicates.csv"
OUT = ROOT / "results" / "evaluation.md"
ERRORS = ROOT / "results" / "errors.csv"


def read(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def subject(text: str) -> str:
    line = text.split("\n", 1)[0].strip()
    return line[len("Subject:"):].strip() if line.startswith("Subject:") else line


def confusion(rows: list[dict], key: str = "prediction") -> dict:
    c = {(t, p): 0 for t in ("spam", "ham") for p in ("spam", "ham")}
    for r in rows:
        c[(r["label"], r[key])] += 1
    return c


def frac(k: int, n: int) -> str:
    return f"{k}/{n} ({pl(k / n, '.1%')})" if n else f"{k}/0 (–)"


def metrics(c: dict) -> tuple[int, int, int, int]:
    """(spam wykryty, wszystkie spamy, ham jako spam, wszystkie hamy)."""
    return c[("spam", "spam")], c[("spam", "spam")] + c[("spam", "ham")], \
        c[("ham", "spam")], c[("ham", "spam")] + c[("ham", "ham")]


def cm_table(c: dict) -> list[str]:
    return ["| etykieta \\ przewidywanie | spam | ham | razem |", "|---|---|---|---|",
            f"| spam | {c[('spam', 'spam')]} | {c[('spam', 'ham')]} | {c[('spam', 'spam')] + c[('spam', 'ham')]} |",
            f"| ham | {c[('ham', 'spam')]} | {c[('ham', 'ham')]} | {c[('ham', 'spam')] + c[('ham', 'ham')]} |"]


def validation_stats(model, all_texts: list[str]) -> dict:
    """Ograniczenia z Z3 (bez etykiet): tokeny spoza słownika i pewność decyzji."""
    vec, nb = model.named_steps["vec"], model.named_steps["nb"]
    analyzer, vocab = vec.build_analyzer(), vec.vocabulary_
    toks = [analyzer(t) for t in all_texts]
    n_tok = sum(len(t) for t in toks)
    n_oov = sum(w not in vocab for t in toks for w in t)
    ci = {c: i for i, c in enumerate(nb.classes_)}
    jll = nb.predict_joint_log_proba(vec.transform(all_texts))
    margin = np.abs(jll[:, ci["spam"]] - jll[:, ci["ham"]])
    return {"oov": n_oov / n_tok, "min_margin": float(margin.min()),
            "below_shift": int((margin < np.log(2)).sum()), "shift": float(np.log(2))}


def error_analysis(model, errors: list[dict], texts: dict[str, str], all_texts: list[str]) -> list[str]:
    """Analiza pomyłek zapisanym modelem (tylko odczyt): słowa spoza słownika i wkład słów w decyzję.

    Margines = log P(spam|x) − log P(ham|x) = [log P(spam) − log P(ham)] + Σ liczba(w)·[log P(w|spam) − log P(w|ham)].
    """
    vec, nb = model.named_steps["vec"], model.named_steps["nb"]
    analyzer, vocab, words = vec.build_analyzer(), vec.vocabulary_, vec.get_feature_names_out()
    ci = {c: i for i, c in enumerate(nb.classes_)}
    score = nb.feature_log_prob_[ci["spam"]] - nb.feature_log_prob_[ci["ham"]]
    prior = float(nb.class_log_prior_[ci["spam"]] - nb.class_log_prior_[ci["ham"]])

    def oov_share(t: str) -> float:
        toks = analyzer(t)
        return sum(w not in vocab for w in toks) / len(toks)

    shares = [oov_share(t) for t in all_texts]
    avg, med = float(np.mean(shares)), float(np.median(shares))
    L = ["## 7. Analiza pomyłek (bez zmian modelu i przewidywań)", "",
         "Margines = log P(spam|x) − log P(ham|x): dodatni → spam. Składa się z wpływu proporcji klas "
         f"(log(1/3) − log(2/3) = {pl(prior, '+.2f')}) i sumy wkładów słów: liczba wystąpień × "
         "[log P(w|spam) − log P(w|ham)]. Słowa spoza słownika train nie mają wkładu.", "",
         f"Udział tokenów spoza słownika w wiadomościach walidacji: średnio {pl(avg, '.1%')}, mediana {pl(med, '.1%')}.", ""]
    for r in errors:
        t = texts[r["message_id"]]
        toks = analyzer(t)
        oov = Counter(w for w in toks if w not in vocab)
        x = vec.transform([t]).tocoo()
        contrib = {words[j]: (int(c), float(c * score[j])) for j, c in zip(x.col, x.data)}
        margin = prior + sum(v for _, v in contrib.values())
        jll = nb.predict_joint_log_proba(vec.transform([t]))[0]
        assert abs(margin - (jll[ci["spam"]] - jll[ci["ham"]])) < 1e-6
        pos = sorted(contrib.items(), key=lambda kv: -kv[1][1])[:10]
        neg = sorted(contrib.items(), key=lambda kv: kv[1][1])[:10]
        tag_words = {w for tag in re.findall(r"\[([A-Za-z][A-Za-z0-9-]*)\]", t.split("\n", 1)[0])
                     for w in analyzer(tag)}
        rank = sorted(contrib, key=lambda w: -contrib[w][1])
        cell = lambda items: ", ".join(f"`{w}` ×{c} ({pl(v, '+.2f')})" for w, (c, v) in items)
        L += [f"### {r['message_id']} – etykieta {r['label']}, model {r['prediction']}", "",
              f"Temat: {r['subject']}", "",
              f"- Tokenów: {len(toks)}, spoza słownika: {sum(oov.values())} ({pl(sum(oov.values()) / len(toks), '.1%')}); "
              f"znanych różnych słów: {len(contrib)}.",
              f"- Margines: {pl(margin, '+.2f')} (proporcja klas {pl(prior, '+.2f')}, słowa za spamem "
              f"{pl(sum(v for _, v in contrib.values() if v > 0), '+.2f')}, słowa za hamem "
              f"{pl(sum(v for _, v in contrib.values() if v < 0), '+.2f')}).",
              f"- Najczęstsze słowa spoza słownika: " + (", ".join(f"`{w}` ×{c}" for w, c in oov.most_common(12)) or "brak") + ".",
              f"- Słowa najmocniej za spamem: {cell(pos)}.",
              f"- Słowa najmocniej za hamem: {cell(neg)}."]
        tag_total = 0.0
        for w in sorted(tag_words):
            if w in contrib:
                c, v = contrib[w]
                tag_total += v
                L.append(f"- Słowo z tagu listy w temacie: `{w}` ×{c}, wkład {pl(v, '+.2f')} "
                         f"(miejsce {rank.index(w) + 1} z {len(rank)} w kolejności „za spamem”; "
                         f"margines bez niego: {pl(margin - v, '+.2f')}).")
        # Wnioski według jawnych reguł: udział OOV ≥ 2× średnia; tag przesądza, jeśli bez niego zmienia się znak marginesu.
        share = sum(oov.values()) / len(toks)
        concl = []
        if share >= 2 * avg:
            concl.append(f"udział słów spoza słownika jest {pl(share / avg, '.1f')}× wyższy niż średnio – model widzi "
                         "tylko niewielką część tekstu, a decyzję podejmują słowa znane przypadkiem")
        if tag_words & contrib.keys():
            concl.append("słowa z tagu listy " + ("**przesądzają** o decyzji (bez nich zmienia się wynik)"
                                                  if np.sign(margin - tag_total) != np.sign(margin)
                                                  else "**nie przesądzają** o decyzji (bez nich wynik ten sam)"))
        if concl:
            L.append("- **Wniosek:** " + "; ".join(concl) + ".")
        L.append("")
    return L


def main() -> int:
    pred = {r["message_id"]: r["prediction"] for r in read(PRED)}
    val = read(VAL)
    near = {r["message_id"] for r in read(NEAR)}
    model = joblib.load(MODEL)  # tylko odczyt – do analizy pomyłek i ograniczeń

    # ---- krok 7: połączenie po message_id ----
    val_ids = {r["message_id"] for r in val}
    checks = {
        "każda wiadomość walidacji ma przewidywanie": val_ids == set(pred),
        "6 niemal kopii jest w walidacji": near <= val_ids and len(near) == 6,
        "niemal kopie mają etykietę spam": all(r["label"] == "spam" for r in val if r["message_id"] in near),
    }
    rows = [{"message_id": r["message_id"], "label": r["label"], "prediction": pred[r["message_id"]],
             "always_ham": "ham", "subject": subject(r["text"]), "near": r["message_id"] in near}
            for r in val]
    variants = {
        "60": ("Cała walidacja (60 wiadomości)", rows),
        "54": ("Bez 6 niemal kopii (54 wiadomości)", [r for r in rows if not r["near"]]),
    }
    cms = {k: confusion(v[1]) for k, v in variants.items()}
    base = {k: confusion(v[1], "always_ham") for k, v in variants.items()}
    checks["macierze sumują się do 60 i 54"] = (sum(cms["60"].values()), sum(cms["54"].values())) == (60, 54)
    near_rows = [r for r in rows if r["near"]]
    near_hit = sum(r["prediction"] == "spam" for r in near_rows)

    errors = [r for r in rows if r["label"] != r["prediction"]]
    ERRORS.parent.mkdir(parents=True, exist_ok=True)
    with open(ERRORS, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["message_id", "label", "prediction", "subject", "near_duplicate"])
        for r in errors:
            w.writerow([r["message_id"], r["label"], r["prediction"], r["subject"], "tak" if r["near"] else "nie"])

    # ---- krok 8: miary ----
    L = ["# Ocena na walidacji (kroki 7–8)", "",
         "Wygenerowano przez `src/evaluate.py` z `results/predictions.csv` (model z `models/model.joblib`, "
         "uczony wyłącznie na train). Ocena jednorazowa – model nie jest zmieniany po zobaczeniu wyników.", "",
         "## 1. Kontrola połączenia", "", "| Sprawdzenie | Wynik |", "|---|---|"]
    L += [f"| {k} | {'**OK**' if ok else '**PROBLEM**'} |" for k, ok in checks.items()]
    L += [""]
    for i, (k, (title, _)) in enumerate(variants.items(), 2):
        L += [f"## {i}. Macierz pomyłek – {title.lower()}", ""] + cm_table(cms[k]) + [""]

    L += ["## 4. Miary", "",
          "*Recall spamu* = część spamu wykryta przez model; *odsetek fałszywych alarmów* = część hamu "
          "oznaczona jako spam. Obie nie zależą od proporcji klas.", "",
          "| Wariant | Rozwiązanie | Recall spamu | Fałszywe alarmy |", "|---|---|---|---|"]
    for k, (title, _) in variants.items():
        for name, c in (("model", cms[k]), ("„zawsze ham”", base[k])):
            tp, p, fp, n = metrics(c)
            L.append(f"| {k} wiad. | {name} | {frac(tp, p)} | {frac(fp, n)} |")
    tp60, p60, _, _ = metrics(cms["60"])
    tp54, p54, _, _ = metrics(cms["54"])
    diff = tp60 / p60 - tp54 / p54
    L += ["", "## 5. Wpływ niemal kopii", "",
          f"- Recall spamu: 60 wiad. {pl(tp60 / p60, '.1%')} vs 54 wiad. {pl(tp54 / p54, '.1%')} – różnica {pl(diff * 100, '+.1f')} pp.",
          f"- Same niemal kopie: wykryte {frac(near_hit, len(near_rows))}; "
          f"pozostały spam: wykryty {frac(tp54, p54)}.",
          "- Plan §5: duża różnica oznaczałaby, że wynik na całej walidacji jest zawyżony przez wiadomości "
          "prawie identyczne z treningowymi.",
          f"- **Interpretacja:** różnica wynika z niemal kopii wykrytych w komplecie ({near_hit}/{len(near_rows)}) "
          f"i jest niewielka; przy {p54} spamach jedna wiadomość zmienia "
          f"recall o {pl(1 / p54 * 100, '.1f')} pp, więc precyzja obu liczb jest niska. Rzetelny opis: model wykrył "
          f"{tp54} z {p54} spamów niebędących kopiami treningowych.", "",
          "## 6. Lista pomyłek", "",
          f"Pomyłek: {len(errors)} (pełna lista: `results/errors.csv`)." if errors else "Brak pomyłek.", ""]
    if errors:
        L += ["| message_id | etykieta | przewidywanie | temat | niemal kopia |", "|---|---|---|---|---|"]
        L += [f"| {r['message_id']} | {r['label']} | {r['prediction']} | {r['subject'].replace('|', '\\|')} | "
              f"{'tak' if r['near'] else 'nie'} |" for r in errors]
        L.append("")
        L += error_analysis(model, errors, {r["message_id"]: r["text"] for r in val}, [r["text"] for r in val])

    # ---- Z5: odstępstwa od planu i ograniczenia ----
    s = validation_stats(model, [r["text"] for r in val])
    _, _, _, n60 = metrics(cms["60"])
    L += ["## 8. Odstępstwa od planu i ograniczenia", "",
          "### Odstępstwa od `plan.md` (wszystkie przyjęte przed oceną na walidacji)", "",
          "1. **Zliczenia słów zamiast TF-IDF.** Przy znormalizowanym TF-IDF i domyślnym wygładzaniu (alpha = 1) "
          "wygładzanie stanowiło ok. 93% mianownika w klasie spam (próba na train: tylko 52/60 spamu wykryte na danych "
          "uczących). Słownik nadal dopasowany wyłącznie na train.",
          "2. **Podkreślenie `_` rozdziela słowa** (decyzja w Z1, przed uczeniem): `_Ian` → `ian`, "
          "`perl_programmers` → `perl` · `programmers`.",
          "3. **Usuwanie `<…>` obejmuje tylko znaczniki HTML** (szczegół wykonania reguły): adresy `<jan@host>` "
          "i `<http://…>` zostają jako słowa (`results/data_check.md` §3).",
          "4. **Lista 6 niemal kopii** (`near_duplicates.csv`, poza `data/`) przeniesiona z analizy z etapu planowania: "
          "spamy walidacyjne o podobieństwie cosinusowym TF-IDF ≥ 0,8 do spamu z train.",
          "5. **Analizy dodatkowe bez wpływu na model:** marginesy decyzji (train i walidacja) oraz analiza pomyłek (§7).",
          "",
          "### Ograniczenia", "",
          "*Przetwarzanie tekstu* (szczegóły: `results/data_check.md` §6):",
          "- wstawki typu `<wink>` usuwane jak znaczniki HTML;",
          "- tekst japoński bez spacji daje całe frazy jako jeden token;",
          "- znaki U+0080–U+009F (źle odkodowane apostrofy) – wpływ pomijalny;",
          "- symbole spoza ASCII (`☆`, `£`, `！`) nie są tokenami;",
          "- długie losowe ciągi ze spamu trafiają do słownika jako jednorazowe słowa.", "",
          "*Model* (szczegóły: `results/train_report.md` §7):",
          "- słowa z adresów/URL (np. `freshrpms`, `sourceforge`, `newsisfree`) są wśród najsilniejszych – model "
          "częściowo rozpoznaje źródło wiadomości, a nie treść;",
          "- ślad anonimizacji korpusu: adres `zzzz@spamassassin.taint.org` występuje tylko w spamie z train;",
          "- rzadkie słowa wśród najsilniejszych – skutek zliczeń (słowo powtórzone w jednej wiadomości dostaje dużą wagę);",
          "- sprawdzenie proporcji klas na train jest słabe – decyzje na danych uczących są daleko od granicy.", "",
          "*Walidacja i dane*:",
          f"- {pl(s['oov'], '.1%')} tokenów walidacji nie występuje w słowniku train i nie wpływa na decyzję "
          "(dla spamu po francusku znacznie więcej, §7);",
          f"- decyzje są bardzo pewne (najmniejszy |margines| {pl(s['min_margin'], '.2f')}; poniżej log 2 = "
          f"{pl(s['shift'], '.2f')}: {s['below_shift']}), ale prawdopodobieństwa Bayesa są przesadzone – oceniana jest "
          "tylko decyzja; proporcja klas 1/3 vs 1/2 nie zmieniłaby żadnej odpowiedzi;",
          f"- mała próbka: jedna wiadomość to {pl(1 / p60 * 100, '.1f')} pp recall (60 wiad.), "
          f"{pl(1 / p54 * 100, '.1f')} pp (54 wiad.) i {pl(1 / n60 * 100, '.1f')} pp fałszywych alarmów;",
          "- ham pochodzi wyłącznie z `easy_ham` – wynik dla hamu może być optymistyczny;",
          "- mały, historyczny zbiór (2002) – wynik nie przenosi się na współczesną pocztę (plan §1).", "",
          "### Wnioski na przyszłość (niezastosowane – walidacja jest już wykorzystana)", "",
          "1. Każdą zmianę modelu sprawdzać na **nowym, nieużywanym zbiorze testowym** – walidacja została już "
          "obejrzana, więc dalsze poprawki na niej byłyby strojeniem.",
          "2. Wiadomości z dużym udziałem słów spoza słownika (np. w innym języku) oznaczać jako **niepewne** zamiast "
          "rozstrzygać – decyzja zapada wtedy na przypadkowo znanych słowach (przykład: spam po francusku, §7).",
          "3. **Więcej danych uczących**, także trudniejszego hamu i wiadomości nieangielskich – przy 60 spamach słowa "
          "tematyczne (np. sprzęt: `floppy`, `drive`, `pentium`) przypadkowo wiążą się ze spamem (fałszywy alarm, §7).",
          "4. Usunąć ślady przygotowania korpusu (`zzzz@spamassassin.taint.org`) i rozważyć pominięcie nazw serwerów "
          "w adresach, żeby model uczył się treści, a nie źródła wiadomości.",
          ""]
    OUT.write_text("\n".join(L), encoding="utf-8")

    print(f"Zapisano {OUT.relative_to(ROOT)} i {ERRORS.relative_to(ROOT)}")
    for k, ok in checks.items():
        print(f"  [{'OK' if ok else 'PROBLEM'}] {k}")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
