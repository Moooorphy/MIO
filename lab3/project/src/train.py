"""Kroki 3–5 planu: reprezentacja (zliczenia słów) i naiwny Bayes dopasowane wyłącznie na train, zapis modelu.

Wyniki:
  models/model.joblib     – pipeline: przetwarzanie + CountVectorizer + MultinomialNB (ustawienia domyślne)
  results/train_report.md – słownik, top 20 słów obu klas, eksperyment z równą proporcją klas (na train)

Skrypt nie czyta pliku walidacyjnego.
"""
import csv
import re
import sys
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.metrics import confusion_matrix
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from preprocess import TOKEN_RE, build_vectorizer, preprocess

from pl_format import pl

ROOT = Path(__file__).resolve().parent.parent
TRAIN = ROOT / "data" / "train.csv"
MODEL = ROOT / "models" / "model.joblib"
REPORT = ROOT / "results" / "train_report.md"
TOP_N = 20

# Tag listy: jednowyrazowa etykieta w nawiasach kwadratowych w linii tematu, np. [ILUG], [SAtalk].
LIST_TAG_RE = re.compile(r"\[([A-Za-z][A-Za-z0-9-]*)\]")
# Adresy w tekście po przetworzeniu: e-mail oraz URL.
ADDRESS_RE = re.compile(r"[^\s<>()\"']+@[^\s<>()\"']+|(?:https?|ftp)://[^\s<>\"']+|www\.[^\s<>\"']+")


def load_train() -> tuple[list[str], np.ndarray]:
    with open(TRAIN, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return [r["text"] for r in rows], np.array([r["label"] for r in rows])


def build_model() -> Pipeline:
    return Pipeline([("vec", build_vectorizer()), ("nb", MultinomialNB())])


def list_tag_words(texts: list[str]) -> set[str]:
    words = set()
    for t in texts:
        subject = t.split("\n", 1)[0]
        for tag in LIST_TAG_RE.findall(subject):
            words.update(TOKEN_RE.findall(tag.lower()))
    return words


def address_counts(texts: list[str]) -> Counter:
    """Ile wystąpień każdego słowa pochodzi z adresów e-mail / URL."""
    c = Counter()
    for t in texts:
        for a in ADDRESS_RE.findall(preprocess(t)):
            c.update(TOKEN_RE.findall(a))
    return c


def cm_line(y_true, y_pred) -> tuple[int, int, int, int]:
    """(spam wykryty, spam przepuszczony, ham poprawnie, ham jako spam)."""
    (hh, hs), (sh, ss) = confusion_matrix(y_true, y_pred, labels=["ham", "spam"])
    return ss, sh, hh, hs


def main() -> int:
    texts, y = load_train()
    n_spam, n_ham = int((y == "spam").sum()), int((y == "ham").sum())

    # ---- kroki 3–4: dopasowanie na train ----
    model = build_model().fit(texts, y)
    vec, nb = model.named_steps["vec"], model.named_steps["nb"]
    vocab = vec.get_feature_names_out()

    # ---- krok 5: zapis i kontrola odczytu ----
    MODEL.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL)
    reloaded = joblib.load(MODEL)
    pred = model.predict(texts)
    same = bool((reloaded.predict(texts) == pred).all())

    # ---- najsilniejsze słowa ----
    ci = {c: i for i, c in enumerate(nb.classes_)}
    score = nb.feature_log_prob_[ci["spam"]] - nb.feature_log_prob_[ci["ham"]]
    X = vec.transform(texts)
    df_spam = np.asarray((X[y == "spam"] > 0).sum(axis=0)).ravel()
    df_ham = np.asarray((X[y == "ham"] > 0).sum(axis=0)).ravel()
    total = np.asarray(X.sum(axis=0)).ravel()
    tags = list_tag_words(texts)
    addr = address_counts(texts)

    def table(idx) -> list[str]:
        out = ["| # | Słowo | log P(w\\|spam) − log P(w\\|ham) | Ile razy bardziej | Spam z tym słowem (/%d) | "
               "Ham z tym słowem (/%d) | %% wystąpień w adresach/URL | Uwagi |" % (n_spam, n_ham),
               "|---|---|---|---|---|---|---|---|"]
        for rank, j in enumerate(idx, 1):
            w = vocab[j]
            share = addr[w] / total[j] if total[j] else 0.0
            notes = []
            if w in tags:
                notes.append("tag listy")
            if share >= 0.5:
                notes.append("adres/URL")
            if df_spam[j] + df_ham[j] <= 2:
                notes.append("rzadkie (≤2 wiad.)")
            out.append(f"| {rank} | `{w}` | {pl(score[j], '+.2f')} | {pl(np.exp(abs(score[j])), '.1f')}× | {df_spam[j]} | {df_ham[j]} | "
                       f"{pl(share, '.0%')} | {', '.join(notes) or '–'} |")
        return out

    order = np.argsort(score, kind="stable")
    top_spam, top_ham = order[::-1][:TOP_N], order[:TOP_N]
    flagged = lambda idx, cond: sum(1 for j in idx if cond(j))
    is_tag = lambda j: vocab[j] in tags
    is_addr = lambda j: total[j] and addr[vocab[j]] / total[j] >= 0.5
    is_rare = lambda j: df_spam[j] + df_ham[j] <= 2

    # ---- eksperyment: równa proporcja klas (tylko train, model zapisany się nie zmienia) ----
    eq = Pipeline([("vec", build_vectorizer()), ("nb", MultinomialNB(class_prior=[0.5, 0.5]))]).fit(texts, y)
    pred_eq = eq.predict(texts)
    changed = pred != pred_eq
    h2s = int((changed & (pred == "ham")).sum())
    s2h = int((changed & (pred == "spam")).sum())
    h2s_true_spam = int((changed & (pred == "ham") & (y == "spam")).sum())

    # Margines decyzji: log P(spam|x) − log P(ham|x). Zmiana proporcji 1/3 → 1/2 przesuwa go o log 2.
    jll = nb.predict_joint_log_proba(X)
    margin = jll[:, ci["spam"]] - jll[:, ci["ham"]]
    min_margin = float(np.abs(margin).min())
    shift = float(np.log(2))

    ss, sh, hh, hs = cm_line(y, pred)
    ss2, sh2, hh2, hs2 = cm_line(y, pred_eq)
    prior = np.exp(nb.class_log_prior_)

    L = ["# Raport z uczenia (kroki 3–5)", "",
         "Wygenerowano przez `src/train.py`. Wszystko liczone wyłącznie na `train.csv` "
         f"({len(texts)} wiad.: {n_ham} ham, {n_spam} spam).", "",
         "## 1. Model", "",
         f"- Reprezentacja: zliczenia słów (`CountVectorizer`, przetwarzanie z `src/preprocess.py`), "
         f"słownik: **{pl(len(vocab), ',')} słów** (wszystkie słowa z train).",
         f"- Model: `MultinomialNB` z ustawieniami domyślnymi: alpha = {pl(nb.alpha, 'g')}, proporcja klas z train: "
         f"ham {pl(prior[ci['ham']], '.3f')}, spam {pl(prior[ci['spam']], '.3f')}.",
         f"- Zapis: `models/model.joblib` (scikit-learn {sklearn.__version__}); "
         f"po ponownym wczytaniu przewidywania na train identyczne: {'**tak**' if same else '**NIE**'}.",
         "",
         "## 2. Kontrolnie: wynik na danych uczących", "",
         "To nie jest ocena modelu (model widział te wiadomości) – sprawdza tylko, czy uczenie przebiegło poprawnie.", "",
         "| | przewidziany spam | przewidziany ham |", "|---|---|---|",
         f"| spam ({n_spam}) | {ss} | {sh} |", f"| ham ({n_ham}) | {hs} | {hh} |", "",
         f"Spam wykryty: {ss}/{n_spam}, ham oznaczony jako spam: {hs}/{n_ham} "
         "(próba przed implementacją, z nieco innymi regułami: 60/60 i 0/120).", "",
         f"## 3. Top {TOP_N} słów wskazujących na spam", "",
         "Miara: log P(w|spam) − log P(w|ham) z wyuczonego modelu (dodatnia = słowo typowe dla spamu). "
         "„Ile razy bardziej” = exp(|miara|). Kolumny „z tym słowem” = liczba wiadomości train zawierających słowo. "
         "Uwagi: *tag listy* – słowo z tagu w nawiasach w temacie (np. `[ILUG]`); *adres/URL* – ≥50% wystąpień "
         "słowa w train pochodzi z adresów e-mail lub URL; *rzadkie* – słowo w ≤2 wiadomościach.", ""]
    L += table(top_spam)
    L += ["", f"## 4. Top {TOP_N} słów wskazujących na ham", "", "Miara ujemna = słowo typowe dla hamu.", ""]
    L += table(top_ham)
    L += ["", "## 5. Odniesienie do niewiadomych z planu (§5)", "",
          "| Założenie | Wynik na train | Wniosek |", "|---|---|---|",
          f"| Model nie opiera się na tagach list / adresach | top 20 spam: tag listy {flagged(top_spam, is_tag)}, "
          f"adres/URL {flagged(top_spam, is_addr)}; top 20 ham: tag listy {flagged(top_ham, is_tag)}, "
          f"adres/URL {flagged(top_ham, is_addr)} | "
          + ("założenie potwierdzone" if not any(flagged(i, f) for i in (top_spam, top_ham) for f in (is_tag, is_addr))
             else "model częściowo opiera się na tagach/adresach – zgodnie z planem zostają, opisane jako ograniczenie")
          + " |",
          f"| Rzadkie słowa nie dominują | rzadkie (≤2 wiad.) w top 20 spam: {flagged(top_spam, is_rare)}, "
          f"w top 20 ham: {flagged(top_ham, is_rare)} | "
          + ("założenie potwierdzone" if not (flagged(top_spam, is_rare) + flagged(top_ham, is_rare))
             else "rzadkie słowa występują wśród najsilniejszych – słownik zostaje pełny, opisane jako ograniczenie")
          + " |",
          f"| Proporcja klas 1/3 nie zaniża recall | przy równej proporcji zmienia się {int(changed.sum())} decyzji "
          f"(ham→spam: {h2s}, w tym prawdziwy spam: {h2s_true_spam}; spam→ham: {s2h}) | "
          + ("na train proporcja klas nie wpływa na decyzje" if not changed.any()
             else "proporcja wpływa na część decyzji – zmiana tylko jako wniosek na przyszłość")
          + " |",
          "", "## 6. Eksperyment: równa proporcja klas (tylko train)", "",
          "Ten sam model z `class_prior = [0.5, 0.5]` zamiast proporcji z train. Wynik służy tylko do opisu; "
          "zapisany model pozostaje bez zmian.", "",
          "| | proporcja z train (1/3 spam) | równa proporcja |", "|---|---|---|",
          f"| spam wykryty (/{n_spam}) | {ss} | {ss2} |",
          f"| ham jako spam (/{n_ham}) | {hs} | {hs2} |",
          f"| zmienione decyzje | – | {int(changed.sum())} (ham→spam: {h2s}, spam→ham: {s2h}) |", "",
          f"Zmiana proporcji z 1/3 na 1/2 przesuwa margines decyzji (log P(spam|x) − log P(ham|x)) o log 2 = {pl(shift, '.2f')}. "
          f"Najmniejszy |margines| na train wynosi {pl(min_margin, '.2f')}, mediana {pl(float(np.median(np.abs(margin))), '.1f')}. "
          + ("Na danych uczących decyzje są tak pewne, że przesunięcie nie może niczego zmienić – sprawdzenie jest więc "
             "słabe: na nowych wiadomościach marginesy mogą być mniejsze." if min_margin > shift
             else "Część decyzji na train leży blisko granicy."), ""]
    # ---- ograniczenia (lista słów wyliczana z danych) ----
    fmt = lambda idx: ", ".join(f"`{vocab[j]}`" for j in idx) or "brak"
    addr_words = [j for j in list(top_spam) + list(top_ham) if is_addr(j)]
    rare_words = [j for j in list(top_spam) + list(top_ham) if is_rare(j)]
    anon = Counter(lab for t, lab in zip(texts, y) if "zzzz@spamassassin.taint.org" in t.lower())
    L += ["## 7. Ograniczenia (bez zmian modelu, zgodnie z planem)", "",
          f"- **Słowa z adresów/URL wśród najsilniejszych:** {fmt(addr_words)}. Model rozpoznaje częściowo "
          "źródło wiadomości (serwery list i serwisów, z których pochodzi easy_ham), a nie tylko treść.",
          f"- **Anonimizacja korpusu:** adres `zzzz@spamassassin.taint.org` (odbiorca zanonimizowany przez autora korpusu) "
          f"występuje w treści {anon.get('spam', 0)} spamów i {anon.get('ham', 0)} hamów z train, więc słowo `zzzz` "
          "niesie informację o sposobie przygotowania korpusu, a nie o spamie (w hamie `zzzz` pojawia się tylko "
          "w tagu `[zzzzteana]`, który daje inne słowo).",
          f"- **Rzadkie słowa wśród najsilniejszych:** {fmt(rare_words)}. Przy zliczeniach słowo powtórzone wiele razy "
          "w jednej wiadomości (np. temat jednego wątku) dostaje dużą wagę.",
          "- **Sprawdzenie proporcji klas jest słabe:** na danych uczących wszystkie decyzje są daleko od granicy (§6).",
          ""]
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(L), encoding="utf-8")
    print(f"Zapisano {MODEL.relative_to(ROOT)} i {REPORT.relative_to(ROOT)}; "
          f"słownik {len(vocab)}, train: spam {ss}/{n_spam}, ham jako spam {hs}/{n_ham}, odczyt zgodny: {same}")
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
