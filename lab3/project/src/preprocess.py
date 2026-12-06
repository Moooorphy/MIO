"""Przetwarzanie tekstu wiadomości – wspólne dla uczenia (train.py) i klasyfikacji (predict.py).

Reguły (plan.md §2 + decyzje z plan_implementacji.md):
  1. usunięcie komentarzy i znaczników HTML (zastępowane spacją, żeby nie sklejać słów),
  2. zamiana encji HTML na znaki (po usunięciu znaczników, żeby &lt;b&gt; nie zniknęło jako znacznik),
  3. małe litery,
  4. tokeny: słowa = ciągi liter i cyfr (także litery spoza ASCII, jednoznakowe), każdy '!' i każdy '$'
     osobno ('!!!' -> trzy tokeny '!'). Podkreślenie '_' rozdziela słowa ('_Ian' -> 'ian',
     'max_value' -> 'max', 'value'). Słowa z adresów e-mail i URL zostają jako zwykłe słowa.

Funkcje są zdefiniowane na poziomie modułu, żeby zapisany model (joblib) dało się wczytać.
"""
import html
import re

from sklearn.feature_extraction.text import CountVectorizer

# Komentarze HTML <!-- ... --> (mogą obejmować wiele linii).
HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)

# Znacznik HTML: '<' lub '</', nazwa = litera + litery/cyfry, potem od razu '>', spacja lub '/'.
# Deklaracje typu <!DOCTYPE ...>. Adresy w nawiasach (<jan@example.com>, <http://...>) NIE pasują,
# bo po nazwie występuje '@', '.' lub ':', a nie spacja, '/' ani '>'.
HTML_TAG_RE = re.compile(r"</?[a-z][a-z0-9]*(?:[\s/][^<>]*)?>|<![^<>]*>", re.IGNORECASE)

# [^\W_] = litera lub cyfra (\w bez podkreślenia).
TOKEN_PATTERN = r"[^\W_]+|!|\$"
TOKEN_RE = re.compile(TOKEN_PATTERN)


def preprocess(text: str) -> str:
    """Tekst wiadomości -> tekst po usunięciu HTML, zamianie encji i zmianie na małe litery."""
    text = HTML_COMMENT_RE.sub(" ", text)
    text = HTML_TAG_RE.sub(" ", text)
    text = html.unescape(text)
    return text.lower()


def tokenize(text: str) -> list[str]:
    """Pełna tokenizacja jednej wiadomości (to samo, co robi wektoryzator)."""
    return TOKEN_RE.findall(preprocess(text))


def build_vectorizer() -> CountVectorizer:
    """Reprezentacja: zliczenia słów, słownik ze wszystkich słów train (bez słów stop, bez limitu)."""
    return CountVectorizer(
        preprocessor=preprocess,  # przy własnym preprocesorze sklearn nie zmienia wielkości liter sam
        token_pattern=TOKEN_PATTERN,
        lowercase=False,
    )
