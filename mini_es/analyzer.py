"""Analysis chain: char filters -> tokenizer -> token filters  (doc section 3).

Every component is tiny, has a `type` and a `config()`, and can be rebuilt from
that config. The engine stores the *index-time* analyzer's config in the
manifest, so reopening an index with a different analyzer fails loudly instead
of silently returning garbage.

Tokens are (term, position). Stopword removal leaves position gaps. Synonym
expansion emits extra terms at the SAME position (Lucene's posInc=0), which the
query side treats as alternatives. Use synonyms on the search analyzer
(query time) so you can change them without reindexing.
"""
import html
import re
import unicodedata

from . import stemmer

STOPWORDS = frozenset(
    "a an and are as at be but by for if in into is it no not of on or such "
    "that the their then there these they this to was will with".split()
)

_ASCII_WORD = re.compile(r"[A-Za-z0-9]+")
_TAG_RE = re.compile(r"<[^>]+>")


# ------------------------------------------------------------------ char filters
class HtmlStripCharFilter:
    type = "html_strip"

    def __call__(self, text: str) -> str:
        return html.unescape(_TAG_RE.sub(" ", text))

    def config(self):
        return {"type": self.type}


class NormalizeCharFilter:
    """Unicode NFKC (full-width -> ASCII, ligatures, compatibility forms)."""
    type = "nfkc"

    def __call__(self, text: str) -> str:
        return unicodedata.normalize("NFKC", text)

    def config(self):
        return {"type": self.type}


# ------------------------------------------------------------------- tokenizers
def _is_word_char(ch: str) -> bool:
    # letters/digits, plus combining marks (matras, virama, anusvara...) so that
    # Devanagari etc. don't get split in the middle of a word
    return ch != "_" and (ch.isalnum() or unicodedata.category(ch)[0] == "M")


class StandardTokenizer:
    type = "standard"

    def __call__(self, text: str) -> list[tuple[str, int]]:
        if text.isascii():
            return [(m, i) for i, m in enumerate(_ASCII_WORD.findall(text))]
        out, cur = [], []
        for ch in text:
            if _is_word_char(ch):
                cur.append(ch)
            elif cur:
                out.append("".join(cur)); cur = []
        if cur:
            out.append("".join(cur))
        return [(t, i) for i, t in enumerate(out)]

    def config(self):
        return {"type": self.type}


class WhitespaceTokenizer:
    type = "whitespace"

    def __call__(self, text: str) -> list[tuple[str, int]]:
        return [(t, i) for i, t in enumerate(text.split())]

    def config(self):
        return {"type": self.type}


# ---------------------------------------------------------------- token filters
class LowercaseFilter:
    type = "lowercase"

    def __call__(self, tokens):
        return [(t.lower(), p) for t, p in tokens]

    def config(self):
        return {"type": self.type}


def _fold(term: str) -> str:
    """Strip accents from Latin letters only (cafe/naive/resume). Anything whose
    decomposition isn't Latin (Devanagari, CJK...) is left untouched, since
    stripping 'combining' marks there would destroy the word."""
    if term.isascii():
        return term
    out = []
    for ch in term:
        if ch.isascii():
            out.append(ch)
            continue
        d = unicodedata.normalize("NFKD", ch)
        if d and d[0].isascii():
            out.append("".join(c for c in d if not unicodedata.combining(c)))
        else:
            out.append(ch)
    return "".join(out)


fold_ascii = _fold   # also used to normalize wildcard/fuzzy query terms


class AsciiFoldingFilter:
    type = "asciifolding"

    def __call__(self, tokens):
        return [(_fold(t), p) for t, p in tokens]

    def config(self):
        return {"type": self.type}


class StopFilter:
    type = "stop"

    def __init__(self, words=STOPWORDS):
        self.words = frozenset(words)

    def __call__(self, tokens):
        return [(t, p) for t, p in tokens if t not in self.words]   # gaps stay

    def config(self):
        return {"type": self.type, "words": sorted(self.words)}


class StemFilter:
    """Porter stemmer on plain ASCII-alphabetic tokens; everything else as-is."""
    type = "porter_stem"

    def __call__(self, tokens):
        return [(stemmer.stem(t) if t.isascii() and t.isalpha() else t, p)
                for t, p in tokens]

    def config(self):
        return {"type": self.type}


class SynonymMap:
    """Solr-style rules, single-word terms only:
         car, automobile, vehicle     equivalence: each expands to all of them
         ipod => ipod, i-pod          explicit: left is replaced by the right
       Lines starting with # are comments. A term in several rules: last rule wins.
    """

    def __init__(self, rules):
        self.rules = [r.strip() for r in rules if r.strip() and not r.strip().startswith("#")]
        self.map: dict[str, tuple[str, ...]] = {}
        for r in self.rules:
            if "=>" in r:
                lhs, rhs = r.split("=>", 1)
                targets = tuple(dict.fromkeys(t.strip().lower() for t in rhs.split(",") if t.strip()))
                sources = [s.strip().lower() for s in lhs.split(",") if s.strip()]
            else:
                targets = tuple(dict.fromkeys(t.strip().lower() for t in r.split(",") if t.strip()))
                sources = list(targets)
            for term in (*sources, *targets):
                if " " in term:
                    raise ValueError(f"multi-word synonyms are not supported: '{term}'")
            for s in sources:
                self.map[s] = targets


class SynonymFilter:
    type = "synonym"

    def __init__(self, rules):
        self.synonyms = rules if isinstance(rules, SynonymMap) else SynonymMap(rules)

    def __call__(self, tokens):
        out = []
        for t, p in tokens:
            for s in self.synonyms.map.get(t, (t,)):
                out.append((s, p))                  # same position = alternatives
        return out

    def config(self):
        return {"type": self.type, "rules": self.synonyms.rules}


_REGISTRY = {c.type: c for c in (
    HtmlStripCharFilter, NormalizeCharFilter, StandardTokenizer, WhitespaceTokenizer,
    LowercaseFilter, AsciiFoldingFilter, StopFilter, StemFilter, SynonymFilter)}


def _build(cfg: dict):
    cfg = dict(cfg)
    return _REGISTRY[cfg.pop("type")](**cfg)


# --------------------------------------------------------------------- analyzer
class Analyzer:
    """Analyzer() with no arguments = the English chain:
    html_strip -> standard tokenizer -> lowercase, asciifolding, stop, porter."""

    def __init__(self, char_filters=None, tokenizer=None, filters=None):
        if char_filters is None and tokenizer is None and filters is None:
            char_filters = [HtmlStripCharFilter()]
            tokenizer = StandardTokenizer()
            filters = [LowercaseFilter(), AsciiFoldingFilter(), StopFilter(), StemFilter()]
        self.char_filters = list(char_filters or [])
        self.tokenizer = tokenizer or StandardTokenizer()
        self.filters = list(filters or [])

    def analyze(self, text: str) -> list[tuple[str, int]]:
        for cf in self.char_filters:
            text = cf(text)
        tokens = self.tokenizer(text)
        for f in self.filters:
            tokens = f(tokens)
        seen, out = set(), []
        for tp in tokens:                           # drop exact (term, pos) dupes
            if tp not in seen:
                seen.add(tp)
                out.append(tp)
        return out

    def config(self) -> dict:
        return {
            "char_filters": [c.config() for c in self.char_filters],
            "tokenizer": self.tokenizer.config(),
            "filters": [f.config() for f in self.filters],
        }

    @classmethod
    def from_config(cls, cfg: dict) -> "Analyzer":
        return cls([_build(c) for c in cfg["char_filters"]], _build(cfg["tokenizer"]),
                   [_build(f) for f in cfg["filters"]])


def english_analyzer(synonyms=None, stopwords=STOPWORDS, stem: bool = True) -> Analyzer:
    """Standard English chain; `synonyms` = list of rule strings (see SynonymMap)."""
    filters = [LowercaseFilter(), AsciiFoldingFilter(), StopFilter(stopwords)]
    if synonyms:
        filters.append(SynonymFilter(synonyms))     # before stemming, like Lucene
    if stem:
        filters.append(StemFilter())
    return Analyzer([HtmlStripCharFilter()], StandardTokenizer(), filters)


def simple_analyzer() -> Analyzer:
    """Lowercase tokens only: no stopwords, no stemming."""
    return Analyzer([HtmlStripCharFilter()], StandardTokenizer(), [LowercaseFilter()])
