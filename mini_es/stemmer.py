"""Porter stemmer (M.F. Porter, 1980), from scratch. English only.

Word shape is [C](VC){m}[V]; most rules only fire above a minimum "measure" m.
"""
import re
from functools import lru_cache

_STEP2 = sorted((
    ("ational", "ate"), ("tional", "tion"), ("enci", "ence"), ("anci", "ance"),
    ("izer", "ize"), ("abli", "able"), ("alli", "al"), ("entli", "ent"),
    ("eli", "e"), ("ousli", "ous"), ("ization", "ize"), ("ation", "ate"),
    ("ator", "ate"), ("alism", "al"), ("iveness", "ive"), ("fulness", "ful"),
    ("ousness", "ous"), ("aliti", "al"), ("iviti", "ive"), ("biliti", "ble"),
), key=lambda x: -len(x[0]))
_STEP3 = sorted((
    ("icate", "ic"), ("ative", ""), ("alize", "al"), ("iciti", "ic"),
    ("ical", "ic"), ("ful", ""), ("ness", ""),
), key=lambda x: -len(x[0]))
_STEP4 = sorted((
    "al", "ance", "ence", "er", "ic", "able", "ible", "ant", "ement", "ment",
    "ent", "ion", "ou", "ism", "ate", "iti", "ous", "ive", "ize",
), key=lambda s: -len(s))
_RUNS = re.compile(r"(.)\1+")


def _cons(w: str, i: int) -> bool:
    c = w[i]
    if c in "aeiou":
        return False
    if c == "y":
        return i == 0 or not _cons(w, i - 1)
    return True


def _m(stem: str) -> int:
    """Measure: number of VC sequences."""
    form = "".join("c" if _cons(stem, i) else "v" for i in range(len(stem)))
    return _RUNS.sub(r"\1", form).count("vc")


def _has_vowel(stem: str) -> bool:
    return any(not _cons(stem, i) for i in range(len(stem)))


def _doublec(w: str) -> bool:
    return len(w) >= 2 and w[-1] == w[-2] and _cons(w, len(w) - 1)


def _cvc(w: str) -> bool:
    n = len(w)
    return (n >= 3 and _cons(w, n - 3) and not _cons(w, n - 2)
            and _cons(w, n - 1) and w[-1] not in "wxy")


def _replace(w: str, table, min_m: int) -> str:
    for suf, rep in table:                     # longest suffix wins, then stop
        if w.endswith(suf):
            stem = w[: -len(suf)]
            return stem + rep if _m(stem) > min_m else w
    return w


@lru_cache(maxsize=65536)
def stem(w: str) -> str:
    if len(w) <= 2:
        return w
    # 1a: plurals
    if w.endswith("sses"):
        w = w[:-2]
    elif w.endswith("ies"):
        w = w[:-2]
    elif w.endswith("ss"):
        pass
    elif w.endswith("s"):
        w = w[:-1]
    # 1b: -eed / -ed / -ing
    if w.endswith("eed"):
        if _m(w[:-3]) > 0:
            w = w[:-1]
    else:
        for suf in ("ed", "ing"):
            if w.endswith(suf) and _has_vowel(w[: -len(suf)]):
                w = w[: -len(suf)]
                if w.endswith(("at", "bl", "iz")):
                    w += "e"
                elif _doublec(w) and w[-1] not in "lsz":
                    w = w[:-1]
                elif _m(w) == 1 and _cvc(w):
                    w += "e"
                break
    # 1c: y -> i
    if w.endswith("y") and _has_vowel(w[:-1]):
        w = w[:-1] + "i"
    w = _replace(w, _STEP2, 0)
    w = _replace(w, _STEP3, 0)
    # 4: delete suffixes when m > 1
    for suf in _STEP4:
        if w.endswith(suf):
            s = w[: -len(suf)]
            if _m(s) > 1 and (suf != "ion" or s.endswith(("s", "t"))):
                w = s
            break
    # 5a: final e
    if w.endswith("e"):
        s = w[:-1]
        m = _m(s)
        if m > 1 or (m == 1 and not _cvc(s)):
            w = s
    # 5b: -ll
    if _m(w) > 1 and _doublec(w) and w.endswith("l"):
        w = w[:-1]
    return w
