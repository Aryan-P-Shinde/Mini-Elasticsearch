import os, sys, shutil, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mini_es import MiniES, Analyzer, english_analyzer, simple_analyzer
from mini_es.stemmer import stem

# Reference pairs straight from Porter's paper / reference vocabulary
PORTER = """caresses caress|ponies poni|ties ti|caress caress|cats cat|feed feed|agreed agre|plastered plaster|
bled bled|motoring motor|sing sing|conflated conflat|troubled troubl|sized size|hopping hop|tanned tan|
falling fall|hissing hiss|fizzed fizz|failing fail|filing file|happy happi|sky sky|relational relat|
conditional condit|rational ration|valenci valenc|hesitanci hesit|digitizer digit|radicalli radic|
differentli differ|vileli vile|analogousli analog|vietnamization vietnam|predication predic|operator oper|
feudalism feudal|decisiveness decis|hopefulness hope|callousness callous|formaliti formal|sensitiviti sensit|
sensibiliti sensibl|triplicate triplic|formative form|formalize formal|electriciti electr|electrical electr|
hopeful hope|goodness good|revival reviv|allowance allow|inference infer|airliner airlin|gyroscopic gyroscop|
adjustable adjust|defensible defens|irritant irrit|replacement replac|adjustment adjust|dependent depend|
adoption adopt|homologou homolog|communism commun|activate activ|angulariti angular|homologous homolog|
effective effect|bowdlerize bowdler|probate probat|rate rate|cease ceas|controll control|roll roll|
generalization gener|oscillators oscil|distributed distribut|systems system|coordinate coordin|
computers comput|algorithms algorithm|learning learn|machine machin"""


def test_porter_reference_vocabulary():
    pairs = [p.split() for p in PORTER.replace("\n", "").split("|")]
    bad = [(w, stem(w), want) for w, want in pairs if stem(w) != want]
    assert not bad, bad


def toks(an, text):
    return [(t, p) for t, p in an.analyze(text)]


def test_chain_and_gaps():
    an = Analyzer()
    assert toks(an, "The QUICK <b>brown</b> foxes &amp; the dogs!") == [
        ("quick", 1), ("brown", 2), ("fox", 3), ("dog", 5)]      # stopword gaps keep positions
    assert toks(simple_analyzer(), "The Foxes") == [("the", 0), ("foxes", 1)]


def test_unicode_folding_and_indic():
    an = Analyzer()
    assert [t for t, _ in an.analyze("Café NAÏVE résumé")] == ["cafe", "naiv", "resum"]
    hindi = "हिंदी भाषा"                      # matras/virama must not split or get stripped
    assert [t for t, _ in an.analyze(hindi)] == ["हिंदी", "भाषा"]
    assert [t for t, _ in an.analyze("पुणे city 2026")] == ["पुणे", "citi", "2026"]


def test_synonym_filter_positions():
    an = english_analyzer(synonyms=["car, automobile", "tv => television, telly"])
    out = toks(an, "car on tv")
    assert ("car", 0) in out and ("automobil", 0) in out           # alternatives share a position
    assert ("televis", 2) in out and ("telli", 2) in out and ("tv", 2) not in out   # explicit replaces
    try:
        english_analyzer(synonyms=["new york => ny"])
        assert False
    except ValueError:
        pass


def test_config_roundtrip():
    an = english_analyzer(synonyms=["a1, b1"])
    again = Analyzer.from_config(an.config())
    assert again.config() == an.config()
    assert again.analyze("A1 running") == an.analyze("A1 running")


def make_engine(**kw):
    es = MiniES(analyzer=english_analyzer(), **kw)
    for i, (t, b) in enumerate([
        ("Automobile engine repair", "fixing the engine of an old automobile"),
        ("Bicycle frame", "lightweight carbon frame"),
        ("Car wash", "cheap car wash near you"),
    ]):
        es.index({"id": i, "title": t, "body": b})
    return es


SYN = english_analyzer(synonyms=["car, automobile, vehicle"])


def test_query_time_synonyms_no_reindex():
    es = make_engine()
    assert {h.id for h in es.search("car")} == {2}                 # no synonyms yet
    es.search_analyzer = SYN                                       # change at query time only
    assert {h.id for h in es.search("car")} == {0, 2}
    assert {h.id for h in es.search("vehicle")} == {0, 2}


def test_synonym_groups_with_and_and_phrases():
    es = make_engine()
    es.search_analyzer = SYN
    assert {h.id for h in es.search("car engine", operator="and")} == {0}   # (car|automobile) AND engine
    assert {h.id for h in es.search('"car engine"')} == {0}                 # phrase through alternatives
    assert {h.id for h in es.search('"car wash"')} == {2}
    assert es.search('"engine car"') == []
    # no double counting: doc with both 'car' and 'automobile' scores like one clause
    es.index({"id": 9, "title": "car automobile", "body": "car automobile"})
    hits = {h.id: h.score for h in es.search("car")}
    assert hits[9] < 3 * hits[2]


def test_analyze_helper():
    es = make_engine(); es.search_analyzer = SYN
    assert [t["term"] for t in es.analyze("running cars")] == ["run", "car"]
    assert {t["term"] for t in es.analyze("car", "search")} == {"car", "automobil", "vehicl"}


def test_analyzer_mismatch_on_reopen():
    d = tempfile.mkdtemp()
    try:
        es = MiniES(path=d, analyzer=english_analyzer()); es.index({"id": 1, "title": "x", "body": "running"})
        es.commit(); es.close()
        MiniES(path=d, analyzer=english_analyzer(), search_analyzer=SYN)   # search analyzer may differ
        try:
            MiniES(path=d, analyzer=simple_analyzer())
            assert False, "index analyzer mismatch must be rejected"
        except ValueError as e:
            assert "analyzer" in str(e)
    finally:
        shutil.rmtree(d)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
