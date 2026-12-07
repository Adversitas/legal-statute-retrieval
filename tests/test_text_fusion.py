from statute.fusion import rrf
from statute.text import light_stem, strip_accents, tokenize


def test_tokenize_lowercases_strips_accents_and_stopwords():
    assert tokenize("Quels sont les délais de préavis ?") == ["delai", "preavi"]


def test_light_stem_merges_plurals_but_keeps_numbers_and_short_words():
    assert light_stem("loyers") == light_stem("loyer") == "loyer"
    assert light_stem("1998") == "1998"
    assert light_stem("bail") == "bail"


def test_strip_accents():
    assert strip_accents("Été à Liège") == "Ete a Liege"


def test_rrf_rewards_documents_ranked_well_by_both_lists():
    fused = rrf([[1, 2, 3], [3, 2, 4]])
    assert fused[0] in (2, 3)
    assert set(fused) == {1, 2, 3, 4}
    assert fused.index(2) < fused.index(4)


def test_rrf_respects_depth():
    assert 3 not in rrf([[1, 2, 3]], depth=2)
