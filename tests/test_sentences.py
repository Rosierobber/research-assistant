from research_assistant.sentences import normalise, sentence_id, split_sentences


def texts(t):
    return [s for _, s in split_sentences(t)]


def test_basic_split():
    assert texts("We train a model. It works well! Does it scale? Yes.") == [
        "We train a model.", "It works well!", "Does it scale?", "Yes."]


def test_abbreviations_do_not_split():
    t = "As shown by He et al. in Fig. 3, deeper nets help, e.g. ResNet. Next sentence here."
    assert texts(t) == ["As shown by He et al. in Fig. 3, deeper nets help, e.g. ResNet.", "Next sentence here."]


def test_initials_and_decimals():
    t = "J. Smith reported 3.57% error. The next one is lower."
    assert texts(t) == ["J. Smith reported 3.57% error.", "The next one is lower."]


def test_offsets_point_into_text():
    t = "First one.  Second one here. Third."
    for off, s in split_sentences(t):
        assert t[off:off + len(s)] == s


def test_empty_text():
    assert split_sentences("") == []
    assert split_sentences("   ") == []


def test_sentence_id_is_stable_and_distinct():
    a = sentence_id("abc", "The cat sat.", 0)
    assert a == sentence_id("abc", "The  cat   sat.", 0)  # whitespace does not change the ID
    assert a != sentence_id("abc", "The cat sat.", 1)    # repeated sentence gets its own ID
    assert a != sentence_id("xyz", "The cat sat.", 0)    # another file gets another ID
    assert a.startswith("S-")


def test_normalise_ligatures():
    assert normalise("ef\ufb01cient  model") == "efficient model"
