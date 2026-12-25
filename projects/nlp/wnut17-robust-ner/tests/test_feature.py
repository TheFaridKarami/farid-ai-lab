from wnut_ner.features import (
    context_features,
    sentence_features,
    token_features,
    word_shape,
)


def test_word_shape():
    assert word_shape("iPhone7") == "xXxxxxd"
    assert word_shape("#AI-2") == "#XX-d"          # punctuation is kept


def test_token_features():
    features = token_features("Paris")
    assert features["lower"] == "paris"
    assert features["is_title"] is True
    assert features["prefix_3"] == "par"
    assert features["suffix_2"] == "is"


def test_tweet_signals():
    assert token_features("@elonmusk")["is_mention"]
    assert token_features("#nlp")["is_hashtag"]
    assert token_features("HTTP://t.co/x")["is_url"]   # case doesn't matter


def test_context_in_the_middle():
    features = context_features(["I", "visit", "Paris"], 1)
    assert features["-1:lower"] == "i"
    assert features["+1:lower"] == "paris"
    assert "BOS" not in features and "EOS" not in features


def test_single_word_is_both_start_and_end():
    assert context_features(["Hi"], 0) == {"BOS": True, "EOS": True}


def test_one_dictionary_per_token():
    features = sentence_features(["I", "visit", "Paris"])
    assert len(features) == 3
    assert features[0]["BOS"] and features[-1]["EOS"]
    assert sentence_features([]) == []             # empty input is safe