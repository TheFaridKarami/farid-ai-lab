from wnut_ner.data import (
    build_vocabularies,
    encode_characters,
    pad_character_sequences,
    pad_sequences,
)

# A tiny fake dataset, so tests need no download
FAKE = {"train": {"tokens": [["I", "won"], ["I"]]}}


def test_rare_words_are_left_out():
    word2id, *_ = build_vocabularies(FAKE, min_frequency=2)
    assert "I" in word2id          # appears twice
    assert "won" not in word2id    # appears once


def test_label_padding():
    padded = pad_sequences([[1, 2], [3]], padding_value=-100)
    assert padded.tolist() == [[1, 2], [3, -100]]


def test_character_padding_shape():
    _, _, char2id, _ = build_vocabularies(FAKE)
    encoded = encode_characters([["I", "won"], ["ok"]], char2id)
    padded = pad_character_sequences(encoded)
    assert padded.shape == (2, 2, 3)    # sentences, words, characters
    assert padded[1, 1].sum() == 0      # the missing word is all padding