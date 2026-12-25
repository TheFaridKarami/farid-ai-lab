from types import SimpleNamespace

import pytest
import torch
from wnut_ner.predict import load_predictor, predict_entities

ID2LABEL = {0: "O", 1: "B-location", 2: "I-location"}
TEXT = "in New York"


class FakeEncoding(dict):
    """Pretends to be tokenizer output: [CLS] in New Yo ##rk [SEP]."""

    def __init__(self):
        super().__init__(
            input_ids=torch.zeros((1, 6), dtype=torch.long),
            offset_mapping=torch.tensor([[[0, 0], [0, 2], [3, 6], [7, 9], [9, 11], [0, 0]]][0:1]),
        )

    def word_ids(self, batch_index=0):
        return [None, 0, 1, 2, 2, None]

    def to(self, device):
        return self


class FakeTokenizer:
    is_fast = True

    def __call__(self, text, **kwargs):
        return FakeEncoding()


class FakeModel(torch.nn.Module):
    """Always predicts the label IDs it was given."""

    def __init__(self, label_ids):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))   # gives the model a device
        self.label_ids = torch.tensor([label_ids])

    def forward(self, input_ids):
        logits = torch.nn.functional.one_hot(self.label_ids, num_classes=3) * 10.0
        return SimpleNamespace(logits=logits)


def predict(label_ids):
    return predict_entities(TEXT, FakeModel(label_ids), FakeTokenizer(), ID2LABEL)


def test_merges_words_and_subwords_into_one_entity():
    entity, = predict([0, 0, 1, 2, 0, 0])     # ##rk says O and must be ignored
    assert (entity["text"], entity["label"]) == ("New York", "location")
    assert (entity["start"], entity["end"]) == (3, 11)
    assert entity["confidence"] > 0.99


def test_no_entities():
    assert predict([0] * 6) == []


def test_blank_text():
    assert predict_entities("   ", None, None, ID2LABEL) == []


def test_non_string_input():
    with pytest.raises(TypeError):
        predict_entities(123, None, None, ID2LABEL)


def test_slow_tokenizer_is_rejected():
    with pytest.raises(ValueError):
        predict_entities(TEXT, None, SimpleNamespace(is_fast=False), ID2LABEL)


def test_missing_model_directory(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_predictor(tmp_path / "missing")