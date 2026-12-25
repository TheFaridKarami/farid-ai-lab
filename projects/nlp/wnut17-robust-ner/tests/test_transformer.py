import pytest
from transformers import BertConfig, BertForTokenClassification
from wnut_ner.models import transformer

LABELS = ["O", "B-location", "I-location"]
ID2LABEL = dict(enumerate(LABELS))
LABEL2ID = {label: i for i, label in ID2LABEL.items()}


@pytest.fixture(autouse=True)
def tiny_bert(monkeypatch):
    """Replace from_pretrained with a tiny random BERT."""
    def fake_from_pretrained(name, ignore_mismatched_sizes, **label_settings):
        config = BertConfig(
            vocab_size=30, hidden_size=8, num_hidden_layers=1,
            num_attention_heads=2, intermediate_size=16, **label_settings,
        )
        return BertForTokenClassification(config)

    monkeypatch.setattr(
        transformer.AutoModelForTokenClassification,
        "from_pretrained", fake_from_pretrained,
    )


def build(**settings):
    config = {"pretrained_model_name": "fake", **settings}
    return transformer.build_transformer(config, len(LABELS), ID2LABEL, LABEL2ID)


def test_label_settings_reach_the_model():
    model = build()
    assert model.classifier.out_features == 3
    assert model.config.id2label == ID2LABEL
    assert model.config.label2id == LABEL2ID


def test_encoder_is_trainable_by_default():
    assert all(p.requires_grad for p in build().parameters())


def test_freeze_encoder_keeps_classifier_trainable():
    model = build(freeze_encoder=True)
    assert not any(p.requires_grad for p in model.base_model.parameters())
    assert all(p.requires_grad for p in model.classifier.parameters())