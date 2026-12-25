import pytest
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import BertConfig, BertForTokenClassification, PreTrainedTokenizerFast
from wnut_ner.predict import load_predictor, predict_entities


@pytest.fixture
def predictor(tmp_path):
    """Save a tiny model that tags everything B-location, then load it."""
    vocab = {"[PAD]": 0, "[UNK]": 1, "in": 2, "Paris": 3}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]"
    ).save_pretrained(tmp_path)

    model = BertForTokenClassification(BertConfig(
        vocab_size=4, hidden_size=8, num_hidden_layers=1,
        num_attention_heads=2, intermediate_size=16,
        id2label={0: "O", 1: "B-location"}, label2id={"O": 0, "B-location": 1},
    ))
    model.classifier.weight.data.zero_()
    model.classifier.bias.data.fill_(0)
    model.classifier.bias.data[1] = 10          # always predict B-location
    model.save_pretrained(tmp_path)

    return load_predictor(tmp_path, device="cpu")


def test_saved_model_predicts_end_to_end(predictor):
    entities = predict_entities("in Paris", *predictor)
    assert [(e["text"], e["start"], e["end"]) for e in entities] == [
        ("in", 0, 2), ("Paris", 3, 8)]


def test_long_input_is_truncated(predictor):
    assert len(predict_entities("in Paris", *predictor, max_length=1)) == 1