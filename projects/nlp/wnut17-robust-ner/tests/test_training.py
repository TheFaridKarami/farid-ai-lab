import pytest
import torch
from datasets import ClassLabel, Dataset, DatasetDict, Features, Sequence, Value
from torch.utils.data import DataLoader
from transformers import BertConfig, BertForTokenClassification
from wnut_ner.models.hybrid import build_bilstm_crf
from wnut_ner.models.recurrent import build_bilstm
from wnut_ner.training import (
    classical_train,
    hybrid_train,
    recurrent_train,
    transformer_train,
)

LABELS = ["O", "B-location", "I-location"]
ID2LABEL = dict(enumerate(LABELS))
MODEL = {"vocab_size": 10, "embedding_dim": 8, "hidden_dim": 8,
         "num_labels": 3, "num_layers": 1, "dropout": 0.0}


def tiny_split():
    features = Features({"tokens": Sequence(Value("string")),
                         "ner_tags": Sequence(ClassLabel(names=LABELS))})
    data = {"tokens": [["in", "Paris"], ["hello"]] * 4, "ner_tags": [[0, 1], [0]] * 4}
    return Dataset.from_dict(data, features=features)


def loader(module):
    data = module.NERDataset([[2, 3], [4]], [[0, 1], [0]])
    return DataLoader(data, batch_size=2, collate_fn=module.collate_fn)


# Classical
def test_prepare_classical_data_is_aligned():
    features, tags = classical_train.prepare_classical_data(tiny_split(), ID2LABEL)
    assert [len(f) for f in features] == [len(t) for t in tags]
    assert tags[0] == ["O", "B-location"]


@pytest.mark.parametrize("name", ["train_crf", "train_logistic_regression"])
def test_classical_training_saves_outputs(name, monkeypatch, tmp_path):
    dataset = DatasetDict(train=tiny_split(), validation=tiny_split())
    monkeypatch.setattr(classical_train, "load_wnut17_dataset", lambda: dataset)
    monkeypatch.setattr(classical_train, "PROJECT_ROOT", tmp_path)
    results = getattr(classical_train, name)({"max_iterations": 20} if name == "train_crf" else {})
    assert "micro_f1" in results
    assert len(list((tmp_path / "artifacts").iterdir())) == 2   # model and scores


# Neural
@pytest.mark.parametrize("module", [recurrent_train, hybrid_train])
def test_collate_pads_words_and_labels(module):
    batch = next(iter(loader(module)))
    assert batch["input_ids"].tolist() == [[2, 3], [4, 0]]
    assert batch["labels"].tolist() == [[0, 1], [0, -100]]
    assert batch["lengths"].tolist() == [2, 1]


def test_recurrent_epoch_and_evaluation():
    model = build_bilstm({**MODEL, "bidirectional": True})
    data, device = loader(recurrent_train), torch.device("cpu")
    loss = recurrent_train.train_one_epoch(
        model, data, torch.optim.Adam(model.parameters()),
        torch.nn.CrossEntropyLoss(ignore_index=-100), device, 1.0)
    assert loss > 0
    assert "micro_f1" in recurrent_train.evaluate_model(model, data, device, ID2LABEL)


def test_hybrid_epoch_and_evaluation():
    model = build_bilstm_crf(MODEL)
    data, device = loader(hybrid_train), torch.device("cpu")
    loss = hybrid_train.train_one_epoch(
        model, data, torch.optim.Adam(model.parameters()), device, 1.0)
    assert loss > 0
    assert "micro_f1" in hybrid_train.evaluate_model(model, data, device, ID2LABEL)


# Transformer
def test_alignment_labels_first_subword_only():
    class Encoding(dict):
        def word_ids(self, batch_index):
            return [None, 0, 1, 1, None]          # second word has two pieces

    def tokenizer(sentences, **kwargs):
        return Encoding(input_ids=[[0] * 5 for _ in sentences])

    data = Dataset.from_dict({"tokens": [["New", "York"]], "ner_tags": [[1, 2]]})
    result = transformer_train.tokenize_and_align_labels(data, tokenizer, 128)
    assert result[0]["labels"] == [-100, 1, 2, -100, -100]


def test_scheduler_warms_up_then_decays():
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
    scheduler = transformer_train.create_scheduler(optimizer, 10, 0.2)
    rates = [optimizer.param_groups[0]["lr"]]
    for _ in range(10):
        optimizer.step()
        scheduler.step()
        rates.append(optimizer.param_groups[0]["lr"])
    assert (rates[0], rates[2], rates[10]) == (0.0, 1.0, 0.0)


def test_transformer_epoch():
    model = BertForTokenClassification(BertConfig(
        vocab_size=10, hidden_size=8, num_hidden_layers=1,
        num_attention_heads=2, intermediate_size=16, num_labels=3))
    batch = {"input_ids": torch.tensor([[1, 2, 3]]),
             "attention_mask": torch.ones(1, 3, dtype=torch.long),
             "labels": torch.tensor([[-100, 1, -100]])}
    optimizer = torch.optim.AdamW(model.parameters())
    scheduler = transformer_train.create_scheduler(optimizer, 1, 0.0)
    loss = transformer_train.train_one_epoch(
        model, [batch], optimizer, scheduler, torch.device("cpu"))
    assert loss > 0