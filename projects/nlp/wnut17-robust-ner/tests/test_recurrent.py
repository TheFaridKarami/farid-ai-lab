import pytest
import torch
from wnut_ner.models.recurrent import (
    RecurrentTagger,
    build_bigru,
    build_bilstm,
    build_rnn,
)

CONFIG = {
    "vocab_size": 20, "embedding_dim": 8, "hidden_dim": 6,
    "num_labels": 3, "num_layers": 1, "dropout": 0.2,
}
BUILDERS = [(build_rnn, torch.nn.RNN), (build_bilstm, torch.nn.LSTM),
            (build_bigru, torch.nn.GRU)]


@pytest.mark.parametrize("builder, layer_type", BUILDERS)
def test_builder_and_output_shape(builder, layer_type):
    model = builder({**CONFIG, "bidirectional": True})
    input_ids = torch.tensor([[2, 3, 4, 5], [6, 7, 0, 0]])
    logits = model(input_ids, torch.tensor([4, 2]))

    assert isinstance(model.recurrent, layer_type)
    assert logits.shape == (2, 4, 3)               # sentences, words, labels
    assert model.classifier.in_features == 12      # 6 per direction


def test_padding_does_not_change_predictions():
    model = build_bilstm({**CONFIG, "bidirectional": True}).eval()
    alone = model(torch.tensor([[6, 7]]), torch.tensor([2]))
    padded = model(torch.tensor([[6, 7, 0, 0]]), torch.tensor([2]))
    assert torch.allclose(alone[0], padded[0, :2])


def test_unknown_type_is_rejected():
    with pytest.raises(ValueError):
        RecurrentTagger(**CONFIG, rnn_type="transformer")