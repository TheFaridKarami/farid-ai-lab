import torch
from wnut_ner.models.hybrid import build_bilstm_crf

CONFIG = {
    "vocab_size": 20, "embedding_dim": 8, "hidden_dim": 16,
    "num_labels": 3, "num_layers": 1, "dropout": 0.0,
}
IDS = torch.tensor([[2, 3, 4, 5], [6, 7, 0, 0]])
TAGS = torch.tensor([[0, 1, 2, 0], [1, 2, -100, -100]])
LENGTHS = torch.tensor([4, 2])


def test_emission_shape():
    model = build_bilstm_crf(CONFIG)
    assert model(IDS, LENGTHS).shape == (2, 4, 3)     # sentences, words, tags


def test_loss_is_a_positive_scalar_with_gradients():
    model = build_bilstm_crf(CONFIG)
    loss = model.compute_loss(model(IDS, LENGTHS), TAGS, LENGTHS)
    assert loss.ndim == 0 and loss.item() > 0         # negative log-likelihood
    loss.backward()
    assert model.crf.transitions.grad is not None     # CRF layer is learning


def test_loss_ignores_padding_tags():
    model = build_bilstm_crf(CONFIG)
    emissions = model(IDS, LENGTHS)
    zeros = TAGS.masked_fill(TAGS == -100, 0)
    assert torch.allclose(
        model.compute_loss(emissions, TAGS, LENGTHS),
        model.compute_loss(emissions, zeros, LENGTHS),
    )


def test_decode_returns_one_tag_per_real_word():
    model = build_bilstm_crf(CONFIG).eval()
    paths = model.decode(model(IDS, LENGTHS), LENGTHS)
    assert [len(path) for path in paths] == [4, 2]


def test_can_memorize_a_tiny_batch():
    torch.manual_seed(0)
    model = build_bilstm_crf(CONFIG)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
    for _ in range(100):
        optimizer.zero_grad()
        model.compute_loss(model(IDS, LENGTHS), TAGS, LENGTHS).backward()
        optimizer.step()
    model.eval()
    assert model.decode(model(IDS, LENGTHS), LENGTHS) == [[0, 1, 2, 0], [1, 2]]