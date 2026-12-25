from sklearn_crfsuite import CRF
from wnut_ner.models.classical import build_crf, build_logistic_regression


def test_crf_uses_config():
    model = build_crf({"algorithm": "lbfgs", "c1": 0.5, "c2": 0.2})
    assert isinstance(model, CRF)
    assert (model.c1, model.c2) == (0.5, 0.2)


def test_crf_learns_tiny_data():
    X = [[{"word": "in"}, {"word": "paris"}]] * 5     # list of sentences
    y = [["O", "B-location"]] * 5
    model = build_crf({"algorithm": "lbfgs", "max_iterations": 50})
    model.fit(X, y)
    assert list(model.predict(X[:1])[0]) == ["O", "B-location"]


def test_logistic_regression_learns_tiny_data():
    X = [{"word": "in"}, {"word": "paris"}] * 5       # flat list of tokens
    y = ["O", "B-location"] * 5
    model = build_logistic_regression({"max_iter": 200})
    model.fit(X, y)
    assert model.predict(X[:2]).tolist() == ["O", "B-location"]
    assert model.named_steps["classifier"].max_iter == 200