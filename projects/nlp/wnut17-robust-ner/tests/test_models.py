import pytest
import yaml
from wnut_ner.data import PROJECT_ROOT
from wnut_ner.models import classical, hybrid, recurrent

CONFIG = yaml.safe_load((PROJECT_ROOT / "configs" / "model.yaml").read_text())
SIZES = {"vocab_size": 100, "num_labels": 13}


@pytest.mark.parametrize("name", ["rnn", "bilstm", "bigru"])
def test_recurrent_config_builds(name):
    builder = getattr(recurrent, f"build_{name}")
    assert builder({**CONFIG["recurrent"][name], **SIZES})


def test_hybrid_config_builds():
    assert hybrid.build_bilstm_crf({**CONFIG["hybrid"]["bilstm_crf"], **SIZES})


def test_classical_configs_build():
    assert classical.build_crf(CONFIG["classic_ml"]["crf"]) is not None
    assert classical.build_logistic_regression(CONFIG["classic_ml"]["logistic_regression"])