"""Training pipelines for WNUT17 NER models."""

import joblib
import yaml
from wnut_ner.data import PROJECT_ROOT, load_wnut17_dataset
from wnut_ner.evaluate import evaluate_tags, save_results
from wnut_ner.features import sentence_features
from wnut_ner.models.classical import build_crf, build_logistic_regression


def load_model_config()->dict:
    """Load model configurations from the YAML file."""

    config_path = PROJECT_ROOT / "configs" / "model.yaml"

    with config_path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)



def prepare_classical_data(split, id2label: dict[int, str]) -> tuple:
    """Convert a dataset split into CRF features and string labels."""

    features = [sentence_features(tokens) for tokens in split["tokens"]]

    labels = [[id2label[label_id] for label_id in sentence] for sentence in split["ner_tags"]]

    return features, labels



def train_crf(config: dict) -> dict:
    """Train a CRF model and evaluate it on the validation set."""


    model_path = PROJECT_ROOT / "artifacts" / "crf_model.joblib"

    model_path.parent.mkdir(parents=True, exist_ok=True)

    dataset = load_wnut17_dataset()

    id2label = {
        index: label
        for index, label in enumerate(
            dataset["train"].features["ner_tags"].feature.names
        )
    }

    train_features, train_labels = prepare_classical_data(
        dataset["train"], id2label
    )

    validation_features, validation_labels = prepare_classical_data(
        dataset["validation"], id2label
    )

    model = build_crf(config)
    model.fit(train_features, train_labels)

    predictions = model.predict(validation_features)

    results = evaluate_tags(validation_labels, predictions)


    joblib.dump(model, model_path)

    save_results(results, "crf", PROJECT_ROOT / "artifacts")

    return results


def train_logistic_regression(config: dict) -> dict:
    """Train Logistic Regression and evaluate it on the validation set."""

    model_path = PROJECT_ROOT / "artifacts" / "logistic_regression_model.joblib"
    model_path.parent.mkdir(parents=True, exist_ok= True)

    dataset = load_wnut17_dataset()

    id2label = {
        index: label
        for index, label in enumerate(dataset["train"].features["ner_tags"].feature.names)
    }

    train_features, train_labels = prepare_classical_data(dataset["train"], id2label)
    val_features, val_labels = prepare_classical_data(dataset["validation"], id2label)

    flat_train_features = [feature for sentence in train_features for feature in sentence]
    flat_train_labels = [label for sentence in train_labels for label in sentence]
    flat_val_features = [feature for sentence in val_features for feature in sentence]

    model = build_logistic_regression(config)
    model.fit(flat_train_features, flat_train_labels)
    flat_predictions = model.predict(flat_val_features)
    predictions = []
    cursor = 0

    for sentence in val_features:
        next_cursor = cursor + len(sentence)
        predictions.append(flat_predictions[cursor:next_cursor].tolist())
        cursor = next_cursor


    results = evaluate_tags(val_labels, predictions)
    joblib.dump(model, model_path)
    save_results(results, "logistic_regression", PROJECT_ROOT / "artifacts")

    return results


if __name__ == "__main__":
    config = load_model_config()

    crf_results = train_crf(config["classic_ml"]["crf"])
    lr_results = train_logistic_regression(
        config["classic_ml"]["logistic_regression"]
    )

    for model_name, results in (
        ("CRF", crf_results),
        ("Logistic Regression", lr_results),
    ):
        print(f"\n{model_name}")
        for metric in ("precision", "recall", "micro_f1", "macro_f1"):
            print(f"{metric}: {results[metric]:.4f}")