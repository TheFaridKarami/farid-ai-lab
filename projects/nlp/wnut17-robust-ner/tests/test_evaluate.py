import json

import pytest
from wnut_ner.data import IGNORE_INDEX
from wnut_ner.evaluate import evaluate_tags, ids_to_tags, save_results


def test_ids_to_tags_converts_labels_correctly():
    true_ids = [[0, 1, 2, 0]]
    predicted_ids = [[0, 1, 2, 0]]

    id2label = {
        0:"O",
        1:"B-PER",
        2:"I-PER",
    }

    true_tags, predicted_tags = ids_to_tags(
        true_ids,
        predicted_ids,
        id2label
    )


    assert true_tags == [["O", "B-PER", "I-PER", "O"]]
    assert predicted_tags == [["O", "B-PER", "I-PER", "O"]]



def test_ids_to_tags_ignore_masked_positions():
    true_ids =[[0, 1, IGNORE_INDEX, 2, 1, IGNORE_INDEX, 0]]
    predicted_ids = [[0, 1, 0, 2, 1, 0, 0]]

    id2label = {
        0:"O",
        1:"B-PER",
        2:"I-PER",
    }

    true_tags, predicted_tags = ids_to_tags(
        true_ids,
        predicted_ids,
        id2label
    )

    assert true_tags == [["O", "B-PER","I-PER", "B-PER","O"]]
    assert predicted_tags == [["O", "B-PER","I-PER", "B-PER","O"]]


def test_ids_to_tags_raises_error_for_mismatched_lengths():
    true_ids = [[0, 1, 2, 2, 0]]
    predicted_ids = [[0, 1, 2, 0]]

    id2label = {
        0:"O",
        1:"B-PER",
        2:"I-PER",
    }


    with pytest.raises(ValueError):
        ids_to_tags(
        true_ids,
        predicted_ids,
        id2label
    )



def test_evaluate_tags_returns_correct_metrics():

    true_tags = [
        ["B-PER", "I-PER", "O", "B-LOC"],
        ["O", "B-ORG"],
    ]

    predicted_tags = [
        ["B-PER", "I-PER", "O", "B-LOC"],
        ["O", "B-ORG"],
    ]

    results = evaluate_tags(true_tags, predicted_tags)

    assert results["precision"] == 1.0
    assert results["recall"]    == 1.0
    assert results["micro_f1"]  == 1.0
    assert results["macro_f1"]  == 1.0

    assert "PER" in results["per_entity_type"]
    assert "LOC" in results["per_entity_type"]
    assert "ORG" in results["per_entity_type"]



def test_save_results_creates_valid_json(tmp_path):

    results = {
        "precision": 0.85,
        "recall": 0.80,
        "micro_f1": 0.82,
        "macro_f1": 0.79,
    }


    output_path = save_results(results,
                               model_name="bilstm",
                               output_dir= tmp_path)

    assert output_path.exists()

    with output_path.open(encoding="utf-8") as file:
        saved_results = json.load(file)

    assert saved_results == results