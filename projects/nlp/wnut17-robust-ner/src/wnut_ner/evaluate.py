"""Entity-level and token-level evaluation for WNUT17."""

import json
from pathlib import Path

from seqeval.metrics import classification_report
from seqeval.scheme import IOB2
from wnut_ner.data import IGNORE_INDEX

AVERAGES = {"micro avg", "macro avg", "weighted avg"}


def ids_to_tags(
    true_ids: list[list[int]],
    predicted_ids: list[list[int]],
    id2label: dict[int, str],
) -> tuple[list[list[str]], list[list[str]]]:
    """Convert IDs to tags, skipping positions ignored in the true labels."""

    true_tags = []
    predicted_tags = []

    for true_row, predicted_row in zip(
        true_ids, predicted_ids, strict=True
    ):
        pairs = [
            (id2label[int(true_id)], id2label[int(predicted_id)])
            for true_id, predicted_id in zip(
                true_row, predicted_row, strict=True
            )
            if true_id != IGNORE_INDEX
        ]

        true_tags.append([true_tag for true_tag, _ in pairs])
        predicted_tags.append([predicted_tag for _, predicted_tag in pairs])

    return true_tags, predicted_tags


def evaluate_tags(
    true_tags: list[list[str]],
    predicted_tags: list[list[str]],
) -> dict:
    """Calculate token accuracy and strict entity-level metrics."""

    report = classification_report(
        true_tags,
        predicted_tags,
        mode="strict",
        scheme=IOB2,
        output_dict=True,
        zero_division=0,
    )

    def clean(scores: dict) -> dict:
        return {
            "precision": float(scores["precision"]),
            "recall": float(scores["recall"]),
            "f1": float(scores["f1-score"]),
            "support": int(scores["support"]),
        }

    # Flatten the sequences to calculate token-level accuracy.
    all_true_tags = [
        tag
        for sentence in true_tags
        for tag in sentence
    ]

    all_predicted_tags = [
        tag
        for sentence in predicted_tags
        for tag in sentence
    ]

    if len(all_true_tags) != len(all_predicted_tags):
        raise ValueError("True and predicted tag counts do not match.")

    if not all_true_tags:
        raise ValueError("Cannot evaluate an empty dataset.")

    accuracy = sum(
        true_tag == predicted_tag
        for true_tag, predicted_tag in zip(
            all_true_tags, all_predicted_tags, strict=True
        )
    ) / len(all_true_tags)

    micro = clean(report["micro avg"])

    return {
        "accuracy": float(accuracy),
        "precision": micro["precision"],
        "recall": micro["recall"],
        "micro_f1": micro["f1"],
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "per_entity_type": {
            name: clean(scores)
            for name, scores in report.items()
            if name not in AVERAGES
        },
    }


def save_results(
    results: dict,
    model_name: str,
    output_dir: Path,
) -> Path:
    """Save evaluation metrics as a JSON file."""

    output_dir.mkdir(parents=True, exist_ok=True)

    path = output_dir / f"{model_name}_evaluation.json"

    path.write_text(
        json.dumps(results, indent=4),
        encoding="utf-8",
    )

    return path