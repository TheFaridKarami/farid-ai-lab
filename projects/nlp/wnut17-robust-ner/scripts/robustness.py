"""Robustness evaluation of the Transformer NER model on noisy text."""

import argparse
import json
import random
from collections.abc import Callable
from pathlib import Path

import torch
from wnut_ner.data import PROJECT_ROOT, build_label_mapping, load_wnut17_dataset
from wnut_ner.evaluate import evaluate_tags
from wnut_ner.predict import load_predictor

BATCH_SIZE = 16
MAX_LENGTH = 128
TYPO_RATE = 0.2
SEED = 42

OUTPUT_DIR = PROJECT_ROOT / "artifacts"


def add_typos(tokens: list[str]) -> list[str]:
    """Swap two internal letters in selected words deterministically."""

    rng = random.Random(f"{SEED} {' '.join(tokens)}")

    noisy_tokens = []

    for token in tokens:
        if (
            len(token) > 3
            and token.isalpha()
            and rng.random() < TYPO_RATE
        ):
            index = rng.randrange(1, len(token) - 2)

            token = (
                token[:index]
                + token[index + 1]
                + token[index]
                + token[index + 2:]
            )

        noisy_tokens.append(token)

    return noisy_tokens


CONDITIONS: dict[str, Callable[[list[str]], list[str]]] = {
    "original": list,
    "lowercase": lambda tokens: [token.lower() for token in tokens],
    "uppercase": lambda tokens: [token.upper() for token in tokens],
    "typos": add_typos,
}


@torch.inference_mode()
def predict_tags(
    model,
    tokenizer,
    sentences: list[list[str]],
    id2label: dict[int, str],
) -> list[list[str]]:
    """Predict one tag per represented word, excluding truncated words."""

    model.eval()

    device = next(model.parameters()).device
    all_tags = []

    for start in range(0, len(sentences), BATCH_SIZE):

        batch = sentences[start:start + BATCH_SIZE]

        encoded = tokenizer(
            batch,
            is_split_into_words=True,
            truncation=True,
            max_length=MAX_LENGTH,
            padding=True,
            return_tensors="pt",
        ).to(device)

        predicted_ids = model(**encoded).logits.argmax(dim=-1).tolist()

        for row, words in enumerate(batch):

            word_predictions = {}

            word_ids = encoded.word_ids(batch_index=row)

            for position, word_id in enumerate(word_ids):

                if word_id is None or word_id in word_predictions:
                    continue

                word_predictions[word_id] = id2label[
                    predicted_ids[row][position]
                ]

            # Keep only words that actually reached the model.
            sentence_tags = [
                word_predictions[index]
                for index in sorted(word_predictions)
            ]

            all_tags.append(sentence_tags)

    return all_tags


def evaluate_condition(
    model,
    tokenizer,
    sentences: list[list[str]],
    true_tags: list[list[str]],
    id2label: dict[int, str],
    transform: Callable[[list[str]], list[str]],
) -> dict:
    """Evaluate one text transformation against aligned ground truth."""

    transformed_sentences = [
        transform(tokens) for tokens in sentences
    ]

    predicted_tags = predict_tags(
        model=model,
        tokenizer=tokenizer,
        sentences=transformed_sentences,
        id2label=id2label,
    )

    # Remove ground-truth labels for words lost through truncation.
    aligned_true_tags = [
        tags[:len(predictions)]
        for tags, predictions in zip(
            true_tags,
            predicted_tags,
            strict=True,
        )
    ]

    return evaluate_tags(
        aligned_true_tags,
        predicted_tags,
    )


def save_results(results: dict, split: str) -> Path:
    """Save evaluation results as JSON."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / f"robustness_{split}_results.json"

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            results,
            file,
            indent=4,
            ensure_ascii=False,
        )

    return output_path


def main() -> None:

    parser = argparse.ArgumentParser(
        description="Evaluate NER robustness against noisy text."
    )

    parser.add_argument(
        "--split",
        default="validation",
        choices=["validation", "test"],
        help="Dataset split used for robustness evaluation.",
    )

    split = parser.parse_args().split

    dataset = load_wnut17_dataset()

    id2label, _, _ = build_label_mapping(dataset)

    sentences = dataset[split]["tokens"]

    true_tags = [
        [id2label[int(label)] for label in labels]
        for labels in dataset[split]["ner_tags"]
    ]

    model, tokenizer, _ = load_predictor()

    results = {}

    for name, transform in CONDITIONS.items():

        print(f"\nEvaluating: {name}")

        results[name] = evaluate_condition(
            model=model,
            tokenizer=tokenizer,
            sentences=sentences,
            true_tags=true_tags,
            id2label=id2label,
            transform=transform,
        )

        metrics = results[name]

        print(
            f"Precision: {metrics['precision']:.4f} | "
            f"Recall: {metrics['recall']:.4f} | "
            f"Micro F1: {metrics['micro_f1']:.4f} | "
            f"Macro F1: {metrics['macro_f1']:.4f}"
        )

        if "original" in results and name != "original":
            change = (
                metrics["micro_f1"]
                - results["original"]["micro_f1"]
            )

            print(f"Micro F1 change: {change:+.4f}")

    output_path = save_results(results, split)

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()