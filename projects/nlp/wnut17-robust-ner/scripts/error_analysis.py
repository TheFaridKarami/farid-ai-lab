"""Error analysis for the WNUT17 Transformer NER model."""

import argparse
import json
import random
from collections import Counter, defaultdict

from robustness import predict_tags
from seqeval.scheme import IOB2, Entities
from wnut_ner.data import PROJECT_ROOT, build_label_mapping, load_wnut17_dataset
from wnut_ner.predict import load_predictor

Span = tuple[int, int, str]


def extract_spans(tag_sequences: list[list[str]]) -> list[list[Span]]:
    """Extract entity spans using strict IOB2 validation."""
    return [
        [(entity.start, entity.end, entity.tag) for entity in entities]
        for entities in Entities(tag_sequences, IOB2).entities
    ]


def surface(tokens: list[str], span: Span) -> str:
    """Return the text represented by an entity span."""
    start, end, _ = span
    return " ".join(tokens[start:end])


def classify(
    gold: list[Span],
    predicted: list[Span],
) -> list[tuple[str, Span | None, Span | None]]:
    """Assign each entity exactly one mutually exclusive outcome."""

    unmatched_predictions = set(predicted)
    unmatched_gold = []
    outcomes = []

    for gold_span in gold:
        match = next(
            (
                prediction
                for prediction in sorted(unmatched_predictions)
                if prediction[:2] == gold_span[:2]
            ),
            None,
        )

        if match is None:
            unmatched_gold.append(gold_span)
            continue

        unmatched_predictions.remove(match)

        category = "correct" if match[2] == gold_span[2] else "wrong_type"
        outcomes.append((category, gold_span, match))

    remaining_gold = []

    for gold_span in unmatched_gold:
        match = next(
            (
                prediction
                for prediction in sorted(unmatched_predictions)
                if gold_span[0] < prediction[1]
                and prediction[0] < gold_span[1]
            ),
            None,
        )

        if match is None:
            remaining_gold.append(gold_span)
            continue

        unmatched_predictions.remove(match)
        outcomes.append(("boundary", gold_span, match))

    outcomes.extend(
        ("missed", gold_span, None)
        for gold_span in remaining_gold
    )

    outcomes.extend(
        ("spurious", None, prediction)
        for prediction in sorted(unmatched_predictions)
    )

    return outcomes


def analyze(
    sentences: list[list[str]],
    true_tags: list[list[str]],
    predicted_tags: list[list[str]],
    seen_entities: set[str],
) -> dict:
    """Analyze entity-level errors and generalization behavior."""

    counts = Counter()
    type_counts = defaultdict(Counter)
    seen_total = Counter()
    seen_correct = Counter()
    examples = []

    gold_sequences = extract_spans(true_tags)
    predicted_sequences = extract_spans(predicted_tags)

    for tokens, gold_spans, predicted_spans in zip(
        sentences,
        gold_sequences,
        predicted_sequences,
        strict=True,
    ):
        sentence_errors = []

        for category, gold_span, predicted_span in classify(
            gold_spans,
            predicted_spans,
        ):
            counts[category] += 1

            if gold_span is not None:
                entity_type = gold_span[2]
                type_counts[entity_type]["total"] += 1
                type_counts[entity_type][category] += 1

                entity_surface = surface(tokens, gold_span).casefold()
                group = "seen" if entity_surface in seen_entities else "unseen"

                seen_total[group] += 1

                if category == "correct":
                    seen_correct[group] += 1
            else:
                entity_type = predicted_span[2]

            if category == "correct":
                continue

            sentence_errors.append(
                {
                    "category": category,
                    "entity_type": entity_type,
                    "gold": (
                        {
                            "text": surface(tokens, gold_span),
                            "span": list(gold_span),
                        }
                        if gold_span is not None
                        else None
                    ),
                    "predicted": (
                        {
                            "text": surface(tokens, predicted_span),
                            "span": list(predicted_span),
                        }
                        if predicted_span is not None
                        else None
                    ),
                }
            )

        if sentence_errors:
            examples.append(
                {
                    "text": " ".join(tokens),
                    "errors": sentence_errors,
                }
            )

    entity_type_statistics = {}

    for entity_type, metrics in sorted(type_counts.items()):
        total = metrics["total"]
        correct = metrics["correct"]

        entity_type_statistics[entity_type] = {
            "total": total,
            "correct": correct,
            "missed": metrics["missed"],
            "wrong_type": metrics["wrong_type"],
            "boundary": metrics["boundary"],
            "recall": correct / total if total else 0.0,
        }

    generalization_statistics = {
        group: {
            "entities": total,
            "correct": seen_correct[group],
            "recall": seen_correct[group] / total if total else 0.0,
        }
        for group, total in sorted(seen_total.items())
    }

    return {
        "summary": {
            "total_sentences": len(sentences),
            "sentences_with_errors": len(examples),
            "total_gold_entities": sum(map(len, gold_sequences)),
            "total_predicted_entities": sum(map(len, predicted_sequences)),
            "error_counts": dict(sorted(counts.items())),
        },
        "per_entity_type": entity_type_statistics,
        "seen_vs_unseen": generalization_statistics,
        "examples": examples,
    }


def build_seen_entities(dataset, id2label: dict[int, str]) -> set[str]:
    """Collect normalized entity surfaces from training data."""

    train = dataset["train"]

    train_tags = [
        [id2label[int(label)] for label in sequence]
        for sequence in train["ner_tags"]
    ]

    train_spans = extract_spans(train_tags)

    return {
        surface(tokens, span).casefold()
        for tokens, spans in zip(train["tokens"], train_spans, strict=True)
        for span in spans
    }


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--split",
        default="validation",
        choices=["validation", "test"],
    )
    parser.add_argument("--max-examples", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    if args.max_examples < 0:
        parser.error("--max-examples must be non-negative")

    return args


def main() -> None:
    """Run the complete error analysis pipeline."""

    args = parse_args()

    dataset = load_wnut17_dataset()
    id2label = build_label_mapping(dataset)[0]

    split = dataset[args.split]
    sentences = split["tokens"]

    true_tags = [
        [id2label[int(label)] for label in sequence]
        for sequence in split["ner_tags"]
    ]

    seen_entities = build_seen_entities(dataset, id2label)

    model, tokenizer, _ = load_predictor()

    print(f"Analyzing {args.split} split...")

    predicted_tags = predict_tags(
        model=model,
        tokenizer=tokenizer,
        sentences=sentences,
        id2label=id2label,
    )

    if len(predicted_tags) != len(sentences):
        raise ValueError("Prediction count does not match sentence count.")

    for index, (gold, predicted) in enumerate(
        zip(true_tags, predicted_tags, strict=True)
    ):
        if len(predicted) > len(gold):
            raise ValueError(
                f"Prediction contains more tokens than ground truth "
                f"at sentence {index}."
            )

    aligned_true_tags = [
        gold[:len(predicted)]
        for gold, predicted in zip(true_tags, predicted_tags, strict=True)
    ]

    results = analyze(
        sentences=sentences,
        true_tags=aligned_true_tags,
        predicted_tags=predicted_tags,
        seen_entities=seen_entities,
    )

    results["examples"] = random.Random(args.seed).sample(
        results["examples"],
        min(args.max_examples, len(results["examples"])),
    )

    output_path = (
        PROJECT_ROOT / "artifacts" / f"error_analysis_{args.split}.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    output_path.write_text(
        json.dumps(results, indent=4, ensure_ascii=False),
        encoding="utf-8",
    )

    for section in ("summary", "per_entity_type", "seen_vs_unseen"):
        print(f"\n{section.replace('_', ' ').title()}")
        print(json.dumps(results[section], indent=4))

    print(f"\nDetailed report saved to: {output_path}")


if __name__ == "__main__":
    main()