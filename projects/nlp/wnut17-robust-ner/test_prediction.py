"""Manually verify the BERT inference pipeline."""

from wnut_ner.predict import load_predictor, predict_entities


def main() -> None:
    model, tokenizer, id2label = load_predictor()

    text = "Apple is opening a new office in London."

    entities = predict_entities(
        text=text,
        model=model,
        tokenizer=tokenizer,
        id2label=id2label,
    )

    print(f"\nInput: {text}")
    print("\nPredicted entities:")

    if not entities:
        print("No entities detected.")
        return

    for entity in entities:
        print(entity)


if __name__ == "__main__":
    main()