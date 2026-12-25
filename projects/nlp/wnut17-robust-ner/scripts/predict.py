"""Print the named entities found in a piece of text."""

import argparse

from wnut_ner.predict import DEFAULT_MODEL_PATH, load_predictor, predict_entities


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text")
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    args = parser.parse_args()

    entities = predict_entities(args.text, *load_predictor(args.model_path))
    if not entities:
        print("No entities found.")
    for e in entities:
        print(f"{e['label']:15s} {e['text']}  ({e['confidence']:.2f})")


if __name__ == "__main__":
    main()