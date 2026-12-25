"""Inference utilities for BERT-based WNUT17 NER."""


from pathlib import Path

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_MODEL_PATH = (
    PROJECT_ROOT / "artifacts" / "bert_wnut17"
)


def load_predictor(
    model_path: str | Path = DEFAULT_MODEL_PATH,
    device: str | None = None,
) -> tuple[torch.nn.Module, object, dict[int, str]]:
    """Load a fine-tuned BERT model and its tokenizer."""

    model_path = Path(model_path)

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model directory not found: {model_path}"
        )

    device = torch.device(
        device or ("cuda" if torch.cuda.is_available() else "cpu")
    )

    model = AutoModelForTokenClassification.from_pretrained(
        model_path
    )

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        use_fast=True,
    )

    if not tokenizer.is_fast:
        raise ValueError(
            "A fast tokenizer is required for word alignment."
        )

    id2label = {
        int(label_id): label
        for label_id, label in model.config.id2label.items()
    }

    model.to(device)
    model.eval()

    return model, tokenizer, id2label



@torch.inference_mode()
def predict_entities(
    text: str,
    model: torch.nn.Module,
    tokenizer,
    id2label: dict[int, str],
    max_length: int = 128,
) -> list[dict]:
    """Extract named entities from raw text using BERT."""

    if not isinstance(text, str):
        raise TypeError("Input text must be a string.")

    if not text.strip():
        return []

    if not tokenizer.is_fast:
        raise ValueError(
            "A fast tokenizer is required for word alignment."
        )

    encoded_inputs = tokenizer(
        text,
        truncation=True,
        max_length=max_length,
        return_offsets_mapping=True,
        return_tensors="pt",
    )

    word_ids = encoded_inputs.word_ids(batch_index=0)
    offset_mapping = encoded_inputs.pop("offset_mapping")[0].tolist()

    device = next(model.parameters()).device
    encoded_inputs = encoded_inputs.to(device)

    outputs = model(**encoded_inputs)

    probabilities = torch.softmax(outputs.logits, dim=-1)

    predicted_ids = probabilities.argmax(dim=-1)[0]
    confidences = probabilities.max(dim=-1).values[0]

    word_predictions = {}

    for token_index, word_id in enumerate(word_ids):

        if word_id is None:
            continue

        start, end = offset_mapping[token_index]

        if start == end:
            continue

        label_id = int(predicted_ids[token_index].item())
        confidence = float(confidences[token_index].item())

        if word_id not in word_predictions:
            word_predictions[word_id] = {
                "tag": id2label[label_id],
                "start": start,
                "end": end,
                "confidence": confidence,
            }
        else:
            word_predictions[word_id]["end"] = end

    entities = []
    current_entity = None

    def close_entity():
        nonlocal current_entity

        if current_entity is None:
            return

        entities.append(
            {
                "text": text[
                    current_entity["start"]:current_entity["end"]
                ],
                "label": current_entity["label"],
                "start": current_entity["start"],
                "end": current_entity["end"],
                "confidence": sum(
                    current_entity["confidences"]
                ) / len(current_entity["confidences"]),
            }
        )

        current_entity = None

    for word in word_predictions.values():

        tag = word["tag"]

        if tag == "O":
            close_entity()
            continue

        prefix, separator, entity_type = tag.partition("-")

        if not separator or prefix not in {"B", "I"}:
            close_entity()
            continue

        if (
            prefix == "B"
            or current_entity is None
            or current_entity["label"] != entity_type
        ):
            close_entity()

            current_entity = {
                "label": entity_type,
                "start": word["start"],
                "end": word["end"],
                "confidences": [word["confidence"]],
            }

        else:
            current_entity["end"] = word["end"]
            current_entity["confidences"].append(
                word["confidence"]
            )

    close_entity()

    return entities
