"""Pretrained Transformer models for WNUT17 NER."""

import torch
from transformers import AutoModelForTokenClassification


def build_transformer(
    config: dict,
    num_labels: int,
    id2label: dict[int, str],
    label2id: dict[str, int],
) -> torch.nn.Module:
    """Load a pretrained Transformer for token classification."""

    model = AutoModelForTokenClassification.from_pretrained(
        config["pretrained_model_name"],
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    )

    if config.get("freeze_encoder", False):
        for parameter in model.base_model.parameters():
            parameter.requires_grad = False

    return model