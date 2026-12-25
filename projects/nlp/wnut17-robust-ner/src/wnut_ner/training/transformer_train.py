"""Training pipeline for BERT-based WNUT17 NER."""
import torch
import yaml
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import (
    AutoTokenizer,
    DataCollatorForTokenClassification,
)
from wnut_ner.data import (
    IGNORE_INDEX,
    PROJECT_ROOT,
    build_label_mapping,
    load_wnut17_dataset,
)
from wnut_ner.evaluate import (
    evaluate_tags,
    ids_to_tags,
    save_results,
)
from wnut_ner.models.transformer import build_transformer
from wnut_ner.utils import set_seed


def load_model_config() -> dict:
    """Load base, model, and training configurations."""

    base_config_path = PROJECT_ROOT / "configs" / "base.yaml"
    model_config_path = PROJECT_ROOT / "configs" / "model.yaml"

    with base_config_path.open("r", encoding="utf-8") as file:
        base_config = yaml.safe_load(file)

    with model_config_path.open("r", encoding="utf-8") as file:
        model_config = yaml.safe_load(file)

    return {
        "base": base_config,
        "model": model_config["transformer"],
        "training": model_config["training"]["transformer"],
    }


def tokenize_and_align_labels(
    dataset,
    tokenizer,
    max_length: int,
):
    """Tokenize words and align BIO labels with their first subwords."""

    def tokenize_batch(examples):
        tokenized_inputs = tokenizer(
            examples["tokens"],
            is_split_into_words=True,
            truncation=True,
            max_length=max_length,
        )

        aligned_labels = []

        for batch_index, word_labels in enumerate(examples["ner_tags"]):
            word_ids = tokenized_inputs.word_ids(batch_index=batch_index)

            previous_word_id = None
            label_ids = []

            for word_id in word_ids:
                if word_id is None:
                    label_ids.append(IGNORE_INDEX)

                elif word_id != previous_word_id:
                    label_ids.append(word_labels[word_id])

                else:
                    label_ids.append(IGNORE_INDEX)

                previous_word_id = word_id

            aligned_labels.append(label_ids)

        tokenized_inputs["labels"] = aligned_labels

        return tokenized_inputs

    tokenized_dataset = dataset.map(
        tokenize_batch,
        batched=True,
        remove_columns=dataset.column_names,
    )

    return tokenized_dataset


def prepare_datasets(
    dataset,
    tokenizer,
    max_length: int,
):
    """Tokenize the official WNUT17 splits."""

    tokenized_train = tokenize_and_align_labels(
        dataset["train"],
        tokenizer,
        max_length,
    )

    tokenized_validation = tokenize_and_align_labels(
        dataset["validation"],
        tokenizer,
        max_length,
    )

    tokenized_test = tokenize_and_align_labels(
        dataset["test"],
        tokenizer,
        max_length,
    )

    return (
        tokenized_train,
        tokenized_validation,
        tokenized_test,
    )


def create_dataloader(
    dataset,
    data_collator,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
) -> DataLoader:
    """Create a DataLoader with dynamic token-level padding."""

    dataset.set_format(
        type="torch",
        columns=["input_ids", "attention_mask", "labels"],
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=data_collator,
        pin_memory=torch.cuda.is_available(),
    )


def train_one_epoch(
    model: torch.nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler,
    device: torch.device,
) -> float:
    """Train BERT for one epoch."""

    model.train()
    total_loss = 0.0

    for batch in dataloader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        optimizer.zero_grad(set_to_none=True)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )

        loss = outputs.loss
        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0,
        )

        optimizer.step()
        scheduler.step()

        total_loss += loss.item()

    return total_loss / len(dataloader)


@torch.inference_mode()
def evaluate_model(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    id2label: dict[int, str],
) -> dict:
    """Evaluate BERT using token accuracy and entity-level metrics."""

    model.eval()

    total_loss = 0.0
    all_true_ids = []
    all_predicted_ids = []

    for batch in dataloader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )

        total_loss += outputs.loss.item()

        predictions = outputs.logits.argmax(dim=-1)

        all_true_ids.extend(labels.cpu().tolist())
        all_predicted_ids.extend(predictions.cpu().tolist())

    true_tags, predicted_tags = ids_to_tags(
        all_true_ids,
        all_predicted_ids,
        id2label,
    )

    results = evaluate_tags(true_tags, predicted_tags)

    results["loss"] = total_loss / len(dataloader)

    return results


def create_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_ratio: float,
):
    """Create a linear learning-rate scheduler with warmup."""

    warmup_steps = int(total_steps * warmup_ratio)

    def learning_rate_lambda(current_step: int) -> float:
        if current_step < warmup_steps:
            return float(current_step) / max(1, warmup_steps)

        remaining_steps = total_steps - current_step

        decay_steps = max(1, total_steps - warmup_steps)

        return max(0.0, remaining_steps / decay_steps)

    return torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=learning_rate_lambda,
    )


def train_transformer_model(
    model: torch.nn.Module,
    model_name: str,
    tokenizer,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    test_loader: DataLoader,
    training_config: dict,
    device: torch.device,
    id2label: dict[int, str],
) -> dict:
    """Fine-tune BERT with early stopping and final test evaluation."""

    model = model.to(device)

    optimizer = AdamW(
        model.parameters(),
        lr=training_config["learning_rate"],
        weight_decay=training_config["weight_decay"],
    )

    total_steps = (
        training_config["epochs"] * len(train_loader)
    )

    scheduler = create_scheduler(
        optimizer,
        total_steps,
        training_config["warmup_ratio"],
    )

    checkpoint_dir = PROJECT_ROOT / "artifacts" / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = checkpoint_dir / f"{model_name}_best.pt"

    best_f1 = -1.0
    patience_counter = 0
    patience = training_config.get("patience", 5)

    for epoch in range(training_config["epochs"]):

        train_loss = train_one_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
        )

        train_results = evaluate_model(
            model=model,
            dataloader=train_loader,
            device=device,
            id2label=id2label,
        )

        validation_results = evaluate_model(
            model=model,
            dataloader=validation_loader,
            device=device,
            id2label=id2label,
        )

        validation_f1 = validation_results["micro_f1"]

        print(
            f"Epoch {epoch + 1}/{training_config['epochs']} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Accuracy: {train_results['accuracy']:.4f} | "
            f"Val Loss: {validation_results['loss']:.4f} | "
            f"Val Accuracy: {validation_results['accuracy']:.4f} | "
            f"Val F1: {validation_f1:.4f}"
        )

        if validation_f1 > best_f1:
            best_f1 = validation_f1
            patience_counter = 0

            torch.save(
                model.state_dict(),
                checkpoint_path,
            )

        else:
            patience_counter += 1

        if patience_counter >= patience:
            print("Early stopping triggered.")
            break

    model.load_state_dict(
        torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=True,
        )
    )

    test_results = evaluate_model(
        model=model,
        dataloader=test_loader,
        device=device,
        id2label=id2label,
    )

    model_output_dir = PROJECT_ROOT / "artifacts" / model_name
    model_output_dir.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(model_output_dir)
    tokenizer.save_pretrained(model_output_dir)

    save_results(
        results=test_results,
        model_name=model_name,
        output_dir=PROJECT_ROOT / "artifacts",
    )

    return test_results


if __name__ == "__main__":

    config = load_model_config()

    set_seed(config["base"]["project"]["seed"])

    dataset = load_wnut17_dataset()

    id2label, label2id, label_names = build_label_mapping(dataset)

    print(f"Number of labels: {len(label_names)}")

    tokenizer = AutoTokenizer.from_pretrained(
        config["model"]["pretrained_model_name"],
        use_fast=True,
    )

    if not tokenizer.is_fast:
        raise ValueError("A fast tokenizer is required for word alignment.")

    (
        train_dataset,
        validation_dataset,
        test_dataset,
    ) = prepare_datasets(
        dataset=dataset,
        tokenizer=tokenizer,
        max_length=config["model"]["max_length"],
    )

    data_collator = DataCollatorForTokenClassification(
        tokenizer=tokenizer,
        label_pad_token_id=IGNORE_INDEX,
        pad_to_multiple_of=8 if torch.cuda.is_available() else None,
    )

    training_config = config["training"]

    num_workers = config["base"]["runtime"]["num_workers"]

    train_loader = create_dataloader(
        train_dataset,
        data_collator,
        training_config["batch_size"],
        True,
        num_workers,
    )

    validation_loader = create_dataloader(
        validation_dataset,
        data_collator,
        training_config["batch_size"],
        False,
        num_workers,
    )

    test_loader = create_dataloader(
        test_dataset,
        data_collator,
        training_config["batch_size"],
        False,
        num_workers,
    )

    model = build_transformer(
        config=config["model"],
        num_labels=len(label_names),
        id2label=id2label,
        label2id=label2id,
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Using device: {device}")
    print(f"Training examples: {len(train_dataset)}")
    print(f"Validation examples: {len(validation_dataset)}")
    print(f"Test examples: {len(test_dataset)}")

    results = train_transformer_model(
        model=model,
        model_name="bert_wnut17",
        tokenizer=tokenizer,
        train_loader=train_loader,
        validation_loader=validation_loader,
        test_loader=test_loader,
        training_config=training_config,
        device=device,
        id2label=id2label,
    )

    print("\nBERT Test Results:")

    for metric, value in results.items():
        if isinstance(value, dict):
            continue

        print(f"{metric}: {value:.4f}")