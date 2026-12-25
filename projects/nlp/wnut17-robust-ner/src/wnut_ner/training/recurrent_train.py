"""Training pipelines for recurrent WNUT17 NER models."""

import torch
import yaml
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset
from wnut_ner.data import (
    IGNORE_INDEX,
    PROJECT_ROOT,
    build_label_mapping,
    build_vocabularies,
    encode_sequences,
    load_wnut17_dataset,
)
from wnut_ner.evaluate import evaluate_tags, ids_to_tags, save_results
from wnut_ner.models.recurrent import (
    build_bigru,
    build_bilstm,
    build_rnn,
)
from wnut_ner.utils import set_seed


def load_model_config() ->dict:
    """Load recurrent model and training configurations from YAML."""
    config_path = PROJECT_ROOT /"configs"/ "model.yaml"

    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    return config



class NERDataset(Dataset):
    """PyTorch dataset for token-level named entity recognition."""

    def __init__(self, input_ids: list[list[int]], labels: list[list[int]]):
        self.input_ids = input_ids
        self.labels = labels

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {
            "input_ids": torch.tensor(self.input_ids[index], dtype=torch.long),
            "labels": torch.tensor(self.labels[index], dtype=torch.long),
        }


def compute_class_weights(
    dataset: NERDataset,
    num_labels: int,
) -> torch.Tensor:
    """Calculate balanced class weights from training labels."""

    labels = torch.tensor(
        [label for sequence in dataset.labels for label in sequence],
        dtype=torch.long,
    )

    labels = labels[labels != IGNORE_INDEX]

    class_counts = torch.bincount(
        labels,
        minlength=num_labels,
    ).float()

    if torch.any(class_counts == 0):
        raise ValueError("At least one label is missing from the training set.")

    class_weights = torch.sqrt( labels.numel() / (num_labels * class_counts) )

    return class_weights


def collate_fn(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Pad sentences and labels dynamically within each batch."""

    input_ids = [item["input_ids"] for item in batch]
    labels = [item["labels"] for item in batch]

    lengths = torch.tensor(
        [len(sequence) for sequence in input_ids],
        dtype=torch.long,
    )

    padded_input_ids = pad_sequence(
        input_ids,
        batch_first=True,
        padding_value=0,
    )

    padded_labels = pad_sequence(
        labels,
        batch_first=True,
        padding_value=IGNORE_INDEX,
    )

    return {
        "input_ids": padded_input_ids,
        "labels": padded_labels,
        "lengths": lengths,
    }


def prepare_dataset() -> tuple[NERDataset, NERDataset, NERDataset, int, int]:
    """Load WNUT17 and prepare train, validation, and test datasets."""

    dataset = load_wnut17_dataset()

    word2id, _ , _, _ = build_vocabularies(dataset)

    train_inputs, train_labels = encode_sequences(dataset["train"], word2id)
    val_inputs, val_labels = encode_sequences(dataset["validation"], word2id)
    test_inputs, test_lables = encode_sequences(dataset["test"], word2id)

    train_dataset = NERDataset(train_inputs, train_labels)
    val_dataset = NERDataset(val_inputs, val_labels)
    test_dataset = NERDataset(test_inputs, test_lables)

    vocab_size = len(word2id)
    num_labels = len(dataset["train"].features["ner_tags"].feature.names)

    return (
        train_dataset,
        val_dataset,
        test_dataset,
        vocab_size,
        num_labels
    )


def create_dataloader(
    train_dataset: NERDataset,
    val_dataset: NERDataset,
    test_dataset: NERDataset,
    batch_size: int,
    num_workers: int = 0
) -> tuple [DataLoader, DataLoader, DataLoader]:

    train_loader = DataLoader(
        train_dataset,
        batch_size= batch_size,
        shuffle =True,
        num_workers = num_workers,
        collate_fn = collate_fn,
        pin_memory= torch.cuda.is_available()
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size= batch_size,
        shuffle =False,
        num_workers = num_workers,
        collate_fn = collate_fn,
        pin_memory= torch.cuda.is_available()
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size= batch_size,
        shuffle =False,
        num_workers = num_workers,
        collate_fn = collate_fn,
        pin_memory= torch.cuda.is_available()
    )


    return (train_loader, val_loader, test_loader)


def train_one_epoch(
    model: torch.nn.Module,
    dataloader: DataLoader,
    optimizer:torch.optim.Optimizer,
    criterion: torch.nn.Module,
    device: torch.device,
    grad_clip:float = 0.5
) -> float:
    model.train()

    total_loss =  0.0

    for batch in dataloader:
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        lengths = batch["lengths"]

        optimizer.zero_grad(set_to_none = True)
        logits = model(input_ids, lengths)

        loss = criterion(
            logits.reshape(-1, logits.size(-1)),
            labels.reshape(-1)
        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm = grad_clip,
        )

        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(dataloader)


def evaluate_model(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    id2label: dict[int, int]
) -> dict:
    """Evaluate the model using strict entity-level metrics."""
    model.eval()

    all_true_ids  = []
    all_predicted_ids = []

    with torch.inference_mode():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            lengths = batch["lengths"]

            logits = model(input_ids, lengths)
            predictions = logits.argmax(dim=-1).cpu()

            all_true_ids.extend(labels.tolist())
            all_predicted_ids.extend(predictions.tolist())

        true_tags, predicted_tags = ids_to_tags(
            all_true_ids,
            all_predicted_ids,
            id2label
        )

    return evaluate_tags(true_tags, predicted_tags)


def train_recurrent_model(
    model: torch.nn.Module,
    model_name: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    training_config: dict,
    device: torch.device,
    id2label: dict[int, str]
    ) ->dict:

    """Train with early stopping, restore the best checkpoint, and test."""

    model = model.to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr = training_config["learning_rate"]
    )

    class_weights = compute_class_weights(
        train_loader.dataset,
        num_labels=model.classifier.out_features,
    ).to(device)

    criterion = torch.nn.CrossEntropyLoss(
        weight=class_weights,
        ignore_index=IGNORE_INDEX,
    )

    checkpoint_dir = PROJECT_ROOT / "artifacts" / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / f"{model_name}_best.pt"

    best_f1 = -1.0
    patience_counter = 0


    for epoch in range(training_config["epochs"]):

        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            training_config["grad_clip"]

        )

        val_results = evaluate_model(
            model=model,
            dataloader=val_loader,
            device=device,
            id2label=id2label,
        )

        val_f1 = val_results["micro_f1"]

        print(
        f"Epoch {epoch + 1}/{training_config['epochs']} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Val Accuracy: {val_results['accuracy']:.4f} | "
        f"Val Precision: {val_results['precision']:.4f} | "
        f"Val Recall: {val_results['recall']:.4f} | "
        f"Val F1: {val_results['micro_f1']:.4f}"
    )
        if val_f1 > best_f1:
            best_f1 = val_f1
            patience_counter = 0
            torch.save(model.state_dict(),checkpoint_path)
        else:
            patience_counter +=1

        if patience_counter >= training_config["patience"]:
            print("Early stopping triggered.")
            break

    model.load_state_dict(
        torch.load(checkpoint_path, map_location= device, weights_only = True)
    )

    test_results = evaluate_model(
        model = model,
        dataloader=test_loader,
        device=device,
        id2label= id2label
    )

    save_results(
        results=test_results,
        model_name=model_name,
        output_dir=PROJECT_ROOT / "artifacts",
    )

    return test_results



if __name__ == "__main__":
    config = load_model_config()
    dataset = load_wnut17_dataset()

    id2label,_, _ = build_label_mapping(dataset)


    train_dataset, val_dataset, test_dataset, vocab_size, num_labels = (prepare_dataset())


    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Using device: {device}")

    model_builders = {
        "rnn": build_rnn,
        "bilstm": build_bilstm,
        "bigru": build_bigru
    }


    for model_name, model_builder in model_builders.items():

        for seed in config["training"]["seed"]:
            print(f"\nTraining {model_name.upper()} | Seed: {seed}")

            set_seed(seed)

            train_loader, val_loader, test_loader  = create_dataloader(
                train_dataset= train_dataset,
                val_dataset= val_dataset,
                test_dataset=test_dataset,
                batch_size= config["training"]["recurrent"]["batch_size"]
            )

            model_config = {
                **config["recurrent"][model_name],
                "vocab_size": vocab_size,
                "num_labels": num_labels,
            }

            model = model_builder(model_config)

            results = train_recurrent_model(model,
                                            model_name,
                                            train_loader=train_loader,
                                            val_loader=val_loader,
                                            test_loader=test_loader,
                                            training_config=config["training"]["recurrent"],
                                            device= device,
                                            id2label=id2label)

            print(f"\nTest results for {model_name.upper()} | Seed: {seed}")
            for metric in ("precision", "recall", "micro_f1", "macro_f1"):
                print(f"{metric}: {results[metric]:.4f}")