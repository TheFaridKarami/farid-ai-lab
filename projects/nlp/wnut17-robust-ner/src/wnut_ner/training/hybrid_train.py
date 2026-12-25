"""Training pipeline for the BiLSTM-CRF WNUT17 model."""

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
from wnut_ner.evaluate import evaluate_tags, save_results
from wnut_ner.models.hybrid import build_bilstm_crf
from wnut_ner.utils import set_seed


class NERDataset(Dataset):
    """PyTorch dataset for token-level named entity recognition."""

    def __init__(
        self,
        input_ids: list[list[int]],
        labels:list[list[int]],
    ) ->None:

        self.input_ids = input_ids
        self.labels = labels

    def __len__(self) -> int:
        return len(self.input_ids)


    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:

        return {
            "input_ids": torch.tensor(
                self.input_ids[index],
                dtype=torch.long,
            ),
            "labels": torch.tensor(
                self.labels[index],
                dtype=torch.long,
            ),
        }


def collate_fn(
    batch: list[dict[str, torch.Tensor]],
) -> dict[str, torch.Tensor]:
    """Dynamically pad token IDs and labels within each batch."""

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


def load_model_config() -> dict:
    """Load model and training configurations from YAML files."""

    base_config_path = PROJECT_ROOT / "configs" / "base.yaml"
    model_config_path = PROJECT_ROOT / "configs" / "model.yaml"

    with base_config_path.open("r", encoding="utf-8") as file:
        base_config = yaml.safe_load(file)

    with model_config_path.open("r", encoding="utf-8") as file:
        model_config = yaml.safe_load(file)

    return {
        "base": base_config,
        "model": model_config["hybrid"]["bilstm_crf"],
        "training": model_config["training"]["recurrent"],
    }

def prepare_dataset() -> tuple[NERDataset, NERDataset, NERDataset, int, int]:
    """Load WNUT17 and prepare datasets for BiLSTM-CRF training."""

    dataset = load_wnut17_dataset()

    _, _, label_names = build_label_mapping(dataset)

    word2id, _, _, _ = build_vocabularies(dataset)

    train_inputs, train_labels = encode_sequences(
        dataset["train"], word2id
    )
    validation_inputs, validation_labels = encode_sequences(
        dataset["validation"], word2id
    )
    test_inputs, test_labels = encode_sequences(
        dataset["test"], word2id
    )

    train_dataset = NERDataset(train_inputs, train_labels)
    validation_dataset = NERDataset(validation_inputs, validation_labels)
    test_dataset = NERDataset(test_inputs, test_labels)

    vocab_size = len(word2id)
    num_labels = len(label_names)

    return (
        train_dataset,
        validation_dataset,
        test_dataset,
        vocab_size,
        num_labels,
    )


def create_dataloader(
    dataset: NERDataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
) -> DataLoader:
    """Create a DataLoader for a NER dataset."""

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=torch.cuda.is_available(),
    )


def train_one_epoch(
    model: torch.nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    grad_clip: float,
) -> float:
    """Train the model for one epoch and return the average loss."""

    model.train()
    total_loss = 0.0

    for batch in dataloader:
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        lengths = batch["lengths"].to(device)

        optimizer.zero_grad()

        emissions = model(input_ids, lengths)
        loss = model.compute_loss(emissions, labels, lengths)

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=grad_clip,
        )

        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(dataloader)




@torch.inference_mode()
def evaluate_model(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    id2label: dict[int, str],
) -> dict:
    """Evaluate the BiLSTM-CRF using entity-level metrics."""

    model.eval()
    true_tags = []
    predicted_tags = []

    for batch in dataloader:
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        lengths = batch["lengths"].to(device)

        emissions = model(input_ids, lengths)
        predictions = model.decode(emissions, lengths)

        for index, prediction in enumerate(predictions):
            sequence_length = lengths[index].item()

            true_sequence = labels[index, :sequence_length].tolist()

            true_tags.append([
                id2label[label_id]
                for label_id in true_sequence
            ])

            predicted_tags.append([
                id2label[label_id]
                for label_id in prediction
            ])

    return evaluate_tags(true_tags, predicted_tags)



def train_hybrid_model(
    model: torch.nn.Module,
    model_name: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    training_config: dict,
    device: torch.device,
    id2label: dict[int, str],
) -> dict:
    """Train BiLSTM-CRF with early stopping and evaluate on the test set."""

    model = model.to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=training_config["learning_rate"],
    )

    checkpoint_dir = PROJECT_ROOT / "artifacts" / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = checkpoint_dir / f"{model_name}_best.pt"

    best_f1 = -1.0
    patience_counter = 0

    for epoch in range(training_config["epochs"]):
        train_loss = train_one_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            device=device,
            grad_clip=training_config["grad_clip"],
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
            f"Validation F1: {val_f1:.4f}"
        )

        if val_f1 > best_f1:
            best_f1 = val_f1
            patience_counter = 0

            torch.save(model.state_dict(), checkpoint_path)
        else:
            patience_counter += 1

        if patience_counter >= training_config["patience"]:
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

    save_results(
        results=test_results,
        model_name=model_name,
        output_dir=PROJECT_ROOT / "artifacts",
    )

    return test_results



if __name__ == "__main__":
    config = load_model_config()

    dataset = load_wnut17_dataset()
    id2label, _, _ = build_label_mapping(dataset)

    (
        train_dataset,
        validation_dataset,
        test_dataset,
        vocab_size,
        num_labels,
    ) = prepare_dataset()

    training_config = config["training"]
    model_config = {
        **config["model"],
        "vocab_size": vocab_size,
        "num_labels": num_labels,
    }

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"Using device: {device}")

    set_seed(config["base"]["project"]["seed"])

    train_loader = create_dataloader(
        train_dataset,
        batch_size=training_config["batch_size"],
        shuffle=True,
        num_workers=config["base"]["runtime"]["num_workers"],
    )

    validation_loader = create_dataloader(
        validation_dataset,
        batch_size=training_config["batch_size"],
        shuffle=False,
        num_workers=config["base"]["runtime"]["num_workers"],
    )

    test_loader = create_dataloader(
        test_dataset,
        batch_size=training_config["batch_size"],
        shuffle=False,
        num_workers=config["base"]["runtime"]["num_workers"],
    )

    model = build_bilstm_crf(model_config)

    results = train_hybrid_model(
        model=model,
        model_name="bilstm_crf",
        train_loader=train_loader,
        val_loader=validation_loader,
        test_loader=test_loader,
        training_config=training_config,
        device=device,
        id2label=id2label,
    )

    print("\nBiLSTM-CRF Test Results:")
    for metric, value in results.items():
        print(f"{metric}: {value}")