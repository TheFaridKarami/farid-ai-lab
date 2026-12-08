from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


class IntentPredictor:

    def __init__(self, model_dir: str | Path | None = None)->None:

        project_root = Path(__file__).resolve().parents[2]
        self.model_dir = Path(
        model_dir or (
        project_root
        / "artifacts"
        / "transformer"
        / "distilbert-banking77-best-colab"
        / "distilbert-banking77-best"
    )
)
        if not self.model_dir.exists():
            raise FileNotFoundError(f"File Not Found {self.model_dir}")

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir, local_files_only =True )
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_dir, local_files_only = True)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()

    def predict(self, text:str) -> dict[str, str|float]:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Input text must be a non-empty string.")

        inputs = self.tokenizer(text,
                                truncation = True,
                                return_tensors = "pt",
                                padding=True,
                                max_length = 64)
        inputs.to(self.device)

        with torch.inference_mode():
            logits = self.model(**inputs).logits
            probabilities = torch.softmax(logits, dim=-1)

        predicted_id = probabilities.argmax(dim=-1).item()

        confidence = probabilities.max(dim=-1).values.item()

        return {
            "intent": self.model.config.id2label[predicted_id],
            "confidence": confidence
        }
