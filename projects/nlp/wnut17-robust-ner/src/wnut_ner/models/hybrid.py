"""BiLSTM-CRF architecture for WNUT17 NER."""
import torch
from pyt_crf import CRF
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class BiLSTMCRF(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        num_layers: int,
        embedding_dim: int,
        dropout:float,
        hidden_dim:int,
        num_labels:int,
    ) ->None:

        super().__init__()

        self.embedding = nn.Embedding(
            num_embeddings =  vocab_size,
            embedding_dim = embedding_dim,
            padding_idx = 0
        )


        self.lstm = nn.LSTM(

            input_size = embedding_dim,
            hidden_size = hidden_dim,
            num_layers = num_layers,
            batch_first = True,
            bidirectional = True,
            dropout = dropout if num_layers > 1 else 0.0

        )

        self.dropout = nn.Dropout(dropout)

        self.classifier = nn.Linear(
            in_features = hidden_dim * 2,
            out_features = num_labels,
        )

        self.crf = CRF(num_tags=num_labels)

    def forward(self,
                input_ids: torch.Tensor,
                lengths:torch.Tensor) -> torch.Tensor:

        embeddings = self.embedding(input_ids)

        packed_embeddings = pack_padded_sequence(embeddings,
                                                 lengths.cpu(),
                                                 batch_first = True,
                                                 enforce_sorted = False)

        packed_output, _ = self.lstm(packed_embeddings)

        lstm_output, _  = pad_packed_sequence(packed_output,
                                          batch_first = True,
                                          total_length=input_ids.size(1))
        lstm_output = self.dropout(lstm_output)

        emissions = self.classifier(lstm_output)

        return emissions

    def compute_loss(
                    self,
                    emissions: torch.Tensor,
                    tags: torch.Tensor,
                    lengths: torch.Tensor,
                ) -> torch.Tensor:

        positions = torch.arange(
            tags.size(1),
            device=tags.device,
        ).unsqueeze(0)

        mask = positions < lengths.to(tags.device).unsqueeze(1)

        safe_tags = tags.masked_fill(~mask, 0)

        loss = self.crf(
            emissions.float(),
            safe_tags,
            mask,
        )

        return loss


    def decode(
                self,
                emissions: torch.Tensor,
                lengths: torch.Tensor,
            ) -> list[list[int]]:

            positions = torch.arange(
                emissions.size(1),
                device=emissions.device,
            ).unsqueeze(0)

            mask = positions < lengths.to(emissions.device).unsqueeze(1)

            predictions = self.crf.decode(
                emissions.float(),
                mask,
            )

            return predictions




def build_bilstm_crf(config: dict) -> BiLSTMCRF:
    """Build a BiLSTM-CRF model from configuration."""
    return BiLSTMCRF(**config)