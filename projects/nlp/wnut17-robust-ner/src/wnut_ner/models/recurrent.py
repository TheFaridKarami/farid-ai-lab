import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class RecurrentTagger(nn.Module):
    """A configurable recurrent neural network for sequence labeling."""

    def __init__(self,
                 vocab_size:int,
                 hidden_dim:int,
                 num_labels:int,
                 embedding_dim:int,
                 num_layers:int,
                 dropout:float,
                 bidirectional: bool = False,
                 rnn_type:str ="lstm"):

        super().__init__()

        self.embedding = nn.Embedding(
            num_embeddings = vocab_size,
            embedding_dim = embedding_dim,
            padding_idx = 0,
        )

        recurrent_layers = {
            "rnn" :nn.RNN,
            "lstm":nn.LSTM,
            "gru":nn.GRU,
        }

        if rnn_type not in recurrent_layers:
            raise ValueError(f"Unsupported recurrent type: {rnn_type}")

        self.recurrent = recurrent_layers[rnn_type](
            input_size = embedding_dim,
            hidden_size = hidden_dim,
            num_layers = num_layers,
            batch_first = True,
            bidirectional = bidirectional,
            dropout = dropout if num_layers > 1 else 0.0
        )

        recurrent_output_dim = hidden_dim * (2 if bidirectional else 1)

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(recurrent_output_dim, num_labels)

    def forward(self, input_ids: torch.Tensor, lengths: torch.Tensor,
                            ) -> torch.Tensor:

            embeddings = self.embedding(input_ids)

            packed_embeddings = pack_padded_sequence(
                embeddings,
                lengths.cpu(),
                batch_first=True,
                enforce_sorted=False,
            )

            packed_output, _ = self.recurrent(packed_embeddings)

            recurrent_output, _ = pad_packed_sequence(
                packed_output,
                batch_first=True,
                total_length=input_ids.size(1),
            )

            recurrent_output = self.dropout(recurrent_output)
            logits = self.classifier(recurrent_output)

            return logits



def build_rnn(config: dict) -> RecurrentTagger:
    return RecurrentTagger(rnn_type="rnn", **config)


def build_bilstm(config: dict) -> RecurrentTagger:
    return RecurrentTagger(rnn_type="lstm", **config)


def build_bigru(config: dict) -> RecurrentTagger:
    return RecurrentTagger(rnn_type="gru", **config)