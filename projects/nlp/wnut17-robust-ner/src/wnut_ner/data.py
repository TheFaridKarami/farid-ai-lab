"""Loading, encoding and label alignment for WNUT17."""

from collections import Counter
from pathlib import Path

import numpy as np
from datasets import Dataset, DatasetDict, load_dataset, load_from_disk
from transformers import BatchEncoding, PreTrainedTokenizerBase

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "wnut17"
PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
IGNORE_INDEX = -100                                  # skipped by the loss


def load_wnut17_dataset() -> DatasetDict:
    """Load the local copy, downloading it on the first run."""
    if RAW_DATA_PATH.exists():
        return load_from_disk(str(RAW_DATA_PATH))

    dataset = load_dataset("flaitenberger/wnut_17")
    dataset.save_to_disk(str(RAW_DATA_PATH))
    return dataset


def build_label_mapping(
    dataset: DatasetDict,
) -> tuple[dict[int, str], dict[str, int], list[str]]:
    """Return ID-to-label, label-to-ID and the ordered label names."""
    label_names = dataset["train"].features["ner_tags"].feature.names
    id2label = dict(enumerate(label_names))
    label2id = {label: label_id for label_id, label in id2label.items()}
    return id2label, label2id, label_names


def build_vocabularies(
    dataset: DatasetDict,
    min_frequency: int = 2,
) -> tuple[dict[str, int], dict[int, str], dict[str, int], dict[int, str]]:
    """Build word and character vocabularies from the training split only."""
    word_counts = Counter()
    characters = set()

    for tokens in dataset["train"]["tokens"]:
        word_counts.update(tokens)
        for token in tokens:
            characters.update(token)

    word2id = {PAD_TOKEN: 0, UNK_TOKEN: 1}
    for word, count in word_counts.items():
        if count >= min_frequency:                   # rare words become <UNK>
            word2id.setdefault(word, len(word2id))

    char2id = {PAD_TOKEN: 0, UNK_TOKEN: 1}
    for character in sorted(characters):             # same IDs on every run
        char2id.setdefault(character, len(char2id))

    id2word = {index: word for word, index in word2id.items()}
    id2char = {index: char for char, index in char2id.items()}
    return word2id, id2word, char2id, id2char


def encode_sequences(
    split: Dataset,
    word2id: dict[str, int],
) -> tuple[list[list[int]], list[list[int]]]:
    """Turn one split's words into IDs. Labels are already IDs."""
    encoded_sentences = [
        [word2id.get(token, word2id[UNK_TOKEN]) for token in tokens]
        for tokens in split["tokens"]
    ]
    encoded_labels = [list(labels) for labels in split["ner_tags"]]
    return encoded_sentences, encoded_labels


def encode_characters(
    sentences: list[list[str]],
    char2id: dict[str, int],
) -> list[list[list[int]]]:
    """Turn every word into a list of character IDs."""
    return [
        [[char2id.get(char, char2id[UNK_TOKEN]) for char in token] for token in tokens]
        for tokens in sentences
    ]


def pad_sequences(
    sequences: list[list[int]],
    padding_value: int = 0,                          # pass IGNORE_INDEX for labels
    max_length: int | None = None,
) -> np.ndarray:
    """Pad or cut sequences to one length."""
    if max_length is None:
        max_length = max(len(sequence) for sequence in sequences)

    padded = np.full((len(sequences), max_length), padding_value, dtype=np.int64)
    for row, sequence in enumerate(sequences):
        truncated = sequence[:max_length]
        padded[row, : len(truncated)] = truncated
    return padded


def pad_character_sequences(
    sentences: list[list[list[int]]],         # sentences -> words -> character IDs
    padding_value: int = 0,
    max_length: int | None = None,            # words per sentence
    max_word_length: int | None = None,       # characters per word
) -> np.ndarray:

    """Return shape (sentences, words, characters)."""
    if max_length is None:
        max_length = max(len(words) for words in sentences)
    if max_word_length is None:
        max_word_length = max(len(chars) for words in sentences for chars in words)

    # Start with a block full of padding
    shape = (len(sentences), max_length, max_word_length)
    padded = np.full(shape, padding_value, dtype=np.int64)

    # Copy the real character IDs over the padding
    for row, words in enumerate(sentences):
        for column, chars in enumerate(words[:max_length]):
            truncated = chars[:max_word_length]
            padded[row, column, : len(truncated)] = truncated

    return padded

def tokenize_and_align_labels(
    batch: dict[str, list],
    tokenizer: PreTrainedTokenizerBase,
    max_length: int = 128,
) -> BatchEncoding:
    """Tokenize into subwords and label only the first piece of each word."""
    encodings = tokenizer(
        batch["tokens"],
        is_split_into_words=True,
        truncation=True,
        max_length=max_length,
    )

    aligned_labels = []
    for sentence_index, word_labels in enumerate(batch["ner_tags"]):
        previous_word_index = None
        subword_labels = []

        for word_index in encodings.word_ids(batch_index=sentence_index):
            if word_index is None or word_index == previous_word_index:
                subword_labels.append(IGNORE_INDEX)  # special or continuation token
            else:
                subword_labels.append(word_labels[word_index])
            previous_word_index = word_index

        aligned_labels.append(subword_labels)

    encodings["labels"] = aligned_labels
    return encodings