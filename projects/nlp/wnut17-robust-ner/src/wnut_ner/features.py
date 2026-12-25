"""Handcrafted features for the classical NER models."""

Features = dict[str, str | bool]


def word_shape(token: str) -> str:
    """Map characters to their type, e.g. 'iPhone7' -> 'xXxxxxd'."""
    return "".join(
        "X" if char.isupper()
        else "x" if char.islower()
        else "d" if char.isdigit()
        else char                       # keep punctuation as it is
        for char in token
    )


def token_features(token: str) -> Features:
    """Clues from the word itself."""
    lower = token.lower()
    return {
        # Identity and shape
        "lower": lower,
        "shape": word_shape(token),
        "is_upper": token.isupper(),
        "is_title": token.istitle(),
        "is_digit": token.isdigit(),
        "has_digit": any(char.isdigit() for char in token),
        "has_hyphen": "-" in token,
        # Prefixes and suffixes help with unseen words
        "prefix_2": lower[:2],
        "prefix_3": lower[:3],
        "suffix_2": lower[-2:],
        "suffix_3": lower[-3:],
        # Tweet signals
        "is_mention": token.startswith("@"),
        "is_hashtag": token.startswith("#"),
        "is_url": lower.startswith(("http", "www.")),
    }


def context_features(tokens: list[str], index: int) -> Features:
    """Clues from the neighbouring words."""
    features: Features = {}

    # Previous word (-1) and next word (+1)
    for offset, boundary in ((-1, "BOS"), (1, "EOS")):
        neighbor_index = index + offset

        if 0 <= neighbor_index < len(tokens):
            neighbor = tokens[neighbor_index]
            features[f"{offset:+d}:lower"] = neighbor.lower()
            features[f"{offset:+d}:is_title"] = neighbor.istitle()
            features[f"{offset:+d}:is_upper"] = neighbor.isupper()
        else:
            features[boundary] = True   # start or end of the sentence

    return features


def sentence_features(tokens: list[str]) -> list[Features]:
    """Return one feature dictionary per token."""
    return [
        token_features(token) | context_features(tokens, index)  # merge both
        for index, token in enumerate(tokens)
    ]


if __name__ == "__main__":              # demo only; skipped on import
    tokens = ["Farid", "lives", "in", "the", "USA"]
    for token, features in zip(tokens, sentence_features(tokens)):
        print(token, features)