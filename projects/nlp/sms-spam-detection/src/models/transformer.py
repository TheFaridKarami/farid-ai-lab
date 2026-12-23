import keras
import numpy as np

EMBEDDING_DIM = 128
NUM_HEADS = 8
FFN_DIM = 256
DROPOUT_RATE = 0.1


def create_positional_encoding(sequence_length, embedding_dim):
    positions = np.arange(sequence_length)[:, np.newaxis]
    dimensions = np.arange(embedding_dim)[np.newaxis, :]

    angle_rates = 1 / np.power(
        10000,
        (2 * (dimensions // 2)) / embedding_dim,
    )

    angles = positions * angle_rates

    positional_encoding = np.where(
        dimensions % 2 == 0,
        np.sin(angles),
        np.cos(angles),
    )

    return keras.ops.convert_to_tensor(
        positional_encoding[np.newaxis, ...],
        dtype="float32",
    )


def build_transformer_classifier(vocabulary_size, sequence_length):
    inputs = keras.Input(
        shape=(sequence_length,),
        dtype="int32",
        name="token_ids",
    )

    # Identify real tokens and padding tokens.
    padding_mask = keras.ops.not_equal(inputs, 0)

    # Token embeddings + positional information.
    x = keras.layers.Embedding(
        input_dim=vocabulary_size,
        output_dim=EMBEDDING_DIM,
        name="token_embedding",
    )(inputs)

    x = x + create_positional_encoding(
        sequence_length,
        EMBEDDING_DIM,
    )

    # Multi-head self-attention.
    attention_mask = keras.ops.expand_dims(
        padding_mask,
        axis=1,
    )

    attention_output = keras.layers.MultiHeadAttention(
        num_heads=NUM_HEADS,
        key_dim=EMBEDDING_DIM // NUM_HEADS,
        dropout=DROPOUT_RATE,
        name="multi_head_attention",
    )(
        query=x,
        value=x,
        key=x,
        attention_mask=attention_mask,
    )

    # Residual connection + normalization.
    x = keras.layers.Add()([x, attention_output])
    x = keras.layers.LayerNormalization()(x)

    # Feed-forward network.
    ffn_output = keras.layers.Dense(
        FFN_DIM,
        activation="relu",
    )(x)

    ffn_output = keras.layers.Dense(
        EMBEDDING_DIM,
    )(ffn_output)

    # Second residual connection + normalization.
    x = keras.layers.Add()([x, ffn_output])
    x = keras.layers.LayerNormalization()(x)

    # Exclude padding positions from the final representation.
    x = keras.layers.GlobalAveragePooling1D(
        name="global_average_pooling",
    )(x, mask=padding_mask)

    x = keras.layers.Dropout(DROPOUT_RATE)(x)

    outputs = keras.layers.Dense(
        1,
        activation="sigmoid",
        name="spam_probability",
    )(x)

    return keras.Model(
        inputs=inputs,
        outputs=outputs,
        name="sms_transformer_classifier",
    )
