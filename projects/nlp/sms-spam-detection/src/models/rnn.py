from keras import Model, optimizers
from keras.callbacks import EarlyStopping, ReduceLROnPlateau
from keras.layers import (
    GRU,
    LSTM,
    Dense,
    Embedding,
    Input,
    SimpleRNN,
    SpatialDropout1D,
)

EMBEDDING_DIM = 128
RNN_UNITS = 128
DROPOUT_RATE = 0.3


def build_simple_rnn(vocabulary_size: int,
                     sequence_length: int,):
    inputs = Input(shape=(sequence_length,))

    embedding = Embedding(
        input_dim=vocabulary_size,
        output_dim=EMBEDDING_DIM,
        mask_zero=True,
    )(inputs)

    embedding = SpatialDropout1D(DROPOUT_RATE)(embedding)

    simple_rnn = SimpleRNN(
        RNN_UNITS,
        activation="tanh",
    )(embedding)

    predictions = Dense(
        units=1,
        activation="sigmoid",
    )(simple_rnn)

    return Model(inputs, predictions)


def build_lstm(vocabulary_size: int,
               sequence_length: int,):
    inputs = Input(shape=(sequence_length,))

    embedding = Embedding(
        input_dim=vocabulary_size,
        output_dim=EMBEDDING_DIM,
        mask_zero=True,
    )(inputs)

    embedding = SpatialDropout1D(DROPOUT_RATE)(embedding)

    lstm = LSTM(
        RNN_UNITS,
        activation="tanh",
    )(embedding)

    predictions = Dense(
        units=1,
        activation="sigmoid",
    )(lstm)

    return Model(inputs, predictions)


def build_gru(vocabulary_size: int,
              sequence_length: int,):
    inputs = Input(shape=(sequence_length,))

    embedding = Embedding(
        input_dim=vocabulary_size,
        output_dim=EMBEDDING_DIM,
        mask_zero=True,
    )(inputs)

    embedding = SpatialDropout1D(DROPOUT_RATE)(embedding)

    gru = GRU(
        RNN_UNITS,
        activation="tanh",
    )(embedding)

    predictions = Dense(
        units=1,
        activation="sigmoid",
    )(gru)

    return Model(inputs, predictions)


def compile_model(model):
    model.compile(
        optimizer=optimizers.Adam(learning_rate=0.001),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    return model


def fit_model(
    model,
    X_train,
    y_train,
    X_val,
    y_val,
    batch_size: int,
):
    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            mode="min",
            patience=5,
            min_delta=1e-4,
            restore_best_weights=True,
            start_from_epoch=5,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            mode="min",
            factor=0.5,
            patience=2,
            min_lr=1e-5,
            verbose=1,
        ),
    ]

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=100,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1,
    )

    return history