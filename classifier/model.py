"""Model parts: encoder, decoder, autoencoder and the classifier on top of the encoder."""
from tensorflow import keras
from tensorflow.keras import Model, layers

from .data import build_augment, build_preprocess


def build_encoder(input_shape=(256, 256, 3), latent_dim=128) -> Model:
    """Compress a 256x256 image into a 128-number feature vector."""
    inputs = keras.Input(shape=input_shape)
    x = build_preprocess(input_shape[:2])(inputs)
    for filters in (32, 64, 128, 256):  # 256 -> 128 -> 64 -> 32 -> 16
        x = layers.Conv2D(filters, 3, activation="relu", padding="same")(x)
        x = layers.MaxPooling2D(2)(x)
    x = layers.Flatten()(x)
    latent = layers.Dense(latent_dim, activation="relu", name="latent")(x)
    return Model(inputs, latent, name="encoder")


def build_decoder(output_shape=(256, 256, 3), latent_dim=128) -> Model:
    """Rebuild a 256x256 image from the feature vector."""
    channels = output_shape[2]
    latent_in = keras.Input(shape=(latent_dim,))
    x = layers.Dense(16 * 16 * 256, activation="relu")(latent_in)
    x = layers.Reshape((16, 16, 256))(x)
    for filters in (256, 128, 64, 32):  # 16 -> 32 -> 64 -> 128 -> 256
        x = layers.Conv2DTranspose(filters, 3, strides=2, activation="relu", padding="same")(x)
    outputs = layers.Conv2D(channels, 3, activation="sigmoid", padding="same")(x)
    return Model(latent_in, outputs, name="decoder")


def build_autoencoder(encoder: Model, decoder: Model, input_shape) -> Model:
    inputs = keras.Input(shape=input_shape)
    autoencoder = Model(inputs, decoder(encoder(inputs)), name="autoencoder")
    autoencoder.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3), loss="mse")
    return autoencoder


def copy_encoder(encoder: Model, input_shape, latent_dim, trainable=False) -> Model:
    """Make a new encoder with the same (pre-trained) weights."""
    enc = build_encoder(input_shape, latent_dim)
    enc.set_weights(encoder.get_weights())
    enc.trainable = trainable
    return enc


def build_classifier(encoder: Model, input_shape, num_classes, dropout, dense_units,
                     learning_rate, name="classifier") -> Model:
    """Put a small dense head on top of the encoder to predict the class."""
    inputs = keras.Input(shape=input_shape)
    x = build_augment()(inputs)
    z = encoder(x)  # the encoder already resizes and rescales
    x = layers.Dropout(dropout)(z)
    x = layers.Dense(dense_units, activation="relu")(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = Model(inputs, outputs, name=name)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def unfreeze_last_layers(encoder: Model, n: int):
    """Let the last n encoder layers train again (stage 2 fine-tuning)."""
    # the encoder itself must be trainable, otherwise Keras ignores the inner layers
    encoder.trainable = True
    for layer in encoder.layers[:-n]:
        layer.trainable = False
    return encoder
