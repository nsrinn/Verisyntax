import tensorflow as tf
from tensorflow.keras import Model, layers, regularizers

MAX_LEN, VOCAB, EMB = 512, 30000, 32


@tf.keras.utils.register_keras_serializable()
class Attention(layers.Layer):
    """Additive attention layer compatible with saved model/detector.keras weights."""

    def __init__(self, units=64, **kw):
        super().__init__(**kw)
        self.units = units
        self.w1 = layers.Dense(units)
        self.w2 = layers.Dense(units)
        self.v = layers.Dense(1)

    def build(self, input_shape):
        self.w1.build(input_shape)
        self.w2.build((input_shape[0], 1, input_shape[-1]))
        self.v.build((input_shape[0], input_shape[1], self.units))
        super().build(input_shape)

    def call(self, x):
        # NOTE: On post-padded sequences shorter than MAX_LEN, x[:, -1:, :] hits zero padding.
        # Kept here only for weight compatibility with the currently saved detector.keras.
        q = x[:, -1:, :]
        w = tf.nn.softmax(self.v(tf.nn.tanh(self.w1(x) + self.w2(q))), axis=1)
        return tf.reduce_sum(w * x, axis=1)

    def get_config(self):
        return {**super().get_config(), "units": self.units}


@tf.keras.utils.register_keras_serializable()
class MaskedAttention(layers.Layer):
    """Masked additive attention over non-padded sequence timesteps for Colab retraining."""

    def __init__(self, units=64, **kw):
        super().__init__(**kw)
        self.units = units
        self.supports_masking = True

    def build(self, input_shape):
        self.w = self.add_weight(
            name="att_w",
            shape=(input_shape[-1], self.units),
            initializer="glorot_uniform",
        )
        self.b = self.add_weight(
            name="att_b",
            shape=(self.units,),
            initializer="zeros",
        )
        self.u = self.add_weight(
            name="att_u",
            shape=(self.units, 1),
            initializer="glorot_uniform",
        )
        super().build(input_shape)

    def call(self, x, mask=None):
        score = tf.keras.ops.matmul(
            tf.keras.ops.tanh(tf.keras.ops.matmul(x, self.w) + self.b),
            self.u,
        )
        if mask is not None:
            mask_f = tf.keras.ops.cast(
                tf.keras.ops.expand_dims(mask, axis=-1), "float32"
            )
            score = score + (1.0 - mask_f) * -1e9
        weights = tf.keras.ops.softmax(score, axis=1)
        return tf.keras.ops.sum(weights * x, axis=1)

    def get_config(self):
        return {**super().get_config(), "units": self.units}


def build_model():
    """Original architecture matching backend/model/detector.keras."""
    inp = layers.Input((MAX_LEN,))
    x = layers.Embedding(VOCAB, EMB)(inp)
    x = layers.Conv1D(128, 3, padding="same", activation="relu")(x)
    init = layers.MaxPooling1D(2)(x)
    seq = layers.Bidirectional(layers.LSTM(64, return_sequences=True, dropout=0.3))(init)
    att = Attention(64)(seq)
    z = layers.Concatenate()([layers.Flatten()(init), att])
    z = layers.Dropout(0.3)(layers.Dense(64, activation="relu")(z))
    out = layers.Dense(1, activation="sigmoid")(z)
    m = Model(inp, out)
    opt = tf.keras.optimizers.Adam(learning_rate=1e-3, clipvalue=1.0)
    m.compile(optimizer=opt, loss="binary_crossentropy", metrics=["accuracy"])
    return m


def build_paper_model(
    max_len=MAX_LEN,
    vocab_size=VOCAB,
    emb_dim=100,
    pos_vocab_size=64,
    pos_emb_dim=16,
    embedding_matrix=None,
):
    """
    Paper-aligned hybrid architecture for retraining in Colab
    (Blake et al., IEEE Access 2025: POS features + Conv1D + Bi-LSTM + Attention + Residual).
    """
    text_inp = layers.Input(shape=(max_len,), name="text_tokens")
    pos_inp = layers.Input(shape=(max_len,), name="pos_tags")

    if embedding_matrix is not None:
        text_emb = layers.Embedding(
            vocab_size,
            emb_dim,
            weights=[embedding_matrix],
            trainable=True,
            name="word_embedding",
        )(text_inp)
    else:
        text_emb = layers.Embedding(vocab_size, emb_dim, name="word_embedding")(text_inp)

    pos_emb = layers.Embedding(pos_vocab_size, pos_emb_dim, name="pos_embedding")(pos_inp)
    x = layers.Concatenate(axis=-1)([text_emb, pos_emb])
    x = layers.SpatialDropout1D(0.2)(x)

    # Local n-gram feature extraction + pooled residual branch (avoids Flatten parameter explosion)
    conv = layers.Conv1D(128, 3, padding="same", activation="relu")(x)
    pooled = layers.MaxPooling1D(2)(conv)
    residual = layers.GlobalAveragePooling1D()(pooled)

    # Bidirectional sequence modeling + masked attention
    seq = layers.Bidirectional(
        layers.LSTM(64, return_sequences=True, dropout=0.3)
    )(pooled)
    seq_mask = tf.keras.ops.not_equal(text_inp[:, ::2], 0)
    att = MaskedAttention(64)(seq, mask=seq_mask)

    z = layers.Concatenate()([residual, att])
    z = layers.Dense(64, activation="relu", kernel_regularizer=regularizers.l2(1e-4))(z)
    z = layers.Dropout(0.3)(z)
    out = layers.Dense(1, activation="sigmoid")(z)

    m = Model([text_inp, pos_inp], out)
    opt = tf.keras.optimizers.Adam(learning_rate=1e-3, clipvalue=1.0)
    m.compile(optimizer=opt, loss="binary_crossentropy", metrics=["accuracy"])
    return m
