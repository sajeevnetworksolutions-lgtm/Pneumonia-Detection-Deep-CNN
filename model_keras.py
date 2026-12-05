"""
M.Tech Dissertation Architecture Implementation (TensorFlow / Keras 2.x)
Automated Pneumonia Detection from Chest Radiographs Using Deep
Convolutional Neural Networks with Batch-Normalized Spatial Regularization

Provided for framework-level reproducibility alongside the primary PyTorch 2.x
implementation (`model_torch.py`).
"""

from typing import Tuple


def build_keras_pneumonia_cnn(
    input_shape: Tuple[int, int, int] = (150, 150, 1),
    use_bn: bool = True,
    dropout_rates: Tuple[float, float, float, float, float] = (0.20, 0.20, 0.25, 0.30, 0.40),
    bn_before_relu: bool = True,
):
    """
    Constructs the Keras model matching Section 8 & 9 of the proposal.
    Requires: tensorflow >= 2.10
    """
    try:
        import tensorflow as tf
        from tensorflow.keras import layers, models, optimizers
    except ImportError as exc:
        raise ImportError(
            "TensorFlow is not installed in the active Python environment. "
            "Use model_torch.py for the primary PyTorch 2.x implementation."
        ) from exc

    model = models.Sequential(name="Pneumonia_Detection_CNN_Regularized")
    model.add(layers.Input(shape=input_shape, name="input_grayscale"))

    filters_list = [32, 64, 128, 256]
    for idx, filters in enumerate(filters_list, start=1):
        model.add(layers.Conv2D(filters, (3, 3), strides=(1, 1), padding="same", name=f"conv{idx}"))
        if bn_before_relu:
            if use_bn:
                model.add(layers.BatchNormalization(name=f"bn{idx}"))
            model.add(layers.ReLU(name=f"relu{idx}"))
        else:
            model.add(layers.ReLU(name=f"relu{idx}"))
            if use_bn:
                model.add(layers.BatchNormalization(name=f"bn{idx}"))
        model.add(layers.MaxPooling2D(pool_size=(2, 2), name=f"pool{idx}"))
        if dropout_rates[idx - 1] > 0.0:
            model.add(layers.SpatialDropout2D(dropout_rates[idx - 1], name=f"spatial_dropout{idx}"))

    model.add(layers.Flatten(name="flatten"))
    model.add(layers.Dense(128, name="dense_128"))
    if bn_before_relu:
        if use_bn:
            model.add(layers.BatchNormalization(name="bn_dense"))
        model.add(layers.ReLU(name="relu_dense"))
    else:
        model.add(layers.ReLU(name="relu_dense"))
        if use_bn:
            model.add(layers.BatchNormalization(name="bn_dense"))
    if dropout_rates[4] > 0.0:
        model.add(layers.Dropout(dropout_rates[4], name="dropout_dense"))
    model.add(layers.Dense(1, activation="sigmoid", name="output_sigmoid"))

    optimizer = optimizers.RMSprop(learning_rate=1e-3, rho=0.9, epsilon=1e-7)
    model.compile(
        optimizer=optimizer,
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
            tf.keras.metrics.AUC(name="auc"),
        ],
    )
    return model
