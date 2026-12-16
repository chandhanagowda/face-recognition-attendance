"""FaceNet's network, Inception-ResNet-v1, written in Keras.

The architecture is from Szegedy et al., "Inception-v4, Inception-ResNet and the
Impact of Residual Connections on Learning" (2016); FaceNet (Schroff et al., 2015)
trains such a network so that its output vector (the embedding) is close for photos
of the same person and far apart for different people.

Layer names match the pretrained weight file exactly, because the weights are loaded
by name (see embedding_model.py).

Shape walk-through for a 160x160x3 input:

    Stem (plain convolutions)       160x160x3  -> 17x17x256
    5 x Block35  (Inception-ResNet-A)            17x17x256
    Mixed_6a     (reduction)        17x17x256  -> 8x8x896
    10 x Block17 (Inception-ResNet-B)            8x8x896
    Mixed_7a     (reduction)        8x8x896    -> 3x3x1792
    6 x Block8   (Inception-ResNet-C)            3x3x1792
    Global average pooling                     -> 1792
    Bottleneck (Dense) + BatchNorm             -> 128 or 512   = the embedding

Key ideas you can explain:
  * Inception branches: each block looks at the input with several filter sizes in
    parallel (1x1, 3x3, stacked 3x3s, or 1x7 then 7x1) and concatenates the results,
    so it sees both fine detail and wider patterns.
  * Residual connection: the block's output is ADDED to its input (x + scale * f(x)).
    This lets very deep networks train, because each block only learns a correction.
  * Residual scaling (0.17 / 0.10 / 0.20): the correction is scaled down before adding,
    which the paper found keeps training of very deep residual Inception nets stable.
  * 1x1 convolutions: cheap layers that change the number of channels (mix features)
    without looking at neighbouring pixels.
"""
from __future__ import annotations

import keras
from keras import layers


def conv_bn(x, filters: int, kernel, name: str, strides: int = 1, padding: str = "same", activation: bool = True):
    """Convolution -> Batch Normalization -> ReLU, the basic unit of the network.

    No convolution bias: BatchNorm's beta does the same job. scale=False because the
    pretrained network has no BatchNorm gamma (ReLU follows, so a scale adds nothing).
    """
    x = layers.Conv2D(filters, kernel, strides=strides, padding=padding, use_bias=False, name=name)(x)
    x = layers.BatchNormalization(axis=3, momentum=0.995, epsilon=0.001, scale=False, name=f"{name}_BatchNorm")(x)
    if activation:
        x = layers.Activation("relu", name=f"{name}_Activation")(x)
    return x


def _residual(x, branches: list, channels: int, scale: float, name: str, activation: bool = True):
    """Concatenate branches, project back to `channels` with a 1x1 conv, add to the input."""
    mixed = layers.Concatenate(axis=3, name=f"{name}_Concatenate")(branches)
    up = layers.Conv2D(channels, 1, padding="same", use_bias=True, name=f"{name}_Conv2d_1x1")(mixed)
    up = layers.Rescaling(scale, name=f"{name}_ScaleSum")(up)
    x = layers.Add(name=f"{name}_Add")([x, up])
    if activation:
        x = layers.Activation("relu", name=f"{name}_Activation")(x)
    return x


def block35(x, name: str, scale: float = 0.17):
    """Inception-ResNet-A (17x17 grid): 1x1 | 1x1->3x3 | 1x1->3x3->3x3."""
    b0 = conv_bn(x, 32, 1, f"{name}_Branch_0_Conv2d_1x1")
    b1 = conv_bn(x, 32, 1, f"{name}_Branch_1_Conv2d_0a_1x1")
    b1 = conv_bn(b1, 32, 3, f"{name}_Branch_1_Conv2d_0b_3x3")
    b2 = conv_bn(x, 32, 1, f"{name}_Branch_2_Conv2d_0a_1x1")
    b2 = conv_bn(b2, 32, 3, f"{name}_Branch_2_Conv2d_0b_3x3")
    b2 = conv_bn(b2, 32, 3, f"{name}_Branch_2_Conv2d_0c_3x3")
    return _residual(x, [b0, b1, b2], 256, scale, name)


def block17(x, name: str, scale: float = 0.10):
    """Inception-ResNet-B (8x8 grid): 1x1 | 1x1->1x7->7x1 (a cheap 7x7 view)."""
    b0 = conv_bn(x, 128, 1, f"{name}_Branch_0_Conv2d_1x1")
    b1 = conv_bn(x, 128, 1, f"{name}_Branch_1_Conv2d_0a_1x1")
    b1 = conv_bn(b1, 128, (1, 7), f"{name}_Branch_1_Conv2d_0b_1x7")
    b1 = conv_bn(b1, 128, (7, 1), f"{name}_Branch_1_Conv2d_0c_7x1")
    return _residual(x, [b0, b1], 896, scale, name)


def block8(x, name: str, scale: float = 0.20, activation: bool = True):
    """Inception-ResNet-C (3x3 grid): 1x1 | 1x1->1x3->3x1."""
    b0 = conv_bn(x, 192, 1, f"{name}_Branch_0_Conv2d_1x1")
    b1 = conv_bn(x, 192, 1, f"{name}_Branch_1_Conv2d_0a_1x1")
    b1 = conv_bn(b1, 192, (1, 3), f"{name}_Branch_1_Conv2d_0b_1x3")
    b1 = conv_bn(b1, 192, (3, 1), f"{name}_Branch_1_Conv2d_0c_3x1")
    return _residual(x, [b0, b1], 1792, scale, name, activation=activation)


def build_inception_resnet_v1(embedding_size: int = 128, input_size: int = 160) -> keras.Model:
    """Build the (untrained) FaceNet network. Load pretrained weights afterwards."""
    inputs = keras.Input(shape=(input_size, input_size, 3), name="input_1")

    # Stem: shrink the image and extract low-level features (edges, textures)
    x = conv_bn(inputs, 32, 3, "Conv2d_1a_3x3", strides=2, padding="valid")   # 79x79
    x = conv_bn(x, 32, 3, "Conv2d_2a_3x3", padding="valid")                   # 77x77
    x = conv_bn(x, 64, 3, "Conv2d_2b_3x3")                                    # 77x77
    x = layers.MaxPooling2D(3, strides=2, name="MaxPool_3a_3x3")(x)           # 38x38
    x = conv_bn(x, 80, 1, "Conv2d_3b_1x1", padding="valid")                   # 38x38
    x = conv_bn(x, 192, 3, "Conv2d_4a_3x3", padding="valid")                  # 36x36
    x = conv_bn(x, 256, 3, "Conv2d_4b_3x3", strides=2, padding="valid")       # 17x17x256

    for i in range(1, 6):
        x = block35(x, f"Block35_{i}")

    # Mixed_6a: reduce 17x17 -> 8x8 while widening 256 -> 896 channels
    b0 = conv_bn(x, 384, 3, "Mixed_6a_Branch_0_Conv2d_1a_3x3", strides=2, padding="valid")
    b1 = conv_bn(x, 192, 1, "Mixed_6a_Branch_1_Conv2d_0a_1x1")
    b1 = conv_bn(b1, 192, 3, "Mixed_6a_Branch_1_Conv2d_0b_3x3")
    b1 = conv_bn(b1, 256, 3, "Mixed_6a_Branch_1_Conv2d_1a_3x3", strides=2, padding="valid")
    b2 = layers.MaxPooling2D(3, strides=2, padding="valid", name="Mixed_6a_Branch_2_MaxPool_1a_3x3")(x)
    x = layers.Concatenate(axis=3, name="Mixed_6a")([b0, b1, b2])

    for i in range(1, 11):
        x = block17(x, f"Block17_{i}")

    # Mixed_7a: reduce 8x8 -> 3x3 while widening 896 -> 1792 channels
    b0 = conv_bn(x, 256, 1, "Mixed_7a_Branch_0_Conv2d_0a_1x1")
    b0 = conv_bn(b0, 384, 3, "Mixed_7a_Branch_0_Conv2d_1a_3x3", strides=2, padding="valid")
    b1 = conv_bn(x, 256, 1, "Mixed_7a_Branch_1_Conv2d_0a_1x1")
    b1 = conv_bn(b1, 256, 3, "Mixed_7a_Branch_1_Conv2d_1a_3x3", strides=2, padding="valid")
    b2 = conv_bn(x, 256, 1, "Mixed_7a_Branch_2_Conv2d_0a_1x1")
    b2 = conv_bn(b2, 256, 3, "Mixed_7a_Branch_2_Conv2d_0b_3x3")
    b2 = conv_bn(b2, 256, 3, "Mixed_7a_Branch_2_Conv2d_1a_3x3", strides=2, padding="valid")
    b3 = layers.MaxPooling2D(3, strides=2, padding="valid", name="Mixed_7a_Branch_3_MaxPool_1a_3x3")(x)
    x = layers.Concatenate(axis=3, name="Mixed_7a")([b0, b1, b2, b3])

    for i in range(1, 6):
        x = block8(x, f"Block8_{i}")
    x = block8(x, "Block8_6", scale=1.0, activation=False)  # last block: no scaling, no ReLU

    # Head: one 1792-number summary of the face -> compact embedding
    x = layers.GlobalAveragePooling2D(name="AvgPool")(x)
    x = layers.Dropout(0.2, name="Dropout")(x)  # only active during training
    x = layers.Dense(embedding_size, use_bias=False, name="Bottleneck")(x)
    x = layers.BatchNormalization(momentum=0.995, epsilon=0.001, scale=False, name="Bottleneck_BatchNorm")(x)
    return keras.Model(inputs, x, name="inception_resnet_v1")
