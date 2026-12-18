"""Sinusoidal positional encoding from the original Transformer paper."""
import numpy as np


def sinusoidal_positional_encoding(max_positions=10, model_dim=8):
    """
    Return a (max_positions, model_dim) positional-encoding matrix.

    PE(pos, 2i)   = sin(pos / 10000 ** (2i / model_dim))
    PE(pos, 2i+1) = cos(pos / 10000 ** (2i / model_dim))
    """
    if max_positions <= 0 or model_dim <= 0:
        raise ValueError("max_positions and model_dim must be positive.")

    positions = np.arange(max_positions)[:, np.newaxis]
    dimensions = np.arange(model_dim)[np.newaxis, :]
    angle_rates = 1 / np.power(10000, (2 * (dimensions // 2)) / model_dim)
    angles = positions * angle_rates

    encoding = np.zeros((max_positions, model_dim), dtype=np.float64)
    encoding[:, 0::2] = np.sin(angles[:, 0::2])
    encoding[:, 1::2] = np.cos(angles[:, 1::2])
    return encoding
