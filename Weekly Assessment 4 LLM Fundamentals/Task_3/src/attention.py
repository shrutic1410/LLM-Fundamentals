"""NumPy implementations of scaled dot-product and multi-head self-attention."""
import numpy as np


def softmax(x, axis=-1):
    """Numerically stable softmax."""
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(shifted)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


def scaled_dot_product_attention(x, w_q=None, w_k=None, w_v=None):
    """
    Single-head self-attention.

    Args:
        x: Input sequence, shape (sequence_length, input_dim).
        w_q, w_k, w_v: Optional projection matrices. If omitted, identity
            projections are used (input_dim must then equal head_dim).

    Returns:
        output: (sequence_length, head_dim)
        weights: (sequence_length, sequence_length)
        scores: Un-normalized scaled attention scores.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError("x must be a 2D array: (sequence_length, input_dim)")

    dim = x.shape[1]
    w_q = np.eye(dim) if w_q is None else np.asarray(w_q, dtype=np.float64)
    w_k = np.eye(dim) if w_k is None else np.asarray(w_k, dtype=np.float64)
    w_v = np.eye(dim) if w_v is None else np.asarray(w_v, dtype=np.float64)

    q, k, v = x @ w_q, x @ w_k, x @ w_v
    if q.shape[1] != k.shape[1]:
        raise ValueError("Query and key dimensions must match.")
    scores = (q @ k.T) / np.sqrt(q.shape[1])
    weights = softmax(scores, axis=-1)
    output = weights @ v
    return output, weights, scores


class MultiHeadSelfAttention:
    """Small educational multi-head self-attention layer using NumPy."""

    def __init__(self, model_dim=8, num_heads=2, seed=7):
        if model_dim % num_heads:
            raise ValueError("model_dim must be divisible by num_heads.")
        self.model_dim = model_dim
        self.num_heads = num_heads
        self.head_dim = model_dim // num_heads
        rng = np.random.default_rng(seed)
        scale = 1 / np.sqrt(model_dim)
        self.w_q = rng.normal(0, scale, (model_dim, model_dim))
        self.w_k = rng.normal(0, scale, (model_dim, model_dim))
        self.w_v = rng.normal(0, scale, (model_dim, model_dim))
        self.w_o = rng.normal(0, scale, (model_dim, model_dim))

    def __call__(self, x):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != self.model_dim:
            raise ValueError(f"x must have shape (sequence_length, {self.model_dim})")

        seq_len = x.shape[0]
        q = (x @ self.w_q).reshape(seq_len, self.num_heads, self.head_dim)
        k = (x @ self.w_k).reshape(seq_len, self.num_heads, self.head_dim)
        v = (x @ self.w_v).reshape(seq_len, self.num_heads, self.head_dim)

        # (heads, sequence, head_dim)
        q, k, v = (a.transpose(1, 0, 2) for a in (q, k, v))
        scores = (q @ k.transpose(0, 2, 1)) / np.sqrt(self.head_dim)
        weights = softmax(scores, axis=-1)
        head_outputs = weights @ v

        # Concatenate all heads, then apply the output projection.
        concatenated = head_outputs.transpose(1, 0, 2).reshape(seq_len, self.model_dim)
        output = concatenated @ self.w_o
        return output, weights, concatenated
