import unittest
import numpy as np

from src.attention import scaled_dot_product_attention, MultiHeadSelfAttention
from src.positional_encoding import sinusoidal_positional_encoding


class TransformerConceptTests(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(1).normal(size=(4, 8))

    def test_single_head_attention_shape_and_row_sums(self):
        output, weights, _ = scaled_dot_product_attention(self.x)
        self.assertEqual(output.shape, (4, 8))
        self.assertEqual(weights.shape, (4, 4))
        np.testing.assert_allclose(weights.sum(axis=1), np.ones(4))

    def test_multi_head_attention_shape_and_row_sums(self):
        layer = MultiHeadSelfAttention(model_dim=8, num_heads=2)
        output, weights, concatenated = layer(self.x)
        self.assertEqual(output.shape, (4, 8))
        self.assertEqual(concatenated.shape, (4, 8))
        self.assertEqual(weights.shape, (2, 4, 4))
        np.testing.assert_allclose(weights.sum(axis=-1), np.ones((2, 4)))

    def test_positional_encoding_shape(self):
        pe = sinusoidal_positional_encoding(10, 8)
        self.assertEqual(pe.shape, (10, 8))
        self.assertAlmostEqual(pe[0, 0], 0.0)
        self.assertAlmostEqual(pe[0, 1], 1.0)


if __name__ == "__main__":
    unittest.main()
