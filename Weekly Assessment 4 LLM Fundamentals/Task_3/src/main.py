"""Task 3: Transformer concepts implemented with NumPy and Hugging Face."""
import argparse
import numpy as np

from attention import scaled_dot_product_attention, MultiHeadSelfAttention
from positional_encoding import sinusoidal_positional_encoding


def run_numpy_demos():
    np.set_printoptions(precision=4, suppress=True)
    print("=" * 65)
    print("TASK 3 - TRANSFORMER CONCEPTS IN CODE")
    print("=" * 65)

    # Four token vectors with eight features each.
    rng = np.random.default_rng(21)
    x = rng.normal(size=(4, 8))

    print("\n1) SINGLE-HEAD SCALED DOT-PRODUCT SELF-ATTENTION")
    output, weights, scores = scaled_dot_product_attention(x)
    print("Attention scores (Q @ K.T / sqrt(d)):")
    print(scores)
    print("\nAttention weights (4x4):")
    print(weights)
    print("Row sums:", weights.sum(axis=1))
    print("Each row sums to 1:", np.allclose(weights.sum(axis=1), 1.0))
    print("Single-head output shape:", output.shape)

    print("\n2) TWO-HEAD SELF-ATTENTION + OUTPUT PROJECTION")
    multi_head = MultiHeadSelfAttention(model_dim=8, num_heads=2, seed=11)
    mh_output, head_weights, concatenated = multi_head(x)
    for head_index, head_weight in enumerate(head_weights, start=1):
        print(f"\nHead {head_index} attention weights:")
        print(head_weight)
        print("Row sums:", head_weight.sum(axis=1))
    print("\nConcatenated heads shape:", concatenated.shape)
    print("After output projection shape:", mh_output.shape)

    print("\n3) SINUSOIDAL POSITIONAL ENCODING (10 POSITIONS x 8 DIMENSIONS)")
    pe = sinusoidal_positional_encoding(max_positions=10, model_dim=8)
    print(pe)
    print("Positional encoding shape:", pe.shape)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-hf", action="store_true",
        help="Skip Hugging Face model demos (useful for offline NumPy testing)."
    )
    parser.add_argument(
        "--bert-only", action="store_true",
        help="Run NumPy demos and only the BERT example."
    )
    parser.add_argument(
        "--gpt2-only", action="store_true",
        help="Run NumPy demos and only the GPT-2 example."
    )
    args = parser.parse_args()
    if args.bert_only and args.gpt2_only:
        parser.error("Choose at most one of --bert-only or --gpt2-only.")

    run_numpy_demos()
    if args.skip_hf:
        return

    from huggingface_examples import run_bert_example, run_gpt2_example
    if args.bert_only:
        run_bert_example()
    elif args.gpt2_only:
        run_gpt2_example()
    else:
        run_bert_example()
        run_gpt2_example()


if __name__ == "__main__":
    main()
