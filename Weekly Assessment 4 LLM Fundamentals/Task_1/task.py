
import json
from typing import Dict

try:
    import tiktoken
except ImportError as exc:
    raise SystemExit(
        "Missing dependency. Run: python -m pip install -r requirements.txt"
    ) from exc


MODEL_COMPARISON = [
    {
        "family": "GPT",
        "owner": "OpenAI",
        "weights": "Closed",
        "context_window": "Varies by model (GPT-4.1: 1,047,576; deprecated)",
        "strengths": "Instruction following, tool/function calling, broad general-purpose tasks",
        "source": "https://developers.openai.com/api/docs/models/gpt-4.1",
    },
    {
        "family": "Claude",
        "owner": "Anthropic",
        "weights": "Closed",
        "context_window": "Up to 1M (current Opus/Sonnet family examples)",
        "strengths": "Long-context analysis, coding, reasoning, writing and tool use",
        "source": "https://platform.claude.com/docs/en/models/overview",
    },
    {
        "family": "Llama",
        "owner": "Meta",
        "weights": "Open weights (license terms apply)",
        "context_window": "Llama 4 Scout: 10M advertised; 256K trained/post-trained context",
        "strengths": "Self-hosting, customization/fine-tuning, multimodal use; deployment control",
        "source": "https://ai.meta.com/blog/llama-4-multimodal-intelligence/",
    },
    {
        "family": "Gemini",
        "owner": "Google",
        "weights": "Closed",
        "context_window": "Varies by model; check current model catalog",
        "strengths": "Multimodal understanding, long-context workflows, structured output and tools",
        "source": "https://ai.google.dev/gemini-api/docs",
    },
]


SAMPLE_TEXTS: Dict[str, str] = {
    "sentence": "Large language models process text as sequences of tokens.",
    "paragraph": (
        "A foundation model is trained on a broad collection of data and can be "
        "adapted to many downstream tasks. Tokenization converts text into smaller "
        "units that a model can process. The number of tokens depends on the text "
        "and the tokenizer used."
    ),
    "page": (
        "Artificial intelligence is changing how people search for information, "
        "write documents, analyze data, and communicate with digital services. "
        "Large language models learn statistical patterns from large training "
        "datasets. During inference, a tokenizer converts the input into token "
        "IDs, the model processes those IDs, and a decoder converts generated "
        "tokens back into readable text. A context window limits the total amount "
        "of input and output that can be handled in one request. Developers should "
        "measure token usage with the tokenizer for the exact model being deployed, "
        "because different model families may split the same text differently. "
        "They should also monitor latency, quality, privacy, safety, and cost when "
        "selecting a model for an application."
    ),
    "json": json.dumps(
        {
            "customer_id": 101,
            "name": "Arun",
            "city": "Chennai",
            "active": True,
            "orders": [{"order_id": "A-1001", "amount": 1250.50}],
        },
        ensure_ascii=False,
        separators=(",", ":"),
    ),
    "Tamil/Hindi sentence": "வணக்கம்! आप कैसे हैं? यह एक भाषा परीक्षण है।",
}


def get_encoding():
    """Return the GPT-4o tokenizer encoding."""
    return tiktoken.encoding_for_model("gpt-4o")


def count_tokens(text: str, encoding=None) -> int:
    """Count tokens using the selected tiktoken encoding."""
    encoding = encoding or get_encoding()
    return len(encoding.encode(text))


def estimate_cost(
    input_tokens: int,
    output_tokens: int,
    price_in: float,
    price_out: float,
) -> float:
    
    if min(input_tokens, output_tokens, price_in, price_out) < 0:
        raise ValueError("Token counts and prices cannot be negative.")
    return (input_tokens / 1_000_000 * price_in) + (
        output_tokens / 1_000_000 * price_out
    )


def monthly_cost(
    chats_per_day: int = 1000,
    input_tokens_per_chat: int = 1500,
    output_tokens_per_chat: int = 400,
    days: int = 30,
    price_in: float = 2.00,
    price_out: float = 10.00,
):
    total_input = chats_per_day * input_tokens_per_chat * days
    total_output = chats_per_day * output_tokens_per_chat * days
    cost = estimate_cost(total_input, total_output, price_in, price_out)
    return total_input, total_output, cost


def print_model_comparison():
    print("\n1) MODEL FAMILY COMPARISON")
    headers = ("Family", "Owner", "Weights", "Context window", "Strengths")
    widths = (10, 13, 29, 53, 68)
    print(" | ".join(h.ljust(w) for h, w in zip(headers, widths)))
    print("-" * (sum(widths) + 3 * (len(widths) - 1)))
    for row in MODEL_COMPARISON:
        values = (
            row["family"], row["owner"], row["weights"],
            row["context_window"], row["strengths"]
        )
        print(" | ".join(str(v)[:w].ljust(w) for v, w in zip(values, widths)))
        print("  Official source:", row["source"])


def print_token_counts():
    print("\n2) TOKEN COUNTS (GPT-4o tokenizer: o200k_base)")
    encoding = get_encoding()
    counts = {}
    for label, text in SAMPLE_TEXTS.items():
        counts[label] = count_tokens(text, encoding)
        print(f"{label:22} {counts[label]:>6} tokens")
    return counts


def print_context_fit(counts):
    print("\n3) CONTEXT WINDOW FIT")
    print("The five examples are tested individually, not concatenated.")
    for label, tokens in counts.items():
        fit_8k = "FIT" if tokens <= 8_000 else "DOES NOT FIT"
        fit_128k = "FIT" if tokens <= 128_000 else "DOES NOT FIT"
        print(f"{label:22} {tokens:>6} tokens | 8K: {fit_8k:13} | 128K: {fit_128k}")


def print_cost():
    print("\n4) MONTHLY COST ESTIMATE")
    print("Assumption: 1,000 chats/day, 1,500 input + 400 output tokens/chat, 30 days.")
    print("Default example rates: $2.00 input and $10.00 output per 1M tokens.")
    in_total, out_total, cost = monthly_cost()
    print(f"Monthly input tokens : {in_total:,}")
    print(f"Monthly output tokens: {out_total:,}")
    print(f"Estimated monthly cost: ${cost:,.2f} USD")
    print("\nChange price_in and price_out in monthly_cost() to calculate another model.")
    print("Formula: (input_tokens / 1,000,000 * price_in) + "
          "(output_tokens / 1,000,000 * price_out)")


def print_recommendations():
    print("\n5) MODEL RECOMMENDATIONS")
    print("Public customer-support bot: Gemini or GPT hosted API model.")
    print("- Choose a fast/low-cost model with strong tool calling and structured output.")
    print("- Add retrieval from approved help articles, safety rules, and human escalation.")
    print("- Evaluate accuracy, latency, language coverage, and per-chat cost.")
    print("Private on-premise tool: Meta Llama open-weight model.")
    print("- Weights can be deployed on infrastructure controlled by the organization.")
    print("- Fine-tune/customize and keep sensitive data within the private environment.")
    print("- Check hardware needs, license terms, security, and operational costs.")


def main():
    print_model_comparison()
    counts = print_token_counts()
    print_context_fit(counts)
    print_cost()
    print_recommendations()


if __name__ == "__main__":
    main()
