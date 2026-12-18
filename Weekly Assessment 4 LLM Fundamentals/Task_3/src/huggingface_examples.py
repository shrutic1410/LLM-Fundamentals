import argparse


def run_bert_example():
    try:
        from transformers import pipeline
    except ImportError as exc:
        raise RuntimeError(
            "Hugging Face libraries are missing. Install requirements.txt first."
        ) from exc

    print(" Hugging Face BERT: fill-mask ")
    fill_mask = pipeline("fill-mask", model="google-bert/bert-base-uncased")
    sentence = "The capital of France is [MASK]."
    results = fill_mask(sentence, top_k=5)
    print("Input:", sentence)
    for item in results:
        print(f"  {item['token_str'].strip():<15} score={item['score']:.4f}")


def run_gpt2_example():
    try:
        from transformers import pipeline, set_seed
    except ImportError as exc:
        raise RuntimeError(
            "Hugging Face libraries are missing. Install requirements.txt first."
        ) from exc

    print(" Hugging Face GPT-2: text generation ")
    set_seed(42)
    generator = pipeline("text-generation", model="openai-community/gpt2")
    prompt = "Artificial intelligence is"
    results = generator(
        prompt,
        max_new_tokens=40,
        num_return_sequences=1,
        do_sample=True,
        temperature=0.8,
        pad_token_id=generator.tokenizer.eos_token_id,
    )
    print("Prompt:", prompt)
    print("Generated:", results[0]["generated_text"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bert-only", action="store_true",
        help="Run only the BERT fill-mask example."
    )
    parser.add_argument(
        "--gpt2-only", action="store_true",
        help="Run only the GPT-2 generation example."
    )
    args = parser.parse_args()

    if args.bert_only and args.gpt2_only:
        parser.error("Choose at most one of --bert-only or --gpt2-only.")
    if args.bert_only:
        run_bert_example()
    elif args.gpt2_only:
        run_gpt2_example()
    else:
        run_bert_example()
        run_gpt2_example()


if __name__ == "__main__":
    main()
