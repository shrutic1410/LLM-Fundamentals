# Task 1 – Models, Tokens and Cost

This project completes the assignment requirements:

1. Compares GPT, Claude, Llama and Gemini families.
2. Counts tokens for a sentence, paragraph, page-style text, JSON and a Tamil/Hindi sentence.
3. Implements `estimate_cost(input_tokens, output_tokens, price_in, price_out)`.
4. Estimates monthly cost for 1,000 chats/day, 1,500 input tokens and 400 output tokens per chat.
5. Checks whether each sample fits in 8K and 128K context windows.
6. Recommends models for a public customer-support bot and a private on-premise tool.

## Project files

- `main.py` – complete Python program.
- `requirements.txt` – required package.
- `model_comparison.csv` – comparison table with official source URLs.

## Run in VS Code (Windows)

1. Extract the ZIP file.
2. Open the extracted `models_tokens_cost_task1` folder in VS Code.
3. Open Terminal → New Terminal.
4. (Optional but recommended) Create a virtual environment:

   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

5. Install the dependency:

   ```powershell
   python -m pip install -r requirements.txt
   ```

6. Run:

   ```powershell
   python main.py
   ```

If PowerShell blocks activation, you can skip activation and run
`.\.venv\Scripts\python.exe -m pip install -r requirements.txt` and
`.\.venv\Scripts\python.exe main.py`.

## Token-counting note

The script uses `tiktoken.encoding_for_model("gpt-4o")` (the `o200k_base`
encoding). This gives reproducible GPT-4o token counts. It is **not** the
native tokenizer for Claude, Llama or Gemini, so counts for those model
families can differ. Use each provider's official tokenizer/count-tokens
endpoint when exact billing or context validation is required.

The page example is a short page-style sample, not a full formatted A4 page.
The Tamil/Hindi example intentionally contains both scripts.

## Cost calculation

`price_in` and `price_out` are USD per 1 million tokens.

For the assignment's traffic:

- Daily input = 1,000 × 1,500 = 1,500,000 tokens
- Daily output = 1,000 × 400 = 400,000 tokens
- Monthly input (30 days) = 45,000,000 tokens
- Monthly output (30 days) = 12,000,000 tokens

The example rates in `monthly_cost()` are $2 input / $10 output per 1M tokens.
They are editable assumptions, not a universal price for all GPT models.
At those example rates, estimated monthly cost = **$210 USD**.

## Comparison notes and official references

Model context windows and product capabilities change. The table uses
representative examples and links to official provider documentation.
"Open weights" does not mean unrestricted public domain: Llama terms and
acceptable-use requirements still apply.

- OpenAI GPT-4.1 model page (1,047,576 context; marked deprecated):
  https://developers.openai.com/api/docs/models/gpt-4.1
- Anthropic Claude models overview:
  https://platform.claude.com/docs/en/models/overview
- Meta Llama 4 announcement (Scout context details and open-weight release):
  https://ai.meta.com/blog/llama-4-multimodal-intelligence/
- Google Gemini API documentation/model catalog:
  https://ai.google.dev/gemini-api/docs

Always re-check the linked documentation before choosing a production model.
