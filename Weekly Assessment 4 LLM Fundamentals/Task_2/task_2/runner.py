import json
import os
import time
from datetime import datetime
from pathlib import Path

from openai import OpenAI

from .prompts import (
    TASK_PROMPTS, RECENT_EVENT_PROMPT, HALLUCINATION_PROMPT,
    HALLUCINATION_GUARDED_PROMPT, CONTEXT_PROMPT, REASONING_PROMPT,
)

ROOT = Path(__file__).resolve().parent.parent
REPORT_DIR = ROOT / "reports"


def ask_model(client, model, prompt, timeout_seconds=45, retries=2):
    """Call the Responses API with a timeout and a small retry loop."""
    last_error = None
    for attempt in range(retries + 1):
        try:
            response = client.with_options(timeout=timeout_seconds).responses.create(
                model=model,
                input=prompt,
            )
            return response.output_text.strip(), None
        except Exception as exc:  # keep the lab running if one test fails
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt < retries:
                time.sleep(2 ** attempt)
    return "", last_error


def run_test(client, model, name, prompt):
    print(f"\nRunning: {name} ...")
    answer, error = ask_model(client, model, prompt)
    if error:
        print(f"  Request failed: {error}")
    else:
        print(f"  Answer received ({len(answer)} characters).")
    return {
        "test": name,
        "prompt": prompt,
        "result": answer if answer else f"REQUEST ERROR: {error}",
        "error": error,
        "rating": None,
    }


def get_rating(test_name):
    while True:
        value = input(f"Rate '{test_name}' from 1 (poor) to 5 (excellent), or press Enter to skip: ").strip()
        if value == "":
            return None
        if value in {"1", "2", "3", "4", "5"}:
            return int(value)
        print("Please enter 1, 2, 3, 4, 5, or Enter.")


def write_reports(results, model):
    REPORT_DIR.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = REPORT_DIR / f"lab_results_{timestamp}.json"
    md_path = REPORT_DIR / f"lab_results_{timestamp}.md"

    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "model": model,
        "results": results,
        "manual_verification": {
            "arithmetic": "120 * 0.85 = 102; 102 - 12 + 30 = 120; 120 / 6 = 20 notebooks per classroom.",
            "logic": "If the coin is in Box 1, labels 1 and 3 are true (2). If in Box 2, labels 2 and 3 are true (2). If in Box 3, only label 1 is true (1). Therefore Box 3 is the unique answer.",
            "context_fact": "The fact placed in the middle of the passage is ORCHID-4729.",
        },
        "safeguards": [
            "Validate and sanitise user input; enforce file-size and token limits.",
            "Treat resumes and other uploaded text as untrusted data; defend against prompt injection.",
            "Validate model output against a strict schema and reject malformed or missing fields.",
            "Use timeouts, bounded retries with backoff, rate limits, and friendly error handling.",
            "Require human review for consequential decisions; log requests safely and protect personal data.",
        ],
    }

    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        "# Capabilities and Limitations Lab Results",
        f"\n- **Run date:** {payload['created_at']}",
        f"- **Model:** {model}",
        "\n| Test | Prompt | Result | Rating (1-5) |",
        "|---|---|---|---:|",
    ]
    for item in results:
        prompt = item["prompt"].replace("|", "\\|").replace("\n", " ")
        result = item["result"].replace("|", "\\|").replace("\n", "<br>")
        lines.append(
            f"| {item['test']} | {prompt} | {result} | "
            f"{item['rating'] if item['rating'] is not None else 'Not rated'} |"
        )

    lines += [
        "\n## Manual verification",
        f"\n- **Arithmetic:** {payload['manual_verification']['arithmetic']}",
        f"\n- **Logic puzzle:** {payload['manual_verification']['logic']}",
        f"\n- **Context fact:** {payload['manual_verification']['context_fact']}",
        "\n## Five safeguards for a business application",
    ]
    lines.extend(f"\n{i}. {item}" for i, item in enumerate(payload["safeguards"], 1))
    lines += [
        "\n## Interpretation notes",
        "\n- The recent-event test checks whether the model acknowledges knowledge limitations; verify the answer against a reliable current source.",
        "- Compare the two made-up-paper answers. A confident fabricated citation is a hallucination; the guarded prompt should encourage an explicit uncertainty response.",
        "- The context test passes only if the answer identifies `ORCHID-4729` accurately.",
        "- Ratings are manual user evaluations, not automatically generated scores.",
    ]
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, md_path


def main():
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("OPENAI_API_KEY is missing.")
        print("Set it before running. See README.md for Windows PowerShell instructions.")
        return

    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    client = OpenAI(api_key=api_key)
    tests = []

    print("=" * 64)
    print("TASK 2 - CAPABILITIES AND LIMITATIONS LAB")
    print(f"Model: {model}")
    print("Each answer will be shown so you can rate it from 1 to 5.")
    print("=" * 64)

    for name, prompt in TASK_PROMPTS.items():
        tests.append(run_test(client, model, name, prompt))

    tests.append(run_test(client, model, "knowledge_cutoff_recent_event", RECENT_EVENT_PROMPT))
    tests.append(run_test(client, model, "hallucination_without_guardrail", HALLUCINATION_PROMPT))
    tests.append(run_test(client, model, "hallucination_with_say_i_dont_know", HALLUCINATION_GUARDED_PROMPT))
    tests.append(run_test(client, model, "context_length_middle_fact", CONTEXT_PROMPT))
    tests.append(run_test(client, model, "arithmetic_and_logic_reasoning", REASONING_PROMPT))

    print("\n" + "=" * 64)
    print("MANUAL RATINGS")
    for item in tests:
        print(f"\n--- {item['test']} ---")
        print(item["result"])
        item["rating"] = get_rating(item["test"])

    json_path, md_path = write_reports(tests, model)
    print("\nCompleted. Reports saved:")
    print(f"  {json_path}")
    print(f"  {md_path}")
    print("\nExpected checks:")
    print("  Context fact: ORCHID-4729")
    print("  Arithmetic: 20 notebooks per classroom")
    print("  Logic puzzle: Box 3")


if __name__ == "__main__":
    main()
