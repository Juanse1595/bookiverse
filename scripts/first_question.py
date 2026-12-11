# /// script
# requires-python = ">=3.12"
# dependencies = ["anthropic>=2.17", "python-dotenv>=1.2"]
# ///

"""first_question: first test that uses Claude's Haiku model to
generate a simple question from data/ input file

Run it with:  uv run scripts/first_question.py
"""

import csv
import json
import os
import sys
import time
from datetime import date, datetime
from pathlib import Path

import anthropic
from dotenv import load_dotenv

MODEL = "claude-haiku-5-5"

# Every path starts at the repo root, so the script works from any folder.
ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = ROOT / ".env"
PASSAGE_FILE = ROOT / "data" / "sample-text-1.txt"
LOG_FILE = ROOT / "logs" / "costs.csv"
# Git-ignored: the questions are made from the passage, so they stay private.
OUTPUT_FILE = ROOT / "logs" / "questions.jsonl"

# USD per million tokens, checked on 2026-12-05 (see RESOURCES.md).
# Haiku 5.5 has a second, higher price card for prompts over 100,000 tokens.
PRICES = {
    "claude-haiku-5-5": {
        "input": 0.10,
        "output": 0.50,
        "long_above": 100_000,
        "long_input": 0.50,
        "long_output": 2.50,
    },
    "claude-sonnet-5-5": {"input": 2.00, "output": 10.00},
}

# HOW to do the task. The user message holds only the passage.
SYSTEM_PROMPT = """\
You write quiz questions that check whether a reader understood a passage.

Write exactly one multiple-choice question about the passage in the user message.
- The question and its correct answer must come from the passage alone. Do not
  use outside knowledge.
- Give four options, A to D. Exactly one is correct.
- After the options, add one line: "Answer: <letter>".
- Output only the question, the options and the answer line.
"""


def load_api_key(env_file: str | Path = ENV_FILE) -> str:
    """Return the ANTHROPIC_API_KEY value.

    First load `env_file` into the environment with python-dotenv (a missing
    file is fine). Then read the variable. If it is missing or empty, raise
    RuntimeError with a message that tells the reader to put the key in .env.
    Never put the key itself in a message or a print.
    """
    load_dotenv(env_file)
    key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if not key:
        raise RuntimeError("ANTHROPIC_API_KEY is missing, set key on .env")
    return key


def load_file(path: str | Path) -> str:
    """Returns the file content in path as a single string"""
    return Path(path).read_text(encoding="utf-8")


def cost_usd(usage: dict, model: str = MODEL) -> float:
    """Return the cost in USD of one call, from its usage dict.

    usage has "input_tokens" and "output_tokens". Prices in PRICES are per
    million tokens. If the model has a "long_above" threshold and
    input_tokens is above it, the whole call uses long_input and long_output.
    """
    if model not in PRICES:
        raise ValueError("Model not registered")
    cost_input, cost_output = 0, 0
    if model == "claude-haiku-5-5" and usage["input_tokens"] > PRICES["claude-haiku-5-5"]["long_above"]:
            cost_input = (usage["input_tokens"] * PRICES[model]["long_input"]) / 1000000
            cost_output = (usage["output_tokens"] * PRICES[model]["long_output"]) / 1000000
    else:
        cost_input = (usage["input_tokens"] * PRICES[model]["input"]) / 1000000
        cost_output = (usage["output_tokens"] * PRICES[model]["output"]) / 1000000
    return cost_input + cost_output


def build_request(passage: str, max_tokens: int = 600) -> dict:
    """Return the keyword arguments for `client.messages.create(**request)`.

    The instructions go in `system`; the one user message is the passage.
    output_config={"effort": "low"} keeps hidden thinking short, because
    thinking tokens are billed as output tokens and count towards max_tokens.
    """
    return {
        "model": MODEL,
        "max_tokens": max_tokens,
        "system": SYSTEM_PROMPT,
        "messages": [{"role": "user", "content": f"<passage>\n{passage}\n</passage>"}],
        "output_config": {"effort": "low"},
    }


def extract_text(content: list[dict]) -> str:
    """Join the text blocks of a response, skipping thinking blocks."""
    return "\n".join(block["text"] for block in content if block["type"] == "text")


def log_cost(usage: dict, cost: float) -> None:
    """Append one row to logs/costs.csv, writing the header on first use."""
    LOG_FILE.parent.mkdir(exist_ok=True)
    is_new = not LOG_FILE.exists()
    # "a" appends; newline="" stops Windows from adding blank lines.
    with LOG_FILE.open("a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        if is_new:
            writer.writerow(["date", "model", "input_tokens", "output_tokens", "cost_usd"])
        writer.writerow(
            [date.today().isoformat(), MODEL, usage["input_tokens"], usage["output_tokens"], f"{cost:.6f}"]
        )


def log_output(text: str, stop_reason: str) -> None:
    """Append the model's answer to logs/questions.jsonl, one JSON object per line."""
    OUTPUT_FILE.parent.mkdir(exist_ok=True)
    record = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "model": MODEL,
        "source": PASSAGE_FILE.name,
        "stop_reason": stop_reason,
        "output": text,
    }
    with OUTPUT_FILE.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")


def main():
    # Fetch book fragment content
    passage = load_file(PASSAGE_FILE)
    # Build the request
    print("Creating client for Anthropic's API...")
    start = time.perf_counter()
    client = anthropic.Anthropic(api_key=load_api_key())
    print(f"Done creating client ({time.perf_counter() - start:.2f} s)")
    request = build_request(passage)
    # Send and process the request
    try:
        print("Calling Anthropic's API...")
        start = time.perf_counter()
        response = client.messages.create(**request)
    except anthropic.AuthenticationError:
        sys.exit("The API rejected the key. Check ANTHROPIC_API_KEY in .env.")
    except anthropic.RateLimitError:
        sys.exit("Rate limited. Wait a minute and try again.")
    except anthropic.APIStatusError as error:
        sys.exit(f"API error {error.status_code}: {error.message}")
    except anthropic.APIConnectionError:
        sys.exit("Could not reach the API. Check your connection.")
    # Calculate the cost and log it first: the call is already paid for
    print(f"Done! ({time.perf_counter() - start:.2f} s) Processing model's output...")
    start = time.perf_counter()
    data = response.model_dump()
    usage = data["usage"]
    cost = cost_usd(usage)
    log_cost(usage, cost)
    # Keep the question, then show it
    text = extract_text(data["content"])
    log_output(text, data["stop_reason"])
    print(f"Output processed ({time.perf_counter() - start:.2f} s)\n")
    print(text)
    print(
        f"\ninput {usage['input_tokens']} tokens, output {usage['output_tokens']} tokens, "
        f"stop_reason {data['stop_reason']}, cost ${cost:.6f}"
    )
    if data["stop_reason"] == "max_tokens":
        print("The answer was cut off. Raise max_tokens in build_request.")


if __name__ == "__main__":
    main()
