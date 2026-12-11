# /// script
# requires-python = ">=3.12"
# dependencies = ["anthropic>=2.17", "python-dotenv>=1.2"]
# ///

"""first_question: first test that uses Claude's Haiku model to
generate a simple question from data/ input file
"""

import os
import sys
from pathlib import Path

import anthropic
from dotenv import load_dotenv

MODEL = "claude-haiku-5-5"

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

SYSTEM_PROMPT = "You are a concise "

INITIAL_PROMPT = """
From the attached text, generate one multiple choice question. Make sure the question
is completely based on the input text. Do not invent the question or the answer using
external data. 
"""

def load_api_key(env_file: str | Path = ".env") -> str:
    """Return the ANTHROPIC_API_KEY value.

    First load `env_file` into the environment with python-dotenv (a missing
    file is fine). Then read the variable. If it is missing or empty, raise
    RuntimeError with a message that tells the reader to put the key in .env.
    Never put the key itself in a message or a print.
    """
    load_dotenv(env_file)
    key = os.environ.get(key="ANTHROPIC_API_KEY", default="")
    if not key:
        raise RuntimeError("ANTHROPIC_API_KEY is missing, set key on .env")
    return key.strip()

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

def build_request(max_tokens: int = 300) -> dict:
    """Return the keyword arguments for `client.messages.create(**request)`.

    Keys: model (MODEL), max_tokens, system (SYSTEM_PROMPT), messages (a list
    holding one user turn with `question` as its content), and
    output_config={"effort": "low"}, which keeps hidden thinking short
    (thinking tokens are billed as output tokens). Nothing else.
    """
    book_content = load_file(Path(__file__).resolve().parent.parent / "data" / "huyen-ch5-system-prompt.txt")
    prompt = INITIAL_PROMPT + book_content
    return {
        "model": MODEL,
        "max_tokens": max_tokens,
        "system": SYSTEM_PROMPT,
        "messages": [{"role": "user", "content": prompt}],
        "output_config": {"effort": "low"},
    }

def main():
    # Fetch book fragment content
    key=load_api_key()
    # Build the request
    client = anthropic.Anthropic(api_key=key)
    request = build_request()
    # Send and process the request
    try:
        response = client.messages.create(**request)
    except anthropic.AuthenticationError:
        sys.exit("The API rejected the key. Check ANTHROPIC_API_KEY in .env.")
    except anthropic.RateLimitError:
        sys.exit("Rate limited. Wait a minute and try again.")
    except anthropic.APIStatusError as error:
        sys.exit(f"API error {error.status_code}: {error.message}")
    except anthropic.APIConnectionError:
        sys.exit("Could not reach the API. Check your connection.")
    # Calculate the cost
    data = response.model_dump()
    cost = cost_usd(data["usage"])
    # Log the cost to csv file
    

if __name__ == "__main__":
    main()