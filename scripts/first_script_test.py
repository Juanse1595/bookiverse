# /// script
# requires-python = ">=3.12"
# dependencies = ["anthropic>=2.17", "python-dotenv>=1.2"]
# ///
import anthropic
from first_question import MODEL, load_api_key, extract_text

QUESTION = """Paste the question and its four options here."""

client = anthropic.Anthropic(api_key=load_api_key())
for _ in range(5):
    response = client.messages.create(
        model=MODEL,
        max_tokens=600,
        system="Answer the multiple-choice question. Reply with one letter.",
        messages=[{"role": "user", "content": QUESTION}],
        output_config={"effort": "low"},
    )
    print(extract_text(response.model_dump()["content"]))