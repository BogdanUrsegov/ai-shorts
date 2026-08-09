from openai import OpenAI

from ..config import OPENROUTER_API_KEY, OPENROUTER_MODEL


def call_openrouter_llm(prompt: str) -> str:
    """Call Qwen3 Next through OpenRouter."""

    if not OPENROUTER_API_KEY:
        raise RuntimeError(
            "OPENROUTER_API_KEY is not set. "
            "Add it to your .env file."
        )

    client = OpenAI(
        api_key=OPENROUTER_API_KEY,
        base_url="https://openrouter.ai/api/v1",
    )

    response = client.chat.completions.create(
        model=OPENROUTER_MODEL,
        messages=[
            {
                "role": "user",
                "content": prompt,
            }
        ],
        temperature=0.2,
    )

    return response.choices[0].message.content or ""


def call_local_llm(prompt: str) -> str:
    """Entry point used by the local pipeline."""

    return call_openrouter_llm(prompt)