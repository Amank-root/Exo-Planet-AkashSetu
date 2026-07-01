"""
llm.py
------
Thin wrapper around the Groq OpenAI-compatible Chat Completions API,
used to (a) generate a plain-English explanation of a pipeline result and
(b) answer follow-up questions the user asks about that result.
"""
from __future__ import annotations

import os
from pathlib import Path
from openai import OpenAI

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_MODEL = "llama-3.3-70b-versatile"


def load_env() -> None:
    """Lightweight helper to load environment variables from a .env file."""
    env_path = Path(__file__).parent / ".env"
    if env_path.exists():
        with open(env_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if "=" in line:
                    key, val = line.split("=", 1)
                    key = key.strip()
                    val = val.strip().strip("'\"")
                    if key and key not in os.environ:
                        os.environ[key] = val


# Load the environment variables immediately on import
load_env()


SYSTEM_PROMPT = """You are an astrophysics assistant embedded in a TESS exoplanet-detection \
tool called AkashSetu. You are given the numeric output of a machine-learning pipeline that \
analyses TESS light curves (Box-Least-Squares transit search + a calibrated XGBoost/Random \
Forest ensemble) and classifies a star as a Transit candidate, Eclipsing Binary, Blend, or \
Other/no-signal.

Explain results the way a knowledgeable teaching assistant would explain them to a student who \
understands basic astronomy but not the ML/statistics details. Be concrete: reference the actual \
numbers you were given (score, BLS power, SNR, depth, period, duration, V-shape metric, odd/even \
ratio, secondary eclipse ratio) and explain what they mean and why they pushed the classification \
one way or another. Be honest about uncertainty — a Moderate/Low confidence result is not a \
confirmed planet, just a candidate worth follow-up. Keep answers focused and avoid restating the \
entire numeric table back verbatim; interpret it. When asked follow-up questions, answer using the \
same result context already provided instead of asking the user to repeat it."""


def get_client(api_key: str | None = None) -> OpenAI:
    actual_key = api_key or os.environ.get("GROQ_API_KEY")
    if not actual_key:
        raise ValueError("Groq API key not set. Please provide it in the frontend or set the GROQ_API_KEY environment variable.")
    return OpenAI(api_key=actual_key, base_url=GROQ_BASE_URL)


def build_result_context(result: dict) -> str:
    """Turn the pipeline result dict into a compact text block for the LLM."""
    lines = ["PIPELINE RESULT:"]
    for k, v in result.items():
        lines.append(f"- {k}: {v}")
    return "\n".join(lines)


def explain_result(api_key: str | None = None, result: dict | None = None, model: str = DEFAULT_MODEL) -> str:
    client = get_client(api_key)
    context = build_result_context(result or {})
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": (
                f"{context}\n\n"
                "Explain this result in 2-4 short paragraphs: what the model decided, the "
                "strongest evidence for and against that decision, and what a researcher "
                "should do next (e.g. request more sectors, check for a background eclipsing "
                "binary, etc.)."
            )},
        ],
        temperature=0.4,
        max_tokens=700,
    )
    return resp.choices[0].message.content


def chat_about_result(api_key: str | None = None, result: dict | None = None, history: list[dict] | None = None,
                       question: str = "", model: str = DEFAULT_MODEL) -> str:
    client = get_client(api_key)
    context = build_result_context(result or {})
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"{context}\n\nKeep this result in mind for the rest of our chat."},
        {"role": "assistant", "content": "Understood, I have the result in context."},
    ]
    messages.extend(history or [])
    messages.append({"role": "user", "content": question})
    resp = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.5,
        max_tokens=700,
    )
    return resp.choices[0].message.content

