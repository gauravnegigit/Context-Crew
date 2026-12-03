"""ChatGroq adapter for bounded, structured workflow calls."""

import os


GROQ_MODEL = "openai/gpt-oss-20b"


def groq_model(stage: str) -> str:
    return os.getenv(f"MWI_{stage}_MODEL") or os.getenv("MWI_GROQ_MODEL") or GROQ_MODEL


def groq_configured() -> bool:
    return bool(os.getenv("GROQ_API_KEY"))


def post_json(kind: str, endpoint: str, payload: dict) -> dict:
    """Return the common chat result shape from an actual ChatGroq call."""
    if endpoint != "/chat/completions":
        raise ValueError("The ChatGroq adapter accepts chat completion requests.")
    if not groq_configured():
        raise ValueError("Set GROQ_API_KEY to use ChatGroq.")
    from groq import APIConnectionError, APIStatusError
    from langchain_groq import ChatGroq

    selected = payload.get("model") or groq_model(kind)
    messages = [
        ("human" if message["role"] == "user" else message["role"], message["content"])
        for message in payload["messages"]
    ]
    try:
        llm = ChatGroq(model=selected, temperature=0, max_tokens=4096, timeout=30, max_retries=2)
        reply = llm.bind(response_format={"type": "json_object"}).invoke(messages)
    except APIStatusError as error:
        raise ValueError(f"Groq rejected the {kind.lower()} request (HTTP {error.status_code}).") from None
    except APIConnectionError:
        raise ValueError("Could not reach the Groq API.") from None
    if not isinstance(reply.content, str) or not reply.content.strip():
        raise ValueError("ChatGroq returned no JSON text.")
    return {"choices": [{"message": {"content": reply.content}}]}
