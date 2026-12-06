from app.config import get_settings
from app.llm.prompt_builder import build_prompt


def call_llm_fallback(raw_query: str, schema_links: dict, intent: str, entities: dict, client=None) -> dict:
    settings = get_settings()
    if client is None:
        from openai import OpenAI
        client = OpenAI(api_key=settings.openai_api_key)

    prompt = build_prompt(raw_query, schema_links, intent, entities)
    try:
        response = client.chat.completions.create(
            model=settings.openai_model,
            max_tokens=300,
            messages=[{"role": "user", "content": prompt}],
        )
    except Exception as e:
        return {"sql": None, "tokens": None, "error": f"LLM fallback unavailable: {e}"}

    text = response.choices[0].message.content.strip().strip("`")
    if text.lower().startswith("sql"):
        text = text[3:].strip()

    usage = getattr(response, "usage", None)
    tokens = {
        "prompt_tokens": getattr(usage, "prompt_tokens", None) if usage else None,
        "completion_tokens": getattr(usage, "completion_tokens", None) if usage else None,
        "total_tokens": getattr(usage, "total_tokens", None) if usage else None,
    }
    return {"sql": text, "tokens": tokens, "error": None}
