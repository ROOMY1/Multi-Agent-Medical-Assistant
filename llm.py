"""
llm.py - ONE function that every agent uses to talk to an LLM.

What it adds on top of lab02's `message_gemini()`:
  1. Retry      : if a call fails (rate limit, timeout) we try again.
  2. Fallback   : if a provider keeps failing we move to the next one.
  3. JSON       : agents ask for JSON so Python can read the answer.
  4. Metrics    : we count latency, tokens and tool-call success
                  (the brief asks us to record them).
"""
import json
import re
import time

import config


# ---------------------------------------------------------------- metrics
class Metrics:
    """Simple counters. `reset()` is called at the start of every run."""

    def reset(self):
        self.llm_calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.tool_calls = 0
        self.tool_success = 0
        self.providers_used = []

    def __init__(self):
        self.reset()

    def tool(self, ok: bool):
        self.tool_calls += 1
        self.tool_success += int(ok)

    def as_dict(self):
        rate = self.tool_success / self.tool_calls if self.tool_calls else 1.0
        return {
            "llm_calls": self.llm_calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.prompt_tokens + self.completion_tokens,
            "tool_calls": self.tool_calls,
            "tool_success_rate": round(rate, 3),
            "providers_used": sorted(set(self.providers_used)),
        }


METRICS = Metrics()


# ---------------------------------------------------------------- helpers
def parse_json(text: str) -> dict:
    """LLMs sometimes wrap JSON in ```json ...``` - this cleans it up."""
    if not text:
        return {}
    text = text.strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.MULTILINE).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)  # first {...} block
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass
    return {"raw_text": text}


def _build_messages(system, user, image_b64=None, mime="image/png"):
    if image_b64 is None:
        user_content = user
    else:
        # OpenAI-compatible multimodal format (works with Gemini's endpoint)
        user_content = [
            {"type": "text", "text": user},
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{image_b64}"}},
        ]
    return [{"role": "system", "content": system}, {"role": "user", "content": user_content}]


def _wait_seconds(error_text: str, status, attempt: int) -> float:
    """How long to wait before retrying. Rate-limit errors often say 'try again in 7.5s'."""
    match = re.search(r"try again in (?:(\d+)m)?([\d.]+)(ms|s)", error_text)
    if match:
        minutes = int(match.group(1) or 0)
        value = float(match.group(2)) / (1000 if match.group(3) == "ms" else 1)
        return min(minutes * 60 + value + 0.5, 30)
    return (6 if status in (429, 503) else 1.5) * (attempt + 1)


# ---------------------------------------------------------------- main API
def call_llm(task, system, user, json_mode=True, image_b64=None, mime="image/png",
             retries=2, temperature=0.2):
    """
    task      : short name of the agent ("clinical", "verifier", ...) - used by mock mode
    system    : the system prompt (the agent's role)
    user      : the user prompt (the data)
    json_mode : ask the model to answer in JSON and parse it
    image_b64 : base64 image -> uses VISION providers instead of text providers
    Returns a dict (json_mode) or a string.
    """
    if config.MOCK_LLM:
        from mock_llm import mock_answer
        METRICS.llm_calls += 1
        METRICS.providers_used.append("mock")
        answer = mock_answer(task, user)
        return answer if json_mode else json.dumps(answer)

    providers = config.VISION_PROVIDERS if image_b64 else config.TEXT_PROVIDERS
    if not providers:
        raise RuntimeError("No LLM provider configured. Add an API key to .env (see .env.example).")

    messages = _build_messages(system, user, image_b64, mime)
    last_error = None

    for name, client, model in providers:              # FALLBACK loop
        use_json_format = json_mode
        for attempt in range(retries + 1):             # RETRY loop
            try:
                kwargs = dict(model=model, messages=messages, temperature=temperature)
                if use_json_format:
                    kwargs["response_format"] = {"type": "json_object"}
                response = client.chat.completions.create(**kwargs)

                METRICS.llm_calls += 1
                METRICS.providers_used.append(name)
                if response.usage:
                    METRICS.prompt_tokens += response.usage.prompt_tokens or 0
                    METRICS.completion_tokens += response.usage.completion_tokens or 0

                text = response.choices[0].message.content or ""
                return parse_json(text) if json_mode else text

            except Exception as error:  # noqa: BLE001 - we really want to catch everything here
                last_error = error
                status = getattr(error, "status_code", None)
                print(f"[llm] {task}: {name} attempt {attempt + 1} failed "
                      f"({status or type(error).__name__}): {str(error)[:160]}")
                # Some free models don't support response_format (or fail to follow it) -> retry without it
                if "response_format" in str(error) or "failed to generate json" in str(error).lower():
                    use_json_format = False
                    continue
                text = str(error).lower()
                if status in (400, 401, 403, 404) or "timed out" in text or "per day" in text:
                    break                              # wrong key / model / too slow / daily quota: next provider
                time.sleep(_wait_seconds(text, status, attempt))

    raise RuntimeError(f"All LLM providers failed. Last error: {last_error}")
