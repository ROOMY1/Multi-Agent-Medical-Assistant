"""
config.py - All settings and LLM clients in one place.

Same idea as lab02: we use the OpenAI Python SDK, but we point it at
different FREE providers by changing `base_url`.
Every provider below speaks the "OpenAI-compatible" API.
"""
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()  # Load environment variables from .env file

# ---------------------------------------------------------------- API keys
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
NCBI_API_KEY = os.getenv("NCBI_API_KEY")  # optional, PubMed works without it

# ---------------------------------------------------------------- endpoints
groq_url = "https://api.groq.com/openai/v1"
gemini_url = "https://generativelanguage.googleapis.com/v1beta/openai/"
openrouter_url = "https://openrouter.ai/api/v1"
ollama_url = os.getenv("OLLAMA_URL", "http://localhost:11434/v1")

# ---------------------------------------------------------------- models
# Change these in .env if a model name changes (free models change often).
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
# Extra free Groq models: each one has its OWN rate limit, so they are a cheap fallback
GROQ_FALLBACK_MODELS = [m.strip() for m in os.getenv("GROQ_FALLBACK_MODELS", "openai/gpt-oss-20b").split(",") if m.strip()]
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "openrouter/free")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "")  # e.g. "qwen3:8b" ; empty = not used

# MOCK_LLM=1 runs the whole app with fake answers (no internet, no keys).
# Useful for testing the graph / UI. Never use it for real results.
MOCK_LLM = os.getenv("MOCK_LLM", "0") == "1"

# Each LLM call gives up after this many seconds (our own retry/fallback in llm.py takes over).
LLM_TIMEOUT = float(os.getenv("LLM_TIMEOUT", "60"))


def make_client(api_key, base_url):
    """max_retries=0: the SDK must not retry silently, llm.py does it (and logs it)."""
    return OpenAI(api_key=api_key, base_url=base_url, timeout=LLM_TIMEOUT, max_retries=0)


def build_text_providers():
    """
    Ordered list of (name, client, model) used for TEXT reasoning.
    The first one that works is used; if it fails we fall back to the next.
    Order = Groq GPT-OSS -> Gemini Flash -> OpenRouter free -> local Ollama.
    """
    providers = []
    if GROQ_API_KEY:
        providers.append(("groq", make_client(GROQ_API_KEY, groq_url), GROQ_MODEL))
    if GEMINI_API_KEY:
        providers.append(("gemini", make_client(GEMINI_API_KEY, gemini_url), GEMINI_MODEL))
    if GROQ_API_KEY:
        for model in GROQ_FALLBACK_MODELS:
            providers.append((f"groq:{model.split('/')[-1]}", make_client(GROQ_API_KEY, groq_url), model))
    if OPENROUTER_API_KEY:
        providers.append(("openrouter", make_client(OPENROUTER_API_KEY, openrouter_url), OPENROUTER_MODEL))
    if OLLAMA_MODEL:
        providers.append(("ollama", make_client("ollama", ollama_url), OLLAMA_MODEL))
    return providers


def build_vision_providers():
    """Providers that can SEE images. Gemini Flash is multimodal."""
    providers = []
    if GEMINI_API_KEY:
        providers.append(("gemini", make_client(GEMINI_API_KEY, gemini_url), GEMINI_MODEL))
    return providers


TEXT_PROVIDERS = build_text_providers()
VISION_PROVIDERS = build_vision_providers()

# Safety text shown on every report.
DISCLAIMER = (
    "EDUCATIONAL PROTOTYPE - NOT A MEDICAL DIAGNOSIS. "
    "Built on public / synthetic data for a university project. "
    "Always consult a qualified clinician."
)
