"""
Quick check that every API key / model name works (run before the real pipeline).
    python scripts/check_providers.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402

if not config.TEXT_PROVIDERS:
    print("No provider configured - add GROQ_API_KEY / GEMINI_API_KEY")

for name, client, model in config.TEXT_PROVIDERS:
    start = time.time()
    try:
        r = client.chat.completions.create(model=model, messages=[{"role": "user", "content": "Reply with the word OK"}])
        print(f"OK    {name:10s} {model:28s} {time.time() - start:5.1f}s -> {r.choices[0].message.content!r}")
    except Exception as e:  # noqa: BLE001
        print(f"FAIL  {name:10s} {model:28s} {type(e).__name__}: {str(e)[:200]}")
        if name == "gemini":
            try:
                names = [m.id for m in client.models.list()]
                print("      available Gemini models:", [n for n in names if "flash" in n][:15])
            except Exception:  # noqa: BLE001
                pass

try:
    from tools.pubmed_tool import search_pubmed
    hits = search_pubmed("community acquired pneumonia chest radiograph", max_results=2)
    print(f"OK    pubmed     {len(hits)} articles, e.g. PMID {hits[0]['pmid'] if hits else '-'}")
except Exception as e:  # noqa: BLE001
    print(f"FAIL  pubmed     {type(e).__name__}: {str(e)[:200]}")
