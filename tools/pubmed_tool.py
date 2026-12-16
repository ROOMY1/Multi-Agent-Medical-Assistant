"""
TOOL 2 - PubMed search with NCBI E-utilities (free, API key optional).
Docs: https://www.ncbi.nlm.nih.gov/books/NBK25501/

Two calls:
  esearch  -> list of PubMed IDs (PMIDs) for a query
  esummary -> title, journal, year for each PMID
Results are CACHED on disk (data/cache) so repeating a test case
does not hit the API again (the brief asks to cache calls).
"""
import hashlib
import json
from pathlib import Path

import requests

import config

BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def _cache_path(query: str, max_results: int) -> Path:
    key = hashlib.md5(f"{query}|{max_results}".encode()).hexdigest()
    return CACHE_DIR / f"pubmed_{key}.json"


def search_pubmed(query: str, max_results: int = 3, timeout: int = 15) -> list[dict]:
    """Returns a list of {pmid, title, journal, year, url}. Empty list if nothing found."""
    path = _cache_path(query, max_results)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))

    params = {"db": "pubmed", "term": query, "retmode": "json", "retmax": max_results, "sort": "relevance"}
    if config.NCBI_API_KEY:
        params["api_key"] = config.NCBI_API_KEY

    ids = requests.get(BASE + "esearch.fcgi", params=params, timeout=timeout).json()
    pmids = ids.get("esearchresult", {}).get("idlist", [])
    if not pmids:
        path.write_text("[]", encoding="utf-8")
        return []

    summary_params = {"db": "pubmed", "id": ",".join(pmids), "retmode": "json"}
    if config.NCBI_API_KEY:
        summary_params["api_key"] = config.NCBI_API_KEY
    summary = requests.get(BASE + "esummary.fcgi", params=summary_params, timeout=timeout).json()

    articles = []
    for pmid in pmids:
        item = summary.get("result", {}).get(pmid, {})
        articles.append({
            "pmid": pmid,
            "title": item.get("title", ""),
            "journal": item.get("fulljournalname", item.get("source", "")),
            "year": (item.get("pubdate", "") or "")[:4],
            "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
        })
    path.write_text(json.dumps(articles, ensure_ascii=False, indent=2), encoding="utf-8")
    return articles
