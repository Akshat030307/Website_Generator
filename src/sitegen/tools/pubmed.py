"""PubMed (NCBI E-utilities, free, no key): find published studies for an ingredient."""

from __future__ import annotations

import httpx2

from . import ToolError

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"


def search(term: str, *, max_results: int = 4) -> list[dict]:
    """Return [{title, journal, year, url}] for the most relevant studies."""
    try:
        ids = httpx2.get(
            f"{EUTILS}/esearch.fcgi",
            params={"db": "pubmed", "term": term, "retmode": "json", "retmax": max_results, "sort": "relevance"},
            timeout=30,
        ).json()["esearchresult"]["idlist"]
        if not ids:
            return []
        summary = httpx2.get(
            f"{EUTILS}/esummary.fcgi", params={"db": "pubmed", "id": ",".join(ids), "retmode": "json"}, timeout=30
        ).json()["result"]
    except (httpx2.HTTPError, KeyError, ValueError) as e:
        raise ToolError(f"PubMed search failed for '{term}': {e}") from e
    return [
        {
            "title": summary[i].get("title"),
            "journal": summary[i].get("source"),
            "year": (summary[i].get("pubdate") or "")[:4],
            "url": f"https://pubmed.ncbi.nlm.nih.gov/{i}/",
        }
        for i in ids
        if i in summary
    ]
