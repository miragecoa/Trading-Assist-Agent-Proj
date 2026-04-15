"""
User Profile Memory — persistent storage for investor preferences and portfolio state.

Uses ChromaDB for semantic retrieval of past context, and a simple JSON file
as the structured profile store (no database dependency for portability).

Schema:
  {
    "user_id":         str,
    "risk_tolerance":  "conservative" | "moderate" | "aggressive",
    "horizon_years":   int,
    "holdings":        [{"ticker": str, "weight": float, "asset_class": str}],
    "goals":           [str],
    "constraints":     [str],
    "history":         [{"date": str, "scenario": str, "recommendation": str}]
  }
"""

import json
import os
from datetime import datetime

import chromadb
from chromadb.config import Settings

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

_BASE_DIR    = os.path.dirname(os.path.dirname(__file__))
_PROFILE_DIR = os.path.join(_BASE_DIR, "data", "profiles")
_CHROMA_DIR  = os.path.join(_BASE_DIR, "data", "chroma")

os.makedirs(_PROFILE_DIR, exist_ok=True)
os.makedirs(_CHROMA_DIR,  exist_ok=True)

# ---------------------------------------------------------------------------
# Default test-user profile (fixed portfolio from project scope)
# ---------------------------------------------------------------------------

DEFAULT_PROFILE = {
    "user_id":        "test_user",
    "risk_tolerance": "moderate",
    "horizon_years":  5,
    "holdings": [
        {"ticker": "AAPL", "weight": 0.20, "asset_class": "equity"},
        {"ticker": "MSFT", "weight": 0.20, "asset_class": "equity"},
        {"ticker": "NVDA", "weight": 0.20, "asset_class": "equity"},
        {"ticker": "SPY",  "weight": 0.25, "asset_class": "etf"},
        {"ticker": "BND",  "weight": 0.15, "asset_class": "bond"},
    ],
    "goals":       ["long-term growth", "moderate income"],
    "constraints": ["no leverage", "rebalance annually"],
    "history":     [],
}


# ---------------------------------------------------------------------------
# Profile CRUD
# ---------------------------------------------------------------------------

def _profile_path(user_id: str) -> str:
    return os.path.join(_PROFILE_DIR, f"{user_id}.json")


def load_profile(user_id: str = "test_user") -> dict:
    """Load user profile from disk; create default if not found."""
    path = _profile_path(user_id)
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    # First run: persist default
    save_profile(DEFAULT_PROFILE)
    return DEFAULT_PROFILE.copy()


def save_profile(profile: dict) -> None:
    """Persist user profile to disk."""
    path = _profile_path(profile["user_id"])
    with open(path, "w") as f:
        json.dump(profile, f, indent=2)


def update_holdings(user_id: str, new_holdings: list[dict]) -> dict:
    """
    Replace the holdings list in a user profile.

    Args:
        user_id:      e.g. "test_user"
        new_holdings: [{"ticker": "AAPL", "weight": 0.25, "asset_class": "equity"}, ...]

    Returns:
        Updated profile dict
    """
    profile = load_profile(user_id)
    profile["holdings"] = new_holdings
    save_profile(profile)
    return profile


def add_history_entry(user_id: str, scenario: str, recommendation: str) -> None:
    """Append a rebalancing event to the user's history and save to ChromaDB."""
    profile = load_profile(user_id)
    entry = {
        "date":           datetime.now().strftime("%Y-%m-%d"),
        "scenario":       scenario,
        "recommendation": recommendation,
    }
    profile["history"].append(entry)
    save_profile(profile)
    _store_in_chroma(user_id, entry)


# ---------------------------------------------------------------------------
# ChromaDB semantic memory
# ---------------------------------------------------------------------------

def _get_chroma_collection(user_id: str):
    client = chromadb.PersistentClient(path=_CHROMA_DIR)
    return client.get_or_create_collection(name=f"history_{user_id}")


def _store_in_chroma(user_id: str, entry: dict) -> None:
    """Store a history entry as a ChromaDB document for semantic retrieval."""
    collection = _get_chroma_collection(user_id)
    doc_id = f"{user_id}_{entry['date']}_{len(entry['scenario'])}"
    collection.upsert(
        ids=[doc_id],
        documents=[f"Scenario: {entry['scenario']}\nRecommendation: {entry['recommendation']}"],
        metadatas=[{"date": entry["date"], "scenario": entry["scenario"]}],
    )


def retrieve_similar_history(user_id: str, query: str, n_results: int = 3) -> list[dict]:
    """
    Retrieve past rebalancing events semantically similar to the current query.

    Args:
        user_id:   User identifier
        query:     Current scenario description
        n_results: Max number of results to return

    Returns:
        List of {"document": str, "metadata": dict} dicts
    """
    collection = _get_chroma_collection(user_id)
    if collection.count() == 0:
        return []
    results = collection.query(query_texts=[query], n_results=min(n_results, collection.count()))
    return [
        {"document": doc, "metadata": meta}
        for doc, meta in zip(results["documents"][0], results["metadatas"][0])
    ]


# ---------------------------------------------------------------------------
# Profile → context string (injected into agent prompt)
# ---------------------------------------------------------------------------

def profile_to_context(user_id: str = "test_user") -> str:
    """
    Format the user profile as a concise context string for the agent system prompt.

    Returns:
        Multi-line string summarising the investor's profile
    """
    p = load_profile(user_id)
    holdings_str = ", ".join(
        f"{h['ticker']} {int(h['weight']*100)}%" for h in p["holdings"]
    )
    return (
        f"Investor profile:\n"
        f"  Risk tolerance : {p['risk_tolerance']}\n"
        f"  Time horizon   : {p['horizon_years']} years\n"
        f"  Current holdings: {holdings_str}\n"
        f"  Goals          : {', '.join(p['goals'])}\n"
        f"  Constraints    : {', '.join(p['constraints'])}\n"
    )
