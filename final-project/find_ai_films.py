"""
How Movies Imagine AI: find AI films in a large plot dataset
DATA 78000 Final Project

Why this script exists:
    Building the dataset from Wikidata tags and Wikipedia categories
    gave too few works. This script starts from a ready-made dataset
    instead: the Movie Plot Embeddings Dataset (Abraham, 2025) on
    Hugging Face. It has about 92,000 feature films from 1930 to 2024,
    each with a Wikipedia plot summary, year, country, genre and
    director, already joined from Wikidata, Wikipedia and TMDb.

What it does:
    1. Downloads final_dataset.csv (about 200 MB) the first time
    2. Searches every plot summary for words about AI and robots
    3. Counts how many times each film's plot mentions them
    4. Saves the matching films, with the words that matched
    5. Prints counts at different strictness levels, so you can
       choose how strict to be and still have 1,000 or more films

How to run:
    pip install pandas requests
    python find_ai_films.py

Outputs (in the ./data folder next to this script):
    ai_films_all_matches.csv     every film with at least one match
    ai_films_core.csv            films at or above MIN_MENTIONS
    ai_films_spotcheck.csv       a random sample to check by hand

Dataset license is CC BY-NC 4.0 (fine for coursework). Cite it as:
    Abraham, N. (2025). Movie Plot Embeddings Dataset. Hugging Face.
    https://huggingface.co/datasets/NiklasAbraham/MoviePlotEmbeddingsDataset
"""

from pathlib import Path
import re
import sys

import pandas as pd
import requests


# ------------------------------------------------------------------
# Settings
# ------------------------------------------------------------------

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"          # all data files live in ./data
DATA_DIR.mkdir(exist_ok=True)
DATA_FILE = DATA_DIR / "final_dataset.csv"
DATA_URL = ("https://huggingface.co/datasets/NiklasAbraham/"
            "MoviePlotEmbeddingsDataset/resolve/main/final_dataset.csv")

ALL_FILE = DATA_DIR / "ai_films_all_matches.csv"
CORE_FILE = DATA_DIR / "ai_films_core.csv"
CHECK_FILE = DATA_DIR / "ai_films_spotcheck.csv"

# How many mentions a plot needs to count as an AI film.
# 1 catches films with a passing mention ("a robot vacuum").
# 2 or 3 keeps films where AI is part of the story.
# The script prints counts for 1 to 5 so you can pick.
MIN_MENTIONS = 1

# The words to look for. Each is a regular expression, matched as a
# whole word. Edit freely and note your choices in the reflection.
# Words like "computer" and "machine" alone are left out on purpose,
# because they match thousands of films that have nothing to do with AI.
AI_TERMS = {
    "artificial intelligence": r"artificial(ly)?[- ]intelligen(ce|t)",
    "AI":                      None,   # handled separately below
    "robot":                   r"robot(s|ic|ics)?",
    "android":                 r"androids?",
    "cyborg":                  r"cyborgs?",
    "replicant":               r"replicants?",
    # "humanoid" was removed after the first run: it mostly matched
    # humanoid aliens (The Man from Planet X, The Cosmic Man), not machines.
    "automaton":               r"automat(on|ons|a)",
    "mechanical man":          r"mechanical (man|men|woman|women|being|beings)",
    "supercomputer":           r"super[- ]?computers?",
    "sentient machine":        r"sentient (computer|machine|program|software|system|ai)s?",
    "self-aware":              r"self[- ]aware",
    "chatbot":                 r"chat[- ]?bots?",
    "virtual assistant":       r"(virtual|digital|ai) assistants?",
    "operating system":        r"operating systems?",
    "computer program":        r"(computer|rogue|intelligent) programs?",
    "neural network":          r"neural (network|net)s?",
    "machine learning":        r"machine learning",
    "synthetic being":         r"synthetic (human|humans|being|beings|life|person)",
    "uploaded mind":           r"upload(s|ed|ing)? (his|her|their|its)? ?(mind|consciousness|brain)",
    "digital consciousness":   r"(digital|artificial) (consciousness|mind|life|being)s?",
}

# Combine into one pattern per term, case-insensitive, whole words
PATTERNS = {name: re.compile(rf"(?i)\b{rx}\b")
            for name, rx in AI_TERMS.items() if rx is not None}

# "AI" is matched in capitals only (AI, AIs, A.I.), so the name "Ai"
# and words like "aid" or "said" never count.
PATTERNS["AI"] = re.compile(r"\bA\.I\.(?!\w)|\bAIs?\b")


# ------------------------------------------------------------------
# Step 1: get the data
# ------------------------------------------------------------------

def download_if_needed():
    """Download the dataset once and keep it next to this script."""
    if DATA_FILE.exists():
        print(f"Using {DATA_FILE.name} already on disk")
        return
    print("Downloading the dataset (about 200 MB, this takes a few minutes)...")
    with requests.get(DATA_URL, stream=True, timeout=60) as r:
        if r.status_code != 200:
            sys.exit(f"Download failed with status {r.status_code}. "
                     f"Download it by hand from {DATA_URL} "
                     f"and save it as {DATA_FILE}")
        tmp = DATA_FILE.with_suffix(".part")
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
        tmp.rename(DATA_FILE)
    print("Download finished")


# ------------------------------------------------------------------
# Step 2: search each plot
# ------------------------------------------------------------------

def find_terms(plot):
    """
    Return (matched term names, total mentions) for one plot.
    Each mention of each term is counted, so a film that says "robot"
    six times scores 6.
    """
    if not isinstance(plot, str):
        return "", 0
    found, total = [], 0
    for name, pattern in PATTERNS.items():
        n = len(pattern.findall(plot))
        if n:
            found.append(name)
            total += n
    return " | ".join(found), total


# ------------------------------------------------------------------
# Step 3: report, so the strictness choice is out in the open
# ------------------------------------------------------------------

def report(matches, total_films):
    print(f"\nFilms searched: {total_films:,}")
    print("\nFilms found at each strictness level (minimum mentions):")
    for k in range(1, 6):
        marker = "  <- MIN_MENTIONS" if k == MIN_MENTIONS else ""
        print(f"  {k} or more: {(matches['ai_mentions'] >= k).sum():,}{marker}")

    core = matches[matches["ai_mentions"] >= MIN_MENTIONS]
    print(f"\nCore set ({MIN_MENTIONS}+ mentions): {len(core):,} films")

    print("\nHow often each term matched in the core set:")
    terms = core["matched_terms"].str.split(r" \| ").explode()
    print(terms.value_counts().to_string())

    print("\nCore set by decade:")
    print(core["decade"].value_counts().sort_index().to_string())

    if "country" in core:
        print("\nTop 10 countries in the core set:")
        countries = core["country"].dropna().astype(str).str.split(r"\s*[|,]\s*").explode()
        print(countries.value_counts().head(10).to_string())

    print("\nFilms right at the cutoff (check a few by hand):")
    edge = core[core["ai_mentions"] == MIN_MENTIONS]
    print(edge[["title", "year", "matched_terms"]].head(15).to_string(index=False))


# ------------------------------------------------------------------
# Run everything
# ------------------------------------------------------------------

def main():
    download_if_needed()

    print("Reading the dataset...")
    df = pd.read_csv(DATA_FILE, low_memory=False)
    if "plot" not in df.columns:
        sys.exit(f"No 'plot' column found. Columns are: {list(df.columns)}")

    print("Searching plots for AI terms...")
    results = df["plot"].apply(find_terms)
    df["matched_terms"] = [r[0] for r in results]
    df["ai_mentions"] = [r[1] for r in results]

    df["year"] = pd.to_numeric(df.get("year"), errors="coerce").astype("Int64")
    df["decade"] = (df["year"] // 10 * 10).astype("Int64")

    # Keep the columns useful for the topic model and k-modes clustering
    keep = ["movie_id", "title", "year", "decade", "country", "genre",
            "genre_cluster_names", "directors", "wikipedia_link",
            "matched_terms", "ai_mentions", "plot"]
    keep = [c for c in keep if c in df.columns]

    matches = df[df["ai_mentions"] >= 1][keep].sort_values(
        ["ai_mentions", "year"], ascending=[False, True])
    core = matches[matches["ai_mentions"] >= MIN_MENTIONS]

    matches.to_csv(ALL_FILE, index=False, encoding="utf-8")
    core.to_csv(CORE_FILE, index=False, encoding="utf-8")

    # A random sample of 50 for checking by hand. Read each plot and
    # mark whether AI is really part of the story. The share that pass
    # is a precision estimate worth reporting.
    sample = core.sample(n=min(50, len(core)), random_state=42).copy()
    sample["is_really_about_ai"] = ""
    sample.to_csv(CHECK_FILE, index=False, encoding="utf-8")

    report(matches, len(df))
    print(f"\nSaved {len(matches):,} films to {ALL_FILE.name}")
    print(f"Saved {len(core):,} films to {CORE_FILE.name}")
    print(f"Saved {len(sample)} films to {CHECK_FILE.name} for checking by hand")


if __name__ == "__main__":
    main()