"""
How Movies Imagine AI: add books and novels
DATA 78000 Final Project

What this script does:
    1. Downloads the CMU Book Summary Dataset (about 17 MB) the first time.
       It has Wikipedia plot summaries for 16,559 books, with author,
       publication date and genre (Bamman and Smith, 2013).
    2. Searches every summary with the SAME AI terms as find_ai_films.py,
       so films and books are filtered the same way
    3. Saves the matching books
    4. Joins them with the films into one combined file for the topic model

How to run (after find_ai_films.py has run once):
    python find_ai_books.py

This script must sit in the same folder as find_ai_films.py, because it
borrows its search terms and settings from there. Change the terms in
find_ai_films.py, rerun that script, then rerun this one.

Outputs (in the ./data folder):
    ai_books.csv              books with at least MIN_MENTIONS matches
    ai_stories_combined.csv   films and books together, with a "media" column

Limits worth noting in your reflection:
    The book data was collected in 2012, so it has almost nothing after
    that year. It also has no country column.

Cite as:
    Bamman, D., & Smith, N. A. (2013). New alignment methods for
    discriminative book summarization. arXiv:1305.1319.
    Data: https://www.cs.cmu.edu/~dbamman/booksummaries.html
"""

from pathlib import Path
import json
import sys
import tarfile

import pandas as pd
import requests

# Reuse the exact same search terms and strictness as the film script
from find_ai_films import find_terms, MIN_MENTIONS, CORE_FILE, DATA_DIR

HERE = Path(__file__).resolve().parent
ARCHIVE = DATA_DIR / "booksummaries.tar.gz"
ARCHIVE_URL = "https://www.cs.cmu.edu/~dbamman/data/booksummaries.tar.gz"
BOOKS_FILE = DATA_DIR / "ai_books.csv"
COMBINED_FILE = DATA_DIR / "ai_stories_combined.csv"


# ------------------------------------------------------------------
# Step 1: get the data
# ------------------------------------------------------------------

def download_if_needed():
    if ARCHIVE.exists():
        print(f"Using {ARCHIVE.name} already on disk")
        return
    print("Downloading the book dataset (about 17 MB)...")
    r = requests.get(ARCHIVE_URL, timeout=120)
    if r.status_code != 200:
        sys.exit(f"Download failed with status {r.status_code}. Download it by "
                 f"hand from {ARCHIVE_URL} and save it as {ARCHIVE}")
    ARCHIVE.write_bytes(r.content)


def read_books():
    """
    The archive holds one text file, booksummaries.txt. Each line is one
    book, with 7 tab-separated fields:
        Wikipedia ID, Freebase ID, title, author, publication date,
        genres (a JSON list like {"/m/06n90": "Science Fiction"}), summary
    """
    with tarfile.open(ARCHIVE, "r:gz") as tar:
        member = next((m for m in tar.getmembers()
                       if m.name.endswith("booksummaries.txt")), None)
        if member is None:
            sys.exit("Could not find booksummaries.txt inside the archive.")
        text = tar.extractfile(member).read().decode("utf-8")

    rows = []
    for line in text.splitlines():
        parts = line.split("\t")
        if len(parts) != 7:
            continue   # skip any broken line
        wiki_id, _, title, author, date, genres, summary = parts
        try:
            genre_names = " | ".join(json.loads(genres).values()) if genres else ""
        except json.JSONDecodeError:
            genre_names = ""
        rows.append({
            "movie_id": f"book_{wiki_id}",
            "title": title,
            "year": date[:4] if date[:4].isdigit() else None,
            "genre": genre_names,
            "directors": author,     # "creator" column shared with films
            "wikipedia_link": f"https://en.wikipedia.org/?curid={wiki_id}",
            "plot": summary,
        })
    return pd.DataFrame(rows)


# ------------------------------------------------------------------
# Step 2: search, save, and combine with the films
# ------------------------------------------------------------------

def main():
    download_if_needed()
    books = read_books()
    print(f"Books searched: {len(books):,}")

    results = books["plot"].apply(find_terms)
    books["matched_terms"] = [r[0] for r in results]
    books["ai_mentions"] = [r[1] for r in results]
    books["year"] = pd.to_numeric(books["year"], errors="coerce").astype("Int64")
    books["decade"] = (books["year"] // 10 * 10).astype("Int64")
    books["media"] = "book"

    print("\nBooks found at each strictness level (minimum mentions):")
    for k in range(1, 6):
        marker = "  <- MIN_MENTIONS" if k == MIN_MENTIONS else ""
        print(f"  {k} or more: {(books['ai_mentions'] >= k).sum():,}{marker}")

    ai_books = books[books["ai_mentions"] >= MIN_MENTIONS].sort_values(
        ["ai_mentions", "year"], ascending=[False, True])
    ai_books.to_csv(BOOKS_FILE, index=False, encoding="utf-8")
    print(f"\nSaved {len(ai_books):,} books to {BOOKS_FILE.name}")
    print("\nBooks by decade:")
    print(ai_books["decade"].value_counts().sort_index().to_string())

    # Combine with the films, if the film script has been run
    if not CORE_FILE.exists():
        print(f"\n{CORE_FILE.name} not found. Run find_ai_films.py first to combine.")
        return
    films = pd.read_csv(CORE_FILE, low_memory=False)
    films["media"] = "film"
    combined = pd.concat([films, ai_books], ignore_index=True, sort=False)
    combined = combined.rename(columns={"directors": "creators"})
    combined.to_csv(COMBINED_FILE, index=False, encoding="utf-8")

    print(f"\nSaved {len(combined):,} stories to {COMBINED_FILE.name}")
    print(combined["media"].value_counts().to_string())


if __name__ == "__main__":
    main()
