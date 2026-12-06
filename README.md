# Movie Recommendation System — Day 18

A small **content-based recommender** in pure Python (standard library only).
Give it a movie you like and it suggests similar ones — the same core idea
behind "because you watched X" rows on streaming sites.

It compares movies by their **genre vectors** using **cosine similarity**:
two movies that share more genres score closer to 1.0.

## How to run

```bash
# Movies like Inception
python recommender.py --movie "Inception"

# Top-rated comedies
python recommender.py --genre Comedy

# Top 10 rated movies overall
python recommender.py --top 10

# Search titles
python recommender.py --search dark

# List every movie in the catalogue
python recommender.py --list

# Scripted demo
python recommender.py --demo
```

Example:

```
$ python recommender.py --movie "Inception"
Because you liked Inception:
  The Matrix (1999) — Action, Sci-Fi — ★ 8.7  (similarity 0.82)
  Mad Max: Fury Road (2015) — Action, Adventure, Sci-Fi — ★ 8.1  (similarity 0.67)
  John Wick (2014) — Action, Crime, Thriller — ★ 7.4  (similarity 0.67)
  The Avengers (2012) — Action, Adventure, Sci-Fi — ★ 8.0  (similarity 0.67)
  The Dark Knight (2008) — Action, Crime, Drama — ★ 9.0  (similarity 0.33)

$ python recommender.py --genre Comedy --top 3
Top 3 in Comedy:
  Toy Story (1995) — Animation, Adventure, Comedy — ★ 8.3
  Finding Nemo (2003) — Animation, Adventure, Comedy — ★ 8.2
  The Hangover (2009) — Comedy — ★ 7.7
```

## How it works

1. **Genre vectors** — each movie becomes a one-hot vector over the 13
   genres in the catalogue (1 where it has the genre, 0 elsewhere).
2. **Cosine similarity** — `dot(a, b) / (|a| × |b|)`, from 0.0 (nothing in
   common) to 1.0 (identical genres). A zero vector scores 0.0.
3. **Ranking** — highest similarity first; ties break by rating, so the
   better movie wins. A movie never recommends itself.
4. **Extras** — top-rated lists per genre, title search, and a 24-movie
   built-in catalogue (ratings are indicative IMDb-style scores).

## What you learn

- Content-based filtering (no user data needed — only item features)
- Cosine similarity, the workhorse of recommendation systems
- One-hot encoding, ranking, and tie-breaking
- `argparse` CLI design with several sub-commands

## Tests

```bash
python -m unittest discover -v
```

38 tests cover cosine similarity (including a hand-computed value),
genre vectors, title lookup (exact / case-insensitive / partial /
ambiguous / unknown), recommendation ranking and tie-breaking,
genre filtering, top-rated lists, search, and catalogue integrity.
