"""Movie Recommendation System — Day 18.

A small content-based recommender in pure Python (standard library only).
It recommends movies by comparing genre vectors with cosine similarity —
the same core idea behind "because you watched X" rows on streaming sites.

Run it:
    python recommender.py --demo                 # scripted demo
    python recommender.py --movie "Inception"    # movies like Inception
    python recommender.py --genre Comedy         # top-rated comedies
    python recommender.py --top 10               # top 10 rated movies
    python recommender.py --search dark          # search titles
    python recommender.py --list                 # list every movie
"""

import argparse
import math
import sys

# Built-in catalogue: title, year, genres, rating (IMDb-style, indicative).
MOVIES = [
    {"title": "The Shawshank Redemption", "year": 1994,
     "genres": ["Drama"], "rating": 9.3},
    {"title": "The Godfather", "year": 1972,
     "genres": ["Crime", "Drama"], "rating": 9.2},
    {"title": "The Dark Knight", "year": 2008,
     "genres": ["Action", "Crime", "Drama"], "rating": 9.0},
    {"title": "Pulp Fiction", "year": 1994,
     "genres": ["Crime", "Drama"], "rating": 8.9},
    {"title": "The Lord of the Rings: The Fellowship of the Ring", "year": 2001,
     "genres": ["Adventure", "Drama", "Fantasy"], "rating": 8.9},
    {"title": "Forrest Gump", "year": 1994,
     "genres": ["Drama", "Romance"], "rating": 8.8},
    {"title": "Inception", "year": 2010,
     "genres": ["Action", "Sci-Fi", "Thriller"], "rating": 8.8},
    {"title": "Interstellar", "year": 2014,
     "genres": ["Adventure", "Drama", "Sci-Fi"], "rating": 8.7},
    {"title": "The Matrix", "year": 1999,
     "genres": ["Action", "Sci-Fi"], "rating": 8.7},
    {"title": "Spirited Away", "year": 2001,
     "genres": ["Animation", "Adventure", "Fantasy"], "rating": 8.6},
    {"title": "The Lion King", "year": 1994,
     "genres": ["Animation", "Adventure", "Drama"], "rating": 8.5},
    {"title": "Whiplash", "year": 2014,
     "genres": ["Drama", "Music"], "rating": 8.5},
    {"title": "Toy Story", "year": 1995,
     "genres": ["Animation", "Adventure", "Comedy"], "rating": 8.3},
    {"title": "Finding Nemo", "year": 2003,
     "genres": ["Animation", "Adventure", "Comedy"], "rating": 8.2},
    {"title": "Mad Max: Fury Road", "year": 2015,
     "genres": ["Action", "Adventure", "Sci-Fi"], "rating": 8.1},
    {"title": "The Avengers", "year": 2012,
     "genres": ["Action", "Adventure", "Sci-Fi"], "rating": 8.0},
    {"title": "La La Land", "year": 2016,
     "genres": ["Drama", "Music", "Romance"], "rating": 8.0},
    {"title": "Titanic", "year": 1997,
     "genres": ["Drama", "Romance"], "rating": 7.9},
    {"title": "The Social Network", "year": 2010,
     "genres": ["Drama"], "rating": 7.8},
    {"title": "The Hangover", "year": 2009,
     "genres": ["Comedy"], "rating": 7.7},
    {"title": "Get Out", "year": 2017,
     "genres": ["Horror", "Mystery", "Thriller"], "rating": 7.6},
    {"title": "Superbad", "year": 2007,
     "genres": ["Comedy"], "rating": 7.6},
    {"title": "A Quiet Place", "year": 2018,
     "genres": ["Drama", "Horror", "Thriller"], "rating": 7.5},
    {"title": "John Wick", "year": 2014,
     "genres": ["Action", "Crime", "Thriller"], "rating": 7.4},
]

# Every genre in the catalogue, in first-seen order.
GENRES = []
for _movie in MOVIES:
    for _genre in _movie["genres"]:
        if _genre not in GENRES:
            GENRES.append(_genre)


def genre_vector(movie):
    """One-hot genre vector: 1 where the movie has the genre, else 0."""
    return tuple(1 if genre in movie["genres"] else 0 for genre in GENRES)


def cosine_similarity(vec_a, vec_b):
    """Cosine similarity between two equal-length vectors (0.0 to 1.0).

    Returns 0.0 if either vector is all zeros (no direction to compare).
    """
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    # Clamped: floating-point rounding can give 1.0000000000000002.
    return max(0.0, min(1.0, dot / (norm_a * norm_b)))


def find_movie(title):
    """Find a movie by title (case-insensitive, exact or unique partial).

    Returns the movie dict, or raises ValueError if nothing matches
    (or the partial match is ambiguous).
    """
    query = title.strip().lower()
    if not query:
        raise ValueError("Movie title cannot be empty.")
    for movie in MOVIES:
        if movie["title"].lower() == query:
            return movie
    matches = [m for m in MOVIES if query in m["title"].lower()]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        names = ", ".join(m["title"] for m in matches)
        raise ValueError(f"'{title}' matches several movies: {names}. "
                         "Please be more specific.")
    raise ValueError(f"Movie not found: '{title}'. Try --list to see them all.")


def similar_movies(title, n=5):
    """Movies most similar to the given title, as (movie, score) pairs.

    Ranked by cosine similarity of genre vectors; ties break by rating.
    The movie itself is never in its own recommendations.
    """
    target = find_movie(title)
    target_vec = genre_vector(target)
    scored = []
    for movie in MOVIES:
        if movie is target:
            continue
        score = cosine_similarity(target_vec, genre_vector(movie))
        scored.append((movie, score))
    scored.sort(key=lambda pair: (-pair[1], -pair[0]["rating"]))
    return scored[:max(n, 0)]


def recommend_by_genre(genre, n=5):
    """Top-rated movies in a genre (case-insensitive)."""
    query = genre.strip().lower()
    known = [g for g in GENRES if g.lower() == query]
    if not known:
        raise ValueError(f"Unknown genre: '{genre}'. "
                         f"Available genres: {', '.join(list_genres())}.")
    picked = [m for m in MOVIES if known[0] in m["genres"]]
    picked.sort(key=lambda m: -m["rating"])
    return picked[:max(n, 0)]


def top_rated(n=10, genre=None):
    """Top-rated movies overall, or within one genre if given."""
    pool = MOVIES if genre is None else recommend_by_genre(genre, n=len(MOVIES))
    ranked = sorted(pool, key=lambda m: -m["rating"])
    return ranked[:max(n, 0)]


def search(query):
    """Movies whose title contains the query (case-insensitive)."""
    text = query.strip().lower()
    if not text:
        return []
    return [m for m in MOVIES if text in m["title"].lower()]


def list_genres():
    """All genres in the catalogue, alphabetically."""
    return sorted(GENRES)


def format_movie(movie, score=None):
    """One-line display: 'Title (year) — genres — ★ rating'."""
    line = (f"{movie['title']} ({movie['year']}) — "
            f"{', '.join(movie['genres'])} — ★ {movie['rating']:.1f}")
    if score is not None:
        line += f"  (similarity {score:.2f})"
    return line


def demo():
    print("Because you liked Inception:")
    for movie, score in similar_movies("Inception", n=5):
        print("  " + format_movie(movie, score))
    print("\nTop 5 comedies:")
    for movie in recommend_by_genre("Comedy", n=5):
        print("  " + format_movie(movie))
    print("\nTop 5 overall:")
    for movie in top_rated(n=5):
        print("  " + format_movie(movie))


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Recommend movies by genre similarity.")
    parser.add_argument("--movie", metavar="TITLE",
                        help="movies similar to this title")
    parser.add_argument("--genre", metavar="GENRE",
                        help="top-rated movies in this genre")
    parser.add_argument("--top", type=int, default=5, metavar="N",
                        help="how many results to show (default 5)")
    parser.add_argument("--search", metavar="TEXT",
                        help="search titles containing this text")
    parser.add_argument("--list", action="store_true",
                        help="list every movie in the catalogue")
    parser.add_argument("--demo", action="store_true",
                        help="run a scripted demo")
    args = parser.parse_args(argv)

    try:
        if args.demo:
            demo()
        elif args.movie:
            results = similar_movies(args.movie, n=args.top)
            print(f"Because you liked {find_movie(args.movie)['title']}:")
            for movie, score in results:
                print("  " + format_movie(movie, score))
        elif args.genre:
            results = recommend_by_genre(args.genre, n=args.top)
            print(f"Top {args.top} in {args.genre.title()}:")
            for movie in results:
                print("  " + format_movie(movie))
        elif args.search:
            results = search(args.search)
            if not results:
                print(f"No movies found matching '{args.search}'.")
            else:
                for movie in results:
                    print("  " + format_movie(movie))
        elif args.list:
            for movie in MOVIES:
                print("  " + format_movie(movie))
        else:
            parser.print_help()
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
