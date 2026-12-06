"""Tests for the Movie Recommendation System (Day 18).

Run:  python -m unittest discover -v
"""

import math
import unittest

from recommender import (
    GENRES,
    MOVIES,
    cosine_similarity,
    find_movie,
    format_movie,
    genre_vector,
    list_genres,
    recommend_by_genre,
    search,
    similar_movies,
    top_rated,
)


class TestCosineSimilarity(unittest.TestCase):
    def test_identical_vectors_are_one(self):
        self.assertAlmostEqual(cosine_similarity((1, 1, 0), (1, 1, 0)), 1.0)

    def test_orthogonal_vectors_are_zero(self):
        self.assertAlmostEqual(cosine_similarity((1, 0), (0, 1)), 0.0)

    def test_known_value(self):
        # [1,1,0] vs [1,0,0]: 1 / sqrt(2)
        self.assertAlmostEqual(
            cosine_similarity((1, 1, 0), (1, 0, 0)), 1 / math.sqrt(2))

    def test_zero_vector_is_zero(self):
        self.assertEqual(cosine_similarity((0, 0, 0), (1, 0, 0)), 0.0)
        self.assertEqual(cosine_similarity((1, 0, 0), (0, 0, 0)), 0.0)

    def test_result_is_between_zero_and_one(self):
        for a in MOVIES:
            for b in MOVIES:
                score = cosine_similarity(genre_vector(a), genre_vector(b))
                self.assertGreaterEqual(score, 0.0)
                self.assertLessEqual(score, 1.0)


class TestGenreVector(unittest.TestCase):
    def test_length_matches_genre_list(self):
        for movie in MOVIES:
            self.assertEqual(len(genre_vector(movie)), len(GENRES))

    def test_only_zeros_and_ones(self):
        for movie in MOVIES:
            self.assertTrue(all(v in (0, 1) for v in genre_vector(movie)))

    def test_ones_count_matches_genre_count(self):
        for movie in MOVIES:
            self.assertEqual(sum(genre_vector(movie)), len(movie["genres"]))


class TestFindMovie(unittest.TestCase):
    def test_exact_title(self):
        self.assertEqual(find_movie("Inception")["title"], "Inception")

    def test_case_insensitive(self):
        self.assertEqual(find_movie("inception")["title"], "Inception")
        self.assertEqual(find_movie("THE MATRIX")["title"], "The Matrix")

    def test_unique_partial_match(self):
        self.assertEqual(find_movie("shawshank")["title"],
                         "The Shawshank Redemption")

    def test_ambiguous_partial_raises(self):
        with self.assertRaises(ValueError):
            find_movie("the")  # matches many titles

    def test_unknown_title_raises(self):
        with self.assertRaises(ValueError):
            find_movie("No Such Movie 123")

    def test_empty_title_raises(self):
        with self.assertRaises(ValueError):
            find_movie("   ")


class TestSimilarMovies(unittest.TestCase):
    def test_top_match_for_inception_is_the_matrix(self):
        top, score = similar_movies("Inception", n=1)[0]
        self.assertEqual(top["title"], "The Matrix")
        # Inception {Action, Sci-Fi, Thriller} vs Matrix {Action, Sci-Fi}:
        # 2 / (sqrt(3) * sqrt(2))
        self.assertAlmostEqual(score, 2 / math.sqrt(6))

    def test_identical_genres_score_one(self):
        # The Godfather {Crime, Drama} vs Pulp Fiction {Crime, Drama}
        top, score = similar_movies("The Godfather", n=1)[0]
        self.assertEqual(top["title"], "Pulp Fiction")
        self.assertAlmostEqual(score, 1.0)

    def test_movie_never_recommends_itself(self):
        for movie in MOVIES:
            titles = [m["title"] for m, _ in similar_movies(movie["title"])]
            self.assertNotIn(movie["title"], titles)

    def test_scores_sorted_descending(self):
        results = similar_movies("Inception", n=10)
        scores = [s for _, s in results]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_n_is_respected(self):
        self.assertEqual(len(similar_movies("Inception", n=3)), 3)
        self.assertEqual(len(similar_movies("Inception", n=1)), 1)

    def test_unknown_title_raises(self):
        with self.assertRaises(ValueError):
            similar_movies("No Such Movie 123")


class TestRecommendByGenre(unittest.TestCase):
    def test_comedy_top_is_toy_story(self):
        results = recommend_by_genre("Comedy")
        self.assertEqual(results[0]["title"], "Toy Story")

    def test_only_that_genre_returned(self):
        for movie in recommend_by_genre("Horror"):
            self.assertIn("Horror", movie["genres"])

    def test_sorted_by_rating_descending(self):
        results = recommend_by_genre("Drama", n=10)
        ratings = [m["rating"] for m in results]
        self.assertEqual(ratings, sorted(ratings, reverse=True))

    def test_case_insensitive_genre(self):
        self.assertEqual(recommend_by_genre("comedy")[0]["title"],
                         recommend_by_genre("Comedy")[0]["title"])

    def test_unknown_genre_raises(self):
        with self.assertRaises(ValueError):
            recommend_by_genre("Western")

    def test_n_larger_than_available_returns_all(self):
        self.assertEqual(len(recommend_by_genre("Comedy", n=99)), 4)


class TestTopRated(unittest.TestCase):
    def test_first_is_shawshank(self):
        self.assertEqual(top_rated(n=1)[0]["title"],
                         "The Shawshank Redemption")

    def test_sorted_by_rating_descending(self):
        ratings = [m["rating"] for m in top_rated(n=10)]
        self.assertEqual(ratings, sorted(ratings, reverse=True))

    def test_genre_filter(self):
        for movie in top_rated(n=5, genre="Sci-Fi"):
            self.assertIn("Sci-Fi", movie["genres"])


class TestSearch(unittest.TestCase):
    def test_case_insensitive(self):
        titles = [m["title"] for m in search("DARK")]
        self.assertIn("The Dark Knight", titles)

    def test_partial_match(self):
        titles = [m["title"] for m in search("ring")]
        self.assertIn("The Lord of the Rings: The Fellowship of the Ring",
                      titles)

    def test_no_match_is_empty(self):
        self.assertEqual(search("zzzzqqq"), [])

    def test_empty_query_is_empty(self):
        self.assertEqual(search("   "), [])


class TestCatalogue(unittest.TestCase):
    def test_every_movie_has_required_fields(self):
        for movie in MOVIES:
            self.assertIn("title", movie)
            self.assertIn("year", movie)
            self.assertIn("genres", movie)
            self.assertIn("rating", movie)
            self.assertTrue(movie["genres"])
            self.assertGreaterEqual(movie["rating"], 0)
            self.assertLessEqual(movie["rating"], 10)

    def test_no_duplicate_titles(self):
        titles = [m["title"] for m in MOVIES]
        self.assertEqual(len(titles), len(set(titles)))

    def test_list_genres_sorted_and_complete(self):
        genres = list_genres()
        self.assertEqual(genres, sorted(genres))
        for expected in ["Action", "Comedy", "Drama", "Sci-Fi", "Horror"]:
            self.assertIn(expected, genres)


class TestFormatMovie(unittest.TestCase):
    def test_format_contains_title_year_and_rating(self):
        line = format_movie(MOVIES[0])
        self.assertIn("The Shawshank Redemption", line)
        self.assertIn("1994", line)
        self.assertIn("9.3", line)

    def test_format_with_score(self):
        line = format_movie(MOVIES[0], score=0.8165)
        self.assertIn("0.82", line)


if __name__ == "__main__":
    unittest.main()
