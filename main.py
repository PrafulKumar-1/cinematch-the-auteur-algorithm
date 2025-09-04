import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# Synthetic movie data with directorial style features
data = {
    'movie_title': ['Movie A', 'Movie B', 'Movie C', 'Movie D', 'Movie E'],
    'director': ['Director X', 'Director Y', 'Director X', 'Director Z', 'Director Y'],
    'visual_style': ['Dark, gritty', 'Bright, colorful', 'Dark, stylized', 'Neutral', 'Bright, natural'],
    'pacing': ['Slow', 'Fast', 'Slow', 'Medium', 'Fast'],
    'camera_work': ['Static, long takes', 'Dynamic, handheld', 'Static, close-ups', 'Steady cam', 'Dynamic, crane shots'],
    'themes': ['Existentialism', 'Romance', 'Nihilism', 'Family', 'Friendship'],
    'feature_vector': [
        [0.2, 0.1, 0.8, 0.3, 0.5],  # Movie A
        [0.9, 0.7, 0.2, 0.6, 0.1],  # Movie B
        [0.3, 0.2, 0.7, 0.4, 0.6],  # Movie C
        [0.5, 0.4, 0.5, 0.5, 0.5],  # Movie D
        [0.8, 0.6, 0.3, 0.7, 0.2]   # Movie E
    ]
}

df = pd.DataFrame(data)

# Function to calculate similarity based on feature vectors
def calculate_similarity(df):
    feature_matrix = np.array(df['feature_vector'].tolist())
    similarity_matrix = cosine_similarity(feature_matrix)
    return similarity_matrix

# Get the similarity matrix
similarity_matrix = calculate_similarity(df)

# Function to recommend movies based on similarity
def recommend_movies(movie_title, similarity_matrix, df, top_n=3):
    try:
        movie_index = df[df['movie_title'] == movie_title].index[0]
    except IndexError:
        return "Movie not found in the dataset."

    similar_movies = list(enumerate(similarity_matrix[movie_index]))
    sorted_movies = sorted(similar_movies, key=lambda x: x[1], reverse=True)

    recommendations = []
    count = 0
    for i in range(1, len(sorted_movies)):
        movie_index = sorted_movies[i][0]
        recommendations.append(df['movie_title'][movie_index])
        count += 1
        if count >= top_n:
            break
    return recommendations

# Example usage: Recommend movies similar to 'Movie A'
movie_to_recommend = 'Movie A'
recommendations = recommend_movies(movie_to_recommend, similarity_matrix, df)

print(f"Movies similar to {movie_to_recommend}: {recommendations}")

# Example usage: Recommend movies similar to 'Movie D'
movie_to_recommend = 'Movie D'
recommendations = recommend_movies(movie_to_recommend, similarity_matrix, df)

print(f"Movies similar to {movie_to_recommend}: {recommendations}")