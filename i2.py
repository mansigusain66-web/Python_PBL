import pandas as pd
import pickle

# ===== LOAD BEST MODEL (SVM) =====
model = pickle.load(open("svm.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))
columns = pickle.load(open("columns.pkl", "rb"))

movies = pd.read_csv("movies.csv")

def recommend(movie_name):
    movie = movies[movies["title"].str.contains(movie_name, case=False)]
    
    if movie.empty:
        return "Movie not found"
    
    genres = movie.iloc[0]["genres"].split("|")
    
    input_data = [0]*len(columns)
    
    for g in genres:
        if g in columns:
            input_data[list(columns).index(g)] = 1
    
    input_scaled = scaler.transform([input_data])
    
    pred = model.predict(input_scaled)[0]
    
    return "Recommended " if pred == 1 else "Not Recommended "

# ===== INPUT =====
movie = input("Enter movie: ")
print(recommend(movie))