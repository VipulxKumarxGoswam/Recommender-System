import streamlit as st
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.neighbors import NearestNeighbors

st.title("Recommendation System")

@st.cache_resource
def load_model():
    url = "https://raw.githubusercontent.com/zygmuntz/goodbooks-10k/master/ratings.csv"
    df = pd.read_csv(url)

    user_ids = df['user_id'].astype("category").cat.codes
    book_ids = df['book_id'].astype("category").cat.codes

    matrix = csr_matrix((df['rating'], (user_ids, book_ids)))

    model = NearestNeighbors(metric='cosine', algorithm='brute')
    model.fit(matrix)

    return matrix, model

matrix, model = load_model()

st.write("Model ready ")

def recommend(user_index):
    distances, indices = model.kneighbors(matrix[user_index], n_neighbors=6)
    return indices

user = st.number_input("Enter User ID (try 0–50)", min_value=0, step=1)

if st.button("Recommend"):
    rec = recommend(user)
    st.write(rec)
