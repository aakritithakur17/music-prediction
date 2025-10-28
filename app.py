import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel   # <— use linear_kernel

# --- Load Data ---
data = pd.read_csv('cc_ceds_music.csv')

# --- Preprocessing ---
data['combined_features'] = (
    data['genre'].fillna('') + ' ' +
    data['artist_name'].fillna('') + ' ' +
    data['track_name'].fillna('')
)

# limit vocabulary to cut RAM, adjust if you want
tfidf = TfidfVectorizer(stop_words='english', max_features=20000)
tfidf_matrix = tfidf.fit_transform(data['combined_features'])
# ❌  don't pre-compute a giant cosine_sim matrix

# --- Recommendation Function ---
def get_recommendations(song_title, data, tfidf_matrix, top_n=10):
    """Return top_n similar songs to the given title."""
    idx = data.index[data['track_name'] == song_title]
    if len(idx) == 0:
        return pd.DataFrame()

    idx = idx[0]

    # ✅ compute similarity of the single row to all others—stays sparse
    cosine_similarities = linear_kernel(tfidf_matrix[idx], tfidf_matrix).flatten()

    # get top_n most similar excluding the song itself
    similar_indices = cosine_similarities.argsort()[-top_n-1:-1][::-1]
    return data.iloc[similar_indices][['track_name', 'artist_name', 'genre']]

# --- Streamlit UI ---
st.set_page_config(page_title="Music Matcher", page_icon="🎵", layout="wide")
st.title("🎵 Music Matcher - Discover New Songs!")
st.write("Type a song you like, and we'll recommend similar ones!")

# Input Song
song_input = st.text_input("Enter a Song Title:", '')

if song_input:
    with st.spinner('Finding similar songs...'):
        recommendations = get_recommendations(song_input, data, tfidf_matrix, top_n=10)

    if recommendations.empty:
        st.error("Sorry, song not found. Try another one!")
    else:
        st.success(f"Songs similar to '{song_input}':")
        st.dataframe(recommendations)

# --- EDA Plots Section ---
st.header("📊 Explore Music Insights")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Top 10 Genres")
    plt.figure(figsize=(8, 6))
    genre_counts = data['genre'].value_counts().head(10)
    sns.barplot(x=genre_counts.values, y=genre_counts.index, palette='pastel')
    plt.xlabel('Count')
    plt.ylabel('Genre')
    st.pyplot(plt.gcf())
    plt.clf()

with col2:
    st.subheader("Top 10 Artists by Number of Songs")
    plt.figure(figsize=(8, 6))
    top_artists = data['artist_name'].value_counts().head(10)
    sns.barplot(x=top_artists.values, y=top_artists.index, palette='viridis')
    plt.xlabel('Number of Songs')
    plt.ylabel('Artist Name')
    st.pyplot(plt.gcf())
    plt.clf()

st.markdown("---")
st.markdown("Made with ❤ by *[Aakriti]*")