import streamlit as st
import pandas as pd
import altair as alt


st.title("Music Streaming Data Analysis")

st.write(
    "This project explores a music dataset, "
    "cleans its information, and analyzes artist frequency."
)

df = pd.read_csv("music_tracks.csv")

st.header("Part 1: Complete Dataset")

st.subheader("Original Dataset")
st.write("Total tracks:", len(df))
st.write("Total columns:", len(df.columns))

st.dataframe(df, use_container_width=True)

st.subheader("Missing Values Before Cleaning")
st.write(df.isna().sum())

numeric_columns = [
    "release_year",
    "duration_sec",
    "bpm",
    "danceability",
    "energy",
    "acousticness",
    "streams_millions"
]

for column in numeric_columns:
    df[column] = pd.to_numeric(
        df[column], errors="coerce"
    )

text_columns = [
    "track_id",
    "title",
    "artist",
    "genre"
]

for column in text_columns:
    df[column] = (
        df[column]
        .astype("string")
        .str.strip()
    )

duration_median = df["duration_sec"].median()
streams_median = df["streams_millions"].median()

df["duration_sec"] = df["duration_sec"].fillna(
    duration_median
).round().astype(int)

df["streams_millions"] = df["streams_millions"].fillna(
    streams_median
)

df["release_year"] = df["release_year"].astype(int)
df["bpm"] = df["bpm"].astype(int)

df = df.drop_duplicates()
df = df.drop_duplicates(subset=["track_id"])

df.to_csv("cleaned_music_tracks.csv", index=False)

st.subheader("Cleaning Results")

st.write("Missing values after cleaning:")
st.write(df.isna().sum())

st.write(
    "Duplicate track IDs:",
    df["track_id"].duplicated().sum()
)

st.success("Complete dataset cleaned successfully!")

st.subheader("Complete Cleaned Dataset")

st.write(
    "All original columns and records are preserved "
    "and displayed below."
)

st.dataframe(
    df,
    use_container_width=True,
    height=500
)

st.download_button(
    "Download Cleaned CSV",
    data=df.to_csv(index=False),
    file_name="cleaned_music_tracks.csv",
    mime="text/csv"
)

st.divider()

st.header("Part 2: Research Question")

st.subheader(
    "Which artists feature their songs the most?"
)

st.write(
    "This section analyzes how many songs each artist "
    "has in the dataset and compares their rankings."
)

artist_counts = (
    df.groupby("artist")
    .size()
    .reset_index(name="number_of_songs")
    .sort_values(
        "number_of_songs",
        ascending=False
    )
    .reset_index(drop=True)
)

artist_counts["rank"] = (
    artist_counts["number_of_songs"]
    .rank(method="min", ascending=False)
    .astype(int)
)

artist_counts["artist_rank"] = range(
    1, len(artist_counts) + 1
)

highest_count = artist_counts["number_of_songs"].max()

top_artists = artist_counts[
    artist_counts["number_of_songs"] == highest_count
]["artist"].tolist()

st.subheader("Research Findings")

st.metric(
    "Highest Number of Songs",
    highest_count
)

st.write(
    "Artist(s) with the most songs:",
    ", ".join(top_artists)
)

st.subheader("1. Number of Songs per Artist")

st.bar_chart(
    artist_counts,
    x="artist",
    y="number_of_songs"
)

st.subheader("2. Artist Ranking Comparison")

st.line_chart(
    artist_counts,
    x="artist_rank",
    y="number_of_songs"
)

st.subheader("3. Artist Ranking Distribution")

st.scatter_chart(
    artist_counts,
    x="artist_rank",
    y="number_of_songs"
)

st.subheader("4. Cumulative Number of Songs")

artist_counts["cumulative_songs"] = (
    artist_counts["number_of_songs"].cumsum()
)

st.area_chart(
    artist_counts,
    x="artist_rank",
    y="cumulative_songs"
)

st.subheader("Complete Artist Rankings")

st.dataframe(
    artist_counts[
        ["rank", "artist", "number_of_songs"]
    ],
    use_container_width=True
)

st.header("Research Conclusion")

st.write(
    f"The artists with the most songs are "
    f"{', '.join(top_artists)}, "
    f"with {highest_count} songs each."
)

st.success("Both parts of the project are completed!")
