import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os


# Create Output Folder

os.makedirs("Output", exist_ok=True)


# Load Dataset

df = pd.read_csv("netflix_titles.csv")

print("=" * 60)
print("NETFLIX EXPLORATORY DATA ANALYSIS")
print("=" * 60)


# Basic Information

print("\nDataset Shape:")
print(df.shape)

print("\nColumns:")
print(df.columns)

print("\nFirst 5 Rows:")
print(df.head())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:")
print(df.duplicated().sum())


# Remove Duplicates

df.drop_duplicates(inplace=True)


# Convert Date Column

df["date_added"] = pd.to_datetime(
    df["date_added"],
    errors="coerce"
)


# GRAPH 1 : Movies vs TV Shows

plt.figure(figsize=(7,5))
sns.countplot(x="type", data=df)

plt.title("Movies vs TV Shows")
plt.savefig("Output/1_movies_vs_tvshows.png")
plt.show()


# GRAPH 2 : Content Added By Year

year_added = df["date_added"].dt.year.value_counts().sort_index()

plt.figure(figsize=(10,5))
year_added.plot()

plt.title("Netflix Content Added By Year")
plt.xlabel("Year")
plt.ylabel("Count")
plt.savefig("Output/2_content_added_by_year.png")
plt.show()


# GRAPH 3 : Top 10 Countries

country = (
    df["country"]
    .dropna()
    .str.split(", ")
    .explode()
)

top_countries = country.value_counts().head(10)

plt.figure(figsize=(10,5))
top_countries.plot(kind="bar")

plt.title("Top 10 Countries")
plt.savefig("Output/3_top_countries.png")
plt.show()


# GRAPH 4 : Top 10 Ratings

plt.figure(figsize=(10,6))

sns.countplot(
    y="rating",
    data=df,
    order=df["rating"].value_counts().index
)

plt.title("Ratings Distribution")
plt.savefig("Output/4_ratings_distribution.png")
plt.show()

# GRAPH 5 : Top Genres

genres = (
    df["listed_in"]
    .str.split(", ")
    .explode()
)

top_genres = genres.value_counts().head(10)

plt.figure(figsize=(10,6))
top_genres.plot(kind="bar")

plt.title("Top 10 Genres")
plt.savefig("Output/5_top_genres.png")
plt.show()

# ===================================
# GRAPH 6 : Release Year Distribution

plt.figure(figsize=(12,6))

sns.histplot(
    df["release_year"],
    bins=30
)

plt.title("Release Year Distribution")
plt.savefig("Output/6_release_year_distribution.png")
plt.show()


# GRAPH 7 : Top Directors

top_directors = (
    df["director"]
    .dropna()
    .value_counts()
    .head(10)
)

plt.figure(figsize=(10,6))
top_directors.plot(kind="barh")

plt.title("Top Directors")
plt.savefig("Output/7_top_directors.png")
plt.show()


# GRAPH 8 : Movie Duration

movies = df[df["type"] == "Movie"].copy()

movies["duration"] = (
    movies["duration"]
    .str.replace(" min", "", regex=False)
)

movies["duration"] = pd.to_numeric(
    movies["duration"],
    errors="coerce"
)

plt.figure(figsize=(10,6))

sns.histplot(
    movies["duration"].dropna(),
    bins=25
)

plt.title("Movie Duration Distribution")
plt.xlabel("Minutes")
plt.savefig("Output/8_movie_duration.png")
plt.show()


# GRAPH 9 : TV Show Seasons

tvshows = df[df["type"] == "TV Show"].copy()

tvshows["duration"] = (
    tvshows["duration"]
    .str.replace(" Season", "", regex=False)
    .str.replace(" Seasons", "", regex=False)
)

tvshows["duration"] = pd.to_numeric(
    tvshows["duration"],
    errors="coerce"
)

plt.figure(figsize=(10,6))

sns.countplot(
    x="duration",
    data=tvshows
)

plt.title("TV Show Seasons Distribution")
plt.xlabel("Number of Seasons")
plt.savefig("Output/9_tvshow_seasons.png")
plt.show()


# GRAPH 10 : Content Type Pie Chart

content_count = df["type"].value_counts()

plt.figure(figsize=(6,6))

plt.pie(
    content_count,
    labels=content_count.index,
    autopct="%1.1f%%"
)

plt.title("Netflix Content Share")
plt.savefig("Output/10_content_share_piechart.png")
plt.show()


# Summary

print("\n" + "=" * 60)
print("EDA COMPLETED SUCCESSFULLY")
print("=" * 60)

print("\nKey Insights:")
print("1. Movies dominate Netflix content.")
print("2. USA is one of the largest content producers.")
print("3. Netflix content grew rapidly after 2015.")
print("4. TV-MA and TV-14 ratings are common.")
print("5. Drama and International content are highly popular.")
print("6. Most movies are around 90–120 minutes.")
print("7. Most TV Shows have 1–3 seasons.")

print("\nAll charts are saved in the Output folder.")