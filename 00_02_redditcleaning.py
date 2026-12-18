# %%
import pandas as pd
import re
import csv

# %%

INPUT_FILE = "canadian_homelessness_reddit_posts_Dec2026.csv"

df = pd.read_csv(INPUT_FILE, encoding="utf-8")

# Dataset statistics

print("RAW DATASET")
print(f"Total posts: {len(df):,}")

city_counts = (
    df.groupby("city")
      .size()
      .reset_index(name="posts")
      .sort_values("posts", ascending=False)
)

print(city_counts)

# %%

# -------------------------------Remove media / external links
filtered = df.copy()

# Image extensions
image_pattern = (
    r"\.jpg|\.jpeg|\.png|\.gif|\.webp|"
    r"i\.redd\.it|preview\.redd\.it"
)

# Videos
video_pattern = (
    r"\.mp4|\.mov|\.avi|"
    r"v\.redd\.it|youtube\.com|youtu\.be"
)

# External websites
reddit_pattern = r"reddit\.com|redd\.it"

# Remove image posts
filtered = filtered[
    ~filtered["url"].str.contains(image_pattern,
                                  case=False,
                                  na=False)
]

# Remove videos
filtered = filtered[
    ~filtered["url"].str.contains(video_pattern,
                                  case=False,
                                  na=False)
]

# Keep only Reddit-hosted posts
filtered = filtered[
    filtered["url"].str.contains(reddit_pattern,
                                 case=False,
                                 na=False)
]

# Statistics after filtering

print("\n")
print("AFTER MEDIA FILTERING")
print(f"Remaining posts: {len(filtered):,}")

city_counts = (
    filtered.groupby("city")
            .size()
            .reset_index(name="posts")
            .sort_values("posts", ascending=False)
)

print(city_counts)

# %%

# finally save filtered posts

# rename column 'selftext' to 'text' if it exists and 'id' to 'post_id' if it exists
filtered = filtered.rename(columns={"selftext": "text", "id": "post_id"})
filtered.to_csv(
    "filtered_posts_{}.csv".format(pd.Timestamp.now().strftime("%Y%m%d")),
    index=False
)


# %%
