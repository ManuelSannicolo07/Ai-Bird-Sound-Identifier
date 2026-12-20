import os
import pandas as pd

import config
import preprocessing

from sklearn.model_selection import train_test_split




df = pd.read_csv(config.PATH_TRAIN_CSV)

audio_quality_df = pd.read_csv(
    os.path.join(config.PATH_RESULTS, "audio_quality.csv")
)

df = df.merge(
    audio_quality_df[["filename", "total_duration"]],
    on="filename",
    how="left"
)

df = df.rename(columns={"total_duration": "duration"})

""" 
    We are not loading each recording, instead we use metadata in order to 
    identify and save how to break recordings into small segments
"""

segments_df = preprocessing.generate_segments_metadata(
    df,
    segment_duration=5,
    overlap=0.5
)


# segments_df.to_csv(
#     os.path.join(config.PATH_RESULTS, "segments_metadata.csv"),
#     index=False
# )

# print(segments_df.head())
# print("Total segments:", len(segments_df))


# # Number of segments per species
# segment_counts = segments_df["primary_label"].value_counts()

# print("\nTop 10 species by number of segments:")
# print(segment_counts.head(10))

# print("\nBottom 10 species by number of segments:")
# print(segment_counts.tail(10))

# # Class imbalance
# imbalance_ratio = segment_counts.max() / segment_counts.min()

# print("\nNumber of species:", len(segment_counts))
# print("Maximum segments:", segment_counts.max())
# print("Minimum segments:", segment_counts.min())
# print("Segment imbalance ratio:", imbalance_ratio)


# Get unique recordings and their labels
recordings = df[["filename", "primary_label"]].drop_duplicates()

# Split recordings, preserving species distribution
train_files, val_files = train_test_split(
    recordings,
    test_size=0.2,
    random_state=42,
    stratify=recordings["primary_label"]
)

# Assign segments based on their original recording
train_df = segments_df[
    segments_df["filename"].isin(train_files["filename"])
].copy()

val_df = segments_df[
    segments_df["filename"].isin(val_files["filename"])
].copy()

print("Training segments:", len(train_df))
print("Validation segments:", len(val_df))

print("Training recordings:", train_df["filename"].nunique())
print("Validation recordings:", val_df["filename"].nunique())

# Check for data leakage
overlap = set(train_df["filename"]) & set(val_df["filename"])
print("Overlapping recordings:", len(overlap))

train_df.to_csv(
    os.path.join(config.PATH_RESULTS, "train_segments.csv"),
    index=False
)

val_df.to_csv(
    os.path.join(config.PATH_RESULTS, "val_segments.csv"),
    index=False
)
