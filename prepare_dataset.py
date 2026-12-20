import os
import pandas as pd

import config
import preprocessing

from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt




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
# Split recordings, preserving species distribution
train_files = []
val_files = []

for label, group in recordings.groupby("primary_label"):

    # A single recording cannot be split between training and validation
    if len(group) < 2:
        train_files.extend(group["filename"].tolist())
        continue

    train_group, val_group = train_test_split(
        group,
        test_size=0.2,
        random_state=42
    )

    train_files.extend(train_group["filename"].tolist())
    val_files.extend(val_group["filename"].tolist())

train_files = recordings[
    recordings["filename"].isin(train_files)
].copy()

val_files = recordings[
    recordings["filename"].isin(val_files)
].copy()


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

# Check class distribution
train_classes = set(train_df["primary_label"].unique())
val_classes = set(val_df["primary_label"].unique())

print("Training classes:", len(train_classes))
print("Validation classes:", len(val_classes))
print("Classes missing in validation:", train_classes - val_classes)
print("Unknown validation classes:", val_classes - train_classes)

train_df.to_csv(
    os.path.join(config.PATH_RESULTS, "train_segments.csv"),
    index=False
)

val_df.to_csv(
    os.path.join(config.PATH_RESULTS, "val_segments.csv"),
    index=False
)


# Analyze training set distribution

train_stats = train_df.groupby("primary_label").agg(
    segment_count=("filename", "size"),
    recording_count=("filename", "nunique")
)

# Calculate total audio duration per species
train_recordings = train_files.merge(
    df[["filename", "duration"]],
    on="filename",
    how="left"
)

duration_stats = train_recordings.groupby("primary_label").agg(
    total_duration=("duration", "sum"),
    average_duration=("duration", "mean")
)

# Combine statistics
train_stats = train_stats.join(duration_stats)

train_stats = train_stats.sort_values(
    by="segment_count",
    ascending=False
)

print("\nTraining dataset statistics:")
print(train_stats.describe())

print("\nTop 10 species:")
print(train_stats.head(10))

print("\nBottom 10 species:")
print(train_stats.tail(10))


# Analyze rare species

thresholds = [5, 10, 20, 50, 100]

print("\nRare species analysis:")

for threshold in thresholds:
    count = (train_stats["recording_count"] < threshold).sum()

    percentage = count / len(train_stats) * 100

    print(
        f"Species with fewer than {threshold} recordings: "
        f"{count} ({percentage:.2f}%)"
    )

# Species with fewer than 10 recordings
rare_species = train_stats[
    train_stats["recording_count"] < 10
].sort_values("recording_count")

print("\nSpecies with fewer than 10 recordings:")
print(rare_species)

plt.figure(figsize=(12, 5))

plt.hist(
    train_stats["recording_count"],
    bins=30,
    edgecolor="black"
)

plt.xlabel("Number of recordings per species")
plt.ylabel("Number of species")
plt.title("Distribution of recordings per species")
plt.yscale("log")

plt.tight_layout()

plt.savefig(
    os.path.join(config.PATH_PLOTS, "recordings_distribution.png"),
    dpi=300
)

plt.close()


# Segments generated by each recording
segments_per_recording = (
    train_df.groupby(["primary_label", "filename"])
    .size()
    .reset_index(name="segment_count")
)

# Statistics per species
recording_segment_stats = segments_per_recording.groupby(
    "primary_label"
)["segment_count"].agg(
    ["mean", "median", "max"]
)

recording_segment_stats = recording_segment_stats.sort_values(
    by="max",
    ascending=False
)

print("\nSpecies with recordings producing the most segments:")
print(recording_segment_stats.head(15))

print("\nOverall recording segment statistics:")
print(segments_per_recording["segment_count"].describe())


# Distribution of segments per recording

thresholds = [10, 20, 32, 50, 100]

total_recordings = len(segments_per_recording)

print("\nRecordings exceeding segment thresholds:")

for threshold in thresholds:
    count = (
        segments_per_recording["segment_count"] > threshold
    ).sum()

    percentage = count / total_recordings * 100

    print(
        f"More than {threshold} segments: "
        f"{count} ({percentage:.2f}%)"
    )
    
plt.figure(figsize=(12, 5))

plt.hist(
    segments_per_recording["segment_count"],
    bins=50,
    edgecolor="black"
)

plt.xlabel("Segments per recording")
plt.ylabel("Number of recordings")
plt.title("Distribution of segments per recording")

plt.yscale("log")
plt.tight_layout()

plt.savefig(
    os.path.join(
        config.PATH_PLOTS,
        "segments_per_recording_distribution.png"
    ),
    dpi=300
)

plt.close()


# Impact of limiting segments per recording

total_segments = segments_per_recording["segment_count"].sum()

for threshold in [10, 20, 32, 50, 100]:

    selected = segments_per_recording[
        segments_per_recording["segment_count"] > threshold
    ]

    segments_in_long_recordings = selected["segment_count"].sum()

    percentage = (
        segments_in_long_recordings / total_segments
    ) * 100

    print(
        f"Threshold {threshold}: "
        f"{segments_in_long_recordings} segments "
        f"({percentage:.2f}% of all segments)"
    )