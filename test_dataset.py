import os
import pandas as pd
import torch

from torch.utils.data import DataLoader

import config
from dataset import BirdSoundDataset


train_df = pd.read_csv(
    os.path.join(config.PATH_RESULTS, "train_segments.csv")
)

# Create class mapping

classes = sorted(train_df["primary_label"].unique())

class_to_idx = {
    class_name: index
    for index, class_name in enumerate(classes)
}
print("Number of classes:", len(class_to_idx))
print("Class mapping example:", list(class_to_idx.items())[:5])

# Check class consistency
train_classes = set(train_df["primary_label"].unique())

val_df = pd.read_csv(
    os.path.join(config.PATH_RESULTS, "val_segments.csv")
)

val_classes = set(val_df["primary_label"].unique())

print("Training classes:", len(train_classes))
print("Validation classes:", len(val_classes))

print("Classes missing in validation:", train_classes - val_classes)
print("Unknown validation classes:", val_classes - train_classes)

# Create Datasets
train_dataset = BirdSoundDataset(
    csv_path=os.path.join(config.PATH_RESULTS, "train_segments.csv"),
    class_to_idx=class_to_idx,
    max_segments_per_recording=32
)

val_dataset = BirdSoundDataset(
    csv_path=os.path.join(config.PATH_RESULTS, "val_segments.csv"),
    class_to_idx=class_to_idx
)


# Create DataLoaders

train_loader = DataLoader(
    train_dataset,
    batch_size = 16,
    shuffle= True,
    num_workers= 0
)

val_loader = DataLoader(
    val_dataset,
    batch_size = 16,
    shuffle = False,
    num_workers= 0
)


mel_specs, labels = next(iter(train_loader))

print("\nBatch information:")
print("Mel spectrograms shape:", mel_specs.shape)
print("Labels shape:", labels.shape)
print("Labels:", labels)
print("Data type:", mel_specs.dtype)


print("\nDataset sampling test:")

print("Original training segments:", len(train_dataset.full_df))
print("Sampled training segments:", len(train_dataset))

train_dataset.set_epoch(1)
epoch_1 = set(
    zip(train_dataset.df["filename"], train_dataset.df["start_time"])
)


train_dataset.set_epoch(2)
epoch_2 = set(
    zip(train_dataset.df["filename"], train_dataset.df["start_time"])
)

print("Segments in both epochs:", len(epoch_1 & epoch_2))
print("Different segments:", len(epoch_1 ^ epoch_2))