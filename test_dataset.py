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

# Create Datasets
train_dataset = BirdSoundDataset(
    csv_path= os.path.join(config.PATH_RESULTS, "train_segments.csv"),
    class_to_idx=class_to_idx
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