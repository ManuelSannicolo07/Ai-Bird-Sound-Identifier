
""" 
! For semplicity this test is made with AI !
"""


import os
import pandas as pd
import torch

from torch.utils.data import DataLoader

import config
from dataset import BirdSoundDataset
from model import BirdSoundCNN


# 1. Device configuration
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))


# 2. Create class mapping
train_df = pd.read_csv(
    os.path.join(config.PATH_RESULTS, "train_segments.csv")
)

classes = sorted(train_df["primary_label"].unique())

class_to_idx = {
    class_name: index
    for index, class_name in enumerate(classes)
}

num_classes = len(class_to_idx)

print("Number of classes:", num_classes)


# 3. Create dataset
train_dataset = BirdSoundDataset(
    csv_path=os.path.join(config.PATH_RESULTS, "train_segments.csv"),
    class_to_idx=class_to_idx,
    max_segments_per_recording=32
)

train_loader = DataLoader(
    train_dataset,
    batch_size=16,
    shuffle=True,
    num_workers=0
)


# 4. Initialize model
model = BirdSoundCNN(num_classes=num_classes).to(device)

print("\nModel initialized successfully!")


# 5. Get one batch
mel_specs, labels = next(iter(train_loader))

mel_specs = mel_specs.to(device)
labels = labels.to(device)

print("\nInput shape:", mel_specs.shape)
print("Labels shape:", labels.shape)


# 6. Forward pass
outputs = model(mel_specs)

print("\nOutput shape:", outputs.shape)


# 7. Calculate loss
criterion = torch.nn.CrossEntropyLoss()

loss = criterion(outputs, labels)

print("Loss:", loss.item())
print("Is loss finite:", torch.isfinite(loss).item())
