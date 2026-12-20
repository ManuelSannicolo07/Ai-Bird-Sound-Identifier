import os
import random

import numpy as np
import pandas as pd
import torch

from torch import nn
from torch.optim import Adam
from torch.utils.data import DataLoader

from sklearn.metrics import f1_score, accuracy_score
from tqdm.auto import tqdm

import config

from dataset import BirdSoundDataset
from model import BirdSoundCNN


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

BATCH_SIZE = 32
EPOCHS = 5
LEARNING_RATE = 0.001

MAX_SEGMENTS_PER_RECORDING = 32

NUM_WORKERS = 4

USE_AMP = DEVICE.type == "cuda"

TRAIN_CSV = config.PATH_TRAIN_SEGMENTS
VAL_CSV = config.PATH_VAL_SEGMENTS

os.makedirs(config.PATH_MODELS, exist_ok=True)

LATEST_CHECKPOINT = os.path.join(
    config.PATH_MODELS,
    "latest_checkpoint.pth"
)

BEST_MODEL = os.path.join(
    config.PATH_MODELS,
    "best_model.pth"
)


# --------------------------------------------------
# 2. Reproducibility
# --------------------------------------------------

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# --------------------------------------------------
# 3. Check environment
# --------------------------------------------------

print("Device:", DEVICE)

if torch.cuda.is_available():

    print("GPU:", torch.cuda.get_device_name(0))

    print(
        "Number of GPUs:",
        torch.cuda.device_count()
    )

print("Training CSV:", TRAIN_CSV)
print("Validation CSV:", VAL_CSV)

if not os.path.isfile(TRAIN_CSV):
    raise FileNotFoundError(TRAIN_CSV)

if not os.path.isfile(VAL_CSV):
    raise FileNotFoundError(VAL_CSV)

if not os.path.isdir(config.PATH_TRAIN_AUDIO):
    raise FileNotFoundError(config.PATH_TRAIN_AUDIO)


# --------------------------------------------------
# 4. Class mapping
# --------------------------------------------------

train_df = pd.read_csv(TRAIN_CSV)
val_df = pd.read_csv(VAL_CSV)

classes = sorted(
    train_df["primary_label"].unique()
)

class_to_idx = {
    class_name: index
    for index, class_name in enumerate(classes)
}

num_classes = len(class_to_idx)

print("\nNumber of classes:", num_classes)

missing_classes = (
    set(classes)
    - set(val_df["primary_label"].unique())
)

print(
    "Classes missing in validation:",
    len(missing_classes)
)


# --------------------------------------------------
# 5. Dataset
# --------------------------------------------------

train_dataset = BirdSoundDataset(
    csv_path=TRAIN_CSV,
    class_to_idx=class_to_idx,
    max_segments_per_recording=MAX_SEGMENTS_PER_RECORDING
)

val_dataset = BirdSoundDataset(
    csv_path=VAL_CSV,
    class_to_idx=class_to_idx
)

print("\nTraining samples:", len(train_dataset))
print("Validation samples:", len(val_dataset))


# --------------------------------------------------
# 6. DataLoader
# --------------------------------------------------

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=True,
    persistent_workers=False
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=True,
    persistent_workers=False
)


# --------------------------------------------------
# 7. Model
# --------------------------------------------------

model = BirdSoundCNN(
    num_classes=num_classes
).to(DEVICE)

criterion = nn.CrossEntropyLoss()

optimizer = Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

scaler = torch.amp.GradScaler(
    "cuda",
    enabled=USE_AMP
)


# --------------------------------------------------
# 8. Training configuration
# --------------------------------------------------

best_val_f1 = 0.0

print("\nStarting training...")


# --------------------------------------------------
# 9. Training loop
# --------------------------------------------------

for epoch in range(EPOCHS):

    print(f"\n{'=' * 50}")
    print(f"Epoch {epoch + 1}/{EPOCHS}")
    print(f"{'=' * 50}")

    # Update dynamic sampling
    train_dataset.set_epoch(epoch)

    # ----------------------------------------------
    # Training
    # ----------------------------------------------

    model.train()

    train_loss = torch.zeros(
        1,
        device=DEVICE
    )

    train_predictions = []
    train_targets = []

    progress_bar = tqdm(
        train_loader,
        desc="Training"
    )

    for mel_specs, labels in progress_bar:

        mel_specs = mel_specs.to(
            DEVICE,
            non_blocking=True
        )

        labels = labels.to(
            DEVICE,
            non_blocking=True
        )

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type=DEVICE.type,
            dtype=torch.float16,
            enabled=USE_AMP
        ):

            outputs = model(mel_specs)

            loss = criterion(
                outputs,
                labels
            )

        scaler.scale(loss).backward()

        scaler.step(optimizer)

        scaler.update()

        train_loss += loss.detach()

        predictions = outputs.argmax(dim=1)

        train_predictions.append(
            predictions.detach()
        )

        train_targets.append(
            labels.detach()
        )

    train_loss = (
        train_loss / len(train_loader)
    ).item()

    train_predictions = torch.cat(
        train_predictions
    ).cpu().numpy()

    train_targets = torch.cat(
        train_targets
    ).cpu().numpy()

    train_accuracy = accuracy_score(
        train_targets,
        train_predictions
    )

    train_f1 = f1_score(
        train_targets,
        train_predictions,
        average="macro",
        zero_division=0
    )

    # ----------------------------------------------
    # Validation
    # ----------------------------------------------

    model.eval()

    val_loss = torch.zeros(
        1,
        device=DEVICE
    )

    val_predictions = []
    val_targets = []

    with torch.no_grad():

        progress_bar = tqdm(
            val_loader,
            desc="Validation"
        )

        for mel_specs, labels in progress_bar:

            mel_specs = mel_specs.to(
                DEVICE,
                non_blocking=True
            )

            labels = labels.to(
                DEVICE,
                non_blocking=True
            )

            with torch.autocast(
                device_type=DEVICE.type,
                dtype=torch.float16,
                enabled=USE_AMP
            ):

                outputs = model(mel_specs)

                loss = criterion(
                    outputs,
                    labels
                )

            val_loss += loss.detach()

            predictions = outputs.argmax(dim=1)

            val_predictions.append(
                predictions.detach()
            )

            val_targets.append(
                labels.detach()
            )

    val_loss = (
        val_loss / len(val_loader)
    ).item()

    val_predictions = torch.cat(
        val_predictions
    ).cpu().numpy()

    val_targets = torch.cat(
        val_targets
    ).cpu().numpy()

    val_accuracy = accuracy_score(
        val_targets,
        val_predictions
    )

    val_f1 = f1_score(
        val_targets,
        val_predictions,
        average="macro",
        zero_division=0
    )

    # ----------------------------------------------
    # Results
    # ----------------------------------------------

    print("\nTraining results:")
    print(f"Loss:     {train_loss:.4f}")
    print(f"Accuracy: {train_accuracy:.4f}")
    print(f"Macro F1: {train_f1:.4f}")

    print("\nValidation results:")
    print(f"Loss:     {val_loss:.4f}")
    print(f"Accuracy: {val_accuracy:.4f}")
    print(f"Macro F1: {val_f1:.4f}")

    # ----------------------------------------------
    # Checkpoint
    # ----------------------------------------------

    checkpoint = {
        "epoch": epoch + 1,

        "model_state_dict": model.state_dict(),

        "optimizer_state_dict": optimizer.state_dict(),

        "scaler_state_dict": scaler.state_dict(),

        "class_to_idx": class_to_idx,

        "train_loss": train_loss,
        "train_accuracy": train_accuracy,
        "train_f1": train_f1,

        "val_loss": val_loss,
        "val_accuracy": val_accuracy,
        "val_f1": val_f1,

        "best_val_f1": max(best_val_f1, val_f1)
    }

    # Save latest checkpoint
    torch.save(
        checkpoint,
        LATEST_CHECKPOINT
    )

    print("\nLatest checkpoint saved.")

    # Save best model
    if val_f1 > best_val_f1:

        best_val_f1 = val_f1

        torch.save(
            checkpoint,
            BEST_MODEL
        )

        print("Best model updated!")

    print("\nBest validation Macro F1:", best_val_f1)


# --------------------------------------------------
# 10. Training completed
# --------------------------------------------------

print("\nTraining completed!")

print(
    "Best validation Macro F1:",
    best_val_f1
)

print("Best model:", BEST_MODEL)
print("Latest checkpoint:", LATEST_CHECKPOINT)