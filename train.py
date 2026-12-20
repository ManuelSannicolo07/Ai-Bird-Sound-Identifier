
import os
import torch
import pandas as pd

from torch.utils.data import DataLoader
from torch import nn
from torch.optim import Adam
from sklearn.metrics import f1_score, accuracy_score
from tqdm.auto import tqdm

import config
from dataset import BirdSoundDataset
from model import BirdSoundCNN


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BATCH_SIZE = 32
EPOCHS = 5
LEARNING_RATE = 0.001
MAX_SEGMENTS_PER_RECORDING = 32

TRAIN_CSV = "/kaggle/input/datasets/manuelsannicol/bird-recognizer-prepared-metadata/train_segments.csv"
VAL_CSV = "/kaggle/input/datasets/manuelsannicol/bird-recognizer-prepared-metadata/val_segments.csv"

os.makedirs(config.PATH_MODELS, exist_ok=True)


# --------------------------------------------------
# 2. Class mapping
# --------------------------------------------------

train_df = pd.read_csv(TRAIN_CSV)

classes = sorted(train_df["primary_label"].unique())

class_to_idx = {
    class_name: index
    for index, class_name in enumerate(classes)
}

num_classes = len(class_to_idx)

print("Device:", DEVICE)
print("Number of classes:", num_classes)


# --------------------------------------------------
# 3. Dataset and DataLoader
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

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=2,
    pin_memory=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=2,
    pin_memory=True
)


# --------------------------------------------------
# 4. Model, loss and optimizer
# --------------------------------------------------

model = BirdSoundCNN(num_classes=num_classes).to(DEVICE)

criterion = nn.CrossEntropyLoss()

optimizer = Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# --------------------------------------------------
# 5. Training loop
# --------------------------------------------------

best_val_f1 = 0.0

for epoch in range(EPOCHS):

    print(f"\nEpoch {epoch + 1}/{EPOCHS}")

    # Update dynamic segment sampling
    train_dataset.set_epoch(epoch)

    model.train()

    train_loss = 0.0
    train_predictions = []
    train_targets = []

    progress_bar = tqdm(train_loader, desc="Training")

    for mel_specs, labels in progress_bar:

        mel_specs = mel_specs.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)

        optimizer.zero_grad()

        outputs = model(mel_specs)

        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        train_loss += loss.item()

        predictions = outputs.argmax(dim=1)

        train_predictions.extend(predictions.cpu().numpy())
        train_targets.extend(labels.cpu().numpy())

        progress_bar.set_postfix(loss=loss.item())

    train_loss /= len(train_loader)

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


    # --------------------------------------------------
    # 6. Validation
    # --------------------------------------------------

    model.eval()

    val_loss = 0.0
    val_predictions = []
    val_targets = []

    with torch.no_grad():

        progress_bar = tqdm(val_loader, desc="Validation")

        for mel_specs, labels in progress_bar:

            mel_specs = mel_specs.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)

            outputs = model(mel_specs)

            loss = criterion(outputs, labels)

            val_loss += loss.item()

            predictions = outputs.argmax(dim=1)

            val_predictions.extend(predictions.cpu().numpy())
            val_targets.extend(labels.cpu().numpy())

    val_loss /= len(val_loader)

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


    # --------------------------------------------------
    # 7. Results
    # --------------------------------------------------

    print(f"\nTraining Loss:   {train_loss:.4f}")
    print(f"Training Accuracy: {train_accuracy:.4f}")
    print(f"Training Macro F1: {train_f1:.4f}")

    print(f"\nValidation Loss: {val_loss:.4f}")
    print(f"Validation Accuracy: {val_accuracy:.4f}")
    print(f"Validation Macro F1: {val_f1:.4f}")


    # --------------------------------------------------
    # 8. Save best model
    # --------------------------------------------------

    if val_f1 > best_val_f1:

        best_val_f1 = val_f1

        checkpoint = {
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "class_to_idx": class_to_idx,
            "val_f1": val_f1,
            "val_accuracy": val_accuracy
        }

        torch.save(
            checkpoint,
            os.path.join(config.PATH_MODELS, "best_model.pth")
        )

        print("Best model saved!")

print("\nTraining completed!")
print("Best validation Macro F1:", best_val_f1)
