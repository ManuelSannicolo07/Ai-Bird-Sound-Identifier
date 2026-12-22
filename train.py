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


# ==================================================
# CONFIGURATION
# ==================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

BATCH_SIZE = config.BATCH_SIZE
EPOCHS = config.EPOCHS
LEARNING_RATE = config.LEARNING_RATE

MAX_SEGMENTS_PER_RECORDING = (
    config.MAX_SEGMENTS_PER_RECORDING
)

NUM_WORKERS = config.NUM_WORKERS

USE_AMP = (
    config.USE_AMP and DEVICE.type == "cuda"
)

CHECKPOINT_EVERY_N_BATCHES = (
    config.CHECKPOINT_EVERY_N_BATCHES
)

SEED = config.SEED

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


train_loss = 0.0
train_batch_count = 0

# ==================================================
# REPRODUCIBILITY
# ==================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

if DEVICE.type == "cuda":
    torch.backends.cudnn.benchmark = True


# ==================================================
# ENVIRONMENT
# ==================================================

print("=" * 60)
print("BIRD SOUND RECOGNIZER")
print("=" * 60)

print("Device:", DEVICE)

if torch.cuda.is_available():

    print("GPU:", torch.cuda.get_device_name(0))

    print(
        "Number of GPUs:",
        torch.cuda.device_count()
    )

print("AMP enabled:", USE_AMP)

print("Training CSV:", TRAIN_CSV)
print("Validation CSV:", VAL_CSV)

if not os.path.isfile(TRAIN_CSV):
    raise FileNotFoundError(TRAIN_CSV)

if not os.path.isfile(VAL_CSV):
    raise FileNotFoundError(VAL_CSV)

if not os.path.isdir(config.PATH_TRAIN_AUDIO):
    raise FileNotFoundError(config.PATH_TRAIN_AUDIO)


# ==================================================
# DATA
# ==================================================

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


# ==================================================
# DATASETS
# ==================================================

train_dataset = BirdSoundDataset(
    csv_path=TRAIN_CSV,
    class_to_idx=class_to_idx,
    max_segments_per_recording=MAX_SEGMENTS_PER_RECORDING,
    seed=SEED
)

val_dataset = BirdSoundDataset(
    csv_path=VAL_CSV,
    class_to_idx=class_to_idx
)

print("\nTraining samples:", len(train_dataset))
print("Validation samples:", len(val_dataset))


# ==================================================
# MODEL
# ==================================================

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


# ==================================================
# CHECKPOINT FUNCTIONS
# ==================================================

def save_checkpoint(
    epoch,
    next_batch,
    best_val_f1,
    train_loss=None,
    val_loss=None,
    val_accuracy=None,
    val_f1=None
):

    checkpoint = {
        "epoch": epoch,
        "next_batch": next_batch,

        "model_state_dict": model.state_dict(),

        "optimizer_state_dict": optimizer.state_dict(),

        "scaler_state_dict": scaler.state_dict(),

        "class_to_idx": class_to_idx,

        "best_val_f1": best_val_f1,

        "train_loss": train_loss,

        "val_loss": val_loss,

        "val_accuracy": val_accuracy,

        "val_f1": val_f1
    }

    temporary_path = LATEST_CHECKPOINT + ".tmp"

    torch.save(
        checkpoint,
        temporary_path
    )

    os.replace(
        temporary_path,
        LATEST_CHECKPOINT
    )


def load_checkpoint():

    if not os.path.isfile(LATEST_CHECKPOINT):
        return 0, 0, 0.0

    print("\nCheckpoint found!")
    print("Loading:", LATEST_CHECKPOINT)

    checkpoint = torch.load(
        LATEST_CHECKPOINT,
        map_location=DEVICE,
        weights_only=False
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    optimizer.load_state_dict(
        checkpoint["optimizer_state_dict"]
    )

    if "scaler_state_dict" in checkpoint:
        scaler.load_state_dict(
            checkpoint["scaler_state_dict"]
        )

    # Check that the saved classes match the current dataset.
    saved_classes = checkpoint.get("class_to_idx")

    if saved_classes != class_to_idx:
        raise ValueError(
            "Checkpoint classes do not match the current dataset."
        )

    best_f1 = checkpoint.get(
        "best_val_f1",
        0.0
    )

    # New checkpoint format
    if "next_batch" in checkpoint:

        start_epoch = checkpoint["epoch"]
        start_batch = checkpoint["next_batch"]

    else:

        # Compatibility with the previous end-of-epoch format.
        start_epoch = checkpoint["epoch"]
        start_batch = 0

    print("Resuming from epoch:", start_epoch + 1)
    print("Resuming from batch:", start_batch)

    return start_epoch, start_batch, best_f1


# ==================================================
# LOAD CHECKPOINT
# ==================================================

start_epoch, start_batch, best_val_f1 = load_checkpoint()


# ==================================================
# TRAINING
# ==================================================

print("\nStarting training...")

for epoch in range(start_epoch, EPOCHS):

    print("\n" + "=" * 60)
    print(f"Epoch {epoch + 1}/{EPOCHS}")
    print("=" * 60)

    # Select the same segments for this epoch,
    # including when resuming from a checkpoint.
    train_dataset.set_epoch(epoch)

    model.train()

    # --------------------------------------------------
    # Deterministic shuffle
    # --------------------------------------------------

    generator = torch.Generator()

    generator.manual_seed(SEED + epoch)

    indices = torch.randperm(
        len(train_dataset),
        generator=generator
    ).tolist()

    total_batches = (
        len(indices) + BATCH_SIZE - 1
    ) // BATCH_SIZE

    # Skip batches already completed before interruption.
    remaining_indices = indices[
        start_batch * BATCH_SIZE:
    ]

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        sampler=remaining_indices,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE.type == "cuda"),
        persistent_workers=False
    )

    print("Total batches:", total_batches)
    print("Starting from batch:", start_batch)

    train_loss = 0.0
    train_batch_count = 0


    train_predictions = []
    train_targets = []

    # --------------------------------------------------
    # Training batches
    # --------------------------------------------------

    progress_bar = tqdm(
        train_loader,
        desc="Training"
    )

    for local_batch_idx, (mel_specs, labels) in enumerate(
        progress_bar
    ):

        batch_idx = start_batch + local_batch_idx

        mel_specs = mel_specs.to(
            DEVICE,
            non_blocking=True
        )

        labels = labels.to(
            DEVICE,
            non_blocking=True
        )

        optimizer.zero_grad(
            set_to_none=True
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

        scaler.scale(loss).backward()

        scaler.step(optimizer)

        scaler.update()

        train_loss += loss.detach().item()
        train_batch_count += 1

        predictions = outputs.argmax(dim=1)

        train_predictions.append(
            predictions.detach().cpu()
        )

        train_targets.append(
            labels.detach().cpu()
        )

        progress_bar.set_postfix(
            loss=f"{loss.item():.4f}"
        )

        next_batch = batch_idx + 1

        # --------------------------------------------------
        # Periodic checkpoint
        # --------------------------------------------------

        if (
            next_batch % CHECKPOINT_EVERY_N_BATCHES == 0
            or next_batch == total_batches
        ):

            save_checkpoint(
                epoch=epoch,
                next_batch=next_batch,
                best_val_f1=best_val_f1
            )

            print(
                f"\nCheckpoint saved "
                f"(epoch {epoch + 1}, batch {next_batch})"
            )

    # --------------------------------------------------
    # Training metrics
    # --------------------------------------------------

    if train_predictions:

        train_predictions = torch.cat(
            train_predictions
        ).numpy()

        train_targets = torch.cat(
            train_targets
        ).numpy()

        train_loss /= max(train_batch_count, 1)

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

        print("\nTraining results:")
        print(f"Loss:     {train_loss:.4f}")
        print(f"Accuracy: {train_accuracy:.4f}")
        print(f"Macro F1: {train_f1:.4f}")

    else:

        print(
            "\nTraining batches already completed. "
            "Proceeding to validation."
        )

        train_loss = None

    # ==================================================
    # VALIDATION
    # ==================================================

    model.eval()

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE.type == "cuda"),
        persistent_workers=False
    )

    val_loss = 0.0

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

            val_loss += loss.detach().item()

            predictions = outputs.argmax(dim=1)

            val_predictions.append(
                predictions.cpu()
            )

            val_targets.append(
                labels.cpu()
            )

    val_loss /= len(val_loader)

    val_predictions = torch.cat(
        val_predictions
    ).numpy()

    val_targets = torch.cat(
        val_targets
    ).numpy()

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

    # ==================================================
    # RESULTS
    # ==================================================

    print("\nValidation results:")

    print(f"Loss:     {val_loss:.4f}")
    print(f"Accuracy: {val_accuracy:.4f}")
    print(f"Macro F1: {val_f1:.4f}")

    # ==================================================
    # BEST MODEL
    # ==================================================

    if val_f1 > best_val_f1:

        best_val_f1 = val_f1

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "class_to_idx": class_to_idx,
                "val_f1": val_f1,
                "epoch": epoch + 1
            },
            BEST_MODEL
        )

        print("\nBest model updated!")

    print(
        "\nBest validation Macro F1:",
        best_val_f1
    )

    # ==================================================
    # END-OF-EPOCH CHECKPOINT
    # ==================================================

    # epoch + 1 means the next epoch to start.
    save_checkpoint(
        epoch=epoch + 1,
        next_batch=0,
        best_val_f1=best_val_f1,
        train_loss=train_loss,
        val_loss=val_loss,
        val_accuracy=val_accuracy,
        val_f1=val_f1
    )

    print("\nEpoch checkpoint saved.")
    
    # Reset batch counter for the next epoch
    start_batch = 0


# ==================================================
# TRAINING COMPLETED
# ==================================================

print("\n" + "=" * 60)
print("TRAINING COMPLETED!")
print("=" * 60)

print("Best validation Macro F1:", best_val_f1)
print("Best model:", BEST_MODEL)
print("Latest checkpoint:", LATEST_CHECKPOINT)