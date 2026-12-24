import os

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
KAGGLE_INPUT = "/kaggle/input"

# ==================================================
# DATASET PATHS
# ==================================================

_possible_dataset_paths = [
    os.path.join(KAGGLE_INPUT, "competitions", "birdclef-2025"),
    os.path.join(KAGGLE_INPUT, "birdclef-2025"),
]

PATH_DATASET = os.environ.get("BIRD_DATASET_PATH")

if PATH_DATASET is None:
    for path in _possible_dataset_paths:
        if os.path.isdir(os.path.join(path, "train_audio")):
            PATH_DATASET = path
            break

if PATH_DATASET is None:
    raise FileNotFoundError(
        "BirdCLEF dataset not found. "
        "Check that the dataset is attached to Kaggle."
    )

PATH_TRAIN_CSV = os.path.join(PATH_DATASET, "train.csv")
PATH_TRAIN_AUDIO = os.path.join(PATH_DATASET, "train_audio")

# ==================================================
# PREPARED METADATA
# ==================================================

PATH_METADATA = os.environ.get(
    "BIRD_METADATA_PATH",
    os.path.join(
        KAGGLE_INPUT,
        "datasets",
        "manuelsannicol",
        "bird-recognizer-prepared-metadata"
    )
)

PATH_TRAIN_SEGMENTS = os.path.join(
    PATH_METADATA,
    "train_segments.csv"
)

PATH_VAL_SEGMENTS = os.path.join(
    PATH_METADATA,
    "val_segments.csv"
)

# ==================================================
# OUTPUT DIRECTORIES
# ==================================================
PATH_EVALUATION = os.path.join(PROJECT_DIR, "evaluation")
PATH_RESULTS = os.path.join(PATH_EVALUATION, "results")
PATH_PLOTS = os.path.join(PATH_EVALUATION, "plots")
PATH_SEGMENTS = os.path.join(PATH_EVALUATION, "segments")
PATH_MODELS = os.path.join(PROJECT_DIR, "models")

for path in [
    PATH_RESULTS,
    PATH_PLOTS,
    PATH_SEGMENTS,
    PATH_MODELS
]:
    os.makedirs(path, exist_ok=True)

# ==================================================
# AUDIO PREPROCESSING
# ==================================================

SAMPLE_RATE = 32000
SEGMENT_DURATION = 5

N_FFT = 1024
HOP_LENGTH = 320
N_MELS = 128

FMIN = 0
FMAX = SAMPLE_RATE // 2

OVERLAP = 0.5

# ==================================================
# TRAINING
# ==================================================

BATCH_SIZE = 32
EPOCHS = 5

LEARNING_RATE = 0.001

MAX_SEGMENTS_PER_RECORDING = 32

NUM_WORKERS = 4

USE_AMP = True

# Save a checkpoint every N training batches.
CHECKPOINT_EVERY_N_BATCHES = 250

SEED = 42