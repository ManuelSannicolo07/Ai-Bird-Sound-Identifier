import os
from dotenv import load_dotenv

# Load environment variables from .env
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(PROJECT_DIR, ".env"))

KAGGLE_INPUT = "/kaggle/input"

# ==================================================
# DATASET PATHS
# ==================================================

_possible_dataset_paths = [
    os.path.join(KAGGLE_INPUT, "competitions", "birdclef-2025"),
    os.path.join(KAGGLE_INPUT, "birdclef-2025"),
]

PATH_DATASET = os.environ.get("BIRD_DATASET_PATH")

# If no environment variable is defined, search Kaggle paths.
if not PATH_DATASET:
    for path in _possible_dataset_paths:
        if os.path.isdir(os.path.join(path, "train_audio")):
            PATH_DATASET = path
            break

if not PATH_DATASET or not os.path.isdir(
    os.path.join(PATH_DATASET, "train_audio")
):
    raise FileNotFoundError(
        "BirdCLEF dataset not found. "
        "Check BIRD_DATASET_PATH in your .env file "
        "or verify that the dataset is attached to Kaggle."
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



# ==================================================
# OUTPUT DIRECTORIES
# ==================================================

PATH_EVALUATION = os.path.join(PROJECT_DIR, "evaluation")
PATH_RESULTS = os.path.join(PATH_EVALUATION, "results")
PATH_PLOTS = os.path.join(PATH_EVALUATION, "plots")
PATH_SEGMENTS = os.path.join(PATH_EVALUATION, "segments")
PATH_MODELS = os.path.join(PROJECT_DIR, "models")


PATH_TRAIN_SEGMENTS = os.path.join(
    PATH_RESULTS,
    "train_segments.csv"
)

PATH_VAL_SEGMENTS = os.path.join(
    PATH_RESULTS,
    "val_segments.csv"
)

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

CHECKPOINT_EVERY_N_BATCHES = 250

SEED = 42
