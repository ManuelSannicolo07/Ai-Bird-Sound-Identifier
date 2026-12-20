import os

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

if os.path.exists("/kaggle/input/competitions/birdclef-2025"):
    PATH_DATASET = "/kaggle/input/competitions/birdclef-2025"
else:
    PATH_DATASET = r"C:\Users\Utente\.cache\kagglehub\competitions\birdclef-2025"

PATH_TRAIN_CSV = os.path.join(PATH_DATASET, "train.csv")
PATH_TRAIN_AUDIO = os.path.join(PATH_DATASET, "train_audio")

PATH_RESULTS = os.path.join(PROJECT_DIR, "results")
PATH_PLOTS = os.path.join(PROJECT_DIR, "plots")
PATH_SEGMENTS = os.path.join(PROJECT_DIR, "segments")
PATH_MODELS = os.path.join(PROJECT_DIR, "models")

# Audio preprocessing configuration

SAMPLE_RATE = 32000
SEGMENT_DURATION = 5

N_FFT = 1024
HOP_LENGTH = 320
N_MELS = 128

FMIN = 0
FMAX = SAMPLE_RATE // 2

OVERLAP = 0.5

for path in [PATH_RESULTS, PATH_PLOTS, PATH_SEGMENTS, PATH_MODELS]:
    os.makedirs(path, exist_ok=True)