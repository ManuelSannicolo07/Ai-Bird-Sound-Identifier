import os

if os.path.exists("/kaggle/input"):

    # Kaggle environment
    PATH_DATASET = "/kaggle/input/birdclef-2025"

    PROJECT_DIR = "/kaggle/working/bird_recognizer"

else:

    # Local environment
    PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

    PATH_DATASET = r"C:\Users\Utente\.cache\kagglehub\competitions\birdclef-2025"

PATH_TRAIN_CSV = os.path.join(PATH_DATASET, "train.csv")
PATH_TRAIN_AUDIO = os.path.join(PATH_DATASET, "train_audio")

PATH_RESULTS = os.path.join(PROJECT_DIR, "results")
PATH_PLOTS = os.path.join(PROJECT_DIR, "plots")
PATH_SEGMENTS = os.path.join(PROJECT_DIR, "segments")

for path in [PATH_RESULTS, PATH_PLOTS, PATH_SEGMENTS]:
    os.makedirs(path, exist_ok=True)