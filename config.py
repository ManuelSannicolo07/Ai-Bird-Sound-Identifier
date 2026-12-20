import os
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

PATH_DATASET = r"C:\Users\Utente\.cache\kagglehub\competitions\birdclef-2025"
PATH_TRAIN_CSV= f"{PATH_DATASET}/train.csv"
PATH_TAXONOMY_CSV= f"{PATH_DATASET}/taxonomy.csv"
PATH_TRAIN_AUDIO = os.path.join(PATH_DATASET, "train_audio")

PATH_PLOTS = os.path.join(PROJECT_DIR, "plots")
PATH_RESULTS = os.path.join(PROJECT_DIR, "results")
PATH_SEGMENTS = os.path.join(PROJECT_DIR, "segments")

SEGMENT_DURATION = 5
OVERLAP = 0.5
N_FFT = 1024
HOP_LENGTH = 320
N_MELS = 128
SAMPLE_RATE = 32000 # every sample uses a frequence of 32K



# execute file to create directories
os.makedirs(PATH_SEGMENTS, exist_ok=True)
os.makedirs(PATH_PLOTS, exist_ok=True)
os.makedirs(PATH_RESULTS, exist_ok=True)