import os
import soundfile as sf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import librosa.display

import config
import preprocessing


filename = "blhpar1/iNat34452.ogg"


audio_path = os.path.join(config.PATH_TRAIN_AUDIO, filename)


audio, sample_rate = sf.read(audio_path)

segments = preprocessing.segment_audio(
    audio,
    sample_rate,
    segment_duration= config.SEGMENT_DURATION,
    overlap= config.OVERLAP
)


# print("Original audio duration:", len(audio) / sample_rate)
# print("Number of segments:", len(segments))
# print("Segment shape:", segments[0].shape)
# print("Segment duration:", len(segments[0]) / sample_rate)

metadata = []

for i, segment in enumerate(segments):
    segment_filename = f"segment_{i}.npy"
    
    segment_path = os.path.join(config.PATH_SEGMENTS, segment_filename)
    
    np.save(segment_path, segment["audio"])
    
    metadata.append({
        "filename": filename,
        "segment_filename": segment_filename,
        "start_time": segment["start_time"],
        "end_time": segment["end_time"]
    })
    
    print(
        f"Segment {i + 1}:",
        segment["start_time"],
        "-",
        segment["end_time"],
        "| Shape:",
        segment["audio"].shape,
        "| Type:",
        segment["audio"].dtype
    )
    
    
segments_df = pd.DataFrame(metadata)
segments_df.to_csv(
    os.path.join(config.PATH_RESULTS, "segments_metadata.csv"),
    index=False
)


    
print(segments_df)
print("Total segments:", len(segments))


""" 
We will segment each audio directly during training in order to avoid using massive memory space
"""


# Load training segments metadata
train_df = pd.read_csv(
    os.path.join(config.PATH_RESULTS, "train_segments.csv")
)

# Select one segment
row = train_df.iloc[0]

mel_spec = preprocessing.extract_mel_spectrogram(
    filename=row["filename"],
    start_time=row["start_time"]
)

print("Mel spectrogram shape:", mel_spec.shape)
print("Data type:", mel_spec.dtype)
print("Minimum value:", mel_spec.min())
print("Maximum value:", mel_spec.max())

# Visualization
plt.figure(figsize=(12, 5))

librosa.display.specshow(
    mel_spec,
    sr=32000,
    hop_length=320,
    x_axis="time",
    y_axis="mel"
)

plt.colorbar(format="%+2.0f dB")
plt.title("Mel Spectrogram")

plt.tight_layout()
plt.show()