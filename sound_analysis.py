import os
import pandas as pd
import numpy as np
import soundfile as sf
import librosa
import librosa.display
import matplotlib.pyplot as plt

import config

df = pd.read_csv(config.PATH_TRAIN_CSV)
#=================================================
# First audio
#=================================================

# audio_path = os.path.join(config.PATH_TRAIN_AUDIO, df["filename"].iloc[0]) #first audio
# audio, sample_rate = sf.read(audio_path)

# audio_shape = audio.shape
# n_samples = len(audio)
# duration = n_samples / sample_rate
# # Audio information
# print("Sample rate:", sample_rate)
# print("Audio shape:", audio_shape)
# print("Number of samples:", n_samples)
# print("Duration:", duration)

#=================================================
# General
#=================================================

audio_metadata = []

for i, file in enumerate(df["filename"], start = 1):
    
    audio_path = os.path.join(config.PATH_TRAIN_AUDIO, file)
    
    # read audio metadata
    info = sf.info(audio_path)
    
    #file size 
    file_size = os.path.getsize(audio_path) / (1024 ** 2) # in MB
    
    audio_metadata.append({
        "filename": file,
        "sample_rate": info.samplerate,
        "duration": info.duration,
        "channels": info.channels,
        "file_size_mb": file_size
    })
    
    print(f"{i / len(df["filename"]) * 100}%done")
    

# Convert metadata into a DataFrame
audio_metadata = pd.DataFrame(audio_metadata)

print("\nAudio Metadata Summary:")
print(audio_metadata.describe())

print("\nSample Rate Distribution:")
print(audio_metadata["sample_rate"].value_counts())

print("\nChannel Distribution:")
print(audio_metadata["channels"].value_counts())



# AUDIO DURATION DISTRIBUTION

plt.figure(figsize=(10, 5))
plt.hist(audio_metadata["duration"], bins=50, edgecolor="black")
plt.title("Audio Duration Distribution")
plt.xlabel("Duration (seconds)")
plt.ylabel("Number of recordings")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(
    os.path.join(config.PATH_PLOTS, "duration_distribution.png"),
    dpi=300,
    bbox_inches="tight"
)


# SAMPLE RATE DISTRIBUTION

plt.figure(figsize=(8, 5))
audio_metadata["sample_rate"].value_counts().sort_index().plot(
    kind="bar",
    edgecolor="black"
)
plt.title("Sample Rate Distribution")
plt.xlabel("Sample Rate (Hz)")
plt.ylabel("Number of recordings")
plt.tight_layout()
plt.savefig(
    os.path.join(config.PATH_PLOTS, "sample_rate_distribution.png"),
    dpi=300,
    bbox_inches="tight"
)

# CHANNEL DISTRIBUTION

plt.figure(figsize=(6, 4))
audio_metadata["channels"].value_counts().plot(
    kind="bar",
    edgecolor="black"
)
plt.title("Audio Channel Distribution")
plt.xlabel("Number of Channels")
plt.ylabel("Number of recordings")
plt.tight_layout()
plt.savefig(
    os.path.join(config.PATH_PLOTS, "channel_distribution.png"),
    dpi=300,
    bbox_inches="tight"
)






# WAVEFORM VISUALIZATION

# Load one audio recording
audio_path = os.path.join(
    config.PATH_TRAIN_AUDIO,
    df["filename"].iloc[0]
)

audio, sample_rate = sf.read(audio_path)

# Limit visualization to the first 30 seconds
max_duration = 30
audio_segment = audio[:int(max_duration * sample_rate)]

# Generate time axis
time = np.arange(len(audio_segment)) / sample_rate

# Plot waveform
plt.figure(figsize=(14, 4))
plt.plot(time, audio_segment, linewidth=0.5)

plt.title("Audio Waveform")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(
    os.path.join(config.PATH_PLOTS, "waveform.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# SPECTROGRAM VISUALIZATION

# Compute Short-Time Fourier Transform
D = librosa.stft(audio_segment)

# Convert amplitude to decibels
D_db = librosa.amplitude_to_db(np.abs(D), ref=np.max)

# Plot spectrogram
plt.figure(figsize=(14, 5))

librosa.display.specshow(
    D_db,
    sr=sample_rate,
    x_axis="time",
    y_axis="hz"
)

plt.colorbar(format="%+2.0f dB")
plt.title("Audio Spectrogram")
plt.xlabel("Time (seconds)")
plt.ylabel("Frequency (Hz)")
plt.tight_layout()
plt.savefig(
    os.path.join(config.PATH_PLOTS, "spectogram.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# MEL SPECTROGRAM VISUALIZATION

# Compute Mel Spectrogram
mel_spec = librosa.feature.melspectrogram(
    y=audio_segment,
    sr=sample_rate,
    n_mels=128,
    fmax=sample_rate // 2
)

# Convert power to decibels
mel_spec_db = librosa.power_to_db(
    mel_spec,
    ref=np.max
)

# Plot Mel Spectrogram
plt.figure(figsize=(14, 5))

librosa.display.specshow(
    mel_spec_db,
    sr=sample_rate,
    x_axis="time",
    y_axis="mel"
)

plt.colorbar(format="%+2.0f dB")
plt.title("Mel Spectrogram")
plt.xlabel("Time (seconds)")
plt.ylabel("Mel Frequency")
plt.tight_layout()
plt.savefig(
    os.path.join(config.PATH_PLOTS, "mel.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.close()