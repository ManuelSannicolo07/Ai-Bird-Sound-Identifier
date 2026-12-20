import os
import pandas as pd
import numpy as np
import soundfile as sf
import librosa
import librosa.display
import matplotlib.pyplot as plt
from IPython.display import Audio, display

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

# audio_metadata = []

# for i, file in enumerate(df["filename"], start = 1):
    
#     audio_path = os.path.join(config.PATH_TRAIN_AUDIO, file)
    
#     # read audio metadata
#     info = sf.info(audio_path)
    
#     #file size 
#     file_size = os.path.getsize(audio_path) / (1024 ** 2) # in MB
    
#     audio_metadata.append({
#         "filename": file,
#         "sample_rate": info.samplerate,
#         "duration": info.duration,
#         "channels": info.channels,
#         "file_size_mb": file_size
#     })
    
#     print(f"{i / len(df["filename"]) * 100}%done")
    

# # Convert metadata into a DataFrame
# audio_metadata = pd.DataFrame(audio_metadata)

# print("\nAudio Metadata Summary:")
# print(audio_metadata.describe())

# print("\nSample Rate Distribution:")
# print(audio_metadata["sample_rate"].value_counts())

# print("\nChannel Distribution:")
# print(audio_metadata["channels"].value_counts())



# # AUDIO DURATION DISTRIBUTION

# plt.figure(figsize=(10, 5))
# plt.hist(audio_metadata["duration"], bins=50, edgecolor="black")
# plt.title("Audio Duration Distribution")
# plt.xlabel("Duration (seconds)")
# plt.ylabel("Number of recordings")
# plt.grid(axis="y", alpha=0.3)
# plt.tight_layout()
# plt.savefig(
#     os.path.join(config.PATH_PLOTS, "duration_distribution.png"),
#     dpi=300,
#     bbox_inches="tight"
# )


# # SAMPLE RATE DISTRIBUTION

# plt.figure(figsize=(8, 5))
# audio_metadata["sample_rate"].value_counts().sort_index().plot(
#     kind="bar",
#     edgecolor="black"
# )
# plt.title("Sample Rate Distribution")
# plt.xlabel("Sample Rate (Hz)")
# plt.ylabel("Number of recordings")
# plt.tight_layout()
# plt.savefig(
#     os.path.join(config.PATH_PLOTS, "sample_rate_distribution.png"),
#     dpi=300,
#     bbox_inches="tight"
# )

# # CHANNEL DISTRIBUTION

# plt.figure(figsize=(6, 4))
# audio_metadata["channels"].value_counts().plot(
#     kind="bar",
#     edgecolor="black"
# )
# plt.title("Audio Channel Distribution")
# plt.xlabel("Number of Channels")
# plt.ylabel("Number of recordings")
# plt.tight_layout()
# plt.savefig(
#     os.path.join(config.PATH_PLOTS, "channel_distribution.png"),
#     dpi=300,
#     bbox_inches="tight"
# )






# # WAVEFORM VISUALIZATION

# # Load one audio recording
# audio_path = os.path.join(
#     config.PATH_TRAIN_AUDIO,
#     df["filename"].iloc[0]
# )

# audio, sample_rate = sf.read(audio_path)

# # Limit visualization to the first 30 seconds
# max_duration = 30
# audio_segment = audio[:int(max_duration * sample_rate)]

# # Generate time axis
# time = np.arange(len(audio_segment)) / sample_rate

# # Plot waveform
# plt.figure(figsize=(14, 4))
# plt.plot(time, audio_segment, linewidth=0.5)

# plt.title("Audio Waveform")
# plt.xlabel("Time (seconds)")
# plt.ylabel("Amplitude")
# plt.grid(alpha=0.3)
# plt.tight_layout()
# plt.savefig(
#     os.path.join(config.PATH_PLOTS, "waveform.png"),
#     dpi=300,
#     bbox_inches="tight"
# )

# plt.close()


# # SPECTROGRAM VISUALIZATION

# # Compute Short-Time Fourier Transform
# D = librosa.stft(audio_segment)

# # Convert amplitude to decibels
# D_db = librosa.amplitude_to_db(np.abs(D), ref=np.max)

# # Plot spectrogram
# plt.figure(figsize=(14, 5))

# librosa.display.specshow(
#     D_db,
#     sr=sample_rate,
#     x_axis="time",
#     y_axis="hz"
# )

# plt.colorbar(format="%+2.0f dB")
# plt.title("Audio Spectrogram")
# plt.xlabel("Time (seconds)")
# plt.ylabel("Frequency (Hz)")
# plt.tight_layout()
# plt.savefig(
#     os.path.join(config.PATH_PLOTS, "spectogram.png"),
#     dpi=300,
#     bbox_inches="tight"
# )

# plt.close()


# # MEL SPECTROGRAM VISUALIZATION

# # Compute Mel Spectrogram
# mel_spec = librosa.feature.melspectrogram(
#     y=audio_segment,
#     sr=sample_rate,
#     n_mels=128,
#     fmax=sample_rate // 2
# )

# # Convert power to decibels
# mel_spec_db = librosa.power_to_db(
#     mel_spec,
#     ref=np.max
# )

# # Plot Mel Spectrogram
# plt.figure(figsize=(14, 5))

# librosa.display.specshow(
#     mel_spec_db,
#     sr=sample_rate,
#     x_axis="time",
#     y_axis="mel"
# )

# plt.colorbar(format="%+2.0f dB")
# plt.title("Mel Spectrogram")
# plt.xlabel("Time (seconds)")
# plt.ylabel("Mel Frequency")
# plt.tight_layout()
# plt.savefig(
#     os.path.join(config.PATH_PLOTS, "mel.png"),
#     dpi=300,
#     bbox_inches="tight"
# )

# plt.close()



#=================================================
# Audio Quality Analysis
#=================================================


# # creation of audio_quality.csv


# audio_quality_data = []

# for i, file in enumerate(df["filename"], start=1):

#     audio_path = os.path.join(config.PATH_TRAIN_AUDIO, file)

#     audio, sample_rate = sf.read(audio_path)

#     # RMS
#     rms = np.sqrt(np.mean(audio ** 2))
#     rms_db = 20 * np.log10(rms + 1e-10)

#     # Peak Amplitude
#     peak_amplitude = np.max(np.abs(audio))
#     peak_db = 20 * np.log10(peak_amplitude + 1e-10)

#     # Silence Detection
#     intervals = librosa.effects.split(audio, top_db=30)

#     non_silent_samples = sum(
#         end - start for start, end in intervals
#     )

#     non_silent_duration = non_silent_samples / sample_rate

#     total_duration = len(audio) / sample_rate
#     silence_duration = total_duration - non_silent_duration
#     silence_percentage = (silence_duration / total_duration) * 100

#     # Store results
#     audio_quality_data.append({
#         "filename": file,
#         "rms": rms,
#         "rms_db": rms_db,
#         "peak_amplitude": peak_amplitude,
#         "peak_db": peak_db,
#         "total_duration": total_duration,
#         "non_silent_duration": non_silent_duration,
#         "silence_duration": silence_duration,
#         "silence_percentage": silence_percentage
#     })

#     if i % 1000 == 0:
#         print(f"Processed {i}/{len(df)} recordings")

# # Convert to DataFrame
# audio_quality_df = pd.DataFrame(audio_quality_data)

# print(audio_quality_df.head())
# print(audio_quality_df.describe())



# audio_quality_df.to_csv(
#     os.path.join(config.PATH_RESULTS, "audio_quality.csv"),
#     index=False
# )


audio_quality_df = pd.read_csv(
    os.path.join(config.PATH_RESULTS, "audio_quality.csv")
)

print(audio_quality_df.head())
print(audio_quality_df.describe())

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

#RMS
axes[0,0].hist(audio_quality_df["rms_db"], bins = 50)
axes[0,0].set_title("RMS distribution")
axes[0,0].set_xlabel("RMS (db)")
axes[0,0].set_ylabel("n Recordings")

#Peak
axes[0, 1].hist(audio_quality_df["peak_db"], bins=50)
axes[0, 1].set_title("Peak amplitude distribution")
axes[0, 1].set_xlabel("Peak (dB)")


# Silence percentage
axes[1, 0].hist(audio_quality_df["silence_percentage"], bins=50)
axes[1, 0].set_title("Silence percentage distribution")
axes[1, 0].set_xlabel("Silence (%)")

# Duration
axes[1, 1].hist(audio_quality_df["total_duration"], bins=50)
axes[1, 1].set_title("Audio duration distribution")
axes[1, 1].set_xlabel("Duration (seconds)")

plt.tight_layout()
plt.savefig(
    os.path.join(config.PATH_PLOTS, "audio_quality_distributions.png"),
    dpi=300,
    bbox_inches="tight"
)
# plt.show()


# find recordings with most silence duration 
print("Highest silence percentage:")
print(
    audio_quality_df.nlargest(10, "silence_percentage")[
        ["filename", "silence_percentage", "rms_db", "total_duration"]
    ]
)
'''
    Some recordings have almost 100% of silence !!!
'''


print("\nLowest RMS:")
print(
    audio_quality_df.nsmallest(10, "rms_db")[
        ["filename", "rms_db", "silence_percentage"]
    ]
)

print("\nLongest recordings:")
print(
    audio_quality_df.nlargest(10, "total_duration")[
        ["filename", "total_duration"]
    ]
)




def inspect_audio(filename, max_duration=60):
    audio_path = os.path.join(config.PATH_TRAIN_AUDIO, filename)

    audio, sample_rate = sf.read(audio_path)

    # Limitiamo la visualizzazione ai primi max_duration secondi
    audio_segment = audio[:int(max_duration * sample_rate)]

    time = np.arange(len(audio_segment)) / sample_rate

    fig, axes = plt.subplots(2, 1, figsize=(14, 7))

    # Waveform
    axes[0].plot(time, audio_segment, linewidth=0.5)
    axes[0].set_title(f"Waveform: {filename}")
    axes[0].set_xlabel("Time (seconds)")
    axes[0].set_ylabel("Amplitude")

    # Spectrogram
    D = librosa.stft(audio_segment)
    D_db = librosa.amplitude_to_db(np.abs(D), ref=np.max)

    librosa.display.specshow(
        D_db,
        sr=sample_rate,
        x_axis="time",
        y_axis="hz",
        ax=axes[1]
    )

    axes[1].set_title("Spectrogram")

    plt.tight_layout()
    plt.show()
    
# inspect_audio("blhpar1/iNat34452.ogg") # might be problematic, we need to do more analysis
# inspect_audio("whtdov/iNat208216.ogg")
# inspect_audio("yercac1/XC245490.ogg")

# analysis of first audio 

filename = "blhpar1/iNat34452.ogg"

audio_path = os.path.join(config.PATH_TRAIN_AUDIO, filename)
audio, sample_rate = sf.read(audio_path)

plt.figure(figsize=(14, 4))
plt.plot(np.arange(len(audio)) / sample_rate, audio, linewidth=0.5)

plt.title("Detailed waveform")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")

plt.ylim(-0.05, 0.05)
plt.grid()
# plt.show()

print("Maximum amplitude:", np.max(np.abs(audio)))
print("Minimum amplitude:", np.min(audio))
print("Standard deviation:", np.std(audio))
print("RMS:", np.sqrt(np.mean(audio ** 2)))


#=================================================
# Audio Segmentation
#=================================================

import preprocessing

segments = preprocessing.segment_audio(
    audio,
    sample_rate,
    segment_duration=config.SEGMENT_DURATION,
    overlap=config.OVERLAP
)



