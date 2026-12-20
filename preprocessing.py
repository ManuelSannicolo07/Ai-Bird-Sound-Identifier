import os
import numpy as np
import pandas as pd
import soundfile as sf
import librosa

import config

def segment_audio(audio, sample_rate, segment_duration=5, overlap=0.5):

    segment_samples = int(segment_duration * sample_rate)
    hop_samples = int(segment_samples * (1 - overlap))

    segments = []
    start = 0

    while start < len(audio):

        end = start + segment_samples
        segment = audio[start:end]

        # Add zero-padding to incomplete segments
        if len(segment) < segment_samples:
            segment = np.pad(
                segment,
                (0, segment_samples - len(segment))
            )

        segments.append({
            "audio": segment.astype(np.float32),
            "start_time": start / sample_rate,
            "end_time": min(end / sample_rate, len(audio) / sample_rate)
        })

        # Stop when the recording is fully covered
        if end >= len(audio):
            break

        start += hop_samples

    return segments


def generate_segments_metadata(df: pd.DataFrame, segment_duration=5, overlap=0.5):

    metadata = []

    for i, row in df.iterrows():

        duration = row["duration"]

        hop_duration = segment_duration * (1 - overlap)

        start = 0

        while start < duration:

            end = start + segment_duration

            metadata.append({
                "filename": row["filename"],
                "primary_label": row["primary_label"],
                "start_time": start,
                "end_time": min(end, duration)
            })

            if end >= duration:
                break

            start += hop_duration

        if (i + 1) % 1000 == 0:
            print(f"Processed {i + 1}/{len(df)} recordings")

    return pd.DataFrame(metadata)


def extract_mel_spectrogram(
    filename,
    start_time,
    segment_duration=config.SEGMENT_DURATION,
    n_fft=config.N_FFT,
    hop_length=config.HOP_LENGTH,
    n_mels= config.N_MELS
):
    # Audio path
    audio_path = os.path.join(
        config.PATH_TRAIN_AUDIO,
        filename
    )

    sample_rate = config.SAMPLE_RATE # 32000
    segment_samples = int(segment_duration * sample_rate)

    # Convert time into samples
    start_sample = int(start_time * sample_rate)

    # Read only the required audio segment
    audio, _ = sf.read(
        audio_path,
        start=start_sample,
        frames=segment_samples,
        dtype="float32"
    )

    # Pad if the segment is shorter than 5 seconds
    if len(audio) < segment_samples:
        audio = np.pad(
            audio,
            (0, segment_samples - len(audio))
        )

    # Generate Mel Spectrogram
    mel_spec = librosa.feature.melspectrogram(
        y=audio,
        sr=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        fmin=0,
        fmax=sample_rate // 2
    )

    # Convert power spectrogram to decibels
    mel_spec_db = librosa.power_to_db(
        mel_spec,
        ref=np.max
    )

    return mel_spec_db.astype(np.float32)