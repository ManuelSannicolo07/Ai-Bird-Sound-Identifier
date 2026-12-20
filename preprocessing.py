import os
from functools import lru_cache

import numpy as np
import pandas as pd
import soundfile as sf
import librosa

import config


def segment_audio(
    audio,
    sample_rate,
    segment_duration=5,
    overlap=0.5
):

    segment_samples = int(segment_duration * sample_rate)
    hop_samples = int(segment_samples * (1 - overlap))

    segments = []
    start = 0

    while start < len(audio):

        end = start + segment_samples
        segment = audio[start:end]

        if len(segment) < segment_samples:

            segment = np.pad(
                segment,
                (0, segment_samples - len(segment))
            )

        segments.append({
            "audio": segment.astype(np.float32),
            "start_time": start / sample_rate,
            "end_time": min(
                end / sample_rate,
                len(audio) / sample_rate
            )
        })

        if end >= len(audio):
            break

        start += hop_samples

    return segments


def generate_segments_metadata(
    df: pd.DataFrame,
    segment_duration=5,
    overlap=0.5
):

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
            print(
                f"Processed {i + 1}/{len(df)} recordings"
            )

    return pd.DataFrame(metadata)


# Cache audio sample rates.
# Each DataLoader worker has its own cache.
@lru_cache(maxsize=4096)
def get_audio_sample_rate(audio_path):

    return sf.info(audio_path).samplerate


def extract_mel_spectrogram(
    filename,
    start_time,
    segment_duration=config.SEGMENT_DURATION,
    n_fft=config.N_FFT,
    hop_length=config.HOP_LENGTH,
    n_mels=config.N_MELS
):

    # ==================================================
    # 1. Audio path
    # ==================================================

    audio_path = os.path.join(
        config.PATH_TRAIN_AUDIO,
        filename
    )

    if not os.path.isfile(audio_path):

        raise FileNotFoundError(
            f"Audio file not found: {audio_path}"
        )

    # ==================================================
    # 2. Read audio
    # ==================================================

    original_sample_rate = get_audio_sample_rate(
        audio_path
    )

    start_sample = int(
        start_time * original_sample_rate
    )

    segment_samples = int(
        segment_duration * original_sample_rate
    )

    audio, _ = sf.read(
        audio_path,
        start=start_sample,
        frames=segment_samples,
        dtype="float32"
    )

    # ==================================================
    # 3. Stereo to mono
    # ==================================================

    if audio.ndim == 2:
        audio = np.mean(audio, axis=1)

    # ==================================================
    # 4. Resampling
    # ==================================================

    if original_sample_rate != config.SAMPLE_RATE:

        audio = librosa.resample(
            audio,
            orig_sr=original_sample_rate,
            target_sr=config.SAMPLE_RATE
        )

    audio = audio.astype(np.float32)

    # ==================================================
    # 5. Fixed segment length
    # ==================================================

    target_samples = int(
        segment_duration * config.SAMPLE_RATE
    )

    if len(audio) < target_samples:

        audio = np.pad(
            audio,
            (0, target_samples - len(audio))
        )

    else:

        audio = audio[:target_samples]

    # ==================================================
    # 6. Mel Spectrogram
    # ==================================================

    mel_spec = librosa.feature.melspectrogram(
        y=audio,
        sr=config.SAMPLE_RATE,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        fmin=config.FMIN,
        fmax=config.FMAX
    )

    # ==================================================
    # 7. Convert to decibels
    # ==================================================

    mel_spec_db = librosa.power_to_db(
        mel_spec,
        ref=np.max
    )

    return mel_spec_db.astype(np.float32)