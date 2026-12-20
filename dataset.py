import pandas as pd
import torch

from torch.utils.data import Dataset

import preprocessing


class BirdSoundDataset(Dataset):

    def __init__(
        self,
        csv_path,
        class_to_idx,
        max_segments_per_recording=None,
        seed=42
    ):

        self.full_df = pd.read_csv(csv_path)

        self.class_to_idx = class_to_idx

        self.max_segments_per_recording = (
            max_segments_per_recording
        )

        self.seed = seed

        self.df = self.full_df.copy()

        if self.full_df.empty:
            raise ValueError(
                f"Dataset is empty: {csv_path}"
            )

        # Sample segments if required
        if self.max_segments_per_recording is not None:
            self.set_epoch(0)

        # Check labels
        unknown_labels = (
            set(self.full_df["primary_label"].unique())
            - set(self.class_to_idx.keys())
        )

        if unknown_labels:
            raise ValueError(
                f"Unknown labels found: {unknown_labels}"
            )

    def set_epoch(self, epoch):

        if self.max_segments_per_recording is None:
            return

        sampled_groups = []

        for _, group in self.full_df.groupby(
            "filename",
            sort=False
        ):

            n = min(
                len(group),
                self.max_segments_per_recording
            )

            sampled_group = group.sample(
                n=n,
                random_state=self.seed + epoch
            )

            sampled_groups.append(sampled_group)

        self.df = pd.concat(
            sampled_groups,
            ignore_index=True
        )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):

        row = self.df.iloc[index]

        mel_spec = preprocessing.extract_mel_spectrogram(
            filename=row["filename"],
            start_time=float(row["start_time"])
        )

        mel_spec = torch.from_numpy(
            mel_spec
        ).float()

        # Shape: [1, 128, 501]
        mel_spec = mel_spec.unsqueeze(0)

        label = self.class_to_idx[
            row["primary_label"]
        ]

        label = torch.tensor(
            label,
            dtype=torch.long
        )

        return mel_spec, label