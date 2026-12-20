import pandas as pd
import torch
from torch.utils.data import Dataset

import preprocessing


class BirdSoundDataset(Dataset):
    def __init__(self, csv_path, class_to_idx):
        self.df = pd.read_csv(csv_path)
        self.class_to_idx = class_to_idx
        
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, index):
        row = self.df.iloc[index]
        
        #extract MEL spectogram
        mel_spec = preprocessing.extract_mel_spectrogram(
            filename= row["filename"],
            start_time= row["start_time"]
        ) 
        
        #convert to PyTorch tensor
        mel_spec = torch.from_numpy(mel_spec).float()
        
        # Add channel dimension
        mel_spec = mel_spec.unsqueeze(0)
        
        #Convert special label into intefer
        label = self.class_to_idx[row["primary_label"]]
        label = torch.tensor(label, dtype = torch.long)
        
        return mel_spec, label
    
    
        