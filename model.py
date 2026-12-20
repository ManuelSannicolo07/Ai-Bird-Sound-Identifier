import torch
import torch.nn as nn

class BirdSoundCNN(nn.Module):
    
    def __init__(self, num_classes = 206):
        super().__init__()
        
        self.features = nn.Sequential(
            
            # Convolutional Block 1
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            
            # Convolutional Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Convolutional Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2)
   
        )
        
        self.global_pool = nn.AdaptiveAvgPool2d((1,1))
        
        self.classifier = nn.Linear(128, num_classes)
        
    
    def forward(self, x):
        x = self.features(x)
        x = self.global_pool(x)
        x = torch.flatten(x, start_dim=1)
        x = self.classifier(x)
        
        return x