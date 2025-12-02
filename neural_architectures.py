import torch
import torch.nn as nn

class IDSModel(nn.Module):
    def __init__(self, input_size):
        super(IDSModel, self).__init__()
        
        self.layers = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),
            
            nn.Linear(64, 32),
            nn.ReLU(),
            
            nn.Linear(32, 2)
        )

    def forward(self, x):
        return self.layers(x)