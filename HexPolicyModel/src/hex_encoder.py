import torch
import torch.nn as nn

class HexEncoder(torch.nn.Module):
    def __init__(self, feature_input=99, hidden_class=64, output=64):
        super(HexEncoder, self).__init__()
        self.mlp = nn.Sequential(
            nn.Linear(feature_input,hidden_class),
            nn.ReLU(),
            nn.Linear(hidden_class,output),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.mlp(x)
