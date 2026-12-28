import torch
import torch.nn as nn

class ActionEncoder(nn.Module):
    def __init__(self,feature_input=16, hidden_class=64, output=64):
        super(ActionEncoder, self).__init__()
        self.mlp = nn.Sequential(
            nn.Linear(feature_input, hidden_class),
            nn.ReLU(),
            nn.Linear(hidden_class, output),
        )

    def forward(self, x):
        return self.mlp(x)