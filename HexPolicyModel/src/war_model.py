from torch import nn


class WarModel(nn.Module):
    def __init__(self, input_features=64, hidden_layers=64, output_features=64):
        super(WarModel, self).__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_features, hidden_layers),
            nn.ReLU(),
            nn.Linear(hidden_layers, output_features),
        )

    def forward(self, x):
        return self.mlp(x)