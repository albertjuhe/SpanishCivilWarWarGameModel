import torch.nn as nn
import torch


class BattleModeloBatalla(torch.nn.Module):
    def __init__(self, input_layers, out_features, output_classes):
        super(BattleModeloBatalla, self).__init__()
        self.criterion =  nn.NLLLoss()
        self.mlp = nn.Sequential(
            nn.Linear(input_layers, out_features=out_features),
            nn.ReLU(),
            nn.Linear(out_features, output_classes),
            nn.LogSoftmax(dim=1)
        )

    def forward(self, x):
        x = self.mlp(x)

        return x