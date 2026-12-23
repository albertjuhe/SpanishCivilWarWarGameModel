import torch.nn as nn
import torch


class SimpleModel(torch.nn.Module):
    def __init__(self, input_layers, out_features, output_classes):
        super(SimpleModel, self).__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_layers, out_features=out_features),
            nn.ReLU(),
            nn.Linear(out_features, output_classes),
        )

    def forward(self, x):
        output = self.mlp(x)

        return output