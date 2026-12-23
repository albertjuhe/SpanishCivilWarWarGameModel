import torch.nn as nn
import torch


class SimpleModel(torch.nn.Module):
    def __init__(self, input_layers, out_features, output_classes):
        super(SimpleModel, self).__init__()
        self.hex_mlp = nn.Sequential(
            nn.Linear(input_layers, out_features),
            nn.ReLU(),
        )
        self.head = nn.Linear(out_features, output_classes)

    def forward(self, x):
        # - Entra un batch: (32, 91, 99).
        # - El Linear(99, 32) procesa cada hexágono (los 91) de cada paso del batch, compartiendo pesos.
        # - Genera h de forma (32, 91, 32).
        # - Hace la media de los 91 hexágonos → (32, 32).
        # - Y head lo lleva a (32, 1).
        h = self.hex_mlp(x)  # (batch, 91, out_features)
        pooled = h.mean(dim=1)  # (batch, out_features)
        return self.head(pooled)  # (batch, output_classes)
