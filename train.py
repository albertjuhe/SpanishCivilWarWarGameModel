from LoadData import loadData
from BuildTiradaTensor import buildTiradaTensor
from pathlib import Path
import torch
import torch.nn as nn
from simpleModel import SimpleModel
import random
from torch.utils.data import DataLoader, TensorDataset
from BuildDatasets import buildDatasets

def main():
    BATCH_SIZE = 32
    TRAIN_RATIO = 0.7
    VALIDATE_RATIO = 0.2

    todos = []  # cada elemento: vector_paso.flatten()  (9009,)
    etiquetas = []  # cada elemento: paso.resultado (0 o 1)
    partidas = []

    for ruta in Path("data").iterdir():
        if ruta.is_file():
            with open(ruta, "r", encoding="utf-8") as archivo:
                dataset = loadData(archivo.name)
                tirada = buildTiradaTensor(dataset)
                for vector_paso, resultado in tirada:
                    todos.append(vector_paso.flatten()) # preparem entrada del mlp
                    etiquetas.append(resultado)
                    partidas.append(ruta.name)

    x = torch.stack(todos)
    y = torch.tensor(etiquetas, dtype=torch.float32).unsqueeze(1)
    print("X:", x.shape)
    print("y:", y.shape, y.dtype)
    print("partidas:", len(set(partidas)))

    # Creem els datasets
    train_dataset,val_dataset, test_dataset = buildDatasets(x,y,partidas, train_ratio=TRAIN_RATIO, val_ratio=VALIDATE_RATIO)

    print("train:", len(train_dataset))
    print("validation:", len(val_dataset))
    print("test:", len(test_dataset))

    # Definim un model simple d'entrenament
    simpleModel = SimpleModel(x.shape[1], 32 , 1)
    loss_function = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(simpleModel.parameters(), lr=1e-2)

    # Creem els dataloaders
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    print("Start Training")
    num_estados = 0
    for epoch in range(1,6):
        simpleModel.train()
        loss_acc = 0
        for x,y in train_loader:
            optimizer.zero_grad()  # 1. Limpiar gradientes anteriores
            out = simpleModel(x)  # 2. Forward: (4, 18) -> (4, 10)
            loss = loss_function(out, y)  # 3. Calcular pérdida
            loss.backward()  # 4. Calcular gradientes
            optimizer.step()  # 5. Actualizar pesos
            loss_acc += loss.item() * len(x)
            num_estados += len(x)
        print(f"Época {epoch} | loss media: {loss_acc / num_estados:.4f}")
    print("Training finished")

if __name__ == "__main__":
    main()