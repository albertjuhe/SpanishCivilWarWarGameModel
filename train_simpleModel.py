from LoadData import loadData
from BuildTiradaTensor import buildTiradaTensor
from pathlib import Path
import torch
import torch.nn as nn
from simpleModel import SimpleModel
import random
from torch.utils.data import DataLoader, TensorDataset
from BuildDatasets import buildDatasets
from embedding import TensorsWarGame
import copy

def main():
    BATCH_SIZE = 32
    TRAIN_RATIO = 0.7
    VALIDATE_RATIO = 0.2

    best_state = None
    Path("models").mkdir(exist_ok=True)

    torch.manual_seed(42)
    todos = []  # cada elemento: vector_paso.flatten()  (9009,)
    etiquetas = []  # cada elemento: paso.resultado (0 o 1)
    partidas = []

    tensorsWarGame = None
    for ruta in Path("data").iterdir():
        if ruta.is_file():
            with open(ruta, "r", encoding="utf-8") as archivo:
                dataset = loadData(archivo.name)
                if tensorsWarGame is None:
                    tensorsWarGame = TensorsWarGame(
                        dataset[0].vocab_ficha,
                        dataset[0].vocab_terreno
                    )
                    tensorsWarGame.requires_grad_(False)
                tirada = buildTiradaTensor(dataset, tensorsWarGame)
                for vector_paso, resultado in tirada:
                    todos.append(vector_paso) # preparem entrada del mlp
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
    simpleModel = SimpleModel(x.shape[2], 64 , 1)
    loss_function = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(simpleModel.parameters(), lr=1e-3)

    # Creem els dataloaders
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    best_epoch = 0
    best_loss_media =  float("inf")
    sin_mejora = 0
    patience = 6

    print("Start Training")
    for epoch in range(1,61):
        simpleModel.train()
        loss_acc = 0
        num_estados = 0
        aciertos = 0
        total = 0
        for xb,yb in train_loader:
            optimizer.zero_grad()  # 1. Limpiar gradientes anteriores
            out = simpleModel(xb)  # 2. Forward: (4, 18) -> (4, 10)
            loss = loss_function(out, yb)  # 3. Calcular pérdida
            loss.backward()  # 4. Calcular gradientes
            optimizer.step()  # 5. Actualizar pesos
            loss_acc += loss.item() * len(xb)
            aciertos += ((out > 0).float() == yb).sum().item()
            total += len(xb)

        train_loss = loss_acc / total
        train_acc = aciertos / total

        simpleModel.eval()
        val_loss = 0.0
        val_aciertos = 0
        val_total = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                out = simpleModel(xb)
                val_loss += loss_function(out, yb).item() * len(xb)
                val_aciertos += ((out > 0).float() == yb).sum().item()
                val_total += len(xb)
        val_loss_media = val_loss / val_total
        val_acc_media = val_aciertos / val_total

        if val_loss_media < best_loss_media:
            best_loss_media = val_loss_media
            best_epoch = epoch
            sin_mejora = 0
            best_state = copy.deepcopy(simpleModel.state_dict())
            torch.save({
                "state_dict": best_state,
                "input_layers": x.shape[2],
                "out_features": 64,
                "output_classes": 1,
            }, "./models/SimpleModel.pth")
        else:
            sin_mejora += 1

        if sin_mejora >= patience:
            print("Stop Training because of patiente")
            break

        print(f"Época {epoch} | train loss {train_loss:.4f} acc {train_acc:.4f} | "
              f"val loss {val_loss / val_total:.4f} acc {val_aciertos / val_total:.4f}")
    print(f"Best epoch {best_epoch} | best acc {best_loss_media:.4f}")
    print("Training finished")

    print("Start Testing")
    ckpt = torch.load("./models/SimpleModel.pth")
    model = SimpleModel(ckpt["input_layers"], ckpt["out_features"], ckpt["output_classes"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    test_loss = 0.0
    test_aciertos = 0
    test_total = 0
    with torch.no_grad():
        for xb, yb in test_loader:
            out = simpleModel(xb)
            test_loss += loss_function(out, yb).item() * len(xb)
            test_aciertos += ((out > 0).float() == yb).sum().item()
            test_total += len(xb)
    print(f"TEST | loss {test_loss / test_total:.4f} acc {test_aciertos / test_total:.4f}")

if __name__ == "__main__":
    main()