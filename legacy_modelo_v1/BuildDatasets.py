import random
from torch.utils.data import TensorDataset

def buildDatasets(x,y,partidas, train_ratio, val_ratio):
    nombres = sorted(set(partidas))
    random.Random(42).shuffle(nombres)

    n = len(nombres)
    n_train = int(n * train_ratio) # 70% train
    n_val = int(n * val_ratio) # 20% validation

    # Separem per partides
    partidas_train = set(nombres[:n_train])
    partidas_val = set(nombres[n_train:n_train + n_val])
    partidas_test = set(nombres[n_train + n_val:])

    # guardem index de pasos qeu correcpon a la partida assignada al set
    idx_train = [i for i, nombre in enumerate(partidas) if nombre in partidas_train]
    idx_val = [i for i, nombre in enumerate(partidas) if nombre in partidas_val]
    idx_test = [i for i, nombre in enumerate(partidas) if nombre in partidas_test]

    # creem els tensors abm la parella pasos - resultat
    train_dataset = TensorDataset(x[idx_train], y[idx_train])
    val_dataset = TensorDataset(x[idx_val], y[idx_val])
    test_dataset = TensorDataset(x[idx_test], y[idx_test])

    return train_dataset, val_dataset, test_dataset