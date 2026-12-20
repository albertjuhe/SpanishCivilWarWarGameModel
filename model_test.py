import torch.nn as nn
from modelo_base import TablasEmbeddings
from modeloBatallas import BattleModeloBatalla
import torch


def coordenadas():
    coords_raw = torch.tensor([
        [0.0, 0.0],  # hex 0 -> (0, 0)
        [1.0, 1.0],  # hex 1 -> (1, 1)
        [2.0, 0.0],  # hex 2 -> (2, 0)
        [1.0, 2.0],  # hex 3 -> (1, 2)
    ], dtype=torch.float32)
    coords_qr = coords_raw / 10.0

    return coords_qr

def calculoEmbedingTerrenoFicha():
    DIMENSION_EMBEDING = 4
    tablaEmbeddings = TablasEmbeddings(DIMENSION_EMBEDING)

    id_terreno = torch.tensor([0, 1, 2, 1], dtype=torch.long)  # hex 0: llanura, hex 1: montaña
    # ficha
    ids_ficha = torch.tensor([
        [1, 13, 13],  # hex 0: Columna (1) + 2 vacíos
        [0, 5, 13],
        [13, 13, 13],
        [0, 2, 10],  # hex 1: Infantería (0) + Ingenieros (5) + vacío
    ], dtype=torch.long)
    # tiene pieza - evitem valor quan no hi ha ficha
    existe_ficha = torch.tensor([
        [1, 0, 0],
        [1, 1, 0],
        [0, 0, 0],
        [1, 1, 1]
    ]
    )
    v_terreno, v_ficha = tablaEmbeddings(id_terreno, ids_ficha, existe_ficha)
    resume_ficha = v_ficha.sum(dim=1)

    return v_terreno, resume_ficha


def main():
    # Con 2x2 hexágonos - coordenadas
    coords_qr = coordenadas()

    # terreno y ficha embedding
    v_terreno, resume_ficha = calculoEmbedingTerrenoFicha()

    # 1 valor por cada uno de los 4 hexágonos -> shape (4,)
    # 1 propio, -1 enemigo, 0 neutral
    bando_hex = torch.tensor([1.0, 1.0, 0.0, -1.0], dtype=torch.float32)

    #  4 hexágonos x 7 flags (1.0 = activo, 0.0 = inactivo) -> shape (4, 7)
    flags_hex = torch.tensor([
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],  # hex 0: ciudad + carretera
        [0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0],  # hex 1: fortificación + río
        [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # hex 2: puerto
        [0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0],  # hex 3: aeródromo + puente + carretera
    ], dtype=torch.float32)

    print("coords_raw", coords_qr.shape)
    print("v_terreno", v_terreno.shape)
    print("resume_ficha", resume_ficha.shape)
    print("bando_hex", bando_hex.unsqueeze(-1).shape)
    print("flags_hex", flags_hex.shape)

    # construimos el vector de un hexagono
    x_hex = torch.cat(
        [coords_qr, v_terreno, resume_ficha, bando_hex.unsqueeze(-1), flags_hex],
        dim=1
    )
    print(x_hex.shape)

    battle_model = BattleModeloBatalla(18,32, 10)

    peso_antes = battle_model.mlp[0].weight.detach().clone()
    out = battle_model(x_hex)

    optimizer = torch.optim.Adam(battle_model.parameters(), lr=1e-3)
    labels = torch.randint(low=0, high=10, size=(4,), dtype=torch.long)
    loss_function = battle_model.criterion
    loss = loss_function(out, labels)
    battle_model.zero_grad()
    loss.backward()
    optimizer.step()
    peso_despues = battle_model.mlp[0].weight.detach()

    print("Forma de salida:", out.shape)
    print("Loss:           ", loss.item())
    print("¿Cambiaron los pesos?:", not torch.equal(peso_antes, peso_despues))
    print("Diferencia máxima:   ", (peso_despues - peso_antes).abs().max().item())


if __name__ == "__main__":
    main()
