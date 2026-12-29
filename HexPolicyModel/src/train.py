from load_data import loadData
from pathlib import Path
from build_tirada_tensor import buildTiradaTensor
from embedding import TensorsWarGame
from hex_encoder import HexEncoder
from action_encoder import ActionEncoder
from cross_attention import CrossAttention
import torch


def main():
    DIMENSION_CONTEXTO = 64
    tensorsWarGame = None
    for ruta in Path("../data").iterdir():
        if ruta.is_file() and ruta.name == "CAMP_2026-12-28T21-38-16_227034.jsonl":
            with open(ruta, "r", encoding="utf-8") as archivo:
                dataset = loadData(archivo.name)
                if tensorsWarGame is None:
                    tensorsWarGame = TensorsWarGame(
                        dataset[0].vocab_ficha,
                        dataset[0].vocab_terreno
                    )
                    tensorsWarGame.requires_grad_(False)
                    tirada, legal_movements, origenes, destinos, etiquetas = buildTiradaTensor(dataset, tensorsWarGame)

                # output_tirada = hex_encoder(tirada[0][0])
                # print(output_tirada.shape)
                # action_encoder = ActionEncoder()
                # output_legal_movements = action_encoder(legal_movements[0])
                # print(output_legal_movements.shape)

    hex_encoder = HexEncoder()
    action_encoder = ActionEncoder()
    cross_attention = CrossAttention(DIMENSION_CONTEXTO)

    contexto = []
    for i, (paso, resultado) in enumerate(tirada):
        if etiquetas[i] < 0 or legal_movements[i].shape[0] == 0:
            continue

        output_paso = hex_encoder(paso)  # (1571, 99)
        output_legal_movements = action_encoder(legal_movements[i])
        contexto.append(cross_attention(output_paso,output_legal_movements))

    print("Contexto paso", len(contexto))

if __name__ == "__main__":
    main()
