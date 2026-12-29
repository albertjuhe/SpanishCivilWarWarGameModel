from load_data import loadData
from pathlib import Path
from build_tirada_tensor import buildTiradaTensor
from embedding import TensorsWarGame
from hex_encoder import HexEncoder
from action_encoder import ActionEncoder


def main():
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

                # modelo = HexEncoder()
                # output_tirada = modelo(tirada[0][0])
                # print(output_tirada.shape)

                # modelo_legal = ActionEncoder()
                # output_legal_movements = modelo_legal(legal_movements[0])
                # print(output_legal_movements.shape)

if __name__ == "__main__":
    main()
