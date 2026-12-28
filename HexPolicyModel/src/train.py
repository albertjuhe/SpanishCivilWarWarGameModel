from load_data import loadData
from pathlib import Path
from build_tirada_tensor import buildTiradaTensor
from embedding import TensorsWarGame
from hex_encoder import HexEncoder

def main():
    tensorsWarGame = None
    for ruta in Path("../data").iterdir():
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

    modelo = HexEncoder()
    output = modelo(tirada[0][0])
    print(output.shape)

if __name__ == "__main__":
    main()