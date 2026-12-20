from embedding import TensorsWarGame
from LoadData import loadData
import torch

def main():
    dataset = loadData()
    paso = dataset[0].pasos[0]

    # Posem la informacion geenral per crear el s embedings
    tensorsWarGame = TensorsWarGame(dataset[0].vocab_ficha, dataset[0].vocab_terreno)

    ## Start Vectores de entrenamiento
    coord_qr = tensorsWarGame.tensorCoordNormalize(dataset[0].coord_qr_norm)

    v_terreno, resume_ficha_cada_casilla = tensorsWarGame.tensorTerrenoFicha(dataset[0].id_terreno,paso.ids_ficha,paso.existe_ficha)

    bando_por_casilla = tensorsWarGame.tensorBandoEnCadaCasilla(paso.bando_hex)

    elementos_en_cada_casilla = tensorsWarGame.tensorElementosQueHayEnCadaCasilla(paso.flags_hex)
    # End vectores de entrenamiento

    print("Definicion de coordenadas normalizadas:",coord_qr.shape)
    print("Definicion de tipo de terreno de cada casilla:",v_terreno.shape)
    print("Fichas en cada casilla 91 casillas, en cada casilla hasta 5 unidades:",resume_ficha_cada_casilla.shape)
    print("Que bando hay en cada casilla (-1,0,1):",bando_por_casilla.shape)
    print("Elementos en cada casilla (ciudad, puente, rio,...):",elementos_en_cada_casilla.shape)

    # construimos el vector de una tirada
    paso = torch.cat(
        [coord_qr, v_terreno, resume_ficha_cada_casilla, bando_por_casilla, elementos_en_cada_casilla],
        dim=1
    )

    print("Paso completo:", paso.shape)

if __name__ == "__main__":
    main()