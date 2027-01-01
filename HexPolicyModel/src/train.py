from load_data import loadData
from pathlib import Path
from build_tirada_tensor import buildTiradaTensor
from embedding import TensorsWarGame
from hex_encoder import HexEncoder
from action_encoder import ActionEncoder
from cross_attention import CrossAttention
import torch
from war_model import WarModel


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
                    estados_pasos, acciones_legales_codificadas, origenes, destinos, indices_jugada_real = buildTiradaTensor(dataset, tensorsWarGame)

                # output_tirada = hex_encoder(estados_pasos[0][0])
                # print(output_tirada.shape)
                # action_encoder = ActionEncoder()
                # output_legal_movements = action_encoder(acciones_legales_codificadas[0])
                # print(output_legal_movements.shape)

    hex_encoder = HexEncoder()
    action_encoder = ActionEncoder()
    cross_attention = CrossAttention(DIMENSION_CONTEXTO)
    model = WarModel(DIMENSION_CONTEXTO * 4, DIMENSION_CONTEXTO, 1)
    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)


    for i, (paso, resultado) in enumerate(estados_pasos):
        if indices_jugada_real[i] < 0 or acciones_legales_codificadas[i].shape[0] == 0:
            continue

        output_paso = hex_encoder(paso)  # (1571, 99)
        output_legal_movements = action_encoder(acciones_legales_codificadas[i])
        h_hex = hex_encoder(paso)  # (1571, 64)
        h_origen = h_hex[origenes[i]]  # (N, 64)
        h_destino = h_hex[destinos[i]]
        input= torch.cat([
            output_legal_movements, # movimentos legals N,64
            cross_attention(output_paso , output_legal_movements), # input es (N, 64) cada query tiene el input de cada hexagono
            h_origen,
            h_destino
        ], dim=-1)
        logits = model(input).squeeze(-1)

        loss = loss_fn(
            logits.unsqueeze(0),  # (1, N)
            torch.tensor([indices_jugada_real[i]], dtype=torch.long)
        )

        print(i, "N:", acciones_legales_codificadas[i].shape[0],
              "etiqueta:", indices_jugada_real[i],
              "logits:", logits.shape)


if __name__ == "__main__":
    main()
