from load_data import loadData
from pathlib import Path
from build_tirada_tensor import buildTiradaTensor
from embedding import TensorsWarGame
from hex_encoder import HexEncoder
from action_encoder import ActionEncoder
from cross_attention import CrossAttention
import torch
from war_model import WarModel
from plot_model import plotModel

def main():
    EPOCH = 70
    DIMENSION_CONTEXTO = 64
    LEARNING_RATE = 1e-3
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

    hex_encoder = HexEncoder(feature_input=99, hidden_class=DIMENSION_CONTEXTO, output=DIMENSION_CONTEXTO)
    action_encoder = ActionEncoder(feature_input=16, hidden_class=DIMENSION_CONTEXTO, output=DIMENSION_CONTEXTO)
    cross_attention = CrossAttention(DIMENSION_CONTEXTO)
    model = WarModel(DIMENSION_CONTEXTO * 4, DIMENSION_CONTEXTO, 1)
    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        list(hex_encoder.parameters())
        + list(action_encoder.parameters())
        + list(cross_attention.parameters())
        + list(model.parameters()), lr=LEARNING_RATE)

    historial_loss = []
    historial_accuracy = []
    for epoch in range(EPOCH):
        hex_encoder.train()
        action_encoder.train()
        cross_attention.train()
        paso_loss = 0
        pasos_usados = 0
        accuracy = 0
        for i, (paso, resultado_campana) in enumerate(estados_pasos):
            if indices_jugada_real[i] < 0 or acciones_legales_codificadas[i].shape[0] == 0:
                continue

            pasos_usados += 1
            optimizer.zero_grad()
            output_paso = hex_encoder(paso)  # (1571, 64)
            output_legal_movements = action_encoder(acciones_legales_codificadas[i])
            h_origen = output_paso[origenes[i]]  # (N, 64)
            h_destino = output_paso[destinos[i]]
            # [
            #     output_legal_movements,          # identidad de la acción
            #     cross_attention,          # contexto del tablero que ha consultado esa acción
            #     h_origen,   # estado del hexágono de origen
            #     h_destino   # estado del hexágono de destino
            # ]
            input= torch.cat([
                output_legal_movements, # movimentos legals N,64
                cross_attention(output_paso , output_legal_movements), # input es (N, 64) cada query tiene el input de cada hexagono
                h_origen,
                h_destino
            ], dim=-1)
            #  devuelve puntuaciones sin normalizar, una por acción legal CrossEntropyLoss hace log_softmax
            logits = model(input).squeeze(-1)
            loss = loss_fn(
                logits.unsqueeze(0),  # (1, N)
                torch.tensor([indices_jugada_real[i]], dtype=torch.long)
            )
            paso_loss += loss.item()
            if logits.argmax().item() == indices_jugada_real[i]:
                accuracy += 1
            loss.backward()
            optimizer.step()

            # print(i, "N:", acciones_legales_codificadas[i].shape[0], "etiqueta:", indices_jugada_real[i],"logits:", logits.shape,"loss:", loss.item())
        loss_avg = paso_loss / pasos_usados
        accuracy_avg = accuracy / pasos_usados
        print('Epoch {f} loss / accuracy: ', epoch, loss_avg, accuracy_avg)
        historial_loss.append(loss_avg)
        historial_accuracy.append(accuracy_avg)

    plotModel(historial_loss, historial_accuracy)




if __name__ == "__main__":
    main()
