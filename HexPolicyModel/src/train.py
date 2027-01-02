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

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def main():
    EPOCH = 200
    DIMENSION_CONTEXTO = 64
    LEARNING_RATE = 1e-3
    tensorsWarGame = None
    war_dataset = []
    for ruta in sorted(DATA_DIR.glob("*.jsonl")):
        dataset = loadData(str(ruta))
        if tensorsWarGame is None:
            tensorsWarGame = TensorsWarGame(
                dataset[0].vocab_ficha,
                dataset[0].vocab_terreno
            )
            tensorsWarGame.requires_grad_(False)
        war_dataset.append(buildTiradaTensor(dataset, tensorsWarGame))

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
        for estados_pasos, acciones_legales_codificadas, origenes, destinos, indices_jugada_real in war_dataset:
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
                input = torch.cat([
                    output_legal_movements,  # movimientos legales N,64
                    cross_attention(output_paso, output_legal_movements),  # contexto del tablero para cada acción
                    h_origen,
                    h_destino
                ], dim=-1)
                # devuelve puntuaciones sin normalizar, una por acción legal; CrossEntropyLoss hace log_softmax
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

        loss_avg = paso_loss / pasos_usados
        accuracy_avg = accuracy / pasos_usados
        print(f'Epoch {epoch} loss / accuracy: ', epoch, loss_avg, accuracy_avg)
        historial_loss.append(loss_avg)
        historial_accuracy.append(accuracy_avg)

    plotModel(historial_loss, historial_accuracy)


if __name__ == "__main__":
    main()
