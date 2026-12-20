from modeloBatallas import BattleModeloBatalla
import torch
import torch.nn as nn

def main():
    battle_model = BattleModeloBatalla(18,32,10)
    torch.manual_seed(42)

    torch.manual_seed(42)

    # Simulamos un pequeño conjunto de 20 estados distintos (cada uno de forma 4x18)
    num_estados = 20
    dataset_x = [torch.randn(4, 18, dtype=torch.float32) for _ in range(num_estados)]
    dataset_y = [torch.randint(low=0, high=10, size=(4,), dtype=torch.long) for _ in range(num_estados)]

    loss_function = nn.NLLLoss()
    optimizer = torch.optim.Adam(battle_model.parameters(), lr=1e-2)

    for epoch in range(1,6):
        loss_acc = 0
        optimizer.zero_grad()  # 1. Limpiar gradientes anteriores
        orden = torch.randperm(len(dataset_x)).tolist()
        for idx in orden:
            x_estado = dataset_x[idx]
            y_estado = dataset_y[idx]
            out = battle_model(x_estado)  # 2. Forward: (4, 18) -> (4, 10)
            loss = loss_function(out, y_estado)  # 3. Calcular pérdida
            loss.backward()  # 4. Calcular gradientes
            optimizer.step()  # 5. Actualizar pesos
            loss_acc += loss.item()
        print(f"Época {epoch} | loss media: {loss_acc / num_estados:.4f}")

if __name__ == "__main__":
   main()