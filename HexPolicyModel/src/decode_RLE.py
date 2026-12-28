
import torch
# Empieza en el índice 0 y va avanzando el cursor:
#
# [[0, 86],  →  índices 0..85 valen 0      (cursor ahora en 86)
#  [-1, 1],  →  índice 86 vale -1          (cursor ahora en 87)
#  [0, 37],  →  índices 87..123 valen 0    (cursor ahora en 124)
#  ...]
#
# Al terminar todos los pares, la suma de repeticiones debe ser 1.571.
def decode_information(data):
    TOTAL_HEXAGONS = 1571
    band_hex = torch.zeros(TOTAL_HEXAGONS, 1, dtype=torch.float32)
    cursor = 0
    for valor,repeticiones in data:
        for i in range(repeticiones):
            band_hex[cursor] = valor
            cursor = cursor + 1

    return band_hex

