import torch
from modelo_base import TablasEmbeddings


def test_tablas_embeddings():
    tablas = TablasEmbeddings(dim_emb=4)
    # tablero de 4 hexagonos
    id_terreno = torch.tensor([0, 1, 0, 2], dtype=torch.long)
    # en cada hexagono tenemos las siguientes piezas
    ids_ficha = torch.tensor([
        [1, 13, 13],   # Columna (1) + 2 vacíos (13)
        [13, 13, 13],  # vacío
        [0, 5, 13],    # Infantería (0) + Ingenieros (5) + vacío (13)
        [10, 13, 13],  # Crucero (10) + 2 vacíos (13)
    ], dtype=torch.long)

    existe_ficha = (ids_ficha != 13).float()

    vec_terreno, vec_ficha = tablas(id_terreno, ids_ficha, existe_ficha)

    # 1. Comprobar formas
    assert vec_terreno.shape == (4, 4)
    assert vec_ficha.shape == (4, 3, 4)

    # 2. Comprobar valores finitos
    assert torch.isfinite(vec_terreno).all()
    assert torch.isfinite(vec_ficha).all()

    # 3. Comprobar que el mismo ID devuelve el mismo embedding
    assert torch.equal(vec_terreno[0], vec_terreno[2])  # ambos llanura (0)

    # 4. Comprobar que fluyen gradientes en backward
    loss = vec_terreno.sum() + vec_ficha.sum()
    loss.backward()

    assert tablas.emb_terreno.weight.grad is not None
    assert tablas.emb_tipo_ficha.weight.grad is not None
    print("Test superado correctamente.")


if __name__ == "__main__":
    test_tablas_embeddings()
