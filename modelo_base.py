import torch.nn as nn
import torch

class TablasEmbeddings(nn.Module):
    def __init__(self, dim_emb):
        super().__init__()
        self.tipo_ficha = {
            0: "Ejército",
            1: "Blindado",
            2: "Guarnición",
            3: "Ingenieros",
            4: "Artillería",
            5: "Caza",
            6: "Bombardero",
            7: "Transporte aéreo",
            8: "Acorazado",
            9: "Crucero",
            10: "Destructor",
            11: "Transporte naval",
            12: "Portugués",
            13: "vacio"
        }
        # sobre el numero 13, es cuan esta buit pero el embeding li ah posat valors
        # nosaltres volem que sigui 0, que no tingui influencia
        self.tipo_terreno = {
            0: "Llanura",
            1: "Montaña",
            2: "Mar",
            3: "Neutral bloqueado",
            4: "Portugal",
            5: "Fuera del mapa",
        }
        self.emb_terreno = nn.Embedding(num_embeddings=len(self.tipo_terreno), embedding_dim=dim_emb)
        self.emb_tipo_ficha = nn.Embedding(num_embeddings=len(self.tipo_ficha), embedding_dim=dim_emb)

    def forward(self,
                id_terreno: torch.Tensor,
                ids_ficha: torch.Tensor,
                existe_ficha: torch.Tensor):
        vec_terreno = self.emb_terreno(id_terreno)  # (..., dim_emb)
        vec_ficha = self.emb_tipo_ficha(ids_ficha)  # (..., 5, dim_emb)
        vec_ficha = vec_ficha * existe_ficha.unsqueeze(-1)

        return vec_terreno, vec_ficha

