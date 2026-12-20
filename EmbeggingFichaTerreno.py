import torch.nn as nn
import torch

class EmbeddingsFichaTerreno(nn.Module):


    def __init__(self, tipo_ficha, tipo_terreno):
        super().__init__()
        self.EMMBEDDING_FICHAS = 16
        self.EMMBEDDING_TERRENO = 4

        self.tipo_ficha = tipo_ficha
        # sobre el numero 13, es cuan esta buit pero el embeding li ah posat valors
        # nosaltres volem que sigui 0, que no tingui influencia
        self.tipo_terreno =tipo_terreno
        self.emb_terreno = nn.Embedding(num_embeddings=len(self.tipo_terreno), embedding_dim=self.EMMBEDDING_TERRENO)
        self.emb_tipo_ficha = nn.Embedding(num_embeddings=len(self.tipo_ficha), embedding_dim=self.EMMBEDDING_FICHAS)

    def forward(self,
                id_terreno: torch.Tensor,
                ids_ficha: torch.Tensor,
                existe_ficha: torch.Tensor):
        vec_terreno = self.emb_terreno(id_terreno)  # (..., dim_emb)
        vec_ficha = self.emb_tipo_ficha(ids_ficha)  # (..., 5, dim_emb)
        vec_ficha = vec_ficha * existe_ficha.unsqueeze(-1)

        return vec_terreno, vec_ficha

