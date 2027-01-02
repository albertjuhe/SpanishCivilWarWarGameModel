import torch.nn as nn
from embegging_ficha_terreno import EmbeddingsFichaTerreno
import torch
import math
from decode_RLE import decode_information
from action_types import ACTION_TYPES

class TensorsWarGame(nn.Module):
    def __init__(self, tipo_ficha, tipo_terreno):
        super().__init__()
        self.FICHAS_POR_CASILLA = 5
        self.MAXIMA_FUERZA = 4 * self.FICHAS_POR_CASILLA
        self.MAXIMA_MOVIMIENTO = 4 * self.FICHAS_POR_CASILLA
        self.MAX_PP = 700
        self.FASES = ["REFUERZOS", "MOVIMIENTO", "COMBATE"]
        self.TIPOS = ACTION_TYPES
        self.EMMBEDDING_FICHAS = 16
        self.EMMBEDDING_TERRENO = 4

        self.tipo_ficha = tipo_ficha
        self.tipo_terreno = tipo_terreno
        self.emb_terreno = nn.Embedding(num_embeddings=len(self.tipo_terreno), embedding_dim=self.EMMBEDDING_TERRENO)
        self.emb_tipo_ficha = nn.Embedding(num_embeddings=len(self.tipo_ficha), embedding_dim=self.EMMBEDDING_FICHAS)
        self.embeddingsFichaTerreno = EmbeddingsFichaTerreno(tipo_ficha, tipo_terreno, self.emb_terreno, self.emb_tipo_ficha)
        self.embeddingActions = nn.Embedding(num_embeddings=len(self.TIPOS), embedding_dim=3)
        self.embeddingUnidad = nn.Embedding(num_embeddings=272, embedding_dim=9)

    def tensorCoordNormalize(self,coord_qr):
        coords_raw = torch.tensor(coord_qr, dtype=torch.float32)

        return coords_raw

    def tensorTerrenoFicha(self, coord_qr_norm, id_terreno, ids_ficha, existe_ficha, fichas):
        t_suministros = torch.zeros((len(coord_qr_norm), self.FICHAS_POR_CASILLA), dtype=torch.float32)
        t_ha_atacado = torch.zeros((len(coord_qr_norm), self.FICHAS_POR_CASILLA), dtype=torch.float32)
        t_reserva = torch.zeros((len(coord_qr_norm), self.FICHAS_POR_CASILLA), dtype=torch.float32)
        for ficha in fichas:
            t_suministros[ficha["hex"]][ficha["hueco"]] = ficha["suministro"]
            t_ha_atacado[ficha["hex"]][ficha["hueco"]] = ficha["ha_atacado"]
            t_reserva[ficha["hex"]][ficha["hueco"]] = ficha["reserva"]

        v_terreno, v_ficha = self.embeddingsFichaTerreno(
            torch.tensor(id_terreno, dtype=torch.long),
            torch.tensor(ids_ficha, dtype=torch.long),
            torch.tensor(existe_ficha)
        )

        v_suministros = (v_ficha * t_suministros.unsqueeze(-1)).sum(dim=1)
        v_reserva = (v_ficha * t_reserva.unsqueeze(-1)).sum(dim=1)
        v_ha_atacado = (v_ficha * t_ha_atacado.unsqueeze(-1)).sum(dim=1)
        resume_ficha = v_ficha.sum(dim=1)  # comprimeix les 5 fitxes en una

        return v_terreno, resume_ficha, v_ha_atacado, v_reserva, v_suministros

    def tensorBandoEnCadaCasilla(self, bandos_casillas):
        return decode_information(bandos_casillas)

    def tensorElementosQueHayEnCadaCasilla(self,elementos_que_hay_en_casilla):
        return torch.tensor(elementos_que_hay_en_casilla, dtype=torch.float32)

    def tensorConInformacionBinaria(self, informacion_casilla):
        return decode_information(informacion_casilla)

    def tensorPuentesMaps(self, puentes_maps, direcciones, coord_qr_norm):
        t_puentes = torch.zeros((len(coord_qr_norm), len(direcciones)), dtype=torch.float32)
        for puente in puentes_maps:
            coord, direccion = puente
            t_puentes[coord, direccion] = 1
        return t_puentes

    def tensorCarateristicasFicha(self, coord_qr_norm, fichas):
        t_fuerza = torch.zeros((len(coord_qr_norm), self.FICHAS_POR_CASILLA), dtype=torch.float32)
        t_movimientos = torch.zeros((len(coord_qr_norm), self.FICHAS_POR_CASILLA), dtype=torch.float32)
        for ficha in fichas:
            t_fuerza[ficha["hex"]][ficha["hueco"]] = ficha["fuerza"]
            t_movimientos[ficha["hex"]][ficha["hueco"]] = ficha["movimiento"]

        normalize_fuerza = t_fuerza.sum(dim=1) / self.MAXIMA_FUERZA
        normalize_movimientos = t_movimientos.sum(dim=1) / self.MAXIMA_MOVIMIENTO

        return (normalize_fuerza.unsqueeze(-1),
                normalize_movimientos.unsqueeze(-1))

    def tensorGlobal(self, data_global, total_hex):
        t_global = torch.tensor([
            min(data_global["ronda"], 20) / 20.0,
            min(data_global["rondas_restantes"], 20) / 20.0,
            self.normalizar_pp(data_global["pp_propios"]),
            self.normalizar_pp(data_global["pp_enemigos"]),
            data_global["ciudades_propias"] / 60.0,
            data_global["ciudades_enemigas"] / 60.0,
            data_global["carreteras_abiertas"],
            data_global["portugal_en_guerra"]
        ], dtype=torch.float32)

        t_global = t_global.unsqueeze(0)
        return t_global.repeat(total_hex, 1)

    def tensorFase(self, fase, total_hex):
        vector = [1.0 if fase == f else 0.0 for f in self.FASES]
        return torch.tensor(vector, dtype=torch.float32).unsqueeze(0).repeat(total_hex, 1)

    def normalizar_pp(self, pp, max_pp=700.0):
        return math.log1p(pp) / math.log1p(self.MAX_PP)

    # Entra en esta forma: tipo, legal["unidad"], legal["origen"], destino)
    def tensorAction(self, action, qr):
        TIPO = 0
        UNIDAD = 1
        ORIGEN = 2
        DESTINO = 3

        t_tipo = self.embeddingActions(torch.tensor(self.TIPOS.index(action[TIPO]), dtype=torch.long))
        unidad = action[UNIDAD]
        if unidad < 0:
            unidad = self.embeddingUnidad.num_embeddings - 1
        t_unidad = self.embeddingUnidad(torch.tensor(unidad, dtype=torch.long))
        t_origen = qr[action[ORIGEN]]
        t_destino = qr[action[DESTINO]]


        return torch.cat([t_tipo, t_unidad, t_origen, t_destino])











