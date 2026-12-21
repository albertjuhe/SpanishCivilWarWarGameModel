from JsonReaderWarGame import JsonReaderWarGame
import torch.nn as nn
from EmbeggingFichaTerreno import EmbeddingsFichaTerreno
from modeloBatallas import BattleModeloBatalla
import torch

class TensorsWarGame():

    def __init__(self, tipo_ficha, tipo_terreno):
        self.FICHAS_POR_CASILLA = 5
        self.MAXIMA_FUERZA = 4 * self.FICHAS_POR_CASILLA
        self.MAXIMA_MOVIMIENTO = 4 * self.FICHAS_POR_CASILLA


        self.tipo_ficha = tipo_ficha
        self.tipo_terreno = tipo_terreno
        self.embeddingsFichaTerreno = EmbeddingsFichaTerreno(tipo_ficha, tipo_terreno)

    def tensorCoordNormalize(self,coord_qr):
        coords_raw = torch.tensor(coord_qr, dtype=torch.float32)

        return coords_raw

    def tensorTerrenoFicha(self, id_terreno, ids_ficha, existe_ficha):
        v_terreno, v_ficha = self.embeddingsFichaTerreno(
            torch.tensor(id_terreno, dtype=torch.long),
            torch.tensor(ids_ficha, dtype=torch.long),
            torch.tensor(existe_ficha)
        )
        resume_ficha = v_ficha.sum(dim=1)  # comprimeix les 5 fitxes en una

        return v_terreno, resume_ficha

    def tensorBandoEnCadaCasilla(self, bandos_casillas):
        return torch.tensor(bandos_casillas, dtype=torch.float32).unsqueeze(-1)

    def tensorElementosQueHayEnCadaCasilla(self,elementos_que_hay_en_casilla):
        return torch.tensor(elementos_que_hay_en_casilla, dtype=torch.float32)

    def tensorConInformacionBinaria(self, informacion_casilla):
        return torch.tensor(informacion_casilla, dtype=torch.float32).unsqueeze(-1)

    def tensorPuentesMaps(self, puentes_maps, direcciones, coord_qr_norm):
        t_puentes = torch.zeros((len(coord_qr_norm), len(direcciones)), dtype=torch.float32)
        for puente in puentes_maps:
            coord, direccion = puente
            t_puentes[coord, direccion] = 1
        return t_puentes

    def tensorFuerza(self, coord_qr_norm, fichas):
        t_fuerza = torch.zeros((len(coord_qr_norm), 5), dtype=torch.float32)
        t_movimientos = torch.zeros((len(coord_qr_norm), 5), dtype=torch.float32)
        for ficha in fichas:
            t_fuerza[ficha["hex"]][ficha["hueco"]] = ficha["fuerza"]
            t_movimientos[ficha["hex"]][ficha["hueco"]] = ficha["movimiento"]

        normalize_fuerza = t_fuerza.sum(dim=1) / self.MAXIMA_FUERZA
        normalize_movimientos = t_movimientos.sum(dim=1) / self.MAXIMA_MOVIMIENTO

        return normalize_fuerza.unsqueeze(-1), normalize_movimientos.unsqueeze(-1)








