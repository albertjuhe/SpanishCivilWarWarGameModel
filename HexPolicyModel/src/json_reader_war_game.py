import json



class JsonReaderWarGame:

    def __init__(self):
        self.play_data = []

    def load(self, fileName):
        with open(fileName, "r", encoding="utf-8") as f:
            datos = [json.loads(linea) for linea in f if linea.strip()]

        self.play_data.append(PlayData(datos[0], datos[1:]))

        return self.play_data

# CABECERA
# {"tipo": "cabecera", "reto": "R10", "titulo": "Volar el puente", "bando_reto": "REPUBLICAN",
#  "ganador": "NATIONALIST", "terminada": true, "rondas_jugadas": 5, "pasos": 23, "semilla": 10001,
#  "origen": "bot", "radio": 5, "hexagonos": 91, "centro": [-3, 19], "celdas_qr": [...91],
#  "vocabulario_ficha": [...14], "vocabulario_terreno": [...6],
#  "estatico": {"id_terreno": [...91], "coords_qr": [...91], "rios_borde": [...91],
#               "carreteras_borde": [...91], "produccion_hex": [...91]}}
# LINEA
# {"tipo": "paso", "paso": 2, "faccion": "REPUBLICAN", "lado": "reto", "jugador": "ia", "fase": "MOVIMIENTO",
# "global":  {"ronda": 1, "rondas_restantes": 4, "pp_propios": 8, "ciudades_propias": 5, ...},
# "estado":  {"bando_hex": [...91], "flags_hex": [...91], "meta_hex": [...91], "zoc_enemiga": [...91],
# "suministro_hex": [...91], "puentes": [[45,1], ...],
# "fichas": [{"hex": 45, "hueco": 0, "id": 2, "fuerza": 2, "movimiento": 3, "bando": 1, ...}, ...]},
# "legales": [{"unidad": 0, "ficha": 3, "origen": 66, "puente": [57, 67], "mover": []}, ...],
# "jugada":  {"tipo": "PUENTE", "unidad": 0, "ficha": 3, "origen": 66, "destino": 67},
# "efecto":  {"resultado": "VOLAR"},
# "resultado": 0}

class PlayData():
    """Parte estática (cabecera) + lista de pasos de una partida."""

    def __init__(self, cabecera, pasos):
        self.coord_qr = cabecera["celdas_qr"]
        self.coord_qr_norm = cabecera["estatico"]["coords_qr"]
        self.id_terreno = cabecera["estatico"]["id_terreno"]
        self.fichas_por_hex = cabecera["fichas_por_hex"]
        self.hex_count = cabecera["hexagonos"]
        self.vocab_ficha = cabecera["vocabulario_ficha"]
        self.id_vacio = self.vocab_ficha.index("Vacío")
        self.ciudades = cabecera["ciudades_reto"]
        self.rondas = cabecera["rondas_reto"]
        self.vocab_terreno = cabecera["vocabulario_terreno"]
        self.direcciones = cabecera["direcciones"]
        self.flags_estaticos = cabecera["estatico"]["flags_hex"] #  # flags_hex es la lista de propiedades de cada hexágono: 7 bits por hexágono, en este orden fijo (definido en HEX_FLAGS de recorder.gd): (ciudad, puente, aerodormo, caretera, rio, .. )
        self.pasos = [Paso(p, self) for p in pasos]


class Paso():
    """Una jugada: estado antes de jugar (X), legales, jugada (y) y resultado."""

    def __init__(self, datos, partida):
        self.BIT_PUENTES = 5
        self.BIT_FORTIFICACION = 3
        self.TIPOS = {
            "mover": "MOVER",
            "marcha": "MARCHA",
            "navegar": "NAVEGAR",
            "travesia": "TRAVESIA",
            "cambio_base": "CAMBIO_BASE",
            "atacar": "ATACAR",
            "bombardear": "BOMBARDEAR",
        }

        self.faccion = datos["faccion"]
        self.global_ = datos["global"]
        estado = datos["estado"]
        self.bando_hex = estado["bando_hex"] # Indica em cada casilla si hay 0 neutral, 1 tropas mias, -1 tropas enemigas
        # self.flags_hex = estado["flags_hex"]
        self.legales = datos["legales"] # Todas las acciones que podia hacer
        self.jugada = datos["jugada"] # De todas las acciones q ue podia hacer la que he hecho
        self.efecto = datos["efecto"]
        self.casillas_objetivo = estado["meta_hex"] # En retos y tutoriales sirve para marcar casillas objetivo (por ejemplo, “toma esta ciudad” o “llega aquí”). Son las casillas que se resaltan en pantalla.
        self.zoc_enemiga =  estado["zoc_enemiga"]   # Un hexágono tiene ZOC enemiga si alguno de sus 6 vecinos contiene una unidad terrestre enemiga (no neutral).
        self.suministro_hex = estado["suministro_hex"] # suministro_hex es una máscara de 1.571 valores que dice, desde el punto de vista del bando que actúa en ese paso, si cada hexágono está conectado a la red de suministro de ese bando.
        self.puentes = estado["puentes"] # 1. hex: uno de los dos hexágonos que toca el puente. 2. direccion: hacia cuál de sus 6 vecinos está el puente.
        self.fichas = estado["fichas"]
        self.resultado = datos["resultado"]
        self.fase = datos["fase"]
        self.fortificaciones = estado["fortificaciones"]
        self.flags_hex = [fila[:] for fila in partida.flags_estaticos]
        self.acciones_legales = [] # son todas las acciones posibles MOVER, ATACAR,....
        self.jugada_indice = -1

        for hex, direccion in self.puentes:
            self.flags_hex[hex][self.BIT_PUENTES] = 1

        for hex in self.fortificaciones:
            self.flags_hex[hex][self.BIT_FORTIFICACION] = 1

        # fichas llegan como lista plana (hex, hueco, id): las pasamos a (hex, huecos)
        self.ids_ficha = [[partida.id_vacio] * partida.fichas_por_hex
                          for _ in range(partida.hex_count)]
        for ficha in estado["fichas"]:
            self.ids_ficha[ficha["hex"]][ficha["hueco"]] = ficha["id"]
        self.existe_ficha = [[0.0 if i == partida.id_vacio else 1.0 for i in fila]
                             for fila in self.ids_ficha]

        # construimos en indice de la jugada qeu hemos hecho
        jugada_realizada = (self.jugada["tipo"], self.jugada["unidad"], self.jugada["origen"], self.jugada["destino"])

        for legal in datos["legales"]:
            for clave, tipo in self.TIPOS.items():
                for destino in legal.get(clave, []):
                    self.acciones_legales.append((tipo, legal["unidad"], legal["origen"], destino))

        for indice, accion in enumerate(self.acciones_legales):
            if jugada_realizada == accion:
                self.jugada_indice = indice
                break


