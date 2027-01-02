import json
from action_types import ACTION_TYPES, FICHAS_AEREAS, FICHAS_NAVALES, FICHAS_TERRESTRES, TIPOS_LEGALES


def _decode_rle(data, total):
    if len(data) == total and (not data or not isinstance(data[0], list)):
        return data
    result = []
    for value, count in data:
        result.extend([value] * count)
    return result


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
        self.produccion_hex = cabecera["estatico"].get("produccion_hex", [])
        self.coords_a_indice = {tuple(coord): index for index, coord in enumerate(self.coord_qr)}
        self.flags_estaticos = cabecera["estatico"]["flags_hex"] #  # flags_hex es la lista de propiedades de cada hexágono: 7 bits por hexágono, en este orden fijo (definido en HEX_FLAGS de recorder.gd): (ciudad, puente, aerodormo, caretera, rio, .. )
        self.pasos = []
        paso_anterior = None
        for datos_paso in pasos:
            paso = Paso(datos_paso, self, paso_anterior)
            self.pasos.append(paso)
            paso_anterior = paso


class Paso():
    """Una jugada: estado antes de jugar (X), legales, jugada (y) y resultado."""

    def __init__(self, datos, partida, paso_anterior=None):
        self.BIT_PUENTES = 5
        self.BIT_FORTIFICACION = 3
        self.TIPOS = TIPOS_LEGALES
        self.MOVIMIENTO_MAXIMO = {
            "Ejército": 4, "Blindado": 4, "Portugués": 4, "Guarnición": 3,
            "Ingenieros": 2, "Artillería": 2, "Acorazado": 3, "Crucero": 4,
            "Destructor": 4, "Submarino": 4, "Transporte naval": 3,
        }
        self.AERONAVES_TRANSPORTE = {"Transporte aéreo": 8}
        self.AERONAVES = FICHAS_AEREAS | self.AERONAVES_TRANSPORTE.keys()
        # Reglas de puente aéreo nacional (movement.gd).
        self.PUENTE_AEREO_ORIGEN = {"Ceuta": (-9, 34)}
        self.PUENTE_AEREO_DESTINOS = {"Sevilla": (-5, 26), "Cádiz": (-8, 30)}
        self.CAPACIDAD_PUENTE_AEREO = 2
        self.ULTIMO_TURNO_PUENTE_AEREO = 2
        # Reglas de fortificación (movement.gd).
        self.COSTE_FORTIFICACION = 3
        self.LIMITE_FORTIFICACIONES = 2

        self.faccion = datos["faccion"]
        self.jugador = datos.get("jugador", "")
        self.global_ = datos["global"]
        estado = datos["estado"]
        self.estado = estado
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
        self._acciones_legales_set = set()
        self.jugada_indice = -1
        self.partida = partida
        self.paso_anterior = paso_anterior
        self.bando_decodificado = _decode_rle(self.bando_hex, partida.hex_count)
        self.fichas_por_unidad = {ficha["unidad"]: ficha for ficha in self.fichas}
        # Algunas unidades no caben en los 5 huecos que guarda el estado, pero su
        # tipo sí aparece en las entradas de `legales` (campo `ficha`).
        self.ficha_por_unidad = {
            legal["unidad"]: legal["ficha"] for legal in self.legales if "ficha" in legal
        }
        self.carga = {}
        self.movidas_este_turno = set()
        self.travesias_este_turno = set()
        self.puentes_aereos_usados = 0
        self.avance_pendiente = None
        self.fortificaciones_construidas = {"NATIONALIST": 0, "REPUBLICAN": 0}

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
                    tipo_final = tipo
                    if tipo == "ATACAR" and self._es_naval(legal["unidad"]):
                        if self._hay_naval_enemigo(destino):
                            tipo_final = "COMBATE_NAVAL"
                        else:
                            tipo_final = "DESEMBARCO_ANFIBIO"
                    self._agregar_accion(tipo_final, legal["unidad"], legal["origen"], destino)

        self._reconstruir_acciones_nuevas()

        for indice, accion in enumerate(self.acciones_legales):
            if jugada_realizada == accion:
                self.jugada_indice = indice
                break

    # ------------------------------------------------------------------
    # Utilidades de consulta
    # ------------------------------------------------------------------

    def _agregar_accion(self, tipo, unidad, origen, destino):
        accion = (tipo, unidad, origen, destino)
        if accion not in self._acciones_legales_set:
            self._acciones_legales_set.add(accion)
            self.acciones_legales.append(accion)

    def _nombre_ficha(self, unidad):
        ficha = self.fichas_por_unidad.get(unidad)
        if ficha is not None:
            return self.partida.vocab_ficha[ficha["id"]]
        ficha_id = self.ficha_por_unidad.get(unidad)
        if ficha_id is not None and ficha_id < len(self.partida.vocab_ficha):
            return self.partida.vocab_ficha[ficha_id]
        return ""

    def _es_naval(self, unidad):
        return self._nombre_ficha(unidad) in FICHAS_NAVALES

    def _es_terrestre(self, unidad):
        nombre = self._nombre_ficha(unidad)
        return nombre in FICHAS_TERRESTRES

    def _es_aereo(self, unidad):
        return self._nombre_ficha(unidad) in self.AERONAVES

    def _hay_naval_enemigo(self, hexagono):
        return any(ficha["hex"] == hexagono and ficha["bando"] == -1
                   and self.partida.vocab_ficha[ficha["id"]] in FICHAS_NAVALES
                   for ficha in self.fichas)

    def _hay_terrestre_enemigo(self, hexagono):
        return any(ficha["hex"] == hexagono and ficha["bando"] == -1
                   and self.partida.vocab_ficha[ficha["id"]] in FICHAS_TERRESTRES
                   for ficha in self.fichas)

    def _terreno(self, hexagono):
        return self.partida.vocab_terreno[self.partida.id_terreno[hexagono]]

    def _vecinos(self, hexagono):
        q, r = self.partida.coord_qr[hexagono]
        vecinos = []
        for dq, dr in self.partida.direcciones:
            vecino = self.partida.coords_a_indice.get((q + dq, r + dr))
            if vecino is not None:
                vecinos.append(vecino)
        return vecinos

    def _distancia(self, destino, origen):
        q1, r1 = self.partida.coord_qr[origen]
        q2, r2 = self.partida.coord_qr[destino]
        dq = q1 - q2
        dr = r1 - r2
        return max(abs(dq), abs(dr), abs(dq + dr))

    def _hay_aereo_enemigo(self, hexagono):
        return any(ficha["hex"] == hexagono and ficha["bando"] == -1
                   and self.partida.vocab_ficha[ficha["id"]] in FICHAS_AEREAS
                   for ficha in self.fichas)

    def _es_base_aerea(self, hexagono):
        flags = self.flags_hex[hexagono]
        produccion = self.partida.produccion_hex[hexagono] if self.partida.produccion_hex else 0
        return bool(flags[0] and (flags[2] or produccion >= 2)
                    and self.bando_decodificado[hexagono] == 1
                    and not self._hay_aereo_enemigo(hexagono))

    def _fichas_terrestres_propias_en(self, hexagono):
        return [ficha for ficha in self.fichas
                if ficha["hex"] == hexagono and ficha["bando"] == 1
                and self.partida.vocab_ficha[ficha["id"]] in FICHAS_TERRESTRES]

    def _puede_entrar_terrestre(self, hexagono, nombre=""):
        terreno = self._terreno(hexagono)
        if terreno in ("Mar", "Neutral bloqueado", "Fuera del mapa"):
            return False
        if terreno == "Montaña" and nombre == "Guarnición":
            return False
        if self._hay_terrestre_enemigo(hexagono):
            return False
        return len(self._fichas_terrestres_propias_en(hexagono)) < 3

    def _hay_terrestre_propio(self, hexagono):
        return any(self._fichas_terrestres_propias_en(hexagono))

    # ------------------------------------------------------------------
    # Reconstrucción de acciones que `legales` no registra
    # ------------------------------------------------------------------

    def _reconstruir_acciones_nuevas(self):
        self._actualizar_estado_turno()

        if self.fase == "COMBATE":
            self._reconstruir_avanzar()

        if self.fase == "REFUERZOS":
            self._reconstruir_fortificar()

        if self.fase == "MOVIMIENTO":
            self._reconstruir_puente_aereo()
            self._reconstruir_transporte_aereo()
            self._reconstruir_embarcar()
            self._reconstruir_desembarcar()

    def _actualizar_estado_turno(self):
        """Replica el estado de carga de los transportes y las acciones de este turno."""
        if self.paso_anterior is None:
            return
        previo = self.paso_anterior
        self.carga = dict(previo.carga)
        self.movidas_este_turno = set(previo.movidas_este_turno)
        self.travesias_este_turno = set(previo.travesias_este_turno)
        self.puentes_aereos_usados = previo.puentes_aereos_usados
        self.avance_pendiente = previo.avance_pendiente
        self.fortificaciones_construidas = dict(previo.fortificaciones_construidas)

        nuevo_turno = (
            self.faccion != previo.faccion
            or self.global_["ronda"] != previo.global_["ronda"]
        )
        if nuevo_turno:
            self.movidas_este_turno = set()
            self.travesias_este_turno = set()
            self.puentes_aereos_usados = 0
            self.avance_pendiente = None

        jugada_previa = previo.jugada
        tipo = jugada_previa["tipo"]
        if tipo == "EMBARCAR":
            flota = self._elegir_flota(previo, jugada_previa["origen"])
            if flota is not None:
                self.carga[flota] = self.carga.get(flota, 0) + 1
        elif tipo == "DESEMBARCAR":
            unidad = jugada_previa["unidad"]
            self.carga[unidad] = max(0, self.carga.get(unidad, 0) - 1)
        elif tipo == "PUENTE_AEREO":
            self.puentes_aereos_usados += 1
        elif tipo == "FORTIFICAR":
            self.fortificaciones_construidas[previo.faccion] = \
                self.fortificaciones_construidas.get(previo.faccion, 0) + 1

        if tipo in ("NAVEGAR", "TRAVESIA"):
            self.movidas_este_turno.add(jugada_previa["unidad"])
        if tipo == "TRAVESIA":
            self.travesias_este_turno.add(jugada_previa["unidad"])

        if tipo in ("AVANZAR", "ATACAR"):
            self.avance_pendiente = None
        if tipo == "ATACAR" and previo.jugador != "ia" \
                and previo.efecto.get("resultado") in ("DR", "DE", "EX") \
                and previo.efecto.get("avance_bloqueado", 0) == 0:
            destino = previo.jugada["destino"]
            atacantes = {legal["unidad"] for legal in previo.legales
                         if destino in legal.get("atacar", [])}
            if not atacantes and previo.jugada.get("unidad", -1) >= 0:
                atacantes = {previo.jugada["unidad"]}
            self.avance_pendiente = (previo.jugada["origen"], destino, atacantes)

    def _flotas_transporte_en(self, paso, origen):
        flotas = []
        for ficha in paso.fichas:
            if ficha["hex"] == origen and ficha["bando"] == 1 \
                    and paso.partida.vocab_ficha[ficha["id"]] == "Transporte naval":
                flotas.append(ficha["unidad"])
        for legal in paso.legales:
            if legal["origen"] != origen or legal.get("ficha") != 11:
                continue
            if legal["unidad"] in flotas:
                continue
            if "navegar" in legal or "travesia" in legal:
                flotas.append(legal["unidad"])
        return flotas

    def _elegir_flota(self, paso, origen):
        disponibles = [
            unidad for unidad in self._flotas_transporte_en(paso, origen)
            if unidad not in paso.movidas_este_turno
            and paso.carga.get(unidad, 0) < 2
        ]
        return min(disponibles) if disponibles else None

    def _reconstruir_avanzar(self):
        if self.avance_pendiente is None:
            return
        origen, destino, atacantes = self.avance_pendiente
        for unidad in sorted(atacantes):
            ficha = self.fichas_por_unidad.get(unidad)
            if ficha is None or ficha["bando"] != 1 or ficha["hex"] != origen:
                continue
            nombre = self.partida.vocab_ficha[ficha["id"]]
            if nombre not in FICHAS_TERRESTRES:
                continue
            if not self._puede_entrar_terrestre(destino, nombre):
                continue
            self._agregar_accion("AVANZAR", unidad, origen, destino)

    def _reconstruir_fortificar(self):
        if self.global_.get("ronda", 0) < 2:
            return
        if self.global_.get("pp_propios", 0) < self.COSTE_FORTIFICACION:
            return
        if self.fortificaciones_construidas.get(self.faccion, 0) >= self.LIMITE_FORTIFICACIONES:
            return
        for hexagono in range(self.partida.hex_count):
            if hexagono in self.fortificaciones or self.flags_hex[hexagono][3]:
                continue
            if self._hay_terrestre_propio(hexagono):
                self._agregar_accion("FORTIFICAR", -1, hexagono, hexagono)

    def _reconstruir_puente_aereo(self):
        if self.faccion != "NATIONALIST":
            return
        if self.global_.get("ronda", 0) > self.ULTIMO_TURNO_PUENTE_AEREO:
            return
        if self.puentes_aereos_usados >= self.CAPACIDAD_PUENTE_AEREO:
            return
        aerotransportables = {"Ejército", "Blindado", "Portugués"}
        for coordenada in self.PUENTE_AEREO_ORIGEN.values():
            origen = self.partida.coords_a_indice.get(coordenada)
            if origen is None:
                continue
            for ficha in self.fichas:
                if ficha["bando"] != 1 or ficha["hex"] != origen:
                    continue
                nombre = self.partida.vocab_ficha[ficha["id"]]
                if nombre not in aerotransportables:
                    continue
                if ficha.get("ha_atacado", 0):
                    continue
                if ficha.get("movimiento", 0) != self.MOVIMIENTO_MAXIMO.get(nombre, 0):
                    continue
                for coordenada_destino in self.PUENTE_AEREO_DESTINOS.values():
                    destino = self.partida.coords_a_indice.get(coordenada_destino)
                    if destino is None or not self.flags_hex[destino][0]:
                        continue
                    if self.bando_decodificado[destino] != 1:
                        continue
                    if not self._puede_entrar_terrestre(destino, nombre):
                        continue
                    self._agregar_accion("PUENTE_AEREO", ficha["unidad"], origen, destino)

    def _reconstruir_transporte_aereo(self):
        # El avión de transporte puede quedar fuera de los 5 huecos del estado.
        # Se detecta porque `legales` trae una entrada `cambio_base` con `ficha` 7.
        origenes = {
            legal["origen"] for legal in self.legales
            if "cambio_base" in legal and legal.get("ficha") == 7
        }
        if not origenes:
            return
        for origen in origenes:
            if not self._es_base_aerea(origen):
                continue
            for ficha in self.fichas:
                if ficha["bando"] != 1 or ficha["hex"] != origen:
                    continue
                nombre = self.partida.vocab_ficha[ficha["id"]]
                if nombre not in ("Ejército", "Guarnición"):
                    continue
                if ficha.get("ha_atacado", 0):
                    continue
                if ficha.get("movimiento", 0) != self.MOVIMIENTO_MAXIMO.get(nombre, 0):
                    continue
                for destino in range(self.partida.hex_count):
                    if destino == origen or not self._es_base_aerea(destino):
                        continue
                    if self.bando_decodificado[destino] != 1:
                        continue
                    if not self._puede_entrar_terrestre(destino, nombre):
                        continue
                    if self._distancia(destino, origen) <= self.AERONAVES_TRANSPORTE["Transporte aéreo"]:
                        self._agregar_accion("TRANSPORTE_AEREO", ficha["unidad"], origen, destino)

    def _transporte_naval_disponible(self, origen):
        return self._elegir_flota(self, origen) is not None

    def _reconstruir_embarcar(self):
        for ficha in self.fichas:
            if ficha["bando"] != 1:
                continue
            nombre = self.partida.vocab_ficha[ficha["id"]]
            if nombre not in FICHAS_TERRESTRES:
                continue
            if ficha.get("ha_atacado", 0):
                continue
            if ficha.get("movimiento", 0) != self.MOVIMIENTO_MAXIMO.get(nombre, 0):
                continue
            hexagono = ficha["hex"]
            if not self.flags_hex[hexagono][1] or self.bando_decodificado[hexagono] != 1:
                continue
            if not any(self._terreno(vecino) == "Mar" for vecino in self._vecinos(hexagono)):
                continue
            if self._transporte_naval_disponible(hexagono):
                self._agregar_accion("EMBARCAR", ficha["unidad"], hexagono, hexagono)

    def _reconstruir_desembarcar(self):
        for ficha in self.fichas:
            if ficha["bando"] != 1:
                continue
            if self.partida.vocab_ficha[ficha["id"]] != "Transporte naval":
                continue
            if self.carga.get(ficha["unidad"], 0) <= 0:
                continue
            origen = ficha["hex"]
            if ficha["unidad"] in self.travesias_este_turno:
                if not (self.flags_hex[origen][1] and self.bando_decodificado[origen] == 1):
                    continue
            destinos = [origen] if self._terreno(origen) != "Mar" else self._vecinos(origen)
            for destino in destinos:
                if self._puede_entrar_terrestre(destino):
                    self._agregar_accion("DESEMBARCAR", ficha["unidad"], origen, destino)
