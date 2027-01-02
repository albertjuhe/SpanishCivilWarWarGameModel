import torch

def buildTiradaTensor(dataset,tensorsWarGame):
    ## Start Vectores de entrenamiento
    coord_qr = tensorsWarGame.tensorCoordNormalize(dataset[0].coord_qr_norm)
    total_casillas = dataset[0].hex_count

    estados_pasos = []
    acciones_legales_codificadas = []
    origenes = []
    destinos = []
    indices_jugada_real = []
    for paso in dataset[0].pasos:
        v_terreno, resume_ficha_cada_casilla,v_ha_atacado, v_reserva, v_suministros = tensorsWarGame.tensorTerrenoFicha(dataset[0].coord_qr_norm, dataset[0].id_terreno,paso.ids_ficha,paso.existe_ficha,paso.fichas)

        bando_por_casilla = tensorsWarGame.tensorBandoEnCadaCasilla(paso.bando_hex)

        elementos_en_cada_casilla = tensorsWarGame.tensorElementosQueHayEnCadaCasilla(paso.flags_hex)

        zona_suministros = tensorsWarGame.tensorConInformacionBinaria(paso.suministro_hex)

        zoc_enemiga = tensorsWarGame.tensorConInformacionBinaria(paso.zoc_enemiga)

        t_puentes = tensorsWarGame.tensorPuentesMaps(paso.puentes, dataset[0].direcciones, dataset[0].coord_qr_norm)

        t_fuerza, t_movimiento = tensorsWarGame.tensorCarateristicasFicha(dataset[0].coord_qr_norm, paso.fichas)

        t_global = tensorsWarGame.tensorGlobal(paso.global_,total_casillas)
        t_fase = tensorsWarGame.tensorFase(paso.fase,total_casillas)
        # End vectores de entrenamiento

        # Start el vector de los posibles movimientos legales - para el attention
        acciones_paso = []
        for accion_legal in paso.acciones_legales:
            legal_encoded = tensorsWarGame.tensorAction(accion_legal,  coord_qr) # encoder 16
            acciones_paso.append(legal_encoded)

        if acciones_paso:
            acciones_legales_codificadas.append(torch.stack(acciones_paso))  # (N, 16)
        else:
            acciones_legales_codificadas.append(torch.zeros((0, 16)))
        # End posibles movimientos legales

        indices_jugada_real.append(paso.jugada_indice)

        # Start origen - destino
        origenes_paso = [accion[2] for accion in paso.acciones_legales]
        destinos_paso = [accion[3] for accion in paso.acciones_legales]
        origenes.append(torch.tensor(origenes_paso, dtype=torch.long))
        destinos.append(torch.tensor(destinos_paso, dtype=torch.long))
        # End origen - destino

        # print("Definicion de coordenadas normalizadas:",coord_qr.shape)
        # print("Definicion de tipo de terreno de cada casilla:",v_terreno.shape)
        # print("Fichas en cada casilla, en cada casilla hasta 5 unidades:",resume_ficha_cada_casilla.shape)
        # print("Que bando hay en cada casilla (-1,0,1):",bando_por_casilla.shape)
        # print("Elementos en cada casilla (ciudad, puente, rio,...):",elementos_en_cada_casilla.shape)
        # print("Zona suministros:",zona_suministros.shape)
        # print("Zoc enemiga:",zoc_enemiga.shape)
        # print("Puentes:",t_puentes.shape)
        # print("Fuerza por casilla:",t_fuerza.shape)
        # print("Movimientos por casilla:",t_movimiento.shape)
        # print("Ha atacado:",v_ha_atacado.shape)
        # print("Reserva:",v_reserva.shape)
        # print("suministros:",v_suministros.shape)
        # print("global:",t_global.shape)
        # print("fase:",t_fase.shape)
        # print("legal_encoded:", legal_encoded.shape)

        # construimos el vector de estado del paso
        vector_paso = torch.cat(
            [
                coord_qr,
                v_terreno,
                resume_ficha_cada_casilla,
                bando_por_casilla,
                elementos_en_cada_casilla,
                zona_suministros,
                zoc_enemiga,
                t_puentes,
                t_fuerza,
                t_movimiento,
                v_ha_atacado,
                v_reserva,
                v_suministros,
                t_global,
                t_fase
            ],
            dim=1
        )
        # print("Paso:", vector_paso.shape)
        # paso.resultado:
        # - 1 → la facción que hizo ese paso acabó ganando la campaña.
        # - 0 → la facción que hizo ese paso acabó perdiendo la campaña.
        # - null → la campaña no terminó.
        estados_pasos.append([vector_paso,paso.resultado])

    # print("Total Pasos:", len(estados_pasos))
    # print("Total acciones legales codificadas:", len(acciones_legales_codificadas))
    # print("Total origenes:", len(origenes))
    # print("Total destinos:", len(destinos))

    return estados_pasos, acciones_legales_codificadas, origenes, destinos, indices_jugada_real
