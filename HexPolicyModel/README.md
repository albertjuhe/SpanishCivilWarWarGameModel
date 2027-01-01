# HexPolicyModel (v2)

Segundo modelo del proyecto, para campañas completas sobre el mapa de 1.571 hexágonos. Se ha construido desde cero respecto al modelo v1 (archivado en `legacy_modelo_v1/`), incluido el lector del JSONL.

El objetivo final es un agente capaz de jugar una campaña completa. El primer paso es un modelo de imitación (*behavior cloning*): aprende a reproducir las jugadas registradas en campañas jugadas por Albert, y más adelante se podrá pasar a refuerzo (RL).

## Flujo de datos

1. El juego (Godot) escribe una campaña completa en un JSONL:
   - Una línea de cabecera con mapa, vocabularios y datos estáticos.
   - Una línea por paso con el estado antes de jugar, las acciones legales, la jugada realizada, el efecto y el resultado.
2. `src/json_reader_war_game.py` lee el JSONL y construye objetos `PlayData` / `Paso`:
   - Decodifica RLE (`bando_hex`, `suministro_hex`, `zoc_enemiga`).
   - Recompone `flags_hex` del paso con puentes y fortificaciones.
   - Expande `legales` a `acciones_legales`, lista de tuplas `(tipo, unidad, origen, destino)`.
   - Calcula `jugada_indice`: posición de la jugada real dentro de `acciones_legales` (`-1` si su tipo aún no está mapeado).
3. `src/build_tirada_tensor.py` convierte cada paso en tensores:
   - Estado del tablero `(1571, 99)`, guardado en `estados_pasos`.
   - Acciones legales codificadas `(N, 16)`, en `acciones_legales_codificadas`.
   - Hexágonos de origen y destino `(N,)`, en `origenes` y `destinos`.
   - Índice de la jugada real, en `indices_jugada_real`.
4. `src/train.py` monta el modelo y entrena paso a paso con `CrossEntropyLoss`, usando la acción jugada como etiqueta.

## Tensores

### Estado del tablero: `(1571, 99)`

Cada fila es un hexágono. Las 99 columnas salen de `src/embedding.py`:

- Coordenadas normalizadas (2).
- Terreno y fichas mediante embeddings (`EmbeddingsFichaTerreno`).
- Bando, flags (ciudad, puente, aeródromo, carretera, río…), suministro, ZOC enemiga y puentes.
- Fuerza y movimiento agregados por hexágono.
- Estado de las fichas: ha atacado, reserva y suministro.
- Contexto global y fase repetidos en los 1.571 hexágonos.

### Acción legal: `(N, 16)`

Cada fila describe una acción legal del paso:

- Tipo (`MOVER`, `MARCHA`, `NAVEGAR`, `TRAVESIA`, `CAMBIO_BASE`, `ATACAR`, `BOMBARDEAR`): embedding de 3.
- Unidad: embedding de 9.
- Coordenadas de origen y destino: 2 + 2.

Los embeddings de `TensorsWarGame` se cargan con `requires_grad_(False)` (congelados) en esta fase.

## Arquitectura

`H = 64` (de momento, elegido random probar 64 y 128).

1. `HexEncoder`: `(1571, 99) → (1571, 64)`, un vector `h_hex` por hexágono.
2. `ActionEncoder`: `(N, 16) → (N, 64)`, una query `q` por acción legal.
3. `CrossAttention(dim=64)`:
   - `K = Linear_K(h_hex)`, `V = Linear_V(h_hex)`, `q = Linear_Q(query)`.
   - `scores = q @ K.T / sqrt(64)` → `(N, 1571)`.
   - `weights = softmax(scores, dim=-1)` sobre los hexágonos.
   - `contexto = weights @ V` → `(N, 64)`: resumen del tablero que “mira” cada acción.
4. `WarModel` (scorer): recibe `[q, contexto, h_origen, h_destino]` → `(N, 256)` y devuelve un logit por acción `(N,)`.
   - `q` da la identidad de la acción; `contexto` el tablero filtrado; `h_origen` / `h_destino` los hexágonos extremos.
5. Salida: `logits` `(N,)`. `CrossEntropyLoss` aplica `log_softmax` sobre las `N` acciones y compara con `indices_jugada_real[i]`. En inferencia, `argmax` elige la acción.

Hay dos softmax distintos: el de la atención (reparte peso sobre los 1.571 hexágonos) y el de salida (reparte probabilidad sobre las `N` acciones legales).

### Construcción de `CrossAttention`, paso a paso

#### 1. Qué queremos resolver

En un paso hay `N` acciones legales (en esta campaña, entre 2 y 3.344). La red tiene que puntuar cada una mirando el tablero entero, que son 1.571 hexágonos. Pasar `1571 × N` pares por un MLP sería carísimo y además cada acción debería poder “elegir” qué hexágonos le importan.

La atención resuelve justo eso: cada acción consulta los 1.571 hexágonos, se queda con una mezcla ponderada de los que más le afectan, y resume todo en un vector `contexto` de 64.

#### 2. Por qué hay tres proyecciones (`K`, `V`, `Q`)

`h_hex` ya tiene 64 dimensiones, pero para la attention usamos tres vistas distintas de la información:

- **K (key)**: “qué ofrece este hexágono” para que una acción lo encuentre.
- **V (value)**: “qué información aporta este hexágono” cuando una acción decide mirarlo.
- **Q (query)**: “qué está buscando esta acción” en el tablero.

Todas salen de `nn.Linear(64, 64)` (parámetros aprendidos), así que la red aprende a construir K, V y Q útiles:

```python
key    = self.k(h_hex)      # (1571, 64)
value  = self.v(h_hex)      # (1571, 64)
query  = self.q(queries)    # (N, 64)   donde queries = ActionEncoder(acciones)
```

No se compara `h_hex` con `query` directamente: se compara la proyección `K` con la proyección `Q`.

#### 3. Scores: parecido entre cada acción y cada hexágono

Multiplicamos `query` por `key^T`:

```python
scores = query @ key.T / math.sqrt(64)   # (N, 1571)
```

Cada número `scores[a, h]` es el producto escalar entre la acción `a` y el hexágono `h`:

- más alto → la acción y el hexágono “encajan” más;
- más bajo → menos relación.

Se divide por `sqrt(64)` para que los valores no crezcan demasiado con la dimensión y el `softmax` no se sature.

#### 4. Softmax: repartir atención sobre los 1.571 hexágonos

```python
weights = torch.softmax(scores, dim=-1)  # (N, 1571)
```

Se hace `softmax` sobre la última dimensión, es decir, **sobre los hexágonos**. Para cada acción `a`, sus 1.571 pesos suman 1 (100 %). Si el modelo aprende que una acción solo depende de dos hexágonos, `weights[a]` será `0.5` en esos dos y casi `0` en el resto.

Ejemplo con una acción y 3 hexágonos:

```text
weights = [0.70, 0.20, 0.10]   # suma 1
```

#### 5. Contexto: mezclar los values con esos pesos

```python
contexto = weights @ value   # (N, 64)
```

Para cada acción se calcula una suma ponderada de los `value` de todos los hexágonos. Con el ejemplo anterior:

```text
Value H0 = [10, 2, 0, 8]
Value H1 = [ 0, 8, 4, 6]
Value H2 = [ 0, 4, 10, 2]

Contexto = 0.7 * H0 + 0.2 * H1 + 0.1 * H2
         = [7.0, 3.4, 1.8, 7.0]
```

El `contexto` es un resumen, específico de esa acción, de los hexágonos que la acción ha decidido mirar. No sustituye a la acción: se concatena con `q` en el scorer.

#### 6. Por qué se vuelve a usar `q` en el scorer

`q` y `contexto` responden a preguntas distintas:

- `q`: qué acción es (tipo, unidad, origen, destino).
- `contexto`: qué parte del tablero le importa a esa acción.

El `contexto` es una media ponderada de los `value` y puede ser muy parecido para dos acciones distintas (por ejemplo, `MOVER` y `ATACAR` sobre el mismo hexágono). Por eso el scorer recibe también `q`, además de `h_origen` y `h_destino`:

```python
entrada = torch.cat([q, contexto, h_origen, h_destino], dim=-1)  # (N, 256)
logits = scorer(entrada).squeeze(-1)                            # (N,)
```

Así `q` actúa como una conexión residual: el scorer no tiene que reconstruir la acción a partir del contexto.

#### 7. Las dos softmax que hay en la red

1. **Softmax de atención**, dentro de `CrossAttention`: reparte peso sobre los **1.571 hexágonos** para construir el contexto de cada acción. Forma `(N, 1571)`.
2. **Softmax de salida**, dentro de `CrossEntropyLoss`: reparte probabilidad sobre las **N acciones legales** del paso para elegir la jugada. Forma `(N,)`.

Son cosas diferentes: la primera decide “a qué hexágonos mirar”; la segunda decide “qué acción jugar”.

### Flujo completo de un paso

```text
JSONL (un paso)
    │
    ├─ estado (1571 hexágonos) ───────────────▶ HexEncoder ──▶ h_hex (1571, 64)
    │                                                              │
    ├─ N acciones legales ────────────────────▶ ActionEncoder ─▶ q (N, 64)
    │                                                   │          │
    │                                                   ▼          ▼
    │                                             CrossAttention: q @ K^T / sqrt(64)
    │                                                   │
    │                                                   ▼
    │                                             softmax sobre hexágonos (N, 1571)
    │                                                   │
    │                                                   ▼
    │                                             contexto = weights @ V (N, 64)
    │                                                              │
    ├─ origen/destino de cada acción ─────────▶ h_hex[origen], h_hex[destino] (N, 64)
    │                                                              │
    └──────────────────────────────────────▶ concatenar [q, contexto, h_origen, h_destino]
                                                                   │
                                                                   ▼
                                                            scorer (256 → 64 → 1)
                                                                   │
                                                                   ▼
                                                        logits (N,) ──▶ CrossEntropyLoss
                                                                       contra indices_jugada_real[i]
```

En inferencia no hay etiqueta: se aplica `argmax(logits)` para elegir la acción legal con mayor puntuación, se ejecuta en el juego y se recalcula el estado para el siguiente paso.

## Entrenamiento actual

- Campaña: `data/CAMP_2026-12-28T21-38-16_227034.jsonl` (504 pasos, 17 rondas, ganó `REPUBLICAN`, Albert como República).
- 468 pasos válidos (`indices_jugada_real >= 0` y `N > 0`); 36 pasos tienen `-1` porque usan tipos aún no mapeados (`AVANZAR`, `COMBATE_NAVAL`, `PUENTE`, `EMBARCAR`, `DESEMBARCAR`, `PUENTE_AEREO`, `FORTIFICAR`, `TRANSPORTE_AEREO`).
- Bucle: una muestra = un paso; `optimizer.zero_grad()` por paso; `CrossEntropyLoss(logits.unsqueeze(0), [indice])`.
- Se entrena con `Adam(lr=1e-3)` sobre `HexEncoder`, `ActionEncoder`, `CrossAttention` y scorer.
- Resultado de las primeras 5 épocas: loss medio de `4.73` a `3.75`; el pipeline funciona.

## Estructura

- `src/json_reader_war_game.py`: lector del JSONL y expansión de legales.
- `src/load_data.py`: carga un JSONL.
- `src/decode_RLE.py`: decodificación RLE.
- `src/embedding.py`, `src/embegging_ficha_terreno.py`: tensores de estado y acción.
- `src/build_tirada_tensor.py`: construcción de tensores por paso.
- `src/hex_encoder.py`, `src/action_encoder.py`, `src/cross_attention.py`, `src/war_model.py`: piezas de la red.
- `src/train.py`: entrenamiento.
- `data/`: JSONL de campañas (ignorado por Git). `campana_ejemplo.jsonl` es un ejemplo antiguo incompleto; la campaña buena es `CAMP_2026-12-28T21-38-16_227034.jsonl`.

## Pendiente

- Añadir los tipos de acción que faltan a `TIPOS` para usar los 36 pasos restantes.
- Separar validación (idealmente otra campaña) y medir accuracy por época.
- Jugar más campañas, sobre todo con Nacionales, para variar el dataset.
- Revisar si los embeddings deben seguir congelados.
- Añadir acción de pasar/terminar fase para que el modelo pueda jugar una campaña completa en inferencia.
