# Modelo v1 (archivado)

Primer modelo del proyecto, entrenado sobre retos de 91 hexágonos y etiqueta `resultado` (0/1).

## Contenido
- Código original del primer modelo (lector, embeddings, tensor, MLP y entrenamiento).
- `models/SimpleModel.pth`: pesos del modelo entrenado.
- `datos_ejemplo/campana_ejemplo.jsonl`: ejemplo del JSONL v3 de campaña (1.571 hexágonos).
  Es un ejemplo de formato, no un dataset completo: quedó en 7 rondas, `terminada: false` y sin etiquetas.

## Por qué se archiva
El modelo v2 parte de cero: mapa de campaña de 1.571 hexágonos, acción legal como salida y aprendizaje por imitación / RL.
