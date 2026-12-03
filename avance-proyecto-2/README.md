# Asistente virtual de Servicios Escolares — Avance de Proyecto 2

Amplía el chatbot basado en reglas del Avance 1 con un clasificador de intenciones
entrenado (TF-IDF + SVM/Naive Bayes), un clasificador visual (CNN ResNet50 con
transferencia de aprendizaje) y una integración multimodal entre ambos.

## Estructura

```text
avance-proyecto-2/
├── README.md                        # este archivo
├── AVANCE DE PROYECTO 2.md          # documento de entrega original (Semana 5, sin cambios)
├── texto/
│   ├── dataset_intenciones.py       # 174 frases etiquetadas (7 intenciones)
│   ├── preprocesamiento.py          # tokenización, stopwords, stemming (NLTK)
│   ├── clasificador_texto.py        # TF-IDF + Naive Bayes / SVM + métricas
│   ├── evaluar.py                   # pruebas funcionales (14 frases nuevas)
│   ├── pruebas/casos.csv            # resultado de evaluar.py (generado)
│   └── resultados/                  # métricas, matrices de confusión, modelo (.joblib)
├── imagenes/
│   ├── generar_dataset.py           # genera 520 imágenes sintéticas "limpias" (4 clases)
│   ├── generar_dataset_dificil.py   # 60 imágenes degradadas (proxy de fotos reales)
│   ├── dataset/                     # train/val/test por clase (generado, *no versionado*)
│   ├── dataset_dificil/             # conjunto degradado (generado, *no versionado*)
│   ├── clasificador_imagenes.py     # ResNet50 (transfer learning) + métricas
│   ├── evaluar.py                   # pruebas funcionales (12 imágenes "limpias")
│   ├── evaluar_stress_test.py       # pruebas funcionales (60 imágenes "difíciles")
│   ├── pruebas/casos.csv            # resultado de evaluar.py (generado)
│   └── resultados/                  # métricas, matrices, curvas, modelo .pt (*no versionado*)
└── integracion/
    ├── asistente_multimodal.py      # combina texto + imagen en una sola respuesta coherente
    ├── evaluar.py                   # pruebas funcionales (texto + imagen + ambos)
    ├── pruebas/casos.csv            # resultado de evaluar.py (generado)
    └── resultados_integracion.json  # transcripción de la demo (generado)
```

> **Nota:** `imagenes/dataset/` y `imagenes/dataset_dificil/` (imágenes sintéticas) y
> `imagenes/resultados/modelo_imagenes.pt` (90 MB, el ResNet50 ya entrenado) están
> en `.gitignore` porque son **regenerables** con los scripts de abajo; no tiene
> sentido versionar artefactos binarios grandes que un script reproduce en minutos.

## Mejoras aplicadas para el Proyecto final (retroalimentación del Avance 2)

El profesor (Mackenson Polché) pidió, sobre este avance: revisar la coherencia de las
respuestas de la integración, indicar explícitamente cuándo texto e imagen no
coinciden, ampliar el conjunto de frases y probar el clasificador visual con
documentos reales. El documento de entrega original (`AVANCE DE PROYECTO 2.md`) se
deja intacto como registro histórico; estas correcciones se aplicaron directamente al
código, que es lo que reutiliza el Proyecto final:

1. **Integración coherente:** `asistente_multimodal.py` ya no concatena la respuesta de
   texto con la de imagen cuando ambas describen la misma acción (antes repetía, p. ej.,
   "Levanté un reporte de soporte… un asesor te contactará" **dos veces**). Ahora compone
   una sola respuesta según 3 estados posibles (`coincide`, `no_coincide`,
   `sin_relacion_directa`), expuestos también en `procesar_detallado()` para que la API
   y el agente del Proyecto final puedan decidir con esa información.
2. **Dataset textual ampliado:** de 105 a **174 frases** (+8-10 ejemplos nuevos por
   intención, incluyendo las frases reales de `avance-proyecto-1/reportes_soporte.csv`).
   El modelo SVM pasó de 92.59 % a **93.18 %** de accuracy.
3. **Prueba con "documentos reales":** `generar_dataset_dificil.py` degrada las mismas
   plantillas sintéticas (perspectiva, iluminación desigual, baja resolución, compresión
   JPEG y ruido fuerte) para simular una foto real, sin usar documentos reales de
   estudiantes (privacidad). `evaluar_stress_test.py` corre el modelo ya entrenado
   contra ese conjunto: la accuracy **cae de 100 % a 48.33 %**, confirmando
   empíricamente la limitación que ya se discutía como hipótesis en el Avance 2.

## Cómo ejecutarlo

```bash
pip install nltk scikit-learn pillow matplotlib joblib torch torchvision

# 1) Generar el dataset de imágenes sintéticas
python imagenes/generar_dataset.py

# 2) Entrenar y evaluar el clasificador de texto (TF-IDF + Naive Bayes/SVM)
python texto/clasificador_texto.py

# 3) Entrenar y evaluar el clasificador visual (ResNet50 + transfer learning)
python imagenes/clasificador_imagenes.py

# 4) Correr la demo del asistente multimodal (texto + imagen)
python integracion/asistente_multimodal.py

# 5) (Opcional) generar el conjunto "dificil" y evaluar el modelo visual contra él
python imagenes/generar_dataset_dificil.py
python imagenes/evaluar_stress_test.py
```

## Pruebas

Cada componente tiene su propio `evaluar.py` (pruebas funcionales, mismo criterio
que [`avance-proyecto-1/evaluar.py`](../avance-proyecto-1/evaluar.py)): corre una
lista fija de casos **no usados en el entrenamiento**, compara lo esperado contra
lo detectado y guarda el resultado en `pruebas/casos.csv`.

```bash
# Requiere haber corrido antes el paso correspondiente de "Cómo ejecutarlo"
python texto/evaluar.py             # 14 frases nuevas -> texto/pruebas/casos.csv
python imagenes/evaluar.py          # 12 imágenes de prueba "limpias" -> imagenes/pruebas/casos.csv
python imagenes/evaluar_stress_test.py  # 60 imágenes "difíciles" -> resultados/metricas_stress_test.json
python integracion/evaluar.py       # texto, imagen y ambos combinados -> integracion/pruebas/casos.csv
```

## Resultados

| Componente | Métrica principal |
| --- | --- |
| Clasificador de texto (SVM + TF-IDF, 174 frases) | 93.18 % accuracy |
| Clasificador visual (ResNet50), prueba "limpia" | 100 % accuracy / precision / recall / F1 |
| Clasificador visual (ResNet50), prueba "dificil" (proxy real) | 48.33 % accuracy / 36.06 % F1-macro |

Ver el análisis completo del Avance 2 (incluyendo limitaciones y conclusiones
originales) en [`AVANCE DE PROYECTO 2.md`](./AVANCE%20DE%20PROYECTO%202.md).
