# Asistente virtual de Servicios Escolares — Proyecto final

Proyecto final del curso **Desarrollo de Aplicaciones de Inteligencia Artificial**
(MBIA2602). Integra y amplía los avances 1 y 2 (chatbot basado en reglas →
clasificador de intenciones TF-IDF/SVM + clasificador visual ResNet50 +
integración multimodal) con un **agente inteligente**, una **API REST (Flask)**
y una **interfaz web (Streamlit)**, desplegadas en la nube.

> Los avances 1 y 2, tal como fueron entregados y calificados, quedaron
> preservados en la etiqueta
> [`avances-1-y-2-entregados`](https://github.com/azoreduardo/tecmilenio/tree/avances-1-y-2-entregados)
> en vez de mantenerse como carpetas activas en `main`.

## Estructura

```text
proyecto-final/
├── README.md                        # este archivo
├── datos/
│   └── reportes_soporte.csv         # reportes de soporte registrados (folio consecutivo)
├── texto/
│   ├── dataset_intenciones.py       # 174 frases etiquetadas (7 intenciones)
│   ├── preprocesamiento.py          # tokenización, stopwords, stemming (NLTK)
│   ├── clasificador_texto.py        # TF-IDF + Naive Bayes / SVM + métricas
│   ├── evaluar.py                   # pruebas funcionales (14 frases nuevas)
│   └── resultados/                  # métricas, matrices de confusión, modelo (.joblib)
├── imagenes/
│   ├── generar_dataset.py           # genera 520 imágenes sintéticas "limpias" (4 clases)
│   ├── generar_dataset_dificil.py   # 60 imágenes degradadas (proxy de fotos reales)
│   ├── dataset/                     # train/val/test por clase (generado, *no versionado*)
│   ├── dataset_dificil/             # conjunto degradado (generado, *no versionado*)
│   ├── clasificador_imagenes.py     # ResNet50 (transfer learning) + métricas
│   ├── evaluar.py                   # pruebas funcionales (12 imágenes "limpias")
│   ├── evaluar_stress_test.py       # pruebas funcionales (60 imágenes "difíciles")
│   └── resultados/                  # métricas, matrices, curvas, modelo .pt (*no versionado*)
└── integracion/
    ├── asistente_multimodal.py      # combina texto + imagen en una sola respuesta coherente
    ├── evaluar.py                   # pruebas funcionales (texto + imagen + ambos)
    └── resultados_integracion.json  # transcripción de la demo (generado)
```

**Próximamente en esta carpeta** (en construcción): `agente/` (agente inteligente
híbrido que coordina el chatbot y el clasificador visual), `api.py` (API REST con
Flask) y `app.py` (interfaz web con Streamlit).

> **Nota:** `imagenes/dataset/`, `imagenes/dataset_dificil/` (imágenes sintéticas)
> y `imagenes/resultados/modelo_imagenes.pt` (90 MB, el ResNet50 ya entrenado) están
> en `.gitignore` porque son **regenerables** con los scripts de abajo; no tiene
> sentido versionar artefactos binarios grandes que un script reproduce en minutos.

## Cómo ejecutarlo

```bash
pip install nltk scikit-learn pillow matplotlib joblib torch torchvision numpy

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

Cada componente tiene su propio `evaluar.py` (pruebas funcionales): corre una
lista fija de casos **no usados en el entrenamiento**, compara lo esperado contra
lo detectado y guarda el resultado en `pruebas/casos.csv` (generado, no versionado).

```bash
# Requiere haber corrido antes el paso correspondiente de "Cómo ejecutarlo"
python texto/evaluar.py                 # 14 frases nuevas -> texto/pruebas/casos.csv
python imagenes/evaluar.py              # 12 imágenes "limpias" -> imagenes/pruebas/casos.csv
python imagenes/evaluar_stress_test.py  # 60 imágenes "difíciles" -> resultados/metricas_stress_test.json
python integracion/evaluar.py           # texto, imagen y ambos combinados -> integracion/pruebas/casos.csv
```

## Resultados

| Componente | Métrica principal |
| --- | --- |
| Clasificador de texto (SVM + TF-IDF, 174 frases) | 93.18 % accuracy |
| Clasificador visual (ResNet50), prueba "limpia" | 100 % accuracy / precision / recall / F1 |
| Clasificador visual (ResNet50), prueba "dificil" (proxy real) | 48.33 % accuracy / 36.06 % F1-macro |

El documento técnico final (con arquitectura del agente, API, interfaz,
despliegue, resultados y consideraciones éticas) se agregará a esta carpeta
conforme avance el proyecto.
