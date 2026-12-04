# Asistente virtual de Servicios Escolares — Proyecto final

Proyecto final del curso **Desarrollo de Aplicaciones de Inteligencia Artificial**
(MBIA2602). Integra y amplía los avances 1 y 2 (chatbot basado en reglas →
clasificador de intenciones TF-IDF/SVM + clasificador visual ResNet50 +
integración multimodal) con un **agente inteligente híbrido**, una **API REST
(Flask)** y una **interfaz web (Streamlit)**, desplegadas en la nube.

> Los avances 1 y 2, tal como fueron entregados y calificados, quedaron
> preservados en la etiqueta
> [`avances-1-y-2-entregados`](https://github.com/azoreduardo/tecmilenio/tree/avances-1-y-2-entregados)
> en vez de mantenerse como carpetas activas en `main`.

## Demo

**App en vivo:** https://tecmilenio-proyecto-final.streamlit.app

**Video de demostración** (~5:56 min, narrado): recorre el problema y objetivo, la
arquitectura, el repositorio, el despliegue, los tres modos de decisión del agente
(reactivo, reactivo con acción real, y deliberativo), las evidencias de pruebas,
métricas de clasificación y del chatbot, consideraciones éticas y el plan de mejoras
futuras, directamente sobre la aplicación pública.

<video src="https://github.com/user-attachments/assets/a31ab402-cd69-4d86-a974-f352fa084eb5" controls width="640">
  Tu visor de Markdown no soporta video embebido; descárgalo directamente:
  <a href="./video/video_demo_proyecto_final.mp4">video/video_demo_proyecto_final.mp4</a>.
</video>

## Arquitectura

![Diagrama de arquitectura](./diagrama_arquitectura.png)

Usuario → Cloudflare Tunnel (URL pública) → **Streamlit** (`app.py`) → **API
Flask** (`api.py`) → **Agente inteligente híbrido** (`agente/agente.py`), que
coordina el **chatbot/NLP** (`texto/`) y el **clasificador visual**
(`imagenes/`) a través de la **integración multimodal**
(`integracion/asistente_multimodal.py`), con monitoreo y registro
transversal (`api.log`, `metricas()`, `datos/reportes_soporte.csv`).

## Estructura

```text
proyecto-final/
├── README.md
├── requirements.txt                 # dependencias para desplegar
├── api.py                           # API REST Flask (instrucciones 6 y 9)
├── app.py                           # interfaz web Streamlit (instrucciones 5, 7 y 8)
├── diagrama_arquitectura.png        # diagrama de arquitectura final (entregable)
├── generar_diagrama_arquitectura.py
├── video/
│   └── video_demo_proyecto_final.mp4  # video de demostración narrado (~3:35 min)
├── datos/
│   └── reportes_soporte.csv         # reportes de soporte (folio consecutivo, acción real del agente)
├── agente/
│   ├── agente.py                    # agente inteligente HÍBRIDO (instrucciones 2 y 3)
│   ├── evaluar.py                   # pruebas funcionales (7 casos: reactivo/deliberativo/error)
│   └── resultados_agente.json       # transcripción de la demo (generado)
├── texto/                           # clasificador de intenciones (TF-IDF + SVM, 174 frases)
├── imagenes/                        # clasificador visual (ResNet50, 4 clases)
└── integracion/                     # AsistenteMultimodal: compone texto + imagen en una respuesta coherente
```

> **Nota:** `imagenes/dataset/`, `imagenes/dataset_dificil/` (imágenes sintéticas),
> `imagenes/resultados/modelo_imagenes.pt` (90 MB) y los artefactos de runtime
> (`api.log`, `temp_uploads/`) están en `.gitignore`: son regenerables o
> temporales y no tiene sentido versionarlos.

## El agente inteligente híbrido

`agente/agente.py` implementa un agente **híbrido** (Tema 11): combina una
capa **reactiva** (responde de inmediato cuando el caso es simple) con una
capa **deliberativa** (planea un paso adicional cuando detecta duda o
conflicto), en vez de responder siempre con una única regla fija.

**Flujo de coordinación:** percibe (normaliza texto/imagen) → `AsistenteMultimodal`
clasifica ambos canales → el agente decide el modo → (si delibera) planea el
siguiente paso → ejecuta acciones reales (registra un reporte de soporte con
folio) → registra la decisión para monitoreo.

| Entra en modo **deliberativo** cuando… | Siguiente paso |
| --- | --- |
| Texto e imagen no coinciden (`estado_coincidencia = no_coincide`) | `pedir_confirmacion_documento` |
| La imagen se clasifica con confianza < 60 % | `pedir_foto_mas_clara` |
| La intención es `fallback` o su confianza < 30 % | `ofrecer_opciones` |

Los umbrales (60 % para imagen, 30 % para texto) se calibraron empíricamente
comparando la confianza real del modelo sobre imágenes limpias (77-99 %) vs.
difíciles (39-53 %), y frases claras (36-70 %) vs. ambiguas (17-20 %).

Si el chatbot o el clasificador visual fallan (imagen corrupta, modelo no
cargado), `decidir_y_actuar()` lo captura y responde con un mensaje claro en
vez de propagar la excepción (manejo de errores, instrucción 9).

## Cómo ejecutarlo localmente

```bash
pip install -r requirements.txt

# 1) Generar el dataset de imágenes sintéticas y entrenar los dos clasificadores
python imagenes/generar_dataset.py
python texto/clasificador_texto.py
python imagenes/clasificador_imagenes.py

# 2) (Opcional) generar el conjunto "dificil" para el stress-test del modelo visual
python imagenes/generar_dataset_dificil.py

# 3) Probar el agente por consola (8 casos: reactivo, deliberativo x3, acción real, error)
python agente/agente.py

# 4) Levantar la API Flask (puerto 5000)
python api.py

# 5) En otra terminal, levantar la interfaz Streamlit (puerto 8501)
streamlit run app.py
```

Abre `http://localhost:8501` en el navegador: la interfaz habla con la API en
`http://localhost:5000` por defecto (variable de entorno `API_URL`).

## Pruebas

Cada componente tiene su propio `evaluar.py` (pruebas funcionales):

```bash
python texto/evaluar.py                 # 14 frases nuevas
python imagenes/evaluar.py              # 12 imágenes "limpias"
python imagenes/evaluar_stress_test.py  # 60 imágenes "difíciles" (proxy de documentos reales)
python integracion/evaluar.py           # texto, imagen y ambos combinados
python agente/evaluar.py                # modo reactivo/deliberativo/error (7 casos)
```

## Resultados

| Componente | Métrica principal |
| --- | --- |
| Clasificador de texto (SVM + TF-IDF, 174 frases) | 93.18 % accuracy |
| Clasificador visual (ResNet50), prueba "limpia" | 100 % accuracy / precision / recall / F1 |
| Clasificador visual (ResNet50), prueba "dificil" (proxy real) | 48.33 % accuracy / 36.06 % F1-macro |
| Agente inteligente (modo reactivo/deliberativo/error) | 7/7 (100 %) casos de prueba correctos |

## Despliegue

Siguiendo los recursos del proyecto base (GitHub + Streamlit Community Cloud +
Cloudflare Tunnel):

1. **API Flask (`api.py`):** se ejecuta desde Google Colab y se publica con un
   túnel de Cloudflare. Abre [`Despliegue_API_Colab.ipynb`](./Despliegue_API_Colab.ipynb)
   en Colab y corre las celdas en orden; la última celda imprime la URL pública
   temporal (`https://xxxxx.trycloudflare.com`).
2. **Interfaz Streamlit (`app.py`):** se despliega en
   [share.streamlit.io](https://share.streamlit.io) conectando este repositorio
   y eligiendo `proyecto-final/app.py` como archivo principal. En
   *Settings → Secrets* se agrega `API_URL = "<url del túnel>"` (ver
   [`.streamlit/secrets.toml.example`](./.streamlit/secrets.toml.example)).

> El túnel de Cloudflare es temporal: solo funciona mientras el cuaderno de
> Colab siga corriendo, y la URL cambia cada vez que se reinicia. Para una URL
> permanente de la API, el mismo `api.py` + `requirements.txt` se pueden
> desplegar en Heroku/Render/AWS (ver la sección "Despliegue en la nube" del
> documento técnico, que también analiza esta decisión).

**Estado actual:** la app está desplegada y verificada en vivo en
https://tecmilenio-proyecto-final.streamlit.app, consumiendo una API que
corre en Colab + túnel de Cloudflare (ver el video de demostración arriba).
Si la app muestra "API fuera de línea", es porque esa sesión de Colab se
desconectó; basta con volver a correr [`Despliegue_API_Colab.ipynb`](./Despliegue_API_Colab.ipynb)
y actualizar el secreto `API_URL` en Streamlit Cloud con la nueva URL.
