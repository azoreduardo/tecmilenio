"""Interfaz web (Streamlit) del Proyecto final - MBIA2602 - Instrucciones 5, 7 y 8.

No carga ningún modelo directamente: solo envía texto y/o imagen a la API
Flask (api.py) y muestra la respuesta del agente inteligente (modo de
decisión, confianza, estado de coincidencia y acciones ejecutadas).
`API_URL` se lee de los *Secrets* de Streamlit Cloud o, si no existen, de una
variable de entorno, para apuntar a la API local o a la ya desplegada sin
tocar el código.
"""
import os

import requests
import streamlit as st


def _api_url() -> str:
    try:
        return st.secrets["API_URL"]
    except (KeyError, FileNotFoundError, st.errors.StreamlitSecretNotFoundError):
        return os.getenv("API_URL", "http://localhost:5000")


API_URL = _api_url()


st.set_page_config(page_title="Asistente virtual de Servicios Escolares", page_icon="🎓", layout="wide")

for clave, valor in {
    "historial": [],
    "imagen_pendiente": None,
    "imagen_pendiente_nombre": None,
    "uploader_key": 0,  # se incrementa para "vaciar" el file_uploader tras cada envío
}.items():
    st.session_state.setdefault(clave, valor)


def llamar_api(ruta: str, **kwargs):
    """Llama a la API y devuelve (datos, error) sin romper la interfaz."""
    try:
        r = requests.post(f"{API_URL}{ruta}", timeout=30, **kwargs)
        datos = r.json()
        return (datos, None) if r.ok else (None, datos.get("error", "Error desconocido"))
    except requests.exceptions.RequestException:
        return None, "El servicio de IA no está disponible en este momento. Intenta de nuevo en unos minutos."


def badge_modo(decision: dict) -> str:
    """Resume en una línea cómo decidió el agente, para mostrarla bajo la respuesta."""
    emoji = {"reactivo": "⚡", "deliberativo": "🧭", "error": "⚠️"}.get(decision["modo"], "")
    partes = [f"{emoji} modo: {decision['modo']}"]
    if decision.get("intencion"):
        conf = decision.get("confianza_intencion")
        partes.append(f"intención: {decision['intencion']}" + (f" ({conf:.0%})" if conf is not None else ""))
    if decision.get("clase_imagen"):
        conf = decision.get("confianza_imagen")
        partes.append(f"imagen: {decision['clase_imagen']}" + (f" ({conf:.0%})" if conf is not None else ""))
    if decision.get("estado_coincidencia"):
        partes.append(f"coincidencia: {decision['estado_coincidencia']}")
    if decision.get("acciones"):
        partes.append(f"acciones: {', '.join(decision['acciones'])}")
    partes.append(f"{decision.get('latencia_ms', 0):.0f} ms")
    return " · ".join(partes)


def enviar(mensaje, imagen_bytes, imagen_nombre):
    files = {"file": (imagen_nombre, imagen_bytes, "image/png")} if imagen_bytes else None
    data = {"mensaje": mensaje} if mensaje else {}
    datos, error = llamar_api("/procesar", data=data, files=files)

    st.session_state.historial.append({"rol": "user", "contenido": mensaje or "(sin texto)", "imagen": imagen_bytes})
    if error:
        st.session_state.historial.append({"rol": "assistant", "contenido": error, "meta": None})
    else:
        st.session_state.historial.append(
            {"rol": "assistant", "contenido": datos["respuesta"], "meta": badge_modo(datos)}
        )

    st.session_state.imagen_pendiente = None
    st.session_state.imagen_pendiente_nombre = None
    st.session_state.uploader_key += 1  # cambia la key -> el file_uploader queda vacío


# ---------------- barra lateral: estado del servicio y control de sesión ----------------
with st.sidebar:
    st.header("Servicios Escolares")
    try:
        requests.get(f"{API_URL}/health", timeout=3).json()
        st.success("🟢 API en línea")
    except requests.exceptions.RequestException:
        st.error("🔴 API fuera de línea")

    with st.expander("📊 Métricas del servicio"):
        try:
            metr = requests.get(f"{API_URL}/metrics", timeout=3).json()
            c1, c2 = st.columns(2)
            c1.metric("Solicitudes", metr["solicitudes"])
            c2.metric("Errores", metr["errores"])
            st.metric("Latencia promedio", f"{(metr['latencia_promedio_ms'] or 0):.0f} ms")
            st.caption(
                f"Reactivas: {metr['decisiones_reactivas']} · "
                f"Deliberativas: {metr['decisiones_deliberativas']} · "
                f"Tasa de error: {metr['tasa_error']:.0%}"
            )
        except requests.exceptions.RequestException:
            st.caption("Métricas no disponibles.")

    if st.button("🗑️ Borrar conversación"):
        st.session_state.historial = []
        st.session_state.imagen_pendiente = None
        st.session_state.uploader_key += 1
        st.rerun()

    st.divider()
    st.caption(
        "Prototipo educativo: los resultados son aproximados y no deben usarse para "
        "decisiones críticas. No subas imágenes con datos personales sensibles de otras "
        "personas; los archivos se procesan en memoria y no se conservan en el servidor."
    )

# ---------------- encabezado ----------------
st.title("🎓 Asistente virtual de Servicios Escolares")
st.caption(
    "Pregunta sobre horarios, pago de colegiatura, constancias o soporte de plataformas, "
    "y/o adjunta una imagen (comprobante de pago, constancia, credencial o captura de error)."
)
with st.expander("ℹ️ ¿Cómo funciona?"):
    st.markdown(
        "Un **agente inteligente híbrido** coordina dos modelos: un clasificador de "
        "intenciones (TF-IDF + SVM) para el texto y una CNN (ResNet50) para la imagen. "
        "Si el caso es simple, el agente responde de inmediato (**modo reactivo**); si "
        "detecta un conflicto entre texto e imagen, una imagen poco clara o una "
        "intención no reconocida, **delibera** y pide más información en vez de "
        "adivinar. Cuando la consulta es de soporte de plataformas, además registra un "
        "reporte real con folio de seguimiento."
    )

# ---------------- historial de la conversación ----------------
for turno in st.session_state.historial:
    with st.chat_message(turno["rol"]):
        if turno.get("imagen"):
            st.image(turno["imagen"], width=220)
        st.write(turno["contenido"])
        if turno.get("meta"):
            st.caption(turno["meta"])

# ---------------- adjuntar imagen (opcional) ----------------
archivo = st.file_uploader(
    "📎 Adjuntar imagen (opcional, máx. 5 MB)",
    type=["jpg", "jpeg", "png"],
    key=f"uploader_{st.session_state.uploader_key}",
)
if archivo is not None:
    if archivo.size > 5 * 1024 * 1024:
        st.error("El archivo supera 5 MB. Adjunta una imagen más ligera.")
    else:
        st.session_state.imagen_pendiente = archivo.getvalue()
        st.session_state.imagen_pendiente_nombre = archivo.name
        col_prev, col_btn = st.columns([1, 3])
        with col_prev:
            st.image(archivo, caption="Lista para enviar", width=150)
        with col_btn:
            st.write("")
            if st.button("📤 Enviar solo la imagen"):
                enviar(None, st.session_state.imagen_pendiente, st.session_state.imagen_pendiente_nombre)
                st.rerun()

# ---------------- entrada de texto ----------------
mensaje = st.chat_input("Escribe tu mensaje y presiona Enter (se enviará junto con la imagen, si adjuntaste una)")
if mensaje:
    enviar(mensaje, st.session_state.imagen_pendiente, st.session_state.imagen_pendiente_nombre)
    st.rerun()
