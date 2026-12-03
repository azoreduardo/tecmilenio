"""API REST (Flask) del Proyecto final - MBIA2602 - Instrucciones 6 y 9.

Expone el agente inteligente (chatbot/NLP + clasificador visual) como un
servicio HTTP que consume tanto la interfaz Streamlit (app.py) como cualquier
otro cliente (app móvil, Postman, etc.). Un solo punto de entrada al modelo:
la lógica de IA vive en agente/ e integracion/, no en este archivo.

Endpoints:
    GET  /              Info del servicio.
    GET  /health         Para plataformas/balanceadores ("¿sigues vivo?").
    GET  /metrics        Monitoreo: solicitudes, errores, latencia, modos de decisión.
    POST /chat           JSON {"mensaje": "..."}                      -> solo texto.
    POST /predict-image  multipart "file"                              -> solo imagen.
    POST /procesar       multipart "mensaje" (opcional) + "file" (opcional) -> ambos.
"""
import logging
import sys
import time
import uuid
from pathlib import Path

from flask import Flask, jsonify, request
from werkzeug.utils import secure_filename

CARPETA = Path(__file__).parent
sys.path.insert(0, str(CARPETA / "agente"))
sys.path.insert(0, str(CARPETA / "integracion"))
sys.path.insert(0, str(CARPETA / "texto"))
sys.path.insert(0, str(CARPETA / "imagenes"))

from agente import AgenteInteligente  # noqa: E402

logging.basicConfig(
    filename=str(CARPETA / "api.log"), level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024  # 5 MB: protege memoria y modelo
EXTENSIONES_PERMITIDAS = {"jpg", "jpeg", "png"}
TEMP_DIR = CARPETA / "temp_uploads"

print("Cargando el agente inteligente (clasificador de texto + clasificador visual)...")
AGENTE = AgenteInteligente()  # se carga UNA sola vez al iniciar el servidor
print("Listo. API escuchando.")


def extension_valida(nombre: str) -> bool:
    return "." in nombre and nombre.rsplit(".", 1)[1].lower() in EXTENSIONES_PERMITIDAS


def guardar_archivo_temporal(archivo):
    """Valida y guarda el archivo subido en un temporal; devuelve (ruta, error).

    El nombre se prefija con un UUID: bajo carga concurrente, dos usuarios
    pueden subir un archivo con el MISMO nombre (p. ej. "comprobante.png") al
    mismo tiempo. Guardarlos con el nombre tal cual provocaba una condición de
    carrera real (un hilo borraba o sobrescribía el archivo que otro hilo
    apenas estaba leyendo), detectada durante la prueba de carga de la
    sección "Análisis de desempeño" del documento técnico.
    """
    nombre = secure_filename(archivo.filename or "")
    if not nombre or not extension_valida(nombre):
        return None, "Formato no permitido. Usa JPG, JPEG o PNG"
    TEMP_DIR.mkdir(exist_ok=True)
    destino = TEMP_DIR / f"{uuid.uuid4().hex}_{nombre}"
    archivo.save(destino)
    return destino, None


@app.get("/")
def inicio():
    return jsonify({
        "servicio": "Asistente virtual de Servicios Escolares - API",
        "endpoints": ["/chat", "/predict-image", "/procesar", "/health", "/metrics"],
    })


@app.get("/health")
def health():
    return jsonify({"estado": "ok"})


@app.get("/metrics")
def metrics():
    return jsonify(AGENTE.metricas())


@app.post("/chat")
def chat():
    datos = request.get_json(silent=True) or {}
    mensaje = str(datos.get("mensaje", "")).strip()
    if not mensaje:
        return jsonify({"error": "Envía un JSON con el campo 'mensaje' no vacío"}), 400

    t0 = time.time()
    decision = AGENTE.decidir_y_actuar(mensaje=mensaje)
    logging.info(
        "chat mensaje=%r modo=%s intencion=%s lat_ms=%.1f",
        mensaje, decision.modo, decision.intencion, (time.time() - t0) * 1000,
    )
    return jsonify(decision.to_dict())


@app.post("/predict-image")
def predict_image():
    if "file" not in request.files or not request.files["file"].filename:
        return jsonify({"error": "No se recibió el campo 'file'"}), 400

    ruta, error = guardar_archivo_temporal(request.files["file"])
    if error:
        return jsonify({"error": error}), 400

    try:
        decision = AGENTE.decidir_y_actuar(ruta_imagen=ruta)
    finally:
        ruta.unlink(missing_ok=True)  # no se conservan imágenes de usuarios (privacidad)

    logging.info("predict-image modo=%s clase_imagen=%s", decision.modo, decision.clase_imagen)
    return jsonify(decision.to_dict())


@app.post("/procesar")
def procesar():
    """Endpoint combinado: texto, imagen o ambos en una sola solicitud."""
    mensaje = (request.form.get("mensaje") or "").strip() or None
    ruta = None

    if "file" in request.files and request.files["file"].filename:
        ruta, error = guardar_archivo_temporal(request.files["file"])
        if error:
            return jsonify({"error": error}), 400

    if mensaje is None and ruta is None:
        return jsonify({"error": "Envía 'mensaje', un archivo 'file', o ambos"}), 400

    try:
        decision = AGENTE.decidir_y_actuar(mensaje=mensaje, ruta_imagen=ruta)
    finally:
        if ruta:
            ruta.unlink(missing_ok=True)

    logging.info(
        "procesar mensaje=%r modo=%s intencion=%s clase_imagen=%s",
        mensaje, decision.modo, decision.intencion, decision.clase_imagen,
    )
    return jsonify(decision.to_dict())


@app.errorhandler(413)
def demasiado_grande(_):
    return jsonify({"error": "El archivo supera el límite de 5 MB"}), 413


@app.errorhandler(500)
def error_interno(_):
    logging.exception("Error interno del servidor")
    return jsonify({"error": "Error interno del servidor"}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, threaded=True)
