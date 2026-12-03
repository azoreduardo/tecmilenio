"""Integración multimodal: texto (intenciones) + imagen (tipo de documento).

Proyecto final - MBIA2602 (hereda del Avance de Proyecto 2, instrucciones 9 y 10).
Combina el clasificador de intenciones (texto/clasificador_texto.py) con el
clasificador visual (imagenes/clasificador_imagenes.py) para que el Asistente
virtual de Servicios Escolares pueda:
    1) Procesar un mensaje de texto y responder según la intención detectada.
    2) Clasificar una imagen adjunta (documento) e interpretar su contenido.
    3) Combinar ambos: confirmar si lo que el usuario dice coincide con lo que
       se detecta en la imagen que adjuntó.

Requiere haber ejecutado antes:
    python ../texto/clasificador_texto.py
    python ../imagenes/clasificador_imagenes.py
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import torch
from PIL import Image

CARPETA = Path(__file__).parent
TEXTO_DIR = CARPETA.parent / "texto"
IMAGENES_DIR = CARPETA.parent / "imagenes"

# Los módulos "preprocesamiento" y "clasificador_imagenes" deben ser importables
# para poder deserializar los modelos guardados con joblib/torch.save.
sys.path.insert(0, str(TEXTO_DIR))
sys.path.insert(0, str(IMAGENES_DIR))

from clasificador_imagenes import TRANSFORM_EVAL, construir_modelo  # noqa: E402

# --------------------------------------------------------------------------
# Respuestas del asistente según la intención detectada en el texto.
# Mismo dominio y tono que el Avance de Proyecto 1 (chatbot.py), pero ahora la
# intención se obtiene con el clasificador de Machine Learning (TF-IDF + SVM).
# --------------------------------------------------------------------------
RESPUESTAS_TEXTO = {
    "saludo": "¡Hola! Soy el asistente virtual de Servicios Escolares. ¿En qué te ayudo?",
    "consultar_horario": "Atendemos de lunes a viernes de 9:00 a 18:00 horas.",
    "pagar_colegiatura": "Puedes pagar tu colegiatura en el portal de pagos; la fecha límite es el día 5 de cada mes.",
    "solicitar_constancia": "Puedes solicitar tu constancia desde el portal del alumno; se entrega en 2 días hábiles.",
    "soporte_plataforma": "Levanté un reporte de soporte. Un asesor de TI te contactará en menos de 24 horas.",
    "despedida": "¡Gracias por escribir! Que tengas un excelente día.",
    "fallback": "No estoy seguro de haber entendido. Puedo ayudarte con horarios, pagos, constancias o soporte.",
}

# Qué significa cada clase visual y cómo se interpreta dentro de la conversación.
# "intencion_relacionada" es la intención de texto a la que normalmente corresponde
# ese documento (None cuando el documento no resuelve un trámite específico, como
# la credencial, que solo sirve para validar identidad en cualquier trámite).
INTERPRETACION_IMAGEN = {
    "comprobante_pago": {
        "mensaje": "Veo que adjuntaste un comprobante de pago.",
        "intencion_relacionada": "pagar_colegiatura",
        "accion": "Quedó registrado el pago de tu colegiatura; no necesitas hacer nada más.",
        "nombre": "tu comprobante de pago",
    },
    "constancia": {
        "mensaje": "Veo que adjuntaste una constancia.",
        "intencion_relacionada": "solicitar_constancia",
        "accion": "Tu constancia fue recibida y validada por el sistema.",
        "nombre": "tu constancia",
    },
    "credencial": {
        "mensaje": "Veo que adjuntaste tu credencial de estudiante.",
        "intencion_relacionada": None,
        "accion": "Tu identidad quedó validada para continuar el trámite.",
        "nombre": "tu credencial de estudiante",
    },
    "captura_error": {
        "mensaje": "Veo que adjuntaste una captura de un error de plataforma.",
        "intencion_relacionada": "soporte_plataforma",
        "accion": "Levanté un reporte de soporte con esta evidencia. Un asesor de TI te contactará en menos de 24 horas.",
        "nombre": "la captura del error",
    },
}


def cargar_clasificador_texto():
    ruta = TEXTO_DIR / "resultados" / "modelo_intenciones.joblib"
    if not ruta.exists():
        raise FileNotFoundError(
            f"No se encontró {ruta}. Ejecuta primero: python ../texto/clasificador_texto.py"
        )
    return joblib.load(ruta)


def cargar_clasificador_imagenes():
    ruta = IMAGENES_DIR / "resultados" / "modelo_imagenes.pt"
    if not ruta.exists():
        raise FileNotFoundError(
            f"No se encontró {ruta}. Ejecuta primero: python ../imagenes/clasificador_imagenes.py"
        )
    checkpoint = torch.load(ruta, map_location="cpu", weights_only=False)
    clases = checkpoint["clases"]
    modelo = construir_modelo(len(clases))
    modelo.load_state_dict(checkpoint["state_dict"])
    modelo.eval()
    return modelo, clases


class AsistenteMultimodal:
    def __init__(self):
        paquete_texto = cargar_clasificador_texto()
        self.vectorizador = paquete_texto["vectorizador"]
        self.modelo_texto = paquete_texto["modelo"]
        self.nombre_modelo_texto = paquete_texto["nombre_modelo"]
        self.modelo_imagenes, self.clases_imagenes = cargar_clasificador_imagenes()

    def clasificar_texto(self, mensaje: str) -> str:
        vector = self.vectorizador.transform([mensaje])
        return self.modelo_texto.predict(vector)[0]

    def clasificar_texto_con_confianza(self, mensaje: str) -> tuple[str, float]:
        """Igual que clasificar_texto, pero además calcula una confianza.

        LinearSVC no expone predict_proba (no es un clasificador probabilístico).
        Como proxy honesto de confianza se aplica softmax sobre los márgenes de
        decisión (decision_function) de cada clase: mientras más lejos quede la
        clase ganadora de las demás, más "segura" se considera la predicción.
        """
        vector = self.vectorizador.transform([mensaje])
        etiqueta = self.modelo_texto.predict(vector)[0]
        try:
            margenes = self.modelo_texto.decision_function(vector)[0]
            exp = np.exp(margenes - np.max(margenes))
            probabilidades = exp / exp.sum()
            indice = list(self.modelo_texto.classes_).index(etiqueta)
            confianza = float(probabilidades[indice])
        except AttributeError:
            # Si el modelo seleccionado sí da probabilidades reales (p. ej. Naive Bayes).
            confianza = float(self.modelo_texto.predict_proba(vector).max())
        return etiqueta, confianza

    def clasificar_imagen(self, ruta_imagen: Path) -> str:
        imagen = Image.open(ruta_imagen).convert("RGB")
        tensor = TRANSFORM_EVAL(imagen).unsqueeze(0)
        with torch.no_grad():
            salida = self.modelo_imagenes(tensor)
            indice = salida.argmax(dim=1).item()
        return self.clases_imagenes[indice]

    def clasificar_imagen_con_confianza(self, ruta_imagen: Path) -> tuple[str, float]:
        """Igual que clasificar_imagen, pero además devuelve la probabilidad
        (softmax) de la clase ganadora."""
        imagen = Image.open(ruta_imagen).convert("RGB")
        tensor = TRANSFORM_EVAL(imagen).unsqueeze(0)
        with torch.no_grad():
            salida = self.modelo_imagenes(tensor)
            probabilidades = torch.softmax(salida, dim=1)[0]
            indice = int(probabilidades.argmax())
        return self.clases_imagenes[indice], float(probabilidades[indice])

    def procesar_detallado(self, mensaje: str | None = None, ruta_imagen: Path | None = None) -> dict:
        """Procesa texto, imagen o ambos y arma UNA respuesta coherente (sin repetir
        la misma acción dos veces) junto con los datos que la explican.

        Devuelve un diccionario con la intención y la clase visual detectadas, el
        estado de coincidencia entre ambos canales ("coincide", "no_coincide",
        "sin_relacion_directa" o None si solo llegó un canal) y la respuesta final.
        Este detalle es el que reutilizan la API y el agente del Proyecto final
        para decidir si deben pedir más información al usuario.
        """
        intencion = None
        clase_imagen = None
        confianza_intencion = None
        confianza_imagen = None
        estado = None

        if mensaje and not ruta_imagen:
            intencion, confianza_intencion = self.clasificar_texto_con_confianza(mensaje)
            respuesta = RESPUESTAS_TEXTO.get(intencion, RESPUESTAS_TEXTO["fallback"])

        elif ruta_imagen and not mensaje:
            clase_imagen, confianza_imagen = self.clasificar_imagen_con_confianza(ruta_imagen)
            info = INTERPRETACION_IMAGEN[clase_imagen]
            respuesta = f"{info['mensaje']} {info['accion']}"

        elif mensaje and ruta_imagen:
            intencion, confianza_intencion = self.clasificar_texto_con_confianza(mensaje)
            clase_imagen, confianza_imagen = self.clasificar_imagen_con_confianza(ruta_imagen)
            info = INTERPRETACION_IMAGEN[clase_imagen]
            texto_resp = RESPUESTAS_TEXTO.get(intencion, RESPUESTAS_TEXTO["fallback"])

            if info["intencion_relacionada"] == intencion:
                # Texto e imagen piden lo mismo: UNA sola acción, citando la imagen
                # como evidencia en vez de repetir la misma frase dos veces.
                estado = "coincide"
                respuesta = (
                    f"{texto_resp} Esto coincide con {info['nombre']} que adjuntaste, "
                    "así que no necesitas enviarme nada más."
                )
            elif info["intencion_relacionada"] is not None:
                # La imagen sí resuelve un trámite específico, pero no el que pide
                # el texto: se avisa de forma explícita en vez de mezclar ambas
                # respuestas como si fueran compatibles.
                estado = "no_coincide"
                respuesta = (
                    f"{texto_resp} Sin embargo, la imagen que adjuntaste parece ser "
                    f"{info['nombre']}, que no corresponde a esa solicitud. Verifica "
                    "que sea el archivo correcto o dime si necesitas algo distinto."
                )
            else:
                # La imagen (p. ej. la credencial) no resuelve un trámite por sí
                # misma: aporta valor por separado (validar identidad) sin forzar
                # una coincidencia que no existe.
                estado = "sin_relacion_directa"
                respuesta = f"{texto_resp} Además, {info['nombre']} que adjuntaste quedó validada para confirmar tu identidad."

        else:
            respuesta = "No recibí ningún mensaje ni imagen para analizar."

        return {
            "respuesta": respuesta,
            "intencion": intencion,
            "clase_imagen": clase_imagen,
            "estado_coincidencia": estado,
            "confianza_intencion": confianza_intencion,
            "confianza_imagen": confianza_imagen,
        }

    def procesar(self, mensaje: str | None = None, ruta_imagen: Path | None = None) -> str:
        """Procesa texto, imagen o ambos y arma una respuesta combinada (ver
        procesar_detallado para el desglose intención/clase/estado)."""
        return self.procesar_detallado(mensaje, ruta_imagen)["respuesta"]


CASOS_DEMO = [
    {"mensaje": "Hola, buenas tardes", "imagen": None},
    {"mensaje": "¿Cuál es el horario de atención?", "imagen": None},
    {"mensaje": None, "imagen": "comprobante_pago"},
    {"mensaje": None, "imagen": "captura_error"},
    {"mensaje": "Ya pagué mi colegiatura, aquí está mi comprobante", "imagen": "comprobante_pago"},
    {"mensaje": "No puedo entrar a Canvas", "imagen": "captura_error"},
    {"mensaje": "Necesito mi constancia de estudios", "imagen": "credencial"},
    # Caso de desacuerdo explícito entre texto e imagen (pide constancia, pero
    # adjunta un comprobante de pago): valida que la respuesta ya no finja una
    # coincidencia que no existe.
    {"mensaje": "Necesito mi constancia de estudios", "imagen": "comprobante_pago"},
]


def ejemplo_imagen(clase: str) -> Path:
    """Toma una imagen de prueba del split 'test' generado para esa clase."""
    carpeta = IMAGENES_DIR / "dataset" / "test" / clase
    return next(carpeta.glob("*.png"))


def main():
    asistente = AsistenteMultimodal()
    print(f"Modelo de texto cargado: {asistente.nombre_modelo_texto}")
    print(f"Clases visuales: {asistente.clases_imagenes}\n")

    transcripcion = []
    for caso in CASOS_DEMO:
        ruta_imagen = ejemplo_imagen(caso["imagen"]) if caso["imagen"] else None
        respuesta = asistente.procesar(caso["mensaje"], ruta_imagen)

        entrada_txt = caso["mensaje"] or "(sin texto)"
        entrada_img = f"[imagen: {caso['imagen']}]" if caso["imagen"] else "(sin imagen)"
        print(f"Tú: {entrada_txt} {entrada_img}")
        print(f"Bot: {respuesta}\n")
        transcripcion.append(
            {"entrada_texto": caso["mensaje"], "entrada_imagen": caso["imagen"], "respuesta": respuesta}
        )

    salida = CARPETA / "resultados_integracion.json"
    with open(salida, "w", encoding="utf-8") as f:
        json.dump(transcripcion, f, ensure_ascii=False, indent=2)
    print(f"Transcripción guardada en: {salida}")


if __name__ == "__main__":
    main()
