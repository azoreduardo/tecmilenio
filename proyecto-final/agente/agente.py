"""Agente inteligente HIBRIDO para el Asistente virtual de Servicios Escolares.

Proyecto final - MBIA2602 - Instrucciones 2 y 3.

Arquitectura (Tema 11):
    - Capa REACTIVA (condición → acción, sin "pensar"): cuando el caso es
      simple -- un solo canal con intención clara, o texto e imagen de
      acuerdo con confianza suficiente -- el agente responde de inmediato con
      la respuesta ya compuesta por AsistenteMultimodal.
    - Capa DELIBERATIVA (planifica un paso extra antes de responder): cuando
      el caso NO es simple -- texto e imagen en conflicto, confianza baja en
      cualquiera de los dos clasificadores, o intención sin reconocer
      (fallback) -- el agente decide un "siguiente_paso" (pedir confirmación,
      pedir una foto más clara, u ofrecer el menú de opciones) en vez de
      aplicar una regla fija que podría estar equivocada.

Flujo de coordinación (percibe → decide → actúa → registra):

    Usuario (texto y/o imagen)
        -> percibir()            normaliza la entrada
        -> AsistenteMultimodal   clasifica texto (NLP) e imagen (visión)
        -> _es_caso_simple()     decide el modo: reactivo o deliberativo
        -> _deliberar()          (solo modo deliberativo) planea el siguiente paso
        -> _ejecutar_acciones()  efectos reales (p. ej. registra un reporte de soporte)
        -> Decision              respuesta + confianza + explicación + siguiente paso
        -> metricas()            monitoreo acumulado (solicitudes, errores, latencia)

Si el chatbot o el clasificador visual fallan (modelo no cargado, imagen
corrupta, etc.), decidir_y_actuar() lo captura y responde con un mensaje claro
en vez de propagar la excepción a la interfaz (instrucción 9: manejo de errores).
"""
import csv
import json
import logging
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

CARPETA = Path(__file__).parent
RAIZ = CARPETA.parent

sys.path.insert(0, str(RAIZ / "integracion"))
sys.path.insert(0, str(RAIZ / "texto"))

from asistente_multimodal import AsistenteMultimodal  # noqa: E402
from preprocesamiento import normalizar  # noqa: E402

REPORTES_PATH = RAIZ / "datos" / "reportes_soporte.csv"

# Umbrales calibrados empíricamente (ver proyecto-final/README.md / documento
# técnico): se midió la confianza real del modelo sobre imágenes "limpias"
# (0.77-0.99), imágenes "difíciles" (0.39-0.53) y frases claras vs. ambiguas
# (0.36-0.70 vs. 0.17-0.20), y se fijó el umbral justo entre ambos grupos.
UMBRAL_CONFIANZA_IMAGEN = 0.60
UMBRAL_CONFIANZA_INTENCION = 0.30

PLATAFORMAS = {
    "canvas": ["canvas"],
    "correo institucional": ["correo", "outlook"],
    "blackboard": ["blackboard", "collaborate"],
}

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("agente_inteligente")


@dataclass
class Decision:
    """Resultado de decidir_y_actuar(): lo que consumen la API y la interfaz."""

    modo: str  # "reactivo" | "deliberativo" | "error"
    respuesta: str
    intencion: Optional[str]
    clase_imagen: Optional[str]
    confianza_intencion: Optional[float]
    confianza_imagen: Optional[float]
    estado_coincidencia: Optional[str]
    siguiente_paso: str
    acciones: list = field(default_factory=list)
    latencia_ms: float = 0.0

    def to_dict(self) -> dict:
        return {
            "modo": self.modo,
            "respuesta": self.respuesta,
            "intencion": self.intencion,
            "clase_imagen": self.clase_imagen,
            "confianza_intencion": self.confianza_intencion,
            "confianza_imagen": self.confianza_imagen,
            "estado_coincidencia": self.estado_coincidencia,
            "siguiente_paso": self.siguiente_paso,
            "acciones": self.acciones,
            "latencia_ms": round(self.latencia_ms, 1),
        }


class AgenteInteligente:
    """Agente híbrido que coordina el chatbot/NLP y el clasificador visual."""

    def __init__(self, asistente: "AsistenteMultimodal | None" = None):
        self.asistente = asistente or AsistenteMultimodal()
        self._metricas = {
            "solicitudes": 0,
            "errores": 0,
            "reactivo": 0,
            "deliberativo": 0,
            "latencias_ms": [],
        }

    # ------------------------------------------------------------ percibir
    def percibir(self, mensaje, ruta_imagen):
        """Normaliza la entrada cruda del usuario antes de clasificarla."""
        mensaje = mensaje.strip() if mensaje and mensaje.strip() else None
        ruta_imagen = Path(ruta_imagen) if ruta_imagen else None
        return mensaje, ruta_imagen

    # ------------------------------------------------------- caso simple?
    def _es_caso_simple(self, detalle: dict) -> bool:
        """Un caso es 'simple' (capa reactiva) si no hay ninguna señal de
        conflicto, duda o fallo de reconocimiento que amerite deliberar."""
        if detalle["estado_coincidencia"] == "no_coincide":
            return False
        if detalle["intencion"] == "fallback":
            return False
        conf_txt = detalle["confianza_intencion"]
        if conf_txt is not None and conf_txt < UMBRAL_CONFIANZA_INTENCION:
            return False
        conf_img = detalle["confianza_imagen"]
        if conf_img is not None and conf_img < UMBRAL_CONFIANZA_IMAGEN:
            return False
        return True

    # ------------------------------------------------------------ deliberar
    def _deliberar(self, detalle: dict) -> tuple[str, str]:
        """Planifica (respuesta, siguiente_paso) para un caso que NO es simple.

        En vez de una única regla fija, evalúa 3 posibles causas en orden de
        prioridad (conflicto > imagen ambigua > intención no reconocida) y
        responde de forma distinta según cuál se presentó.
        """
        clase_imagen = detalle["clase_imagen"]
        estado = detalle["estado_coincidencia"]
        conf_img = detalle["confianza_imagen"]
        conf_txt = detalle["confianza_intencion"]

        if estado == "no_coincide":
            return detalle["respuesta"], "pedir_confirmacion_documento"

        if clase_imagen and conf_img is not None and conf_img < UMBRAL_CONFIANZA_IMAGEN:
            return (
                f"No logro identificar bien la imagen que adjuntaste (confianza {conf_img:.0%}). "
                "¿Podrías tomar la foto con más luz, de frente y sin recortar el documento? "
                "También puedes escribirme directamente qué trámite necesitas.",
                "pedir_foto_mas_clara",
            )

        if detalle["intencion"] == "fallback" or (conf_txt is not None and conf_txt < UMBRAL_CONFIANZA_INTENCION):
            return (
                "No logré identificar tu solicitud con seguridad. Puedo ayudarte con: "
                "horarios de atención, pago de colegiatura, constancias o soporte de plataformas. "
                "¿Cuál de estos necesitas?",
                "ofrecer_opciones",
            )

        # Red de seguridad: si no hubo una razón reconocida para deliberar,
        # no se inventa un mensaje nuevo; se usa la respuesta ya compuesta.
        return detalle["respuesta"], "ninguno"

    # --------------------------------------------------------------- actuar
    def _detectar_plataforma(self, mensaje: str) -> str:
        texto = normalizar(mensaje or "")
        for plataforma, palabras in PLATAFORMAS.items():
            if any(re.search(rf"\b{normalizar(p)}\b", texto) for p in palabras):
                return plataforma
        return "sin especificar"

    def _registrar_reporte(self, plataforma: str, detalle_mensaje: str) -> int:
        """Guarda un reporte real en datos/reportes_soporte.csv con folio
        consecutivo (la misma lógica del Avance 1, que antes no se ejecutaba:
        el Avance 2 solo devolvía un texto fijo sin registrar nada)."""
        REPORTES_PATH.parent.mkdir(parents=True, exist_ok=True)
        filas_previas = 0
        if REPORTES_PATH.exists():
            with open(REPORTES_PATH, encoding="utf-8") as f:
                filas_previas = max(sum(1 for _ in f) - 1, 0)
        folio = filas_previas + 1
        es_nuevo = not REPORTES_PATH.exists()
        with open(REPORTES_PATH, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if es_nuevo:
                writer.writerow(["folio", "plataforma", "mensaje"])
            writer.writerow([folio, plataforma, detalle_mensaje])
        return folio

    def _ejecutar_acciones(self, detalle: dict, mensaje) -> list[str]:
        """Efectos reales (no solo texto) que dispara el agente según lo detectado."""
        acciones = []
        if detalle["intencion"] == "soporte_plataforma" and detalle["estado_coincidencia"] != "no_coincide":
            plataforma = self._detectar_plataforma(mensaje or "")
            detalle_reporte = mensaje or f"[imagen adjunta: {detalle['clase_imagen']}]"
            folio = self._registrar_reporte(plataforma, detalle_reporte)
            acciones.append(f"reporte_registrado#{folio:04d}({plataforma})")
        return acciones

    # -------------------------------------------------------- decidir_y_actuar
    def decidir_y_actuar(self, mensaje=None, ruta_imagen=None) -> Decision:
        """Percibe → decide (reactivo o deliberativo) → actúa → registra."""
        t0 = time.time()
        mensaje, ruta_imagen = self.percibir(mensaje, ruta_imagen)
        self._metricas["solicitudes"] += 1

        try:
            detalle = self.asistente.procesar_detallado(mensaje, ruta_imagen)
        except Exception:  # manejo de errores: nunca truena la interfaz
            self._metricas["errores"] += 1
            logger.exception("Error al procesar mensaje=%r imagen=%s", mensaje, ruta_imagen)
            return Decision(
                modo="error",
                respuesta="Ocurrió un problema al analizar tu mensaje o imagen. Intenta de nuevo en un momento.",
                intencion=None,
                clase_imagen=None,
                confianza_intencion=None,
                confianza_imagen=None,
                estado_coincidencia=None,
                siguiente_paso="reintentar",
                acciones=[],
                latencia_ms=(time.time() - t0) * 1000,
            )

        if self._es_caso_simple(detalle):
            modo, respuesta, siguiente_paso = "reactivo", detalle["respuesta"], "ninguno"
        else:
            modo = "deliberativo"
            respuesta, siguiente_paso = self._deliberar(detalle)

        acciones = self._ejecutar_acciones(detalle, mensaje)
        for accion in acciones:
            if accion.startswith("reporte_registrado"):
                folio = accion.split("#")[1].split("(")[0]
                respuesta += f" (Folio de seguimiento: #{folio}.)"

        self._metricas[modo] = self._metricas.get(modo, 0) + 1
        latencia_ms = (time.time() - t0) * 1000
        self._metricas["latencias_ms"].append(latencia_ms)
        logger.info(
            "modo=%s intencion=%s clase_imagen=%s estado=%s latencia_ms=%.1f",
            modo, detalle["intencion"], detalle["clase_imagen"], detalle["estado_coincidencia"], latencia_ms,
        )

        return Decision(
            modo=modo,
            respuesta=respuesta,
            intencion=detalle["intencion"],
            clase_imagen=detalle["clase_imagen"],
            confianza_intencion=detalle["confianza_intencion"],
            confianza_imagen=detalle["confianza_imagen"],
            estado_coincidencia=detalle["estado_coincidencia"],
            siguiente_paso=siguiente_paso,
            acciones=acciones,
            latencia_ms=latencia_ms,
        )

    # -------------------------------------------------------------- métricas
    def metricas(self) -> dict:
        lat = self._metricas["latencias_ms"]
        return {
            "solicitudes": self._metricas["solicitudes"],
            "errores": self._metricas["errores"],
            "tasa_error": round(self._metricas["errores"] / max(self._metricas["solicitudes"], 1), 3),
            "decisiones_reactivas": self._metricas.get("reactivo", 0),
            "decisiones_deliberativas": self._metricas.get("deliberativo", 0),
            "latencia_promedio_ms": round(sum(lat) / len(lat), 1) if lat else None,
        }


# --------------------------------------------------------------------------
# Demo por consola: un caso de cada tipo de decisión (reactivo, deliberativo
# en sus 3 variantes, acción real registrada y manejo de errores).
# --------------------------------------------------------------------------
def _imagen_limpia(clase: str) -> Path:
    return next((RAIZ / "imagenes" / "dataset" / "test" / clase).glob("*.png"))


def _imagen_dificil(clase: str) -> Path:
    return next((RAIZ / "imagenes" / "dataset_dificil" / clase).glob("*.png"))


CASOS_DEMO = [
    {"titulo": "Reactivo (texto claro)", "mensaje": "¿Cuál es el horario de atención?", "imagen": None},
    {"titulo": "Reactivo (imagen clara)", "mensaje": None, "imagen": ("limpia", "comprobante_pago")},
    {"titulo": "Reactivo (texto + imagen coinciden)", "mensaje": "Ya pagué mi colegiatura, aquí está mi comprobante",
     "imagen": ("limpia", "comprobante_pago")},
    {"titulo": "Reactivo + acción real (reporte de soporte)", "mensaje": "No puedo entrar a Canvas",
     "imagen": ("limpia", "captura_error")},
    {"titulo": "Deliberativo (texto e imagen NO coinciden)", "mensaje": "Necesito mi constancia de estudios",
     "imagen": ("limpia", "comprobante_pago")},
    {"titulo": "Deliberativo (imagen de baja confianza)", "mensaje": None, "imagen": ("dificil", "credencial")},
    {"titulo": "Deliberativo (intención no reconocida)", "mensaje": "cual es tu color favorito", "imagen": None},
    {"titulo": "Manejo de errores (archivo no es una imagen)", "mensaje": None, "imagen": "__invalida__"},
]


def main():
    agente = AgenteInteligente()
    transcripcion = []

    for caso in CASOS_DEMO:
        imagen_spec = caso["imagen"]
        if imagen_spec == "__invalida__":
            ruta_imagen = CARPETA / "_archivo_no_valido.tmp"
            ruta_imagen.write_text("esto no es una imagen")
        elif imagen_spec is None:
            ruta_imagen = None
        else:
            origen, clase = imagen_spec
            ruta_imagen = _imagen_limpia(clase) if origen == "limpia" else _imagen_dificil(clase)

        decision = agente.decidir_y_actuar(caso["mensaje"], ruta_imagen)

        print(f"--- {caso['titulo']} ---")
        print(f"Tú: {caso['mensaje'] or '(sin texto)'} "
              f"{'[imagen: ' + str(imagen_spec) + ']' if imagen_spec else '(sin imagen)'}")
        print(f"Agente [{decision.modo} -> {decision.siguiente_paso}]: {decision.respuesta}")
        if decision.acciones:
            print(f"Acciones ejecutadas: {decision.acciones}")
        print()

        fila = {"titulo": caso["titulo"], "mensaje": caso["mensaje"], "imagen": str(imagen_spec)}
        fila.update(decision.to_dict())
        transcripcion.append(fila)

        if imagen_spec == "__invalida__":
            ruta_imagen.unlink(missing_ok=True)

    print("=== Métricas acumuladas ===")
    print(json.dumps(agente.metricas(), indent=2, ensure_ascii=False))

    salida = CARPETA / "resultados_agente.json"
    with open(salida, "w", encoding="utf-8") as f:
        json.dump({"transcripcion": transcripcion, "metricas": agente.metricas()}, f, ensure_ascii=False, indent=2)
    print(f"\nTranscripción guardada en: {salida}")


if __name__ == "__main__":
    main()
