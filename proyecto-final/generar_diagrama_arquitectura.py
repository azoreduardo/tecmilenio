"""Genera el diagrama de arquitectura final del Proyecto final (entregable requerido).

Proyecto final - MBIA2602 - Instrucción 3 / Entregables.
Dibuja el flujo completo: Usuario -> Cloudflare Tunnel -> Streamlit -> API Flask
-> Agente inteligente (híbrido) -> Chatbot/NLP + Clasificador visual, con el
registro/monitoreo como un componente transversal.
"""
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

VERDE_TEC = "#006644"
VERDE_CLARO = "#E2F0D9"
AZUL = "#2F5597"
AZUL_CLARO = "#D9EAF7"
NARANJA = "#BF9000"
NARANJA_CLARO = "#FFF2CC"
MORADO = "#674EA7"
MORADO_CLARO = "#D9D2E9"
GRIS = "#595959"
GRIS_CLARO = "#E7E6E6"
ROJO = "#CC0000"
ROJO_CLARO = "#F4CCCC"


def caja(ax, xy, w, h, texto, color_borde, color_relleno, fontsize=10.5, fontweight="normal"):
    box = mpatches.FancyBboxPatch(
        (xy[0] - w / 2, xy[1] - h / 2), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        linewidth=1.8, edgecolor=color_borde, facecolor=color_relleno,
    )
    ax.add_patch(box)
    ax.text(xy[0], xy[1], texto, ha="center", va="center", fontsize=fontsize,
             fontweight=fontweight, color="#1a1a1a", linespacing=1.5)
    return xy


def flecha(ax, origen, destino, etiqueta="", color="#404040", conexion="arc3,rad=0.0", estilo="-|>"):
    arrow = FancyArrowPatch(
        origen, destino, arrowstyle=estilo, mutation_scale=14,
        linewidth=1.4, color=color, connectionstyle=conexion,
    )
    ax.add_patch(arrow)
    if etiqueta:
        mx, my = (origen[0] + destino[0]) / 2, (origen[1] + destino[1]) / 2
        ax.text(mx + 0.15, my, etiqueta, fontsize=8.5, color="#333333", style="italic")


def main():
    fig, ax = plt.subplots(figsize=(10, 12.5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 15.5)
    ax.axis("off")
    ax.set_title(
        "Arquitectura final — Asistente virtual de Servicios Escolares\nProyecto final · MBIA2602",
        fontsize=13, fontweight="bold", pad=18,
    )

    caja(ax, (5, 14.3), 4.6, 0.9, "Usuario\n(navegador o celular)", VERDE_TEC, VERDE_CLARO)
    caja(ax, (5, 12.75), 4.6, 0.9, "Cloudflare Tunnel\nURL pública HTTPS", ROJO, ROJO_CLARO)
    caja(ax, (5, 11.2), 5.4, 1.0, "Interfaz Streamlit (app.py) · puerto 8501\nchat + carga de imagen + session_state",
         AZUL, AZUL_CLARO)
    caja(ax, (5, 9.45), 6.2, 1.1,
         "API REST Flask (api.py) · puerto 5000\n/chat · /predict-image · /procesar · /health · /metrics",
         NARANJA, NARANJA_CLARO)
    caja(ax, (4.1, 7.5), 6.0, 1.3,
         "Agente inteligente HÍBRIDO (agente.py)\npercibe → decide (reactivo / deliberativo) → actúa",
         MORADO, MORADO_CLARO, fontweight="bold")

    caja(ax, (2.3, 5.5), 3.6, 1.25, "Chatbot / NLP\nTF-IDF + SVM\n7 intenciones (93.18 % acc.)", AZUL, AZUL_CLARO)
    caja(ax, (7.7, 5.5), 3.6, 1.25, "Clasificador visual\nResNet50 (transfer learning)\n4 clases (100 % acc. limpio)",
         NARANJA, NARANJA_CLARO)

    caja(ax, (5, 3.55), 6.8, 1.0,
         "Integración multimodal (asistente_multimodal.py)\nestado: coincide / no_coincide / sin_relación_directa",
         VERDE_TEC, VERDE_CLARO)

    caja(ax, (8.9, 9.45), 1.9, 2.3, "Monitoreo\ny registro\n\napi.log\nmetricas()\nreportes_soporte.csv",
         GRIS, GRIS_CLARO, fontsize=8.5)

    caja(ax, (1.1, 1.3), 2.1, 0.9, "GitHub\ncódigo fuente", GRIS, GRIS_CLARO, fontsize=9)
    caja(ax, (5, 1.3), 3.1, 0.9, "Streamlit Community Cloud\n(despliegue de app.py)", AZUL, AZUL_CLARO, fontsize=9)
    caja(ax, (8.7, 1.3), 2.7, 0.9, "Colab + Cloudflare Tunnel\n(ejecuta api.py)", ROJO, ROJO_CLARO, fontsize=9)

    flecha(ax, (5, 13.85), (5, 13.2), "HTTPS")
    flecha(ax, (5, 12.3), (5, 11.7))
    flecha(ax, (5, 10.7), (5, 10.0), "REST / JSON")
    flecha(ax, (5, 8.9), (4.6, 8.15), "texto y/o imagen")
    flecha(ax, (2.9, 6.85), (2.3, 6.125), "clasifica texto")
    flecha(ax, (6.0, 6.95), (7.7, 6.125), "clasifica imagen")
    flecha(ax, (2.3, 4.875), (4.0, 4.05))
    flecha(ax, (7.7, 4.875), (6.0, 4.05))
    flecha(ax, (5.2, 3.05), (4.8, 2.0), "respuesta compuesta", conexion="arc3,rad=-0.15")

    # El agente envía lo que ocurrió al monitoreo (api.log, metricas(), reportes).
    flecha(ax, (6.9, 7.8), (8.0, 8.5), "registra evento", color="#707070", conexion="arc3,rad=0.25")

    ax.plot([0.3, 9.9], [1.85, 1.85], linestyle="dashed", color="#aaaaaa", linewidth=1)
    flecha(ax, (1.1, 1.75), (1.1, 1.85), estilo="-", color="#999999")
    ax.text(5, 0.55, "Recursos de despliegue: GitHub · Streamlit Community Cloud · Cloudflare Tunnel",
            ha="center", fontsize=9, color="#555555")

    fig.tight_layout()
    fig.savefig("diagrama_arquitectura.png", dpi=160, bbox_inches="tight")
    print("Diagrama guardado en: diagrama_arquitectura.png")


if __name__ == "__main__":
    main()
