"""Conjunto de prueba "dificil": simula fotos reales de documentos (instrucción
pendiente de la retroalimentación del Avance de Proyecto 2: "prueba el modelo
visual con documentos reales").

No se usan documentos reales de estudiantes (serían datos personales y, para
constancias/credenciales ajenas, también un problema de derechos/privacidad).
En su lugar, se parte de las MISMAS plantillas sintéticas de generar_dataset.py
y se les aplica una degradación mucho más agresiva que la usada para
entrenamiento (imagenes/generar_dataset.py solo agrega ruido leve y blur
ocasional), para aproximar cómo luciría una foto real tomada con el celular:

    - Perspectiva (la plantilla ya no está perfectamente de frente)
    - Rotación más amplia (+-12 grados, una foto rara vez queda perfectamente recta)
    - Iluminación desigual (una sombra/gradiente de luz cruzando el documento)
    - Reescalado a baja resolución y de vuelta (simula una cámara con poco detalle)
    - Recompresión JPEG agresiva (artefactos de compresión de una foto de WhatsApp)
    - Ruido más fuerte que en el set de entrenamiento

Este conjunto es un **proxy razonable** de documentos reales, no un reemplazo:
la honestidad de esta limitación se documenta en el Proyecto final.
"""
import io
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from generar_dataset import ANCHO, ALTO, GENERADORES

CARPETA = Path(__file__).parent
DATASET_DIFICIL_DIR = CARPETA / "dataset_dificil"

N_POR_CLASE = 15


def _perspectiva(img: Image.Image, intensidad: float = 0.12) -> Image.Image:
    """Desplaza las 4 esquinas de la imagen para simular que no se tomó de frente."""
    w, h = img.size
    despl = intensidad * min(w, h)

    def d():
        return random.uniform(-despl, despl)

    # Esquinas origen (destino = esquinas reales); PIL pide los puntos del
    # cuadrilátero de ORIGEN que se van a mapear al rectángulo final.
    esquinas = [
        (0 + d(), 0 + d()), (w + d(), 0 + d()),
        (w + d(), h + d()), (0 + d(), h + d()),
    ]
    coeficientes = _coeficientes_perspectiva(esquinas, [(0, 0), (w, 0), (w, h), (0, h)])
    return img.transform((w, h), Image.PERSPECTIVE, coeficientes, resample=Image.BICUBIC, fillcolor=(235, 235, 235))


def _coeficientes_perspectiva(destino, origen):
    """Calcula los 8 coeficientes de la transformación PERSPECTIVE (álgebra lineal estándar de PIL)."""
    matriz = []
    for (x, y), (xp, yp) in zip(origen, destino):
        matriz.append([x, y, 1, 0, 0, 0, -xp * x, -xp * y])
        matriz.append([0, 0, 0, x, y, 1, -yp * x, -yp * y])
    a = np.array(matriz, dtype=np.float64)
    b = np.array(destino, dtype=np.float64).reshape(8)
    res = np.linalg.solve(a, b)
    return res.tolist()


def _iluminacion_desigual(img: Image.Image) -> Image.Image:
    """Agrega un gradiente de sombra/luz, como una foto tomada bajo luz direccional."""
    w, h = img.size
    gradiente = Image.new("L", (w, h))
    d = ImageDraw.Draw(gradiente)
    angulo = random.choice(["horizontal", "vertical", "diagonal"])
    oscuro = random.randint(70, 110)
    for i in range(w if angulo != "vertical" else h):
        valor = int(255 - (oscuro * i / (w if angulo != "vertical" else h)))
        if angulo == "horizontal":
            d.line([(i, 0), (i, h)], fill=valor)
        elif angulo == "vertical":
            d.line([(0, i), (w, i)], fill=valor)
        else:
            d.line([(i, 0), (max(0, i - h), h)], fill=valor)
    base = np.array(img).astype(np.float32)
    factor = (np.array(gradiente).astype(np.float32) / 255.0)[..., None]
    oscurecida = np.clip(base * (0.55 + 0.45 * factor), 0, 255).astype("uint8")
    return Image.fromarray(oscurecida)


def _baja_resolucion(img: Image.Image, factor: float = 0.35) -> Image.Image:
    """Reduce y vuelve a escalar para simular una cámara/compresión de baja calidad."""
    w, h = img.size
    pequena = img.resize((max(1, int(w * factor)), max(1, int(h * factor))), Image.BILINEAR)
    return pequena.resize((w, h), Image.BILINEAR)


def _recompresion_jpeg(img: Image.Image, calidad: int = 35) -> Image.Image:
    buffer = io.BytesIO()
    img.convert("RGB").save(buffer, format="JPEG", quality=calidad)
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")


def _ruido_fuerte(img: Image.Image, intensidad: float = 0.09) -> Image.Image:
    arr = np.array(img).astype(np.int16)
    ruido = np.random.normal(0, 255 * intensidad, arr.shape).astype(np.int16)
    arr = np.clip(arr + ruido, 0, 255).astype("uint8")
    return Image.fromarray(arr)


def degradar_como_foto_real(img: Image.Image) -> Image.Image:
    """Aplica, en orden, todas las degradaciones de la introducción del módulo."""
    img = img.rotate(random.uniform(-12, 12), expand=False, fillcolor=(235, 235, 235))
    img = _perspectiva(img)
    img = _iluminacion_desigual(img)
    img = _baja_resolucion(img)
    img = _ruido_fuerte(img)
    img = _recompresion_jpeg(img)
    return img.resize((ANCHO, ALTO))


def main():
    random.seed(7)
    np.random.seed(7)
    total = 0
    for clase, generador in GENERADORES.items():
        carpeta = DATASET_DIFICIL_DIR / clase
        carpeta.mkdir(parents=True, exist_ok=True)
        for i in range(N_POR_CLASE):
            img_limpia = generador()
            img_dificil = degradar_como_foto_real(img_limpia)
            img_dificil.save(carpeta / f"{clase}_dificil_{i:03d}.png")
            total += 1
        print(f"Clase '{clase}': {N_POR_CLASE} imágenes difíciles generadas.")
    print(f"\nTotal de imágenes difíciles generadas: {total}")
    print(f"Guardadas en: {DATASET_DIFICIL_DIR}")


if __name__ == "__main__":
    main()
