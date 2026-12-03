"""Evalúa el clasificador visual ya entrenado contra el conjunto "dificil"
(proxy de documentos reales, ver generar_dataset_dificil.py).

Proyecto final - MBIA2602 (hereda del Avance de Proyecto 2).
Responde al pendiente de la retroalimentación: "prueba el modelo visual con
documentos reales". Documenta honestamente la caída de desempeño esperada
frente a condiciones más parecidas a una foto real (perspectiva, iluminación
desigual, baja resolución, compresión JPEG, ruido) en vez de reportar solo el
100 % de accuracy obtenido con imágenes sintéticas "limpias".

Requiere haber ejecutado antes:
    python clasificador_imagenes.py
    python generar_dataset_dificil.py
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from PIL import Image
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

from clasificador_imagenes import TRANSFORM_EVAL, construir_modelo

CARPETA = Path(__file__).parent
DATASET_DIFICIL = CARPETA / "dataset_dificil"
RESULTADOS = CARPETA / "resultados"
RESULTADOS.mkdir(exist_ok=True)


def cargar_modelo():
    ruta = RESULTADOS / "modelo_imagenes.pt"
    if not ruta.exists():
        raise FileNotFoundError(f"No se encontró {ruta}. Ejecuta primero: python clasificador_imagenes.py")
    checkpoint = torch.load(ruta, map_location="cpu", weights_only=False)
    clases = checkpoint["clases"]
    modelo = construir_modelo(len(clases))
    modelo.load_state_dict(checkpoint["state_dict"])
    modelo.eval()
    return modelo, clases


def main():
    if not DATASET_DIFICIL.exists():
        raise FileNotFoundError(
            f"No se encontró {DATASET_DIFICIL}. Ejecuta primero: python generar_dataset_dificil.py"
        )
    modelo, clases = cargar_modelo()
    print(f"Clases: {clases}\n")

    y_true, y_pred = [], []
    for carpeta_clase in sorted(DATASET_DIFICIL.iterdir()):
        if not carpeta_clase.is_dir() or carpeta_clase.name not in clases:
            continue
        indice_real = clases.index(carpeta_clase.name)
        for ruta_imagen in sorted(carpeta_clase.glob("*.png")):
            imagen = Image.open(ruta_imagen).convert("RGB")
            tensor = TRANSFORM_EVAL(imagen).unsqueeze(0)
            with torch.no_grad():
                salida = modelo(tensor)
                indice_predicho = salida.argmax(dim=1).item()
            y_true.append(indice_real)
            y_pred.append(indice_predicho)
            marca = "OK " if indice_predicho == indice_real else "XX "
            print(f"{marca}{ruta_imagen.name:30} -> esperado={carpeta_clase.name:18} predicho={clases[indice_predicho]}")

    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    matriz = confusion_matrix(y_true, y_pred, labels=list(range(len(clases))))

    print("\n=== Evaluación en el conjunto 'dificil' (proxy de documentos reales) ===")
    print(f"Accuracy:  {acc:.2%}")
    print(f"Precision: {precision:.2%}")
    print(f"Recall:    {recall:.2%}")
    print(f"F1-score:  {f1:.2%}")

    with open(RESULTADOS / "metricas_imagenes.json", encoding="utf-8") as f:
        metricas_limpias = json.load(f)
    print(f"\n(Referencia, dataset de prueba 'limpio': accuracy {metricas_limpias['accuracy']:.2%})")

    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(matriz, display_labels=clases).plot(ax=ax, xticks_rotation=30, cmap="Oranges", colorbar=False)
    ax.set_title("Matriz de confusión - Conjunto 'dificil' (proxy real)")
    fig.tight_layout()
    fig.savefig(RESULTADOS / "matriz_confusion_dificil.png", dpi=150)
    plt.close(fig)

    resumen = {
        "n_imagenes": len(y_true),
        "accuracy": acc,
        "precision_macro": precision,
        "recall_macro": recall,
        "f1_macro": f1,
        "matriz_confusion": matriz.tolist(),
        "accuracy_dataset_limpio_referencia": metricas_limpias["accuracy"],
        "nota": (
            "Imágenes sintéticas degradadas (perspectiva, iluminación desigual, "
            "baja resolución, compresión JPEG y ruido fuerte) como proxy de fotos "
            "reales de documentos; no se usaron documentos reales de estudiantes "
            "por razones de privacidad. Ver generar_dataset_dificil.py."
        ),
    }
    with open(RESULTADOS / "metricas_stress_test.json", "w", encoding="utf-8") as f:
        json.dump(resumen, f, ensure_ascii=False, indent=2)
    print(f"\nMétricas guardadas en: {RESULTADOS / 'metricas_stress_test.json'}")


if __name__ == "__main__":
    main()
