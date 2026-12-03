"""Pruebas funcionales del agente inteligente (modo reactivo / deliberativo / error).

Proyecto final - MBIA2602 - Instrucción 11.
Verifica que decidir_y_actuar() elija el modo correcto (reactivo o
deliberativo) y, cuando aplica, el siguiente_paso esperado, para casos
representativos de cada una de las 3 razones de deliberación (conflicto,
imagen ambigua, intención no reconocida) y del manejo de errores.

Requiere haber ejecutado antes:
    python ../texto/clasificador_texto.py
    python ../imagenes/clasificador_imagenes.py
    python ../imagenes/generar_dataset_dificil.py
"""
import csv
from pathlib import Path

from agente import AgenteInteligente, _imagen_dificil, _imagen_limpia

CARPETA = Path(__file__).parent
PRUEBAS = CARPETA / "pruebas"
PRUEBAS.mkdir(exist_ok=True)

CASOS_PRUEBA = [
    {
        "caso": "Reactivo: texto claro",
        "mensaje": "¿Cuál es el horario de atención?", "imagen": None,
        "modo_esperado": "reactivo", "paso_esperado": "ninguno",
    },
    {
        "caso": "Reactivo: imagen clara",
        "mensaje": None, "imagen": ("limpia", "constancia"),
        "modo_esperado": "reactivo", "paso_esperado": "ninguno",
    },
    {
        "caso": "Reactivo: texto + imagen coinciden",
        "mensaje": "Ya pagué mi colegiatura, aquí está mi comprobante", "imagen": ("limpia", "comprobante_pago"),
        "modo_esperado": "reactivo", "paso_esperado": "ninguno",
    },
    {
        "caso": "Deliberativo: texto e imagen NO coinciden",
        "mensaje": "Necesito mi constancia de estudios", "imagen": ("limpia", "comprobante_pago"),
        "modo_esperado": "deliberativo", "paso_esperado": "pedir_confirmacion_documento",
    },
    {
        "caso": "Deliberativo: imagen de baja confianza",
        "mensaje": None, "imagen": ("dificil", "comprobante_pago"),
        "modo_esperado": "deliberativo", "paso_esperado": "pedir_foto_mas_clara",
    },
    {
        "caso": "Deliberativo: intención no reconocida (fallback)",
        "mensaje": "me recomiendas una pelicula", "imagen": None,
        "modo_esperado": "deliberativo", "paso_esperado": "ofrecer_opciones",
    },
    {
        "caso": "Manejo de errores: archivo invalido",
        "mensaje": None, "imagen": "__invalida__",
        "modo_esperado": "error", "paso_esperado": "reintentar",
    },
]


def main():
    agente = AgenteInteligente()
    filas = []
    aciertos = 0

    for caso in CASOS_PRUEBA:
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

        if imagen_spec == "__invalida__":
            ruta_imagen.unlink(missing_ok=True)

        correcto = decision.modo == caso["modo_esperado"] and decision.siguiente_paso == caso["paso_esperado"]
        aciertos += correcto

        fila = {
            "caso": caso["caso"],
            "modo_esperado": caso["modo_esperado"],
            "modo_detectado": decision.modo,
            "paso_esperado": caso["paso_esperado"],
            "paso_detectado": decision.siguiente_paso,
            "correcto": correcto,
        }
        filas.append(fila)
        marca = "OK " if correcto else "XX "
        print(f"{marca}{caso['caso']:45} -> modo={decision.modo:12} paso={decision.siguiente_paso}")

    precision = aciertos / len(CASOS_PRUEBA)
    print(f"\nPrecision: {aciertos}/{len(CASOS_PRUEBA)} ({precision:.2%})")
    print("\nMétricas acumuladas durante la corrida:")
    print(agente.metricas())

    with open(PRUEBAS / "casos.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(filas[0].keys()))
        writer.writeheader()
        writer.writerows(filas)
    print(f"\nResultados guardados en: {PRUEBAS / 'casos.csv'}")


if __name__ == "__main__":
    main()
