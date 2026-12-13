# -*- coding: utf-8 -*-
"""v1.42: en Radio y Televisión el «Resumen - Aclaracion» es el texto de
CuerpoEs, también cuando el xlsx trae el encabezado con tilde y en la
pestaña «Columnas personalizadas»."""
import io

import pandas as pd
from openpyxl import load_workbook

import pipeline as P


def _correr(filas, preservar):
    b = io.BytesIO()
    pd.DataFrame(filas).to_excel(b, index=False)
    b.seek(0)
    r = P.process_dossier(b, {}, {}, ai_config={"brand": "Defensoría del Pueblo",
                                                "preservar_columnas": preservar})
    ws = load_workbook(io.BytesIO(r["output_data"])).active
    hdr = [c.value for c in ws[1]]
    return {d["Título"]: d for d in (dict(zip(hdr, row)) for row in ws.iter_rows(min_row=2, values_only=True))}


def _fila(i, tipo, res, cuerpo, col_res="Resumen - Aclaracion"):
    return {"NoticiaId": i, "Fecha": "06/12/2026", "Medio": f"Medio {i}", "Tipo de Medio": tipo,
            "Título": f"Nota {i}", col_res: res, "CuerpoEs": cuerpo,
            "Menciones - Empresa": "Defensoría del Pueblo"}


def test_radio_tv_estandar():
    out = _correr([_fila(1, "AM", "Resumen radio", "Cuerpo radio."),
                   _fila(2, "Aire", "Resumen tv", "Cuerpo tv."),
                   _fila(3, "Cable", "Resumen cable", "")], False)
    assert out["Nota 1"]["Resumen - Aclaracion"] == "Cuerpo radio."
    assert out["Nota 2"]["Resumen - Aclaracion"] == "Cuerpo tv."
    # Sin CuerpoEs en la fila: no queda vacío, se deja el resumen original.
    assert out["Nota 3"]["Resumen - Aclaracion"].startswith("Resumen cable")


def test_radio_tv_columnas_personalizadas_encabezado_con_tilde():
    col = "Resumen - Aclaración"
    out = _correr([_fila(1, "FM", "Resumen radio", "Cuerpo radio.", col),
                   _fila(2, "Televisión", "Resumen tv", "Cuerpo tv.", col),
                   _fila(3, "Online", "Resumen web", "Cuerpo web.", col)], True)
    assert out["Nota 1"][col] == "Cuerpo radio."
    assert out["Nota 2"][col] == "Cuerpo tv."
    # Los demás tipos de medio no cambian en la columna original.
    assert out["Nota 3"][col] == "Resumen web"


def test_v143_personalizada_con_resumen_elegido_como_cuerpo():
    """Si en «Columnas personalizadas» se elige «Resumen - Aclaracion» como
    cuerpo, CuerpoEs queda como «CuerpoEs (original)»: Radio/TV deben llevar
    igual el CuerpoEs completo."""
    largo = "Transcripción completa de la emisión. " * 30 + "FIN DEL CUERPO."
    filas = [_fila(i, t, "Resumen corto truncado...", largo)
             for i, t in enumerate(["AM", "FM", "Aire", "Cable", "Radio", "Televisión", "Online"])]
    b = io.BytesIO()
    pd.DataFrame(filas).to_excel(b, index=False)
    datos = P.renombrar_columnas_xlsx(b.getvalue(), "Título", "Resumen - Aclaracion")
    r = P.process_dossier(io.BytesIO(datos), {}, {}, ai_config={"brand": "Defensoría del Pueblo",
                                                                "preservar_columnas": True})
    ws = load_workbook(io.BytesIO(r["output_data"])).active
    hdr = [c.value for c in ws[1]]
    for row in ws.iter_rows(min_row=2, values_only=True):
        d = dict(zip(hdr, row))
        if d["Tipo de Medio"] in ("Radio", "Televisión"):
            assert d["Resumen - Aclaracion"] == largo
        else:
            assert d["Resumen - Aclaracion"].startswith("Resumen corto")


def test_v144_signos_menor_mayor_no_recortan_el_cuerpo():
    """Los «<» y «>» de una transcripción no son etiquetas HTML: el texto
    entre ellos no se borra. Las etiquetas reales sí se quitan."""
    t = ("Locutor: la temperatura es <5 grados. La Defensoría alertó del riesgo. "
         "Oyente: eso es >lo que decimos. >> Habla el defensor << pausa >> sigue.")
    assert P.clean_cuerpo(t) == t
    assert P.clean_cuerpo('Uno<br>dos <p class="x">tres</p> <b>cuatro</b>') == "Uno\ndos tres cuatro"
    out = _correr([_fila(1, "AM", "Resumen corto", t)], False)
    assert out["Nota 1"]["Resumen - Aclaracion"] == t
