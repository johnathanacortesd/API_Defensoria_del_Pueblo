# -*- coding: utf-8 -*-
"""v1.39 (correcciones del dossier de las 4 p.m. del 2026-12-05).

1. El subtema fijo «Alerta temprana» va como Positivo: si el modelo lo deja
   Neutro pasa a Positivo; Negativo se respeta.
2. «Alerta temprana» sin la palabra «alerta» en la nota queda como dudoso.
3. La guía trae los casos reales del día como ejemplos de referencia.
Este cliente no lleva TIPO ni GÉNERO.
El modelo se reemplaza por una función falsa: no se llama a ninguna API.
"""
import clasificador_ia as ci
from test_clasificador_ia import CLIENTE, ModeloFalso, _leer, _nota, _xlsx


def _clasificar(filas, extra):
    salida, res = ci.clasificar_xlsx(_xlsx(filas), CLIENTE, guia="GUIA",
                                     llamar=ModeloFalso(respuestas_extra=extra))
    ws, h = _leer(salida)
    out = {str(ws.cell(r, h["ID Noticia"]).value): (ws.cell(r, h["Tono_IA"]).value,
                                                    ws.cell(r, h["Subtema_IA"]).value)
           for r in range(2, ws.max_row + 1)}
    return out, res


def test_sin_tipo_ni_genero():
    assert ci.CONFIG[CLIENTE]["con_tipo_genero"] is False


def test_alerta_temprana_neutro_pasa_a_positivo_y_negativo_se_respeta():
    txt = "La Defensoría emitió la Alerta Temprana 032 de 2026 para Santa Rosa."
    filas = [_nota(1, "Nota 1", texto=txt), _nota(2, "Nota 2", texto=txt),
             _nota(3, "Nota 3", texto=txt)]
    out, res = _clasificar(filas, {
        "1": {"tono": "Neutro", "subtema": "Alerta temprana"},
        "2": {"tono": "Negativo", "subtema": "Alerta temprana"},
        "3": {"tono": "Neutro", "subtema": "Operación del Ejército contra drones"},
    })
    assert out["1"] == ("Positivo", "Alerta temprana")
    assert out["2"] == ("Negativo", "Alerta temprana")
    assert out["3"] == ("Neutro", "Operación del Ejército contra drones")
    assert not res["dudosos"]


def test_alerta_temprana_sin_la_palabra_queda_dudosa():
    filas = [_nota(1, "Jornada de salud en Maicao",
                   texto="La Defensoría lideró una jornada de salud en Maicao.")]
    out, res = _clasificar(filas, {"1": {"tono": "Positivo", "subtema": "Alerta temprana"}})
    assert out["1"] == ("Positivo", "Alerta temprana")
    assert [d["ID Noticia"] for d in res["dudosos"]] == [1]
    assert "sin esa mención" in res["dudosos"][0]["Motivo"]


def test_alerta_en_el_titulo_basta():
    filas = [_nota(1, "Defensoría del Pueblo alerta sobre riesgos en Santa Rosa",
                   texto="La Defensoría advirtió riesgos de reclutamiento.")]
    _, res = _clasificar(filas, {"1": {"tono": "Positivo", "subtema": "Alerta temprana"}})
    assert not res["dudosos"]


def test_guia_trae_los_casos_del_dia():
    guia = ci._cargar_guia()
    for fragmento in ("Alerta Temprana de Inminencia 032 de 2026 para Santa Rosa",
                      "Jornada de salud en estación policial de Maicao",
                      "Informe sobre desplazamiento y confinamiento",
                      "Medidas cautelares para proteger Santurbán",
                      "Sistema de información sobre violencia contra periodistas",
                      "Operación del Ejército contra drones en Caquetá",
                      "la alerta solo es la fuente de un dato",
                      "Respuesta de Petro a Abelardo de la Espriella",
                      "Defensoría del Pueblo de ese país",
                      "Crítica del Observatorio Fiscal a reforma tributaria",
                      "defensores del narcotráfico"):
        assert fragmento in guia, fragmento
    assert "TIPO" not in guia.split("Este cliente no lleva TIPO ni GÉNERO.", 1)[1]


def test_subtemas_de_la_guia_tienen_maximo_ocho_palabras():
    import re
    guia = ci._cargar_guia()
    for sub in re.findall(r"→ \*\*(?:Positivo|Neutro|Negativo) / ([^*]+)\*\*", guia):
        assert ci.contar_palabras(sub) <= ci.MAX_PALABRAS, sub
