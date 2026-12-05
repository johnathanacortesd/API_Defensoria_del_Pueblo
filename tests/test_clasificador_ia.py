# -*- coding: utf-8 -*-
"""Pruebas de la clasificación opcional con IA (clasificador_ia.py).
El modelo se reemplaza por una función falsa: no se llama a ninguna API."""
import io
import json
import re

import openpyxl
import pytest

import clasificador_ia as ci

CLIENTE = "defensoria"
CFG = ci.CONFIG[CLIENTE]
ENC = ["ID Noticia", "Fecha", "Medio", "Región", "Tipo de Medio", "Título", "CPE",
       "Tono_IA", "Subtema_IA"] + (["TIPO", "GÉNERO"] if CFG["con_tipo_genero"] else []) + \
      ["Link Nota", "texto", "HORA B", "ID duplicada", "Resumen - Aclaracion", "Web Ext"]


def _xlsx(filas, encabezado=ENC):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(encabezado)
    for f in filas:
        ws.append([f.get(c) for c in encabezado])
    col_link = encabezado.index("Link Nota") + 1
    for r in range(2, ws.max_row + 1):
        c = ws.cell(r, col_link)
        c.value = "Link"
        c.hyperlink = f"https://ejemplo.com/nota{r}"
    out = io.BytesIO()
    wb.save(out)
    return out.getvalue()


def _nota(idn, titulo, medio="El Tiempo", web=None, dup=None, texto="texto de la nota"):
    return {"ID Noticia": idn, "Medio": medio, "Tipo de Medio": "Internet", "Título": titulo,
            "CPE": 100, "texto": texto, "Resumen - Aclaracion": texto, "HORA B": "6:00 p.m.",
            "ID duplicada": dup, "Web Ext": web}


def _leer(blob):
    ws = openpyxl.load_workbook(io.BytesIO(blob)).worksheets[0]
    h = {c.value: c.column for c in ws[1]}
    return ws, h


class ModeloFalso:
    """Clasifica por palabras del título y registra las llamadas."""

    def __init__(self, respuestas_extra=None, unificar=None, acortar=None):
        self.llamadas = []
        self.unificar = unificar or []
        self.acortar = acortar or {}
        self.extra = respuestas_extra or {}

    def __call__(self, system, user, tool):
        self.llamadas.append((tool["name"], user))
        if tool["name"] == "registrar_clasificacion":
            notas = json.loads(user.split("# Notas a clasificar\n", 1)[1])
            salida = []
            for n in notas:
                t = n["titulo"].lower()
                if "foto" in t:
                    r = {"tono": "Positivo", "subtema": "Foto"}
                elif "largo" in t:
                    r = {"tono": "Positivo", "subtema": "Un subtema demasiado largo que tiene muchas más de ocho palabras"}
                elif "racismo" in t:
                    r = {"tono": "Positivo", "subtema": "Rechazo al racismo en El Campín (Bogotá)"}
                else:
                    r = {"tono": "Neutro", "subtema": "Hecho " + n["id"]}
                r.update({"id": n["id"], "dudoso": False, "motivo": "prueba"})
                if CFG["con_tipo_genero"]:
                    r.update({"tipo": "Proyectos y programas", "genero": "Noticia"})
                r.update(self.extra.get(n["id"], {}))
                salida.append(r)
            return {"notas": salida}
        if tool["name"] == "registrar_unificacion":
            return {"cambios": self.unificar}
        if tool["name"] == "registrar_subtemas_cortos":
            originales = re.findall(r'- "(.+)"', user)
            return {"subtemas": [{"original": o, "corto": self.acortar.get(o, o)} for o in originales]}
        raise AssertionError(tool["name"])


def test_clasifica_y_conserva_el_resto_del_archivo():
    entrada = _xlsx([_nota(1, "Alcaldía rechaza racismo"), _nota(2, "Otra nota")])
    modelo = ModeloFalso()
    salida, res = ci.clasificar_xlsx(entrada, CLIENTE, llamar=modelo, guia="GUIA")
    ws, h = _leer(salida)
    ws0, _ = _leer(entrada)
    assert ws.cell(2, h["Subtema_IA"]).value == "Rechazo al racismo en El Campín"  # sin paréntesis
    assert ws.cell(2, h["Tono_IA"]).value == "Positivo"
    editables = {h["Tono_IA"], h["Subtema_IA"]} | ({h["TIPO"], h["GÉNERO"]} if CFG["con_tipo_genero"] else set())
    for r in range(1, ws.max_row + 1):
        for c in range(1, ws.max_column + 1):
            if c not in editables:
                assert ws.cell(r, c).value == ws0.cell(r, c).value
    assert ws.cell(2, h["Link Nota"]).hyperlink.target == "https://ejemplo.com/nota2"
    assert res["clasificadas_ia"] == 2


def test_duplicadas_del_archivo_no_van_al_modelo():
    entrada = _xlsx([_nota(1, "Nota"), _nota(2, "Nota repetida", dup=1)])
    modelo = ModeloFalso()
    salida, res = ci.clasificar_xlsx(entrada, CLIENTE, llamar=modelo, guia="GUIA")
    ws, h = _leer(salida)
    assert ws.cell(3, h["Tono_IA"]).value == "Duplicada"
    assert ws.cell(3, h["Subtema_IA"]).value == "-"
    enviados = json.loads(modelo.llamadas[0][1].split("# Notas a clasificar\n", 1)[1])
    assert [n["id"] for n in enviados] == ["1"]
    assert res["duplicadas_archivo"] == 1


def test_consolidado_reutiliza_ids_marca_duplicadas_y_pasa_subtemas():
    cons = _xlsx([dict(_nota(10, "Ya revisada", web="https://a.com/x/"), **{
        "Tono_IA": "Positivo", "Subtema_IA": "Festival Salsa al Parque 2026",
        "TIPO": "Proyectos y programas", "GÉNERO": "Noticia"})])
    entrada = _xlsx([_nota(10, "Ya revisada"),
                     _nota(11, "Misma URL otro ID", web="https://a.com/x"),
                     _nota(12, "Nueva")])
    modelo = ModeloFalso()
    salida, res = ci.clasificar_xlsx(entrada, CLIENTE, consolidado_bytes=cons, llamar=modelo, guia="GUIA")
    ws, h = _leer(salida)
    assert ws.cell(2, h["Subtema_IA"]).value == "Festival Salsa al Parque 2026"
    assert ws.cell(3, h["Tono_IA"]).value == "Duplicada"
    assert ws.cell(3, h["ID duplicada"]).value == 10
    assert "Festival Salsa al Parque 2026" in modelo.llamadas[0][1]
    assert res["del_consolidado"] == 1 and res["duplicadas_consolidado"] == 1


def test_subtemas_largos_se_acortan_o_quedan_dudosos():
    largo = "Un subtema demasiado largo que tiene muchas más de ocho palabras"
    entrada = _xlsx([_nota(1, "Nota largo")])
    salida, res = ci.clasificar_xlsx(entrada, CLIENTE, guia="GUIA",
                                     llamar=ModeloFalso(acortar={largo: "Subtema corto y preciso"}))
    ws, h = _leer(salida)
    assert ws.cell(2, h["Subtema_IA"]).value == "Subtema corto y preciso"
    salida, res = ci.clasificar_xlsx(entrada, CLIENTE, guia="GUIA", llamar=ModeloFalso())
    assert res["dudosos"] and "8 palabras" in res["dudosos"][0]["Motivo"]


def test_unificacion_solo_acepta_subtemas_conocidos():
    entrada = _xlsx([_nota(1, "Uno"), _nota(2, "Dos")])
    modelo = ModeloFalso(unificar=[{"de": "Hecho 2", "a": "Hecho 1"},
                                   {"de": "Hecho 1", "a": "Nombre inventado"}])
    salida, res = ci.clasificar_xlsx(entrada, CLIENTE, llamar=modelo, guia="GUIA")
    ws, h = _leer(salida)
    assert ws.cell(2, h["Subtema_IA"]).value == "Hecho 1"
    assert ws.cell(3, h["Subtema_IA"]).value == "Hecho 1"
    assert res["unificados"] == [{"de": "Hecho 2", "a": "Hecho 1"}]


def test_subtema_fijo_foto_fuerza_neutro():
    entrada = _xlsx([_nota(1, "Pie de foto")])
    salida, _ = ci.clasificar_xlsx(entrada, CLIENTE, llamar=ModeloFalso(), guia="GUIA")
    ws, h = _leer(salida)
    assert ws.cell(2, h["Tono_IA"]).value == "Neutro"
    if CFG["con_tipo_genero"]:
        assert ws.cell(2, h["TIPO"]).value == "Información general"


def test_nota_que_el_modelo_omite_queda_dudosa():
    class Omite(ModeloFalso):
        def __call__(self, system, user, tool):
            r = super().__call__(system, user, tool)
            if tool["name"] == "registrar_clasificacion":
                r["notas"] = r["notas"][:1]
            return r
    entrada = _xlsx([_nota(1, "Uno"), _nota(2, "Dos")])
    _, res = ci.clasificar_xlsx(entrada, CLIENTE, llamar=Omite(), guia="GUIA")
    assert any(d["ID Noticia"] == 2 for d in res["dudosos"])


def test_sin_api_key_avisa():
    with pytest.raises(ci.ErrorClasificacion):
        ci.clasificar_xlsx(_xlsx([_nota(1, "Uno")]), CLIENTE)


def test_la_guia_del_repo_existe_y_trae_ejemplos():
    guia = ci._cargar_guia()
    assert "Ejemplos de referencia" in guia
    assert "8 palabras" in guia


def test_llamada_a_anthropic_usa_salida_estructurada_sin_forzar_herramienta(monkeypatch):
    import sys
    import types
    capturado = {}

    class Bloque:
        type = "text"
        text = '{"notas": []}'

    class Mensajes:
        def create(self, **kw):
            capturado.update(kw)
            return types.SimpleNamespace(content=[Bloque()], stop_reason="end_turn")

    class Cliente:
        def __init__(self, **kw):
            capturado["init"] = kw
            self.messages = Mensajes()

    monkeypatch.setitem(sys.modules, "anthropic", types.SimpleNamespace(Anthropic=Cliente))
    llamar = ci.llamar_anthropic("clave")
    tool = ci._herramienta_clasificar(CFG)
    assert llamar("GUIA", "hola", tool) == {"notas": []}
    assert capturado["model"] == "claude-sonnet-5-5"
    # Sonnet 5.5 rechaza tool_choice «tool»/«any» (error 400): no se envían herramientas.
    assert "tool_choice" not in capturado and "tools" not in capturado
    esquema = capturado["output_config"]["format"]["schema"]
    assert capturado["output_config"]["format"]["type"] == "json_schema"
    assert esquema["additionalProperties"] is False
    assert esquema["properties"]["notas"]["items"]["additionalProperties"] is False
    assert capturado["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert capturado["init"]["api_key"] == "clave"


def test_respuesta_cortada_o_invalida_avisa(monkeypatch):
    import sys
    import types

    def cliente_con(texto, stop):
        class Mensajes:
            def create(self, **kw):
                return types.SimpleNamespace(
                    content=[types.SimpleNamespace(type="text", text=texto)], stop_reason=stop)

        class Cliente:
            def __init__(self, **kw):
                self.messages = Mensajes()
        return Cliente

    tool = ci._herramienta_clasificar(CFG)
    for texto, stop in (('{"notas": [', "max_tokens"), ("no es json", "end_turn")):
        monkeypatch.setitem(sys.modules, "anthropic", types.SimpleNamespace(Anthropic=cliente_con(texto, stop)))
        with pytest.raises(ci.ErrorClasificacion):
            ci.llamar_anthropic("clave")("GUIA", "hola", tool)
