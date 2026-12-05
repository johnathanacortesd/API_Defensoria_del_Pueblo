# -*- coding: utf-8 -*-
"""Clasificación opcional de tono y subtema con Claude (Sonnet 5.5).

Se aplica sobre el xlsx que ya produjo la limpieza (`pipeline.process_dossier`)
y solo escribe Tono_IA y Subtema_IA (y, en Secretaría, TIPO y GÉNERO). Las
demás celdas, estilos e hipervínculos quedan como estaban.

Cómo se logra la calidad del subtema:
1. El modelo lee cada nota (título, medio, texto y resumen) con la guía del
   cliente (`guia_clasificacion.md`: reglas + ejemplos de referencia reales).
2. Recibe la lista de subtemas que ya existen ese día (del consolidado que el
   usuario sube, opcional) y los que van saliendo en la corrida, para
   reutilizar el mismo nombre cuando es el mismo hecho.
3. Un pase final de unificación junta los subtemas nuevos que son el mismo
   hecho.
4. Validaciones en código: máximo 8 palabras (con un reintento para
   acortar), sin paréntesis, valores permitidos y subtemas fijos.

Duplicadas (según la guía): las que ya traen «ID duplicada» se dejan como
Duplicada / -. Además, si se sube el consolidado, se marcan como duplicadas
las notas con el mismo Medio y la misma Web Ext que una nota del consolidado
o una anterior del archivo, y las notas cuyo ID ya está en el consolidado
toman la clasificación que ya tienen allí (no se vuelven a enviar al modelo).

`llamar` es inyectable para las pruebas: recibe (system, user, tool) y
devuelve el dict que cumple `tool["input_schema"]` (en la API real, con
salidas estructuradas: output_config.format).
"""
from __future__ import annotations

import io
import json
import os
import re
from collections import Counter, OrderedDict
from typing import Callable, Optional

import openpyxl

MODELO = "claude-sonnet-5-5"
MAX_PALABRAS = 8
TAM_LOTE = 12
MAX_RESUMEN = 2500
MAX_TEXTO = 1600

GUIA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "guia_clasificacion.md")

CONFIG = {
    "secretaria": {
        "nombre": "Secretaría General de la Alcaldía de Bogotá",
        "tonos": ["Positivo", "Neutro", "Negativo"],
        "tipos": ["Institucional", "Proyectos y programas", "Información general",
                  "Opinión de terceros", "Ranking"],
        "generos": ["Noticia", "Reportaje", "Opinión", "Entrevista", "Editorial"],
        "fijos": {
            "Foto": {"tono": "Neutro", "tipo": "Información general", "genero": "Noticia"},
            "Aspirantes Alcaldía": {"tono": "Neutro", "tipo": "Información general"},
            "Entorno Gustavo Petro": {"tono": "Neutro", "tipo": "Información general"},
        },
        "con_tipo_genero": True,
    },
    "defensoria": {
        "nombre": "Defensoría del Pueblo",
        "tonos": ["Positivo", "Neutro", "Negativo"],
        "tipos": [],
        "generos": [],
        "fijos": {
            "Foto": {"tono": "Neutro"},
            "Alerta temprana": {},
        },
        # El subtema fijo «Alerta temprana» va cuando la Defensoría emite la
        # alerta, y emitirla es una acción propia: Positivo (guía, sección 2).
        # Si el modelo la deja Neutro, pasa a Positivo; Negativo se respeta
        # (crítica a la Defensoría por la alerta). Caso real 2026-12-05 4 p.m.:
        # las 12 notas de la Alerta Temprana 032 de Santa Rosa (Cauca).
        "neutro_a_positivo": ["Alerta temprana"],
        # «Alerta temprana» sin la palabra «alerta» en título, texto ni resumen
        # no puede ser el subtema fijo: se marca para revisar.
        "exige_palabra": {"Alerta temprana": r"\balertas?\b"},
        "con_tipo_genero": False,
    },
}


class ErrorClasificacion(Exception):
    pass


# ----------------------------------------------------------------------
# Utilidades
# ----------------------------------------------------------------------
def _norm_url(u) -> str:
    return re.sub(r"\s+", "", str(u or "")).rstrip("/").lower()


def _limpio(v) -> str:
    return re.sub(r"\s+", " ", str(v or "")).strip()


def contar_palabras(s: str) -> int:
    return len([p for p in re.split(r"\s+", s.strip()) if p])


def limpiar_subtema(s: str) -> str:
    s = re.sub(r"\s*\([^)]*\)", "", _limpio(s))   # sin paréntesis
    s = s.strip(" .;:-\"'«»")
    return s[:1].upper() + s[1:] if s else s


def _hoja_y_columnas(wb):
    ws = wb.worksheets[0]
    cols = {}
    for c in ws[1]:
        if c.value is not None:
            cols[str(c.value).strip()] = c.column
    return ws, cols


def _valor(ws, fila, cols, nombre):
    col = cols.get(nombre)
    return ws.cell(fila, col).value if col else None


def _cargar_guia(path: Optional[str] = None) -> str:
    with open(path or GUIA_PATH, encoding="utf-8") as f:
        return f.read()


# ----------------------------------------------------------------------
# Consolidado del día (opcional)
# ----------------------------------------------------------------------
def leer_consolidado(xlsx_bytes: Optional[bytes]) -> dict:
    """Devuelve los subtemas existentes, la clasificación por ID y las claves
    Medio+Web Ext del consolidado del día."""
    vacio = {"subtemas": OrderedDict(), "por_id": {}, "web": {}}
    if not xlsx_bytes:
        return vacio
    wb = openpyxl.load_workbook(io.BytesIO(xlsx_bytes), data_only=True, read_only=True)
    ws = wb.worksheets[0]
    filas = ws.iter_rows(values_only=True)
    enc = [str(x).strip() if x is not None else "" for x in next(filas, [])]
    idx = {n: i for i, n in enumerate(enc)}

    def g(r, n):
        i = idx.get(n)
        return r[i] if i is not None and i < len(r) else None

    for r in filas:
        idn = g(r, "ID Noticia")
        if idn is None:
            continue
        tono, sub = _limpio(g(r, "Tono_IA")), _limpio(g(r, "Subtema_IA"))
        datos = {"tono": tono, "subtema": sub, "tipo": _limpio(g(r, "TIPO")),
                 "genero": _limpio(g(r, "GÉNERO"))}
        vacio["por_id"][str(idn)] = datos
        url = _norm_url(g(r, "Web Ext"))
        if url:
            vacio["web"].setdefault((_limpio(g(r, "Medio")).lower(), url), str(idn))
        if sub and sub != "-" and tono != "Duplicada":
            info = vacio["subtemas"].setdefault(sub, {"n": 0, "tono": Counter(), "tipo": Counter(),
                                                      "ejemplo": _limpio(g(r, "Título"))[:140]})
            info["n"] += 1
            info["tono"][tono] += 1
            if datos["tipo"]:
                info["tipo"][datos["tipo"]] += 1
    wb.close()
    return vacio


def _lista_subtemas(subtemas: dict, con_tipo: bool) -> str:
    if not subtemas:
        return "(todavía no hay subtemas hoy)"
    lineas = []
    for s, i in subtemas.items():
        extra = i["tono"].most_common(1)[0][0] if i["tono"] else ""
        if con_tipo and i["tipo"]:
            extra += " / " + i["tipo"].most_common(1)[0][0]
        lineas.append(f'- "{s}" ({i["n"]} notas; {extra}) — ej.: {i["ejemplo"]}')
    return "\n".join(lineas)


# ----------------------------------------------------------------------
# Llamada al modelo
# ----------------------------------------------------------------------
def _herramienta_clasificar(cfg) -> dict:
    props = {
        "id": {"type": "string"},
        "tono": {"type": "string", "enum": cfg["tonos"]},
        "subtema": {"type": "string", "description": f"Máximo {MAX_PALABRAS} palabras, sin paréntesis."},
        "dudoso": {"type": "boolean", "description": "true si la decisión no es clara y conviene revisarla."},
        "motivo": {"type": "string", "description": "Una frase corta con el motivo de la clasificación."},
    }
    req = ["id", "tono", "subtema", "dudoso", "motivo"]
    if cfg["con_tipo_genero"]:
        props["tipo"] = {"type": "string", "enum": cfg["tipos"]}
        props["genero"] = {"type": "string", "enum": cfg["generos"]}
        req += ["tipo", "genero"]
    return {
        "name": "registrar_clasificacion",
        "description": "Registra la clasificación de cada nota del lote.",
        "input_schema": {
            "type": "object",
            "properties": {"notas": {"type": "array", "items": {
                "type": "object", "properties": props, "required": req}}},
            "required": ["notas"],
        },
    }


HERRAMIENTA_UNIFICAR = {
    "name": "registrar_unificacion",
    "description": "Registra qué subtemas nuevos son el mismo hecho que otro y deben llevar su nombre.",
    "input_schema": {
        "type": "object",
        "properties": {"cambios": {"type": "array", "items": {
            "type": "object",
            "properties": {"de": {"type": "string"}, "a": {"type": "string"}},
            "required": ["de", "a"]}}},
        "required": ["cambios"],
    },
}

HERRAMIENTA_ACORTAR = {
    "name": "registrar_subtemas_cortos",
    "description": f"Registra la versión de cada subtema con máximo {MAX_PALABRAS} palabras.",
    "input_schema": {
        "type": "object",
        "properties": {"subtemas": {"type": "array", "items": {
            "type": "object",
            "properties": {"original": {"type": "string"}, "corto": {"type": "string"}},
            "required": ["original", "corto"]}}},
        "required": ["subtemas"],
    },
}


def esquema_estricto(esquema):
    """Copia del esquema con additionalProperties=false en cada objeto, como
    piden las salidas estructuradas (output_config.format)."""
    if isinstance(esquema, dict):
        nuevo = {k: esquema_estricto(v) for k, v in esquema.items()}
        if nuevo.get("type") == "object":
            nuevo["additionalProperties"] = False
        return nuevo
    if isinstance(esquema, list):
        return [esquema_estricto(x) for x in esquema]
    return esquema


def llamar_anthropic(api_key: str, modelo: str = MODELO) -> Callable[[str, str, dict], dict]:
    """Devuelve una función que llama a la API de Anthropic y obtiene la
    respuesta como JSON que cumple el esquema de `tool["input_schema"]`.

    Sonnet 5.5 no acepta forzar una herramienta (tool_choice «tool»/«any»
    da error 400), así que se usan salidas estructuradas
    (output_config.format con json_schema), que garantizan el formato.
    La guía va como system con caché de prompt, porque se repite en cada lote."""
    try:
        import anthropic
    except ImportError as exc:  # pragma: no cover
        raise ErrorClasificacion("Falta el paquete anthropic (pip install -r requirements.txt).") from exc
    cliente = anthropic.Anthropic(api_key=api_key, max_retries=3, timeout=300)

    def llamar(system: str, user: str, tool: dict) -> dict:
        resp = cliente.messages.create(
            model=modelo,
            max_tokens=16000,
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            output_config={"format": {"type": "json_schema",
                                      "schema": esquema_estricto(tool["input_schema"])}},
            messages=[{"role": "user", "content": user}],
        )
        if getattr(resp, "stop_reason", None) == "max_tokens":
            raise ErrorClasificacion("La respuesta del modelo quedó cortada (max_tokens). Prueba con lotes más pequeños.")
        if getattr(resp, "stop_reason", None) == "refusal":
            raise ErrorClasificacion("El modelo no quiso clasificar este lote.")
        texto = "".join(getattr(b, "text", "") for b in resp.content if getattr(b, "type", "") == "text")
        try:
            return json.loads(texto)
        except ValueError as exc:
            raise ErrorClasificacion("El modelo no devolvió un JSON válido.") from exc

    return llamar


def _instrucciones_salida(cfg) -> str:
    base = ("\n\n# Formato de respuesta\nResponde solo con el JSON pedido: una entrada por nota, con el mismo id. "
            f"El subtema tiene máximo {MAX_PALABRAS} palabras, se lee como frase completa y no lleva paréntesis. "
            "Si un hecho ya está en la lista de subtemas del día, usa exactamente ese nombre. "
            "Marca dudoso=true solo cuando la regla no decide con claridad.")
    if cfg["con_tipo_genero"]:
        base += " TIPO y GÉNERO deben ser uno de los valores permitidos."
    return base


# ----------------------------------------------------------------------
# Proceso principal
# ----------------------------------------------------------------------
def clasificar_xlsx(xlsx_bytes: bytes, cliente: str, consolidado_bytes: Optional[bytes] = None,
                    llamar: Optional[Callable] = None, api_key: Optional[str] = None,
                    progreso: Optional[Callable[[int, str], None]] = None,
                    guia: Optional[str] = None, tam_lote: int = TAM_LOTE):
    """Clasifica las notas del xlsx limpio. Devuelve (bytes_xlsx, resumen)."""
    cfg = CONFIG[cliente]
    if llamar is None:
        if not api_key:
            raise ErrorClasificacion("Falta ANTHROPIC_API_KEY en los secrets de la app.")
        llamar = llamar_anthropic(api_key)
    system = (guia if guia is not None else _cargar_guia()) + _instrucciones_salida(cfg)
    avisar = progreso or (lambda p, m: None)

    wb = openpyxl.load_workbook(io.BytesIO(xlsx_bytes))
    ws, cols = _hoja_y_columnas(wb)
    for nec in ("ID Noticia", "Tono_IA", "Subtema_IA"):
        if nec not in cols:
            raise ErrorClasificacion(f"El archivo no tiene la columna «{nec}».")
    if cfg["con_tipo_genero"] and not ("TIPO" in cols and "GÉNERO" in cols):
        raise ErrorClasificacion("El archivo no tiene las columnas TIPO y GÉNERO.")

    cons = leer_consolidado(consolidado_bytes)
    conocidos = OrderedDict((k, v) for k, v in cons["subtemas"].items())
    resultado = {}       # fila -> dict(tono, subtema, tipo, genero, dudoso, motivo, origen)
    resumen = {"filas": 0, "clasificadas_ia": 0, "del_consolidado": 0, "duplicadas_archivo": 0,
               "duplicadas_consolidado": 0, "subtemas_nuevos": [], "unificados": [],
               "dudosos": [], "tonos": {}, "acortados": 0}

    vistos_web = dict(cons["web"])
    pendientes = []
    for fila in range(2, ws.max_row + 1):
        idn = _valor(ws, fila, cols, "ID Noticia")
        if idn in (None, ""):
            continue
        resumen["filas"] += 1
        idn = str(idn)
        dup = _limpio(_valor(ws, fila, cols, "ID duplicada"))
        clave = (_limpio(_valor(ws, fila, cols, "Medio")).lower(), _norm_url(_valor(ws, fila, cols, "Web Ext")))
        if dup:
            resultado[fila] = {"tono": "Duplicada", "subtema": "-", "tipo": "-", "genero": "-", "origen": "dup"}
            resumen["duplicadas_archivo"] += 1
            continue
        if idn in cons["por_id"] and cons["por_id"][idn]["subtema"]:
            d = cons["por_id"][idn]
            resultado[fila] = dict(d, origen="consolidado")
            resumen["del_consolidado"] += 1
            continue
        if clave[1] and clave in vistos_web and vistos_web[clave] != idn:
            resultado[fila] = {"tono": "Duplicada", "subtema": "-", "tipo": "-", "genero": "-",
                               "origen": "dup_web", "id_original": vistos_web[clave]}
            resumen["duplicadas_consolidado"] += 1
            continue
        if clave[1]:
            vistos_web.setdefault(clave, idn)
        pendientes.append({
            "fila": fila, "id": idn,
            "medio": _limpio(_valor(ws, fila, cols, "Medio")),
            "tipo_de_medio": _limpio(_valor(ws, fila, cols, "Tipo de Medio")),
            "titulo": _limpio(_valor(ws, fila, cols, "Título")),
            "texto": _limpio(_valor(ws, fila, cols, "texto"))[:MAX_TEXTO],
            "resumen": _limpio(_valor(ws, fila, cols, "Resumen - Aclaracion"))[:MAX_RESUMEN],
            "cpe": _valor(ws, fila, cols, "CPE"),
        })

    textos = {p["fila"]: " ".join((p["titulo"], p["texto"], p["resumen"])) for p in pendientes}
    tool = _herramienta_clasificar(cfg)
    total_lotes = max(1, -(-len(pendientes) // tam_lote))
    nuevos = OrderedDict()
    for n, i in enumerate(range(0, len(pendientes), tam_lote), start=1):
        lote = pendientes[i:i + tam_lote]
        avisar(int(5 + 80 * (n - 1) / total_lotes), f"Clasificando con IA: lote {n} de {total_lotes}…")
        notas = [{k: v for k, v in p.items() if k not in ("fila", "cpe")} for p in lote]
        user = ("# Subtemas que ya existen hoy\n" + _lista_subtemas(conocidos, cfg["con_tipo_genero"])
                + "\n\n# Notas a clasificar\n" + json.dumps(notas, ensure_ascii=False, indent=1))
        salida = llamar(system, user, tool)
        por_id = {str(x.get("id")): x for x in (salida.get("notas") or [])}
        for p in lote:
            x = por_id.get(p["id"])
            if not x:
                resultado[p["fila"]] = {"tono": "", "subtema": "", "tipo": "", "genero": "",
                                        "dudoso": True, "motivo": "El modelo no devolvió esta nota.",
                                        "origen": "ia"}
                continue
            sub = limpiar_subtema(x.get("subtema", ""))
            r = {"tono": x.get("tono", ""), "subtema": sub, "tipo": x.get("tipo", ""),
                 "genero": x.get("genero", ""), "dudoso": bool(x.get("dudoso")),
                 "motivo": _limpio(x.get("motivo")), "origen": "ia"}
            resultado[p["fila"]] = r
            resumen["clasificadas_ia"] += 1
            if sub and sub not in conocidos:
                nuevos.setdefault(sub, {"n": 0, "tono": Counter(), "tipo": Counter(), "ejemplo": p["titulo"][:140]})
            if sub:
                info = conocidos.setdefault(sub, nuevos.get(sub) or {"n": 0, "tono": Counter(),
                                                                     "tipo": Counter(), "ejemplo": p["titulo"][:140]})
                info["n"] += 1
                info["tono"][r["tono"]] += 1
                if r["tipo"]:
                    info["tipo"][r["tipo"]] += 1

    # Pase de unificación de los subtemas nuevos
    if len(nuevos) >= 2 or (nuevos and cons["subtemas"]):
        avisar(88, "Unificando subtemas del mismo hecho…")
        user = ("# Subtemas que ya existían hoy (no se cambian)\n" + _lista_subtemas(cons["subtemas"], cfg["con_tipo_genero"])
                + "\n\n# Subtemas nuevos de esta corrida\n" + _lista_subtemas(nuevos, cfg["con_tipo_genero"])
                + "\n\nIndica solo los subtemas nuevos que describen exactamente el mismo hecho que otro "
                  "(existente o nuevo) y el nombre que deben llevar. No juntes hechos distintos que solo "
                  "comparten palabras. Si no hay nada que unificar, devuelve una lista vacía.")
        salida = llamar(system, user, HERRAMIENTA_UNIFICAR)
        validos = set(cons["subtemas"]) | set(nuevos)
        mapa = {}
        for c in salida.get("cambios") or []:
            de, a = limpiar_subtema(c.get("de", "")), limpiar_subtema(c.get("a", ""))
            if de in nuevos and a in validos and de != a:
                mapa[de] = a
        for r in resultado.values():
            if r.get("subtema") in mapa:
                r["subtema"] = mapa[r["subtema"]]
        resumen["unificados"] = [{"de": k, "a": v} for k, v in mapa.items()]
        for k in mapa:
            nuevos.pop(k, None)

    # Validaciones: longitud, valores permitidos, subtemas fijos
    largos = sorted({r["subtema"] for r in resultado.values()
                     if r.get("origen") == "ia" and r.get("subtema") and contar_palabras(r["subtema"]) > MAX_PALABRAS})
    if largos:
        avisar(93, "Acortando subtemas de más de 8 palabras…")
        user = ("Reescribe cada subtema con máximo %d palabras, sin perder precisión ni dejarlo "
                "entrecortado (debe leerse como frase completa), sin paréntesis:\n" % MAX_PALABRAS
                + "\n".join(f'- "{s}"' for s in largos))
        salida = llamar(system, user, HERRAMIENTA_ACORTAR)
        cortos = {limpiar_subtema(x.get("original", "")): limpiar_subtema(x.get("corto", ""))
                  for x in salida.get("subtemas") or []}
        for r in resultado.values():
            s = r.get("subtema")
            if s in largos:
                c = cortos.get(s)
                if c and contar_palabras(c) <= MAX_PALABRAS:
                    r["subtema"] = c
                    resumen["acortados"] += 1
                else:
                    r["dudoso"] = True
                    r["motivo"] = (r.get("motivo", "") + " Subtema de más de 8 palabras.").strip()
        nuevos = OrderedDict((cortos.get(k, k), v) for k, v in nuevos.items())

    for fila, r in resultado.items():
        if r.get("origen") != "ia":
            continue
        fijo = cfg["fijos"].get(r["subtema"])
        if fijo:
            for k, v in fijo.items():
                r[k] = v
        if r["subtema"] in cfg.get("neutro_a_positivo", ()) and r["tono"] == "Neutro":
            r["tono"] = "Positivo"
        palabra = cfg.get("exige_palabra", {}).get(r["subtema"])
        if palabra and not re.search(palabra, textos.get(fila, ""), re.I):
            r["dudoso"] = True
            r["motivo"] = (r.get("motivo", "") + f" «{r['subtema']}» sin esa mención en la nota.").strip()
        if r["tono"] not in cfg["tonos"]:
            r["dudoso"], r["motivo"] = True, (r.get("motivo", "") + " Tono no válido.").strip()
        if cfg["con_tipo_genero"]:
            if r["tipo"] not in cfg["tipos"]:
                r["dudoso"], r["motivo"] = True, (r.get("motivo", "") + " TIPO no válido.").strip()
            if r["genero"] not in cfg["generos"]:
                r["genero"] = "Noticia"

    # Escritura: solo Tono_IA, Subtema_IA (y TIPO/GÉNERO) e ID duplicada nueva
    for fila, r in resultado.items():
        ws.cell(fila, cols["Tono_IA"]).value = r.get("tono") or None
        ws.cell(fila, cols["Subtema_IA"]).value = r.get("subtema") or None
        if cfg["con_tipo_genero"]:
            ws.cell(fila, cols["TIPO"]).value = r.get("tipo") or None
            ws.cell(fila, cols["GÉNERO"]).value = r.get("genero") or None
        if r.get("origen") == "dup_web" and "ID duplicada" in cols:
            ws.cell(fila, cols["ID duplicada"]).value = _a_numero(r["id_original"])
        if r.get("dudoso"):
            resumen["dudosos"].append({
                "Fila": fila, "ID Noticia": _valor(ws, fila, cols, "ID Noticia"),
                "Título": _limpio(_valor(ws, fila, cols, "Título"))[:120],
                "Tono": r.get("tono"), "Subtema": r.get("subtema"), "Motivo": r.get("motivo", "")})

    resumen["tonos"] = dict(Counter(r["tono"] for r in resultado.values()
                                    if r.get("tono") and r["tono"] != "Duplicada"))
    resumen["subtemas_nuevos"] = list(nuevos)
    out = io.BytesIO()
    wb.save(out)
    avisar(100, "Clasificación con IA lista")
    return out.getvalue(), resumen


def _a_numero(v):
    try:
        return int(v)
    except (TypeError, ValueError):
        return v
