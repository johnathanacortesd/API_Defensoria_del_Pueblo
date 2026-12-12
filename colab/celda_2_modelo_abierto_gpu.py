# @title ✻ Dossier → Limpieza + Tono y Subtema con modelo abierto en GPU (Qwen3, Apache-2.0) { display-mode: "form" }
# Una sola celda. Requiere GPU: Entorno de ejecución → Cambiar tipo de entorno → T4 GPU.
# Por defecto NO instala nada pesado: usa transformers + PyTorch que ya trae Colab y Qwen3-4B-Instruct-2507
# en fp16 (cabe completo en la T4). Con MOTOR = "vLLM" clasifica más rápido, pero instala vLLM (~2-4 min).
MOTOR = "transformers (arranque rápido)"  # @param ["transformers (arranque rápido)", "vLLM (clasifica más rápido, instala ~3 min)"]
MODELO_LLM = "Qwen/Qwen3-4B-Instruct-2507"  # @param ["Qwen/Qwen3-4B-Instruct-2507", "Qwen/Qwen3-8B", "Qwen/Qwen3-14B-AWQ"]
# Qwen3-8B (fp16) necesita ≥ 20 GB de GPU con transformers; Qwen3-14B-AWQ solo funciona con vLLM.
LOTE_GPU = 16  # @param {type:"slider", min:4, max:48, step:4}

# =====================================================================
# 0. GPU, INSTALACIÓN MÍNIMA Y SECRETOS
# =====================================================================
import os, sys, time, threading, subprocess, gc, shutil, importlib.util, html as _html
from IPython.display import display, HTML

_T0 = time.time()
_inst = display(HTML(""), display_id=True)


def _estado(msg, pct):
    _inst.update(HTML(
        f'<div style="font-family:ui-monospace,Menlo,monospace;background:#faf9f5;border:1px solid #e8e6dc;'
        f'border-radius:10px;padding:10px 14px;max-width:1040px;color:#141413"><b style="color:#d97757">✻</b> '
        f'{_html.escape(msg)} <span style="float:right;color:#73726c">⏱ {int(time.time() - _T0)} s</span>'
        f'<div style="height:6px;background:#f0eee6;border-radius:6px;margin-top:8px;overflow:hidden">'
        f'<div style="width:{pct}%;height:100%;background:#d97757"></div></div></div>'))


def _instalar(paquetes, solo_faltantes=True):
    """uv (segundos) o pip; por defecto solo instala los módulos que no estén."""
    faltan = [pip for mod, pip in paquetes if not solo_faltantes or importlib.util.find_spec(mod) is None]
    if not faltan:
        return True
    cmd = (["uv", "pip", "install", "--system", "-q"] if shutil.which("uv")
           else [sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check"])
    r = subprocess.run(cmd + faltan, capture_output=True, text=True)
    if r.returncode != 0:
        print("⚠️ instalación:", r.stderr[-600:])
    importlib.invalidate_caches()
    return r.returncode == 0


_gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                      capture_output=True, text=True)
if _gpu.returncode != 0 or not _gpu.stdout.strip():
    raise SystemExit("No hay GPU. Ve a Entorno de ejecución → Cambiar tipo de entorno de ejecución → T4 GPU.")
GPU_NOMBRE, _vram = [x.strip() for x in _gpu.stdout.strip().splitlines()[0].split(",")]
VRAM_GB = int(_vram) / 1024
USAR_VLLM = MOTOR.startswith("vLLM")

_estado(f"GPU {GPU_NOMBRE} ({VRAM_GB:.0f} GB). Revisando paquetes…", 5)
_instalar([("python_calamine", "python-calamine"), ("xlsxwriter", "xlsxwriter"), ("openpyxl", "openpyxl"),
           ("unidecode", "unidecode"), ("sklearn", "scikit-learn"), ("ipywidgets", "ipywidgets"),
           ("transformers", "transformers"), ("accelerate", "accelerate")])
if USAR_VLLM and importlib.util.find_spec("vllm") is None:
    _estado("Instalando vLLM con uv (solo la primera vez en esta sesión, ~2-4 min)…", 10)
    if not _instalar([("vllm", "vllm")]):
        print("⚠️ vLLM no se instaló; se usa transformers.")
        USAR_VLLM = False


def _secreto(nombre):
    try:
        from google.colab import userdata
        v = userdata.get(nombre)
        return v.strip() if v else None
    except Exception:
        v = os.environ.get(nombre)
        return v.strip() if v else None


SECRETOS = {k: _secreto(k) for k in ("HF_TOKEN", "REGIONES_CSV_URL", "INTERNET_CSV_URL")}
if SECRETOS["HF_TOKEN"]:
    os.environ["HF_TOKEN"] = SECRETOS["HF_TOKEN"]
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
os.environ.setdefault("VLLM_LOGGING_LEVEL", "WARNING")

TAM_LOTE = 1                 # un grupo de notas por petición; la GPU procesa muchas peticiones a la vez
LIMITE_RESUMEN = 1800
MAX_SUBTEMAS_PROMPT = 80
MAX_SUBTEMAS_UNIFICAR = 150
MAX_LEN = 12288

# =====================================================================
# MOTOR: Qwen3 (Apache-2.0) en la GPU — transformers (por defecto) o vLLM
# =====================================================================
import json as _json
import re as _re
from collections import Counter as _Counter
import torch

USO = _Counter()
_LLM = {"tipo": None, "obj": None, "tok": None, "modelo": MODELO_LLM}
_FP = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16


def _cargar_transformers(modelo):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(modelo, padding_side="left")
    m = AutoModelForCausalLM.from_pretrained(modelo, torch_dtype=_FP, device_map="cuda",
                                             attn_implementation="sdpa")
    m.eval()
    return m, tok


def _cargar_vllm(modelo):
    from vllm import LLM
    cap = torch.cuda.get_device_capability()
    return LLM(model=modelo, dtype="half" if cap[0] < 8 else "auto",
               quantization="awq" if cap[0] < 8 and "AWQ" in modelo else None,
               gpu_memory_utilization=0.88, max_model_len=MAX_LEN, max_num_seqs=48,
               enable_prefix_caching=True, seed=0)


_estado(f"Cargando {MODELO_LLM} en la GPU (descarga en paralelo la primera vez)…", 30)
if USAR_VLLM:
    try:
        _LLM.update(tipo="vllm", obj=_cargar_vllm(MODELO_LLM))
    except Exception as _e:
        print("⚠️ vLLM no arrancó (", type(_e).__name__, str(_e)[:200], "); se usa transformers.")
        _LLM.update(tipo=None, obj=None)
        gc.collect()
        torch.cuda.empty_cache()
if _LLM["tipo"] is None:
    if "AWQ" in _LLM["modelo"] or ("8B" in _LLM["modelo"] and VRAM_GB < 20):
        print(f"ℹ️ {_LLM['modelo']} no corre con transformers en esta GPU; se usa Qwen3-4B-Instruct-2507.")
        _LLM["modelo"] = "Qwen/Qwen3-4B-Instruct-2507"
    _mod, _tok = _cargar_transformers(_LLM["modelo"])
    _LLM.update(tipo="hf", obj=_mod, tok=_tok)

NOMBRE_MOTOR = _LLM["modelo"].split("/")[-1]
MOTOR_DETALLE = (f"{_LLM['modelo']} · {'vLLM' if _LLM['tipo'] == 'vllm' else 'transformers ' + str(_FP).split('.')[-1]} · "
                 f"GPU {GPU_NOMBRE} · licencia Apache-2.0")


def reiniciar_uso():
    USO.clear()


def costo_texto():
    if not USO["peticiones"]:
        return ""
    return (f"{NOMBRE_MOTOR} local: {USO['peticiones']} peticiones · {USO['tok_out']:,} tokens generados · "
            f"{USO['tok_out'] / max(USO['seg'], 1e-6):,.0f} tokens/s · costo US$ 0"
            + (f" · {USO['fallos']} respuestas no válidas" if USO["fallos"] else "")).replace(",", ".")


def _conversacion(system, user, schema):
    return [{"role": "system", "content": system + "\n\nResponde SOLO con un objeto JSON válido que cumpla este "
             "esquema (sin texto extra ni ```):\n" + _json.dumps(schema, ensure_ascii=False)},
            {"role": "user", "content": user}]


def _parsear(texto):
    texto = _re.sub(r"<think>.*?</think>", "", texto or "", flags=_re.S).strip()
    for cand in (texto, (_re.search(r"\{.*\}", texto, _re.S) or [None])[0]):
        if cand:
            try:
                return _json.loads(cand)
            except Exception:
                pass
    USO["fallos"] += 1
    return None


def _tok():
    return _LLM["obj"].get_tokenizer() if _LLM["tipo"] == "vllm" else _LLM["tok"]


def _prompt(conv, limite):
    """Texto del chat (sin «thinking»), recortando el mensaje del usuario si pasa del contexto."""
    tok = _tok()
    for _ in range(3):
        txt = tok.apply_chat_template(conv, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        n = len(tok(txt, add_special_tokens=False)["input_ids"])
        if n <= limite:
            return txt, n
        sobra = int((n - limite) * 3.2) + 200
        conv[1]["content"] = conv[1]["content"][:max(500, len(conv[1]["content"]) - sobra)]
    return txt, n


def _params_vllm(schema, max_tokens):
    from vllm import SamplingParams
    base = dict(temperature=0.0, max_tokens=max_tokens)
    try:
        from vllm.sampling_params import StructuredOutputsParams
        return SamplingParams(structured_outputs=StructuredOutputsParams(json=schema), **base)
    except Exception:
        from vllm.sampling_params import GuidedDecodingParams
        return SamplingParams(guided_decoding=GuidedDecodingParams(json=schema), **base)


def motor_lote(peticiones, avance=None):
    """Lista de (system, user, esquema) → lista de dicts. Lotes en la GPU ordenados por longitud."""
    global LOTE_GPU
    if not peticiones:
        return []
    max_out = 220 if peticiones[0][2] is ESQUEMA_LOTE else 3000
    prompts = [_prompt(_conversacion(*p), MAX_LEN - max_out - 64) for p in peticiones]
    res, t0, hechas = [None] * len(prompts), time.time(), 0
    if _LLM["tipo"] == "vllm":
        sp = _params_vllm(peticiones[0][2], max_out)
        orden = list(range(len(prompts)))
        for i in range(0, len(orden), 64):
            idx = orden[i:i + 64]
            sal = _LLM["obj"].generate([prompts[j][0] for j in idx], sp, use_tqdm=False)
            for j, o in zip(idx, sal):
                USO["tok_out"] += len(o.outputs[0].token_ids)
                res[j] = _parsear(o.outputs[0].text)
            hechas += len(idx)
            if avance:
                avance(hechas, len(prompts))
    else:
        tok, mod = _LLM["tok"], _LLM["obj"]
        pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        orden = sorted(range(len(prompts)), key=lambda j: -prompts[j][1])
        i = 0
        while i < len(orden):
            # tamaño del lote según la longitud (cuida la memoria de la T4)
            largo = prompts[orden[i]][1] + max_out
            tam = max(1, min(LOTE_GPU, int(LOTE_GPU * 3000 / max(largo, 1))))
            idx = orden[i:i + tam]
            enc = tok([prompts[j][0] for j in idx], return_tensors="pt", padding=True,
                      add_special_tokens=False).to("cuda")
            try:
                with torch.inference_mode():
                    gen = mod.generate(**enc, max_new_tokens=max_out, do_sample=False, pad_token_id=pad,
                                       temperature=None, top_p=None, top_k=None)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if tam == 1:
                    raise
                LOTE_GPU = max(1, tam // 2)
                continue
            for j, g in zip(idx, gen[:, enc["input_ids"].shape[1]:]):
                USO["tok_out"] += int((g != pad).sum())
                res[j] = _parsear(tok.decode(g, skip_special_tokens=True))
            i += len(idx)
            hechas += len(idx)
            if avance:
                avance(hechas, len(prompts))
    USO["peticiones"] += len(prompts)
    USO["seg"] += time.time() - t0
    return res


_estado(f"Listo en {int(time.time() - _T0)} s: {MOTOR_DETALLE}. Completa el formulario de abajo.", 100)

# =====================================================================
# 1. LIMPIEZA (réplica de pipeline.py de la app, sin el cliente fijo)
# =====================================================================
import datetime, gc, html, io, json, math, re, unicodedata, logging
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from zipfile import ZipFile
from xml.etree import ElementTree as ET

import numpy as np
import pandas as pd
import xlsxwriter
from openpyxl import load_workbook
from openpyxl.utils.cell import column_index_from_string, coordinate_from_string, range_boundaries
from unidecode import unidecode

logging.getLogger("httpx").setLevel(logging.WARNING)

TIPOS_AV = frozenset({"Radio", "Televisión"})
TIPO_MEDIO_MAP = {
    "online": "Internet", "internet": "Internet", "diario": "Prensa",
    "am": "Radio", "fm": "Radio", "radio": "Radio",
    "aire": "Televisión", "cable": "Televisión", "tv": "Televisión",
    "television": "Televisión", "televisión": "Televisión",
    "revista": "Revistas", "revistas": "Revistas",
}
TIPOS_MEDIO_AUDIO = frozenset({"Radio", "Televisión"})
BASE_OUTPUT_COLUMNS = [
    "ID Noticia", "Fecha", "Hora", "Medio", "Tipo de Medio", "Sección - Programa", "Región", "Título",
    "Autor - Conductor", "Nro. Pagina", "Dimensión", "Duración - Nro. Caracteres", "CPE", "Tier",
    "Audiencia", "Link Nota", "Resumen - Aclaracion", "Link (Streaming - Imagen)", "Menciones - Empresa",
    "ID duplicada",
]
BOLETIN_COLUMNAS = [
    "ID Noticia", "Fecha", "Medio", "Región", "Tipo de Medio", "Sección - Programa", "Título",
    "Duración - Nro. Caracteres", "CPE", "Audiencia", "Tier", "Tono_IA", "Subtema_IA",
    "Link Nota", "Resumen - Aclaracion", "Link (Streaming - Imagen)", "Link Ext",
    "FECHA INFORME", "HORA B", "ID duplicada", "Contexto analizado", "texto", "Audio", "Web Ext",
]
CONTEXTO_COL = "Contexto analizado"
KEY_MAP = {
    "idnoticia": "ID Noticia", "fecha": "Fecha", "hora": "Hora", "medio": "Medio",
    "tipodemedio": "Tipo de Medio", "titulo": "Título", "resumen": "Resumen - Aclaracion",
    "link_nota": "Link Nota", "link_streaming": "Link (Streaming - Imagen)",
    "menciones": "Menciones - Empresa", "idduplicada": "ID duplicada",
}
THOUSANDS_COLS = {"Nro. Pagina", "Dimensión", "Duración - Nro. Caracteres", "Tier", "Audiencia"}
CURRENCY_COLS = {"CPE"}
NUMERIC_COLS = {"ID Noticia", "ID duplicada"} | THOUSANDS_COLS | CURRENCY_COLS
PLAIN_HYPERLINK_COLUMNS_NORM = frozenset({"link nota", "link (streaming - imagen)"})
REL_NS = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
HYPERLINK_TAIL_BYTES = 4 * 1024 * 1024

TEXTO_MIN_PALABRAS = 16
TEXTO_MAX_CARACTERES = 1500
TEXTO_RESUMEN_COMPLETO = 600
TEXTO_SEPARADOR = " […] "
TEXTO_MENCION_CORTA = 150
MAX_PALABRAS_SUBTEMA = 8


class ErrorProceso(Exception):
    pass


# ---------- utilidades de texto ----------
def norm_key(text):
    return "" if text is None else re.sub(r"[^a-z0-9]+", "", unidecode(str(text).strip().lower()))


def get_column_robust(df, name):
    n = norm_key(name)
    for col in df.columns:
        if norm_key(col) == n:
            return df[col]
    return pd.Series([np.nan] * len(df))


def clean_text(text):
    return re.sub(r"\s+", " ", text).strip() if isinstance(text, str) else text


def decode_html_entities(text):
    if not isinstance(text, str):
        return text
    out = text
    for _ in range(3):
        dec = html.unescape(out)
        if dec == out:
            break
        out = dec
    return out


def clean_cuerpo(text):
    if not isinstance(text, str) or text.strip() in ("", "nan", "None"):
        return ""
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.I)
    text = re.sub(r"<[^>]+>", "", text)
    return decode_html_entities(text).strip()


def clean_title_for_output(title):
    return re.sub(r"\s+", " ", decode_html_entities(str(title))).strip() if isinstance(title, str) else ""


def terminar_en_punto(text):
    return text.rstrip(".") + "." if isinstance(text, str) and text.strip() else text


def corregir_texto(text):
    if not isinstance(text, str) or text.strip() in ("", "nan", "None"):
        return ""
    return terminar_en_punto(decode_html_entities(text).strip())


def parse_numeric(val):
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return int(val) if isinstance(val, float) and val.is_integer() else val
    s = re.sub(r"[^\d.,\-eE]", "", str(val).strip())
    if not s:
        return None
    d, c = s.count("."), s.count(",")
    if d > 1 and c == 0:
        s = s.replace(".", "")
    elif c > 1 and d == 0:
        s = s.replace(",", "")
    elif d and c:
        s = s.replace(",", "") if s.rfind(".") > s.rfind(",") else s.replace(".", "").replace(",", ".")
    elif d == 1 and len(s.split(".")[1]) == 3:
        s = s.replace(".", "")
    elif c == 1:
        s = s.replace(",", "") if len(s.split(",")[1]) == 3 else s.replace(",", ".")
    try:
        f = float(s)
        return int(f) if f.is_integer() else f
    except ValueError:
        return None


def _sin_tildes(t):
    return "".join(ch for ch in unicodedata.normalize("NFD", t) if unicodedata.category(ch) != "Mn")


def _oraciones(texto):
    return [o.strip() for o in re.split(r"(?<=[.!?…])\s+", " ".join(str(texto or "").split())) if o.strip()]


_INICIO_SOBRANTE = " \t\r\n   -‐‑‒–—―−:;,.•·*|_>/\\"
_APERTURA = "¿¡\"'«“‘("


def inicio_texto(texto):
    t = str(texto or "").lstrip(_INICIO_SOBRANTE)
    i = 0
    while i < len(t) and t[i] in _APERTURA:
        i += 1
    if i < len(t) and t[i].isalpha() and t[i].islower():
        t = t[:i] + t[i].upper() + t[i + 1:]
    return t


# ---------- menciones de la marca (marca, alias, voceros) ----------
def patron_menciones(brand="", aliases=(), voceros=()):
    """Sin mayúsculas ni tildes; una sigla de 2-3 letras solo cuenta aislada y en mayúsculas."""
    partes, siglas = [], []
    for n in [brand, *(aliases or ()), *(voceros or ())]:
        n = " ".join(str(n or "").split())
        if not n:
            continue
        if n.isupper() and len(n) <= 3:
            siglas.append(re.escape(n))
            continue
        partes.append(r"\b" + r"\s+".join(re.escape(_sin_tildes(w).lower()) for w in n.split()) + r"\b")
    general = re.compile("|".join(partes)) if partes else None
    sigla = re.compile(r"(?<![\w.])(?:" + "|".join(siglas) + r")(?![\w.])") if siglas else None

    def buscar(texto):
        t = str(texto or "")
        if general and general.search(_sin_tildes(t).lower()):
            return True
        return bool(sigla and sigla.search(t))
    return buscar


_DEP_SIGUIENTE = re.compile(
    r"^(?:la entidad|el organismo|la compa[nñ][ií]a|la empresa|ella|[ée]l|seg[uú]n la entidad|para la entidad|"
    r"de acuerdo con (?:el organismo|la entidad|la empresa)|finalmente, la entidad|adem[aá]s, la entidad|"
    r"el documento|el informe|el estudio)\b", re.I)
_DEP_ANTERIOR = re.compile(r"^(?:ella|esto|dicha|dicho)\b", re.I)
_RELLENO = re.compile(r"^(?:le pued\s*e\s*interesar|tambi[eé]n le puede|lea tambi[eé]n|vea tambi[eé]n|"
                      r"siga leyendo|relacionad[oa]s?|ap[oó]yanos|suscr[ií]bete)", re.I)
_CREDITO = re.compile(r"^(?:fotos?|fotograf[ií]a|cr[eé]ditos?|imagen|fuente|cortes[ií]a)\s*:", re.I)


def texto_menciones(resumen, titulo, buscar, maximo=TEXTO_MAX_CARACTERES):
    """Oraciones del Resumen - Aclaracion que nombran a la marca, unidas con « […] » (≈1.500 car.)."""
    res = " ".join(str(resumen or "").split())
    tit = " ".join(str(titulo or "").split())
    if tit and res.startswith(tit):
        res = res[len(tit):].strip()
    if not res:
        return ""
    if len(res) < TEXTO_RESUMEN_COMPLETO:
        return res
    ors = _oraciones(res)
    hits = [i for i, o in enumerate(ors) if buscar(o)]
    if not hits:
        return ""
    reales = [i for i in hits if not _CREDITO.match(ors[i]) and ors[i].count("·") < 2]
    if reales:
        hits = reales
    eleg = set(hits)
    for i in hits:
        if i > 0 and _DEP_ANTERIOR.match(ors[i]) and not _RELLENO.match(ors[i - 1]):
            eleg.add(i - 1)
        for j in (i - 1, i + 1):
            if 0 <= j < len(ors) and _DEP_SIGUIENTE.match(ors[j]):
                eleg.add(j)
    if len(eleg) == 1 and len(ors[hits[0]]) < TEXTO_MENCION_CORTA and hits[0] > 0 \
            and not _RELLENO.match(ors[hits[0] - 1]):
        eleg.add(hits[0] - 1)
    partes, vistas = [], set()
    for i in sorted(eleg):
        o = ors[i]
        if o in vistas:
            continue
        vistas.add(o)
        if partes and len(TEXTO_SEPARADOR.join(partes + [o])) > maximo:
            break
        partes.append(o)
    return TEXTO_SEPARADOR.join(partes)


def texto_con_minimo(texto, resumen, titulo="", minimo=TEXTO_MIN_PALABRAS):
    """«texto» con más de 15 palabras, completando con oraciones LITERALES del resumen."""
    texto = " ".join(str(texto or "").split())
    if len(texto.split()) >= minimo:
        return texto
    res = " ".join(str(resumen or "").split())
    titulo = " ".join(str(titulo or "").split())
    if titulo:
        res = " ".join(res.replace(titulo, " ").split())
    if not res:
        return texto
    ors = _oraciones(res)
    if not texto:
        inicio, partes = 0, []
    else:
        partes, inicio = [texto], None
        pos = res.find(texto)
        if pos >= 0:
            fin, acum = pos + len(texto), 0
            for k, o in enumerate(ors):
                acum = res.find(o, acum)
                if acum >= fin or acum + len(o) > fin:
                    inicio = k if acum >= fin else k + 1
                    break
                acum += len(o)
            if inicio is None:
                inicio = len(ors)
        else:
            inicio = 0
    for o in ors[inicio:]:
        if len(" ".join(partes).split()) >= minimo:
            break
        if o not in " ".join(partes):
            partes.append(o)
    if len(" ".join(partes).split()) < minimo and texto and res.find(texto) >= 0:
        previas = []
        for o in reversed(ors[:max(0, (inicio or 0) - 1)]):
            if len(" ".join(previas + partes).split()) >= minimo:
                break
            if o not in " ".join(partes):
                previas.insert(0, o)
        partes = previas + partes
    return " ".join(" ".join(partes).split())


def contexto_analizado(titulo, cuerpo, buscar):
    """Extracto exacto de la marca (oración con mención + la siguiente), con el título si la menciona."""
    ors = _oraciones(cuerpo)
    hits = [i for i, o in enumerate(ors) if buscar(o)]
    if hits:
        sel = sorted({j for i in hits[:4] for j in (i, i + 1) if j < len(ors)})
        ctx = " ".join(ors[j] for j in sel[:6])
    else:
        ctx = " ".join(ors[:3])
    tit = (titulo or "").strip()
    if tit and buscar(tit) and tit not in ctx:
        ctx = tit + " " + ctx
    if len(ctx.split()) <= 60 and hits:
        ultimo = max(sel[:6]) + 1
        if ultimo < len(ors):
            ctx += " " + ors[ultimo]
    return ctx.strip()


# ---------- hipervínculos incrustados ----------
def _local_tag(tag):
    return tag.rsplit("}", 1)[-1]


def _workbook_rel_path(target):
    t = (target or "").lstrip("/")
    if t.startswith("xl/"):
        return t
    if t.startswith(("worksheets/", "theme/")) or t == "styles.xml":
        return "xl/" + t
    return t


def _assign_hyperlink_ref(result, ref, target):
    if ":" in ref:
        c1, r1, c2, r2 = range_boundaries(ref)
        for r in range(r1, r2 + 1):
            for c in range(c1, c2 + 1):
                result[(r, c)] = target
        return
    col, row = coordinate_from_string(ref)
    result[(row, column_index_from_string(col))] = target


def extract_hyperlinks_from_xlsx(xlsx_bytes, sheet_title):
    """{(fila, col): url} leyendo el XML de la hoja (los enlaces detrás de la palabra «Link»)."""
    result = {}
    try:
        with ZipFile(io.BytesIO(xlsx_bytes)) as zf:
            wb_tree = ET.fromstring(zf.read("xl/workbook.xml"))
            rels = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
            rid_target = {r.attrib.get("Id"): r.attrib.get("Target") for r in rels if r.attrib.get("Id")}
            sheet_path = None
            for el in wb_tree.iter():
                if _local_tag(el.tag) == "sheet" and el.attrib.get("name") == sheet_title:
                    rid = el.attrib.get(REL_NS + "id") or el.attrib.get("r:id")
                    sheet_path = _workbook_rel_path(rid_target.get(rid, ""))
                    break
            if not sheet_path:
                return result
            if sheet_path not in zf.namelist():
                alt = sheet_path[3:] if sheet_path.startswith("xl/") else "xl/" + sheet_path
                if alt not in zf.namelist():
                    return result
                sheet_path = alt
            d, f = sheet_path.rsplit("/", 1)
            rels_path = f"{d}/_rels/{f}.rels"
            url_rid = {}
            if rels_path in zf.namelist():
                for rel in ET.fromstring(zf.read(rels_path)):
                    if rel.attrib.get("TargetMode") == "External" or "hyperlink" in rel.attrib.get("Type", ""):
                        if rel.attrib.get("Id") and rel.attrib.get("Target"):
                            url_rid[rel.attrib["Id"]] = rel.attrib["Target"]
            with zf.open(sheet_path) as fh:
                data = fh.read()
            tail = data[-HYPERLINK_TAIL_BYTES:]
            idx = tail.rfind(b"<hyperlinks")
            if idx < 0:
                return result
            end = tail.find(b"</hyperlinks>", idx)
            chunk = tail[idx:] if end < 0 else tail[idx:end + len(b"</hyperlinks>")]
            if b"xmlns:r=" not in chunk[:300]:
                chunk = chunk.replace(b"<hyperlinks", b'<hyperlinks xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"', 1)
            try:
                tree = ET.fromstring(chunk)
            except ET.ParseError:
                return result
            for el in tree.iter():
                if _local_tag(el.tag) != "hyperlink":
                    continue
                ref = el.attrib.get("ref")
                rid = el.attrib.get(REL_NS + "id") or el.attrib.get("r:id")
                target = url_rid.get(rid) if rid else None
                target = target or el.attrib.get("location")
                if ref and target:
                    _assign_hyperlink_ref(result, ref, target)
    except Exception as exc:
        print("⚠️ No se pudieron leer los hipervínculos:", exc)
    return result


# ---------- lectura del dossier ----------
def _rows_to_dataframe(headers, data_rows, hyperlinks):
    rows, vacias = [], 0
    for ridx, values in enumerate(data_rows, start=2):
        if all(v is None or v == "" for v in values):
            vacias += 1
            if vacias >= 50:
                break
            continue
        vacias = 0
        fila = {}
        for i, h in enumerate(headers):
            if not h:
                continue
            val = values[i] if i < len(values) else None
            url = hyperlinks.get((ridx, i + 1))
            fila[h] = {"value": val or "Link", "url": url} if url else val
        rows.append(fila)
    return pd.DataFrame(rows)


def load_dossier_dataframe(file_bytes):
    try:
        from python_calamine import CalamineWorkbook
        wb = CalamineWorkbook.from_filelike(io.BytesIO(file_bytes))
        title = wb.sheet_names[0]
        links = extract_hyperlinks_from_xlsx(file_bytes, title)
        data = wb.get_sheet_by_name(title).to_python(skip_empty_area=False)
        if not data:
            return pd.DataFrame()
        return _rows_to_dataframe([str(h).strip() if h not in (None, "") else "" for h in data[0]], data[1:], links)
    except Exception:
        wb = load_workbook(io.BytesIO(file_bytes), read_only=True, data_only=True)
        try:
            ws = wb.worksheets[0]
            links = extract_hyperlinks_from_xlsx(file_bytes, ws.title)
            it = ws.iter_rows(values_only=True)
            headers = [str(h).strip() if h not in (None, "") else "" for h in next(it, [])]
            return _rows_to_dataframe(headers, (list(r) for r in it), links)
        finally:
            wb.close()


def _extract_url(val):
    if val is None:
        return ""
    if isinstance(val, dict):
        return str(val.get("url") or "").strip()
    if isinstance(val, float) and pd.isna(val):
        return ""
    s = str(val).strip()
    return "" if s.lower() in ("", "nan", "none", "link") else s


def _normalizar_url(url):
    url = re.sub(r"^https?://", "", (url or "").strip().lower())
    return re.sub(r"^www\.", "", url).rstrip("/")


def _tipo_norm(row):
    s = str(row.get("Tipo de Medio") or "").strip()
    return TIPO_MEDIO_MAP.get(s.lower(), s) if s else ""


def _url_link_ext(row):
    t = _tipo_norm(row)
    if t in TIPOS_MEDIO_AUDIO:
        return _extract_url(row.get("Link Nota"))
    if t == "Internet":
        return _extract_url(row.get("URL (Streaming - Imagen)")) or _extract_url(row.get("Link Nota"))
    if t in ("Prensa", "Revistas"):
        return (_extract_url(row.get("Link (Streaming - Imagen)")) or _extract_url(row.get("Link Nota"))
                or _extract_url(row.get("URL (Streaming - Imagen)")))
    return ""


def _url_web_ext(row):
    return _extract_url(row.get("URL Nota")) if _tipo_norm(row) == "Internet" else ""


def _normalizar_hora(val):
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return ""
    if isinstance(val, (pd.Timestamp, datetime.datetime, datetime.time)):
        return "" if isinstance(val, pd.Timestamp) and pd.isna(val) else val.strftime("%H:%M:%S")
    s = str(val).strip()
    if s.lower() in ("", "nan", "nat", "none"):
        return ""
    m = re.match(r"^(\d{1,2}):(\d{2})(?::(\d{2}))?", s)
    if m:
        h, mi, se = int(m.group(1)), int(m.group(2)), int(m.group(3) or 0)
        if h < 24 and mi < 60 and se < 60:
            return f"{h:02d}:{mi:02d}:{se:02d}"
    return s


def normalize_dossier_dataframe(df, region_map, internet_map):
    if df is None or df.empty:
        return pd.DataFrame()
    if "Tipo de Medio" in df.columns:
        base = df["Tipo de Medio"].astype(str).str.strip()
        df["Tipo de Medio"] = base.str.lower().map(TIPO_MEDIO_MAP).fillna(base)
    else:
        df["Tipo de Medio"] = "Otro"
    is_av = df["Tipo de Medio"].isin(list(TIPOS_AV))
    is_graf = df["Tipo de Medio"].isin(["Prensa", "Internet", "Revistas"])
    is_int = df["Tipo de Medio"] == "Internet"

    cuerpo = get_column_robust(df, "CuerpoEs")
    for alt in ("Resumen - Aclaracion", "Resumen", "Cuerpo", "resumen corto"):
        if cuerpo.dropna().empty:
            cuerpo = get_column_robust(df, alt)

    if "Medio" in df.columns:
        medios = df["Medio"].astype(str).str.lower().str.strip()
        df["Región"] = medios.map(region_map).fillna("N/A") if region_map else "N/A"
        if internet_map:
            df.loc[is_int, "Medio"] = (df.loc[is_int, "Medio"].astype(str).str.lower().str.strip()
                                       .map(internet_map).fillna(df.loc[is_int, "Medio"]))
    else:
        df["Medio"], df["Región"] = "N/A", "N/A"

    vacia = pd.Series([None] * len(df), index=df.index)
    df["ID Noticia"] = df["NoticiaId"] if "NoticiaId" in df.columns else df.get("ID Noticia", vacia)
    df["Fecha"] = pd.to_datetime(df.get("Fecha", vacia), dayfirst=True, errors="coerce").dt.normalize()
    df["Hora"] = df.get("Hora", vacia)
    df["Sección - Programa"] = df.get("Sección - Programa", vacia).astype(str).apply(clean_text)
    tcol = "Título" if "Título" in df.columns else "Titulo"
    df["Título"] = df.get(tcol, vacia).astype(str).apply(clean_title_for_output)
    df["Autor - Conductor"] = df.get("Autor - Conductor", vacia).astype(str).apply(clean_text)
    df["Nro. Pagina"] = df.get("Nro. Pagina", vacia)
    df["Dimensión"] = df.get("Dimensioncm2" if "Dimensioncm2" in df.columns else "Dimensión", vacia)
    df["Duración - Nro. Caracteres"] = df.get("Duración - Nro. Caracteres", vacia)
    df.loc[is_av, "Dimensión"] = df.loc[is_av, "Duración - Nro. Caracteres"]
    df["CPE"] = np.where(is_av, get_column_robust(df, "CPE").values,
                         np.where(is_graf, get_column_robust(df, "Valor de Nota").values, np.nan))
    df["Tier"] = df.get("Tier", vacia)
    df["Audiencia"] = df.get("Audiencia", vacia)
    df["Resumen - Aclaracion"] = cuerpo.astype(str).apply(clean_cuerpo).values

    url_av = df.get("URL Nota AV", df.get("Link Nota AV", pd.Series([""] * len(df), index=df.index)))
    url_str = df.get("URL (Streaming - Imagen)", pd.Series([""] * len(df), index=df.index))
    link_nota = []
    for v_av, v_st, av in zip(url_av, url_str, is_av):
        if av:
            u = v_av.get("url", "") if isinstance(v_av, dict) else str(v_av or "")
            u = "" if u.lower() in ("nan", "none") else u
            link_nota.append({"value": "Link", "url": u.replace(".com.ar", ".com.co") if u else None})
        else:
            link_nota.append(v_st if isinstance(v_st, dict) else
                             {"value": "Link", "url": v_st if v_st and str(v_st).lower() != "nan" else None})
    df["Link Nota"] = link_nota
    url_nota = df.get("URL Nota", pd.Series([""] * len(df), index=df.index))
    df["Link (Streaming - Imagen)"] = [
        (v if isinstance(v, dict) else {"value": "Link", "url": v if v and str(v).lower() != "nan" else None})
        if i else None for v, i in zip(url_nota, is_int)]
    df["Audio"] = np.where(df["Tipo de Medio"].isin(TIPOS_MEDIO_AUDIO), url_str.map(_extract_url), "")
    m_av = df.get("Menciones - Empresa", pd.Series([""] * len(df), index=df.index)).fillna("").astype(str).apply(clean_text)
    m_gr = df.get("Empresa rel.", pd.Series([""] * len(df), index=df.index)).fillna("").astype(str).apply(clean_text)
    df["Menciones - Empresa"] = np.where(is_av, m_av, np.where(is_graf, m_gr, m_av))
    return df


def expand_menciones(df):
    out = []
    for idx, rec in enumerate(df.to_dict("records")):
        ms = [m.strip() for m in str(rec.get("Menciones - Empresa", "")).split(";") if m.strip()] or [""]
        for m in ms:
            r = dict(rec)
            r.update({"Menciones - Empresa": m, "original_index": idx, "is_duplicate": False})
            out.append(r)
    return out


def detectar_duplicados(rows, km=KEY_MAP):
    """Radio/TV: misma mención + medio + hora. Resto: misma URL + misma mención."""
    seen_url, seen_bc = {}, {}
    for i, row in enumerate(rows):
        if row.get("is_duplicate"):
            continue
        tipo = TIPO_MEDIO_MAP.get(str(row.get(km["tipodemedio"], "")).strip().lower(),
                                  str(row.get(km["tipodemedio"], "")))
        mencion = norm_key(row.get(km["menciones"], ""))
        if not mencion:
            continue
        if tipo in TIPOS_AV:
            medio, hora = norm_key(row.get(km["medio"], "")), _normalizar_hora(row.get(km["hora"]))
            if not medio or not hora:
                continue
            k = (mencion, medio, hora)
            if k in seen_bc:
                row["is_duplicate"] = True
                row[km["idduplicada"]] = rows[seen_bc[k]].get(km["idnoticia"], "")
            else:
                seen_bc[k] = i
            continue
        url = _normalizar_url(_extract_url(row.get("URL Nota")) or _extract_url(row.get(km["link_streaming"])))
        if not url:
            continue
        k = (url, mencion)
        if k in seen_url:
            row["is_duplicate"] = True
            row[km["idduplicada"]] = rows[seen_url[k]].get(km["idnoticia"], "")
        else:
            seen_url[k] = i
    return rows


def _zona_bogota():
    try:
        from zoneinfo import ZoneInfo
        return ZoneInfo("America/Bogota")
    except Exception:
        return datetime.timezone(datetime.timedelta(hours=-5))


def hora_boletin(ahora, corte_m, corte_t, etq_m, etq_t):
    return etq_t if corte_m <= ahora.hour < corte_t else etq_m


def columnas_salida(boletin):
    if boletin:
        return list(BOLETIN_COLUMNAS)
    cols = list(BASE_OUTPUT_COLUMNS)
    i = cols.index("Audiencia")
    cols[i + 1:i + 1] = ["Tono_IA", "Subtema_IA"]
    cols += [CONTEXTO_COL, "texto", "Audio", "Link Ext", "Web Ext"]
    cols.remove("Audiencia")
    cols.insert(cols.index("Tier"), "Audiencia")
    return cols


# ---------- exportación (XlsxWriter, hipervínculos conservados) ----------
def generar_excel(rows, cols, revision=None):
    buf = io.BytesIO()
    wb = xlsxwriter.Workbook(buf, {"constant_memory": True, "strings_to_urls": False, "nan_inf_to_errors": False})
    ws = wb.add_worksheet("Resultado")
    f_head = wb.add_format({"bold": True})
    f_link = wb.add_format({"font_color": "#0563C1", "underline": 1, "align": "left"})
    f_plain = wb.add_format({"font_color": "#000000", "underline": False, "align": "left"})
    f_date = wb.add_format({"num_format": "dd/mm/yyyy", "align": "center"})
    f_cur = wb.add_format({"num_format": "$#,##0"})
    f_th = wb.add_format({"num_format": "#,##0"})
    f_id = wb.add_format({"num_format": "0"})
    for i, c in enumerate(cols):
        ancho = 55 if c in ("Título", "Resumen - Aclaracion", CONTEXTO_COL, "Audio", "texto", "Link Ext", "Web Ext") \
            else 15 if c in ("Link Nota", "Link (Streaming - Imagen)") else 28 if c in ("Subtema_IA",) else 20
        ws.set_column(i, i, ancho)
        ws.write(0, i, c, f_head)
    for i, row in enumerate(rows):
        row["Título"] = clean_title_for_output(row.get("Título"))
        row["Resumen - Aclaracion"] = corregir_texto(row.get("Resumen - Aclaracion"))
        if isinstance(row.get(CONTEXTO_COL), str):
            row[CONTEXTO_COL] = decode_html_entities(row[CONTEXTO_COL])
        r = i + 1
        for ci, h in enumerate(cols):
            hn = h.strip().lower()
            if hn in ("link ext", "web ext"):
                u = _url_link_ext(row) if hn == "link ext" else _url_web_ext(row)
                if not u:
                    ws.write_blank(r, ci, None)
                elif hn == "link ext":
                    ws.write_string(r, ci, u, f_plain)
                else:
                    ws.write_url(r, ci, u, f_link, string=u)
                continue
            if h == "texto":
                t = row.get("texto") or ""
                ws.write_string(r, ci, t) if t else ws.write_blank(r, ci, None)
                continue
            val, cv, url = row.get(h), None, None
            if h in ("Fecha", "FECHA INFORME") and val is not None and not isinstance(val, dict) and pd.notna(val):
                cv = val.to_pydatetime() if isinstance(val, pd.Timestamp) else val
            elif h in ("ID Noticia", "ID duplicada"):
                if val is not None and str(val).strip() not in ("", "nan", "None", "-"):
                    limpio = re.sub(r"[^\d.]", "", str(val))
                    try:
                        cv = int(float(limpio)) if limpio else str(val)
                    except ValueError:
                        cv = str(val)
            elif h in NUMERIC_COLS:
                cv = parse_numeric(val)
            elif isinstance(val, dict) and "url" in val:
                cv, url = val.get("value", "Link"), val.get("url")
            elif h == "Audio":
                cv = url = _extract_url(val) or None
            elif val is not None:
                if isinstance(val, str) and val.startswith("http"):
                    cv, url = "Link", val
                elif isinstance(val, float) and math.isfinite(val) and val.is_integer():
                    cv = int(val)
                elif isinstance(val, (int, float)) and not isinstance(val, bool):
                    cv = val
                else:
                    cv = str(val)
            if url:
                fmt = f_plain if hn in PLAIN_HYPERLINK_COLUMNS_NORM else f_link
                try:
                    ws.write_url(r, ci, str(url), fmt, string=str(cv or "Link"))
                except Exception:
                    ws.write(r, ci, str(cv or "Link"), fmt)
            elif h in ("ID Noticia", "ID duplicada") and isinstance(cv, int):
                ws.write_number(r, ci, cv, f_id)
            elif h in ("Fecha", "FECHA INFORME") and isinstance(cv, (datetime.datetime, datetime.date)):
                if not isinstance(cv, datetime.datetime):
                    cv = datetime.datetime(cv.year, cv.month, cv.day)
                ws.write_datetime(r, ci, cv, f_date)
            elif h in CURRENCY_COLS and isinstance(cv, (int, float)) and math.isfinite(cv):
                ws.write_number(r, ci, cv, f_cur)
            elif h in THOUSANDS_COLS and isinstance(cv, (int, float)) and math.isfinite(cv):
                ws.write_number(r, ci, cv, f_th)
            elif cv is None or cv == "" or (isinstance(cv, float) and not math.isfinite(cv)):
                ws.write_blank(r, ci, None)
            else:
                ws.write(r, ci, cv)
    if revision:
        wr = wb.add_worksheet("Revisar IA")
        enc = ["ID Noticia", "Título", "Tono_IA", "Subtema_IA", "Grupo", "Notas en el grupo", "Motivo"]
        for j, c in enumerate(enc):
            wr.write(0, j, c, f_head)
            wr.set_column(j, j, 55 if c in ("Título", "Motivo") else 22)
        for i, d in enumerate(revision, start=1):
            for j, c in enumerate(enc):
                v = d.get(c)
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    wr.write_number(i, j, v, f_id if c == "ID Noticia" else None)
                else:
                    wr.write(i, j, "" if v is None else str(v))
    wb.close()
    return buf.getvalue()


def _fetch_map(csv_url):
    d = pd.read_csv(csv_url, header=None, dtype=str).dropna(how="all")
    m = pd.Series(d.iloc[:, 1].values, index=d.iloc[:, 0].astype(str).str.lower().str.strip()).to_dict()
    return {k: v for k, v in m.items() if k not in ("nan", "")}


# =====================================================================
# 2. REGLAS DE LA SKILL (Foto, contenido relacionado, consolidado)
# =====================================================================
_ETIQUETA_REL = re.compile(r"(lea tambi[eé]n|le puede interesar|le podr[ií]a interesar|noticias? relacionad|"
                           r"vea tambi[eé]n|mira tambi[eé]n|te puede interesar|siga leyendo|relacionad[oa]s?\s*:|"
                           r"m[aá]s noticias|recomendado)", re.I)
_FIRMA = re.compile(r"^(?:[A-ZÁÉÍÓÚÑ][\w.]+\s){1,4}[A-ZÁÉÍÓÚÑ][\w.]*\.?$|^periodista de\b|^redacci[oó]n\b", re.U)


def es_solo_foto(titulo, cuerpo, buscar):
    if buscar(titulo):
        return False
    ors = _oraciones(cuerpo)
    hits = [o for o in ors if buscar(o)]
    if not hits:
        return False
    return all(_CREDITO.match(o) or re.search(r"\b(foto|fotos|imagen|cr[eé]dito)\s*:", o, re.I) and
               len(o.split()) <= 14 for o in hits)


def contenido_relacionado(row, buscar, titulos_otros):
    """Heurística de la skill para Internet: la única mención es un enlace a otra nota («LEA TAMBIÉN»…).
    Devuelve (todas_enlace, parrafos_enlace)."""
    if _tipo_norm(row) != "Internet":
        return False, []
    cuerpo = str(row.get("Resumen - Aclaracion") or "")
    pars = [p.strip() for p in re.split(r"\n+", cuerpo) if p.strip()]
    if len(pars) < 2:
        return False, []
    titulo = str(row.get("Título") or "")
    tit_menciona = buscar(titulo)
    con = [i for i, p in enumerate(pars) if buscar(p)]
    if not con:
        return False, []
    enlaces = []
    for i in con:
        p, pts, fuerte = pars[i], 0, False
        if _ETIQUETA_REL.search(p) or (i > 0 and _ETIQUETA_REL.search(pars[i - 1]) and len(pars[i - 1].split()) <= 6):
            pts += 3
            fuerte = True
        n = len(p.split())
        if 5 <= n <= 35 and not p.rstrip().endswith((".", "!", "?", "…", ":")):
            pts += 1
        if i + 1 < len(pars) and _FIRMA.match(pars[i + 1]) and len(pars[i + 1].split()) <= 6:
            pts += 2
            fuerte = True
        pn = norm_key(p)
        if pn and norm_key(titulo) != pn and any(pn[:60] and (pn[:60] in t or t[:60] in pn) for t in titulos_otros if t):
            pts += 2
        vec = [j for j in (i - 1, i + 1) if 0 <= j < len(pars)]
        if vec and not any(buscar(pars[j]) for j in vec):
            pts += 1
        if not tit_menciona:
            pts += 1
        if (tit_menciona and fuerte) or (not tit_menciona and pts >= 3):
            enlaces.append(i)
    return (len(enlaces) == len(con) and not tit_menciona), [pars[i] for i in enlaces]


def leer_consolidado(xlsx_bytes):
    vacio = {"subtemas": OrderedDict(), "por_id": {}, "web": {}}
    if not xlsx_bytes:
        return vacio
    wb = load_workbook(io.BytesIO(xlsx_bytes), data_only=True, read_only=True)
    ws = wb.worksheets[0]
    it = ws.iter_rows(values_only=True)
    enc = [str(x).strip() if x is not None else "" for x in next(it, [])]
    ix = {n: i for i, n in enumerate(enc)}

    def g(r, n):
        i = ix.get(n)
        return r[i] if i is not None and i < len(r) else None
    for r in it:
        idn = g(r, "ID Noticia")
        if idn in (None, ""):
            continue
        idn = str(parse_numeric(idn) if parse_numeric(idn) is not None else idn)
        tono, sub = clean_text(str(g(r, "Tono_IA") or "")), clean_text(str(g(r, "Subtema_IA") or ""))
        vacio["por_id"][idn] = {"tono": tono, "subtema": sub}
        url = _normalizar_url(str(g(r, "Web Ext") or ""))
        if url:
            vacio["web"].setdefault((clean_text(str(g(r, "Medio") or "")).lower(), url), idn)
        if sub and sub != "-" and tono not in ("Duplicada", "No aplica"):
            info = vacio["subtemas"].setdefault(sub, {"n": 0, "tono": Counter(), "ejemplo": str(g(r, "Título") or "")[:140]})
            info["n"] += 1
            info["tono"][tono] += 1
    wb.close()
    return vacio


def _id_txt(v):
    n = parse_numeric(v) if not isinstance(v, dict) else None
    return str(n) if n is not None else str(v or "")


# =====================================================================
# 3. AGRUPACIÓN DE NOTICIAS IGUALES / SIMILARES (TF-IDF: instantáneo, sin descargas)
# =====================================================================
_STOP_ES = set("""a al algo ante antes como con contra cual cuando de del desde donde durante e el ella ellas ellos
en entre era es esa ese eso esta este esto fue fueron ha han hasta hay la las le les lo los mas me muy no nos o para
pero por que se ser si sin sobre su sus tambien tras un una uno unos y ya asi son esta estan sera segun dijo afirmo
senalo indico aseguro explico agrego cual cuales este estos estas esos esas otro otra otros otras cada todo todos
toda todas porque mientras hace hoy ayer manana anos ano dias dia""".split())


def agrupar_notas(items, umbral, quitar=(), avisar=None):
    """Agrupa por título idéntico y por similitud TF-IDF (palabras y bigramas, sin la marca/alias/voceros,
    que inflarían el parecido). Asignación al grupo cuya similitud MEDIA con sus notas ≥ umbral (sin encadenar)."""
    if not items:
        return []
    from sklearn.feature_extraction.text import TfidfVectorizer
    quitar = sorted({_sin_tildes(q).lower() for q in quitar if q}, key=len, reverse=True)

    def prep(t):
        t = _sin_tildes(t).lower()
        for q in quitar:
            t = t.replace(q, " ")
        return t
    textos = [it["titulo"] + ". " + it["titulo"] + ". " + (it["texto"] or it["resumen"])[:1200] for it in items]
    try:
        X = TfidfVectorizer(preprocessor=prep, stop_words=list(_STOP_ES), ngram_range=(1, 2),
                            sublinear_tf=True, token_pattern=r"(?u)\b\w\w+\b").fit_transform(textos)
        S = (X @ X.T).toarray()
    except ValueError:  # textos vacíos
        S = np.eye(len(items))
    orden = sorted(range(len(items)), key=lambda i: -len(items[i]["texto"] or items[i]["resumen"]))
    grupos, por_titulo = [], {}
    for k, i in enumerate(orden):
        tkey = norm_key(items[i]["titulo"])
        g = por_titulo.get(tkey) if len(tkey) > 25 else None
        if g is None and grupos:
            medias = [float(S[i, gr].mean()) for gr in grupos]
            j = int(np.argmax(medias))
            if medias[j] >= umbral:
                g = j
        if g is None:
            grupos.append([i])
            g = len(grupos) - 1
        else:
            grupos[g].append(i)
        if len(tkey) > 25:
            por_titulo.setdefault(tkey, g)
        if avisar and k % 50 == 0:
            avisar(k / len(orden))
    return grupos


# =====================================================================
# 4. GUÍA Y ESQUEMAS PARA EL MODELO
# =====================================================================
TONOS = ["Positivo", "Neutro", "Negativo"]


def construir_guia(marca, aliases, voceros, reglas_extra):
    al = "; ".join([marca] + list(aliases)) or marca
    vo = "; ".join(voceros) if voceros else "(no se indicaron)"
    extra = ("\n## Reglas adicionales de este cliente (mandan sobre las generales)\n" + reglas_extra.strip()) \
        if reglas_extra and reglas_extra.strip() else ""
    return f"""# Guía de clasificación — {marca}

Clasificas notas del monitoreo de medios de **{marca}**. Para cada nota decides Tono y Subtema.
El tono se decide SOLO sobre {marca} (su marca, alias y voceros), nunca sobre toda la noticia.

## Quién es el cliente
- Cuentan como el cliente: {al}.
- Voceros del cliente: {vo}.
- No cuentan homónimos ni palabras parecidas (otra entidad, otro país, un equipo o una ciudad con el mismo nombre). Si la mención no es del cliente: Neutro y dudoso=true.
- Regla Foto: si la única mención es un crédito de imagen ("Foto: {marca}"), va Neutro / Foto.

## Tono (sobre el cliente, NO sobre la noticia)
- Positivo: la nota destaca una acción, logro, anuncio, alianza, estudio, informe o balance propio, servicio, pronunciamiento, ayuda, defensa de derechos, reconocimiento o premio del cliente, o un vocero suyo habla como fuente experta.
- Neutro: mención referencial o tangencial: cifras suyas citadas por un tercero como dato; aparece en una lista de aliados, participantes o entidades; biografía de alguien que trabajó allí; alguien le pide intervenir; titular relacionado incrustado; la nota se centra en la respuesta de otra entidad al cliente; opinión de un vocero en un foro sin acción propia; la nota no lo menciona.
- Negativo: críticas, cuestionamientos, sanciones, quejas, demandas, escándalos o señalamientos de omisión contra el cliente o sus voceros.
- Si la nota mezcla una acción propia con una crítica explícita al cliente, va Neutro.

## Subtema
- Describe en pocas palabras el HECHO que involucra al cliente, no el titular general.
- Máximo {MAX_PALABRAS_SUBTEMA} palabras, frase completa (no entrecortada), sin paréntesis, sin repetir el nombre del cliente.
- Las notas del mismo hecho llevan EXACTAMENTE el mismo subtema, aunque el tono cambie (el subtema es el hecho; el tono va aparte).
- Si el hecho ya está en la lista de subtemas existentes, usa exactamente ese nombre.
- No juntes hechos distintos solo porque comparten palabras clave.
- Errores que no hay que repetir: dos subtemas para el mismo hecho porque cambió el tono; subtemas genéricos ("Mención de la marca"); copiar el titular completo; tomar como el cliente una palabra parecida.

## Cada nota
Recibes: titulo, medio, texto (las frases que nombran al cliente), resumen (cuerpo), y a veces
"otras_notas_iguales" (titulares de notas casi idénticas que recibirán tu misma clasificación) y
"sin_mencion" (el cliente no aparece literalmente: decide si de verdad es sobre él; si no, Neutro y dudoso=true).
Marca dudoso=true solo cuando la regla no decide con claridad. "motivo": una frase corta.{extra}
"""


ESQUEMA_LOTE = {
    "type": "object",
    "properties": {"notas": {"type": "array", "items": {
        "type": "object",
        "properties": {
            "id": {"type": "string"},
            "tono": {"type": "string", "enum": TONOS},
            "subtema": {"type": "string"},
            "dudoso": {"type": "boolean"},
            "motivo": {"type": "string"},
        },
        "required": ["id", "tono", "subtema", "dudoso", "motivo"], "additionalProperties": False}}},
    "required": ["notas"], "additionalProperties": False,
}
ESQUEMA_UNIFICAR = {
    "type": "object",
    "properties": {"cambios": {"type": "array", "items": {
        "type": "object", "properties": {"de": {"type": "string"}, "a": {"type": "string"}},
        "required": ["de", "a"], "additionalProperties": False}}},
    "required": ["cambios"], "additionalProperties": False,
}
ESQUEMA_ACORTAR = {
    "type": "object",
    "properties": {"subtemas": {"type": "array", "items": {
        "type": "object", "properties": {"original": {"type": "string"}, "corto": {"type": "string"}},
        "required": ["original", "corto"], "additionalProperties": False}}},
    "required": ["subtemas"], "additionalProperties": False,
}


def contar_palabras(s):
    return len([p for p in re.split(r"\s+", (s or "").strip()) if p])


def limpiar_subtema(s):
    s = re.sub(r"\s*\([^)]*\)", "", clean_text(str(s or "")))
    s = s.strip(" .;:-\"'«»")
    return s[:1].upper() + s[1:] if s else s


def _lista_subtemas(subtemas, maximo=200):
    if not subtemas:
        return "(todavía no hay subtemas)"
    out = []
    for s, i in list(subtemas.items())[:maximo]:
        t = i["tono"].most_common(1)[0][0] if i.get("tono") else ""
        out.append(f'- "{s}" ({i["n"]} notas; {t}) — ej.: {i["ejemplo"]}')
    return "\n".join(out)


# =====================================================================
# 5. PROCESO COMPLETO
# =====================================================================
def procesar(file_bytes, nombre_archivo, cfg, ui):
    """cfg: marca, aliases, voceros, reglas, umbral, boletin(+horas), max_filas, consolidado(bytes|None)."""
    tiempos, reloj = [], [time.time()]

    def etapa(nombre):
        ahora = time.time()
        tiempos.append((nombre, ahora - reloj[0]))
        reloj[0] = ahora

    marca, aliases, voceros = cfg["marca"], cfg["aliases"], cfg["voceros"]
    buscar = patron_menciones(marca, aliases, voceros)

    # --- 1. lectura ---
    ui.paso("leer", 2, f"Leyendo {nombre_archivo} y sus hipervínculos…")
    df = load_dossier_dataframe(file_bytes)
    if df.empty:
        raise ErrorProceso("El archivo no tiene filas en la primera hoja.")
    if len(df) > cfg["max_filas"]:
        raise ErrorProceso(f"El archivo tiene {len(df):,} filas y el máximo por corrida es {cfg['max_filas']:,}. "
                           "Divide el XLSX o sube el límite.".replace(",", "."))
    etapa("Lectura del Excel")

    # --- 2. limpieza ---
    ui.paso("limpiar", 10, f"Limpiando y normalizando {len(df)} filas…")
    region_map, internet_map = {}, {}
    for clave, destino in (("REGIONES_CSV_URL", region_map), ("INTERNET_CSV_URL", internet_map)):
        url = SECRETOS.get(clave)
        if url:
            try:
                destino.update(_fetch_map(url))
            except Exception as exc:
                ui.aviso(f"No se pudo leer {clave}: {exc}")
    df = normalize_dossier_dataframe(df, region_map, internet_map)
    medios_sin_region = sorted(set(df.loc[df["Región"] == "N/A", "Medio"].astype(str).str.strip())
                               - {"", "nan", "None"}) if region_map else []
    etapa("Limpieza y normalización")

    # --- 3. menciones y duplicadas ---
    ui.paso("dups", 16, "Expandiendo menciones y detectando duplicadas…")
    rows = detectar_duplicados(expand_menciones(df))
    del df
    gc.collect()
    cons = leer_consolidado(cfg.get("consolidado"))
    etapa("Menciones y duplicadas")

    # --- 4. contexto y texto ---
    ui.paso("texto", 20, "Armando «Contexto analizado» y «texto» con las menciones…")
    for row in rows:
        tit, res = str(row.get("Título") or ""), str(row.get("Resumen - Aclaracion") or "")
        row["_mencion"] = buscar(tit) or buscar(res)
        if row.get("is_duplicate"):
            row[CONTEXTO_COL] = "-"
        else:
            row[CONTEXTO_COL] = decode_html_entities(contexto_analizado(tit, res, buscar))
        tm = texto_menciones(decode_html_entities(res), tit, buscar)
        if not tm:
            base = "" if row[CONTEXTO_COL] == "-" else str(row[CONTEXTO_COL])
            if tit:
                base = base.replace(tit, "")
            tm = texto_con_minimo(" ".join(base.split()), res, tit)
        row["texto"] = inicio_texto(tm)
    etapa("Contexto analizado y texto")

    # --- 5. reglas locales ---
    ui.paso("reglas", 24, "Aplicando reglas: duplicadas, consolidado, Foto, contenido relacionado…")
    titulos_norm = [norm_key(r.get("Título")) for r in rows] + [norm_key(i["ejemplo"]) for i in cons["subtemas"].values()]
    pendientes, resumen = [], Counter()
    vistos_web = dict(cons["web"])
    for idx, row in enumerate(rows):
        row["_idx"] = idx
        idn = _id_txt(row.get("ID Noticia"))
        if row.get("is_duplicate"):
            row.update({"Tono_IA": "Duplicada", "Subtema_IA": "-", "_origen": "dup"})
            resumen["duplicadas"] += 1
            continue
        if idn in cons["por_id"] and cons["por_id"][idn]["subtema"]:
            d = cons["por_id"][idn]
            row.update({"Tono_IA": d["tono"], "Subtema_IA": d["subtema"], "_origen": "consolidado"})
            resumen["del_consolidado"] += 1
            continue
        clave = (clean_text(str(row.get("Medio") or "")).lower(), _normalizar_url(_url_web_ext(row)))
        if clave[1] and clave in vistos_web and vistos_web[clave] != idn:
            row.update({"Tono_IA": "Duplicada", "Subtema_IA": "-", "_origen": "dup_web",
                        "ID duplicada": vistos_web[clave], "is_duplicate": True, CONTEXTO_COL: "-"})
            resumen["duplicadas_consolidado"] += 1
            continue
        if clave[1]:
            vistos_web.setdefault(clave, idn)
        tit, res = str(row.get("Título") or ""), str(row.get("Resumen - Aclaracion") or "")
        if es_solo_foto(tit, res, buscar):
            row.update({"Tono_IA": "Neutro", "Subtema_IA": "Foto", "_origen": "regla"})
            resumen["foto"] += 1
            continue
        todas, enlaces = contenido_relacionado(row, buscar, [t for t in titulos_norm if t != norm_key(tit)])
        if todas:
            row.update({"Tono_IA": "No aplica", "Subtema_IA": "Cont relacionado", "_origen": "regla"})
            row["texto"] = inicio_texto(" ".join(enlaces))
            resumen["cont_relacionado"] += 1
            continue
        txt = row["texto"]
        for e in enlaces:
            txt = txt.replace(e, "")
        pendientes.append({"row": row, "id": idn, "titulo": tit, "medio": str(row.get("Medio") or ""),
                           "tipo_de_medio": str(row.get("Tipo de Medio") or ""), "texto": " ".join(txt.split()),
                           "resumen": " ".join(res.split()), "sin_mencion": not row["_mencion"]})
    etapa("Reglas locales")

    # --- 6. agrupación ---
    ui.paso("agrupar", 28, f"Agrupando {len(pendientes)} notas iguales o similares…")
    grupos = agrupar_notas(pendientes, cfg["umbral"], quitar=[marca, *aliases, *voceros],
                           avisar=lambda f: ui.progreso(28 + int(6 * f)))
    etapa(f"Agrupación ({len(grupos)} grupos)")

    # --- 7. clasificación ---
    guia = construir_guia(marca, aliases, voceros, cfg.get("reglas", ""))
    system = guia + "\n\n# Formato de respuesta\nResponde solo con el JSON pedido: una entrada por nota, con el mismo id."
    subt_exist = _lista_subtemas(cons["subtemas"], MAX_SUBTEMAS_PROMPT)
    reps = []
    for gi, g in enumerate(grupos):
        rep = max(g, key=lambda i: len(pendientes[i]["texto"]) + 0.3 * len(pendientes[i]["resumen"]))
        p = pendientes[rep]
        nota = {"id": f"G{gi + 1}", "titulo": p["titulo"], "medio": p["medio"], "tipo_de_medio": p["tipo_de_medio"],
                "texto": p["texto"][:1600], "resumen": p["resumen"][:LIMITE_RESUMEN]}
        otras = [pendientes[i]["titulo"] for i in g if i != rep][:6]
        if otras:
            nota["otras_notas_iguales"] = otras
        if all(pendientes[i]["sin_mencion"] for i in g):
            nota["sin_mencion"] = True
        reps.append(nota)
    lotes = [reps[i:i + TAM_LOTE] for i in range(0, len(reps), TAM_LOTE)]
    peticiones = [(system, "# Subtemas que ya existen hoy\n" + subt_exist + "\n\n# Notas a clasificar\n"
                   + json.dumps(lote, ensure_ascii=False, indent=1), ESQUEMA_LOTE) for lote in lotes]
    ui.paso("ia", 35, f"Clasificando {len(grupos)} grupos con {NOMBRE_MOTOR} ({len(lotes)} peticiones)…")
    salidas = motor_lote(peticiones, avance=lambda h, t: ui.progreso(35 + int(45 * h / max(1, t)),
                                                                         f"{NOMBRE_MOTOR}: {h}/{t} peticiones"))
    decision = {}
    for lote, sal in zip(lotes, salidas):
        por_id = {str(x.get("id")): x for x in ((sal or {}).get("notas") or [])}
        for nota in lote:
            x = por_id.get(nota["id"])
            if not x:
                decision[nota["id"]] = {"tono": "Neutro", "subtema": "", "dudoso": True,
                                        "motivo": "El modelo no devolvió esta nota."}
                continue
            tono = x.get("tono") if x.get("tono") in TONOS else "Neutro"
            decision[nota["id"]] = {"tono": tono, "subtema": limpiar_subtema(x.get("subtema")),
                                    "dudoso": bool(x.get("dudoso")) or tono != x.get("tono"),
                                    "motivo": clean_text(str(x.get("motivo") or ""))}
    etapa(f"Clasificación con {NOMBRE_MOTOR}")

    # --- 8. unificación de subtemas del mismo hecho ---
    ui.paso("unificar", 82, "Unificando subtemas que son el mismo hecho…")
    nuevos = OrderedDict()
    for gi, g in enumerate(grupos):
        d = decision[f"G{gi + 1}"]
        if d["subtema"] and d["subtema"] not in cons["subtemas"]:
            info = nuevos.setdefault(d["subtema"], {"n": 0, "tono": Counter(), "ejemplo": reps[gi]["titulo"][:140]})
            info["n"] += len(g)
            info["tono"][d["tono"]] += len(g)
    mapa = {}
    if len(nuevos) >= 2 or (nuevos and cons["subtemas"]):
        u = ("# Subtemas que ya existían hoy (no se cambian)\n" + _lista_subtemas(cons["subtemas"], MAX_SUBTEMAS_PROMPT)
             + "\n\n# Subtemas nuevos de esta corrida\n" + _lista_subtemas(nuevos, MAX_SUBTEMAS_UNIFICAR)
             + "\n\nIndica solo los subtemas nuevos que describen exactamente el mismo hecho que otro "
               "(existente o nuevo) y el nombre que deben llevar (uno de la lista). No juntes hechos distintos que "
               "solo comparten palabras. Si no hay nada que unificar, devuelve una lista vacía.")
        sal = motor_lote([(system, u, ESQUEMA_UNIFICAR)])[0] or {}
        validos = set(cons["subtemas"]) | set(nuevos)
        for c in sal.get("cambios") or []:
            de, a = limpiar_subtema(c.get("de")), limpiar_subtema(c.get("a"))
            if de in nuevos and a in validos and de != a and mapa.get(a) != de:
                mapa[de] = a
        for de in list(mapa):  # cadenas a→b→c
            seen = {de}
            while mapa[de] in mapa and mapa[de] not in seen:
                seen.add(mapa[de])
                mapa[de] = mapa[mapa[de]]
        for d in decision.values():
            d["subtema"] = mapa.get(d["subtema"], d["subtema"])

    largos = sorted({d["subtema"] for d in decision.values() if contar_palabras(d["subtema"]) > MAX_PALABRAS_SUBTEMA})
    if largos:
        ui.paso("unificar", 88, f"Acortando {len(largos)} subtemas de más de {MAX_PALABRAS_SUBTEMA} palabras…")
        u = (f"Reescribe cada subtema con máximo {MAX_PALABRAS_SUBTEMA} palabras, sin perder precisión ni dejarlo "
             "entrecortado (frase completa), sin paréntesis:\n" + "\n".join(f'- "{s}"' for s in largos))
        sal = motor_lote([(system, u, ESQUEMA_ACORTAR)])[0] or {}
        cortos = {limpiar_subtema(x.get("original")): limpiar_subtema(x.get("corto")) for x in sal.get("subtemas") or []}
        for d in decision.values():
            c = cortos.get(d["subtema"])
            if d["subtema"] in largos:
                if c and contar_palabras(c) <= MAX_PALABRAS_SUBTEMA:
                    d["subtema"] = c
                else:
                    d["dudoso"] = True
                    d["motivo"] = (d["motivo"] + " Subtema largo.").strip()
    etapa("Unificación y validación de subtemas")

    # --- 9. aplicar a cada nota (iguales/similares = mismo tono y subtema) ---
    revision = []
    for gi, g in enumerate(grupos):
        d = decision[f"G{gi + 1}"]
        if d["subtema"] == "Foto":
            d["tono"] = "Neutro"
        if not d["subtema"]:
            d["dudoso"] = True
        for i in g:
            p = pendientes[i]
            p["row"].update({"Tono_IA": d["tono"], "Subtema_IA": d["subtema"], "_origen": "ia"})
            if d["dudoso"]:
                revision.append({"ID Noticia": parse_numeric(p["id"]) or p["id"], "Título": p["titulo"][:200],
                                 "Tono_IA": d["tono"], "Subtema_IA": d["subtema"], "Grupo": f"G{gi + 1}",
                                 "Notas en el grupo": len(g), "Motivo": d["motivo"]})
    resumen["clasificadas_ia"] = len(pendientes)
    resumen["grupos"] = len(grupos)
    resumen["unificados"] = len(mapa)

    # --- 10. orden, boletín y Excel ---
    ui.paso("excel", 94, "Generando el Excel con hipervínculos…")
    rows.sort(key=lambda r: (norm_key(r.get("Título", "")), str(r.get("ID Noticia", ""))))
    ahora = datetime.datetime.now(_zona_bogota())
    fecha_inf = ahora.replace(tzinfo=None, hour=0, minute=0, second=0, microsecond=0)
    if cfg["boletin"]:
        hb = hora_boletin(ahora, cfg["corte_m"], cfg["corte_t"], cfg["etq_m"], cfg["etq_t"])
        for r in rows:
            r["FECHA INFORME"], r["HORA B"] = fecha_inf, hb
    cols = columnas_salida(cfg["boletin"])
    data = generar_excel(rows, cols, revision)
    etiqueta = re.sub(r"[-\s]+", "_", re.sub(r"[^\w\s-]", "", unidecode(marca)).strip()) or "Limpio"
    nombre = f"Dossier_{etiqueta}_{datetime.datetime.now(_zona_bogota()).strftime('%Y%m%d_%H%M')}.xlsx"
    os.makedirs("/content/resultados", exist_ok=True)
    ruta = os.path.join("/content/resultados", nombre)
    with open(ruta, "wb") as fh:
        fh.write(data)
    etapa("Generación del Excel")

    unicas = [r for r in rows if not r.get("is_duplicate")]
    tonos = Counter(r.get("Tono_IA") for r in unicas if r.get("Tono_IA") not in (None, "", "Duplicada"))
    subt = Counter(r.get("Subtema_IA") for r in unicas
                   if r.get("Subtema_IA") not in (None, "", "-") and r.get("Tono_IA") != "No aplica")
    return {"ruta": ruta, "nombre": nombre, "total": len(rows), "unicas": len(unicas),
            "duplicadas": len(rows) - len(unicas), "tonos": tonos, "subtemas": subt.most_common(12),
            "revision": revision, "resumen": resumen, "tiempos": tiempos, "unificados": mapa,
            "medios_sin_region": medios_sin_region}

# =====================================================================
# 6. INTERFAZ (estilo Claude Code · tema claro)
# =====================================================================
import ipywidgets as W
from IPython.display import display, HTML

CSS = """
<style>
.cc-wrap{font-family:ui-monospace,'JetBrains Mono','SF Mono',Menlo,Consolas,monospace;color:#141413;
  background:#faf9f5;border:1px solid #e8e6dc;border-radius:12px;padding:18px 20px;max-width:1040px}
.cc-head{font-family:ui-monospace,'JetBrains Mono',Menlo,monospace;border:1px solid #d97757;border-radius:10px;padding:12px 16px;background:#fff;margin-bottom:14px}
.cc-head .t{font-size:15px;font-weight:600}.cc-head .t b{color:#d97757}
.cc-head .s{color:#73726c;font-size:12px;margin-top:4px}
.cc-sec{font-size:11px;letter-spacing:.08em;text-transform:uppercase;color:#73726c;margin:12px 0 6px}
.cc-panel{background:#fff;border:1px solid #e8e6dc;border-radius:10px;padding:14px 16px;margin-top:12px;
  font-family:ui-monospace,'JetBrains Mono',Menlo,monospace;font-size:13px;color:#141413}
.cc-bar{height:8px;background:#f0eee6;border-radius:6px;overflow:hidden;margin:10px 0 4px}
.cc-bar>div{height:100%;background:linear-gradient(90deg,#d97757,#c15f3c);transition:width .3s}
.cc-row{display:flex;justify-content:space-between;color:#73726c;font-size:12px}
.cc-step{padding:2px 0;white-space:pre-wrap}.cc-ok{color:#2e7d4f}.cc-run{color:#d97757;font-weight:600}
.cc-pend{color:#b0aea5}.cc-err{color:#c0392b;font-weight:600}.cc-sub{color:#73726c;padding-left:22px}
.cc-kpis{display:flex;gap:10px;flex-wrap:wrap;margin:10px 0}
.cc-kpi{border:1px solid #e8e6dc;border-radius:8px;padding:8px 12px;background:#faf9f5;min-width:110px}
.cc-kpi .n{font-size:20px;font-weight:600}.cc-kpi .l{font-size:11px;color:#73726c}
.cc-tab{border-collapse:collapse;width:100%;font-size:12px;margin-top:6px}
.cc-tab td,.cc-tab th{border-bottom:1px solid #f0eee6;padding:4px 6px;text-align:left;vertical-align:top}
.cc-tab th{color:#73726c;font-weight:500}
.cc-chip{display:inline-block;border-radius:999px;padding:1px 8px;font-size:11px;margin-right:4px}
.cc-pos{background:#e6f2ea;color:#2e7d4f}.cc-neu{background:#f0eee6;color:#57534e}.cc-neg{background:#fbe9e7;color:#c0392b}
.cc-input input,.cc-input textarea{font-family:ui-monospace,Menlo,monospace!important;background:#fff!important;
  border:1px solid #e8e6dc!important;border-radius:6px!important;color:#141413!important}
.cc-btn button,.cc-btn{background:#d97757!important;color:#fff!important;border-radius:8px!important;
  font-family:ui-monospace,Menlo,monospace!important;font-weight:600!important;border:none!important}
.widget-label{color:#3d3d3a!important;font-family:ui-monospace,Menlo,monospace!important;font-size:12px!important}
</style>
"""

PASOS = [("leer", "Leer el Excel e hipervínculos"), ("limpiar", "Limpiar y normalizar"),
         ("dups", "Menciones y duplicadas"), ("texto", "Contexto analizado y texto"),
         ("reglas", "Reglas: consolidado, Foto, contenido relacionado"), ("agrupar", "Agrupar notas iguales o similares"),
         ("ia", "Tono y subtema"), ("unificar", "Unificar y validar subtemas"), ("excel", "Generar Excel")]


def _fmt(seg):
    seg = int(seg)
    return f"{seg // 60:02d}:{seg % 60:02d}"


class Panel:
    def __init__(self, widget):
        self.w, self.lock = widget, threading.Lock()
        self.reset()

    def reset(self):
        self.t0, self.pct, self.msg, self.activo, self.hechos = time.time(), 0, "Esperando…", None, []
        self.avisos, self.final, self.error, self.vivo = [], None, None, False

    def _html(self):
        filas = []
        orden = [k for k, _ in PASOS]
        ia = orden.index(self.activo) if self.activo in orden else -1
        for i, (k, nombre) in enumerate(PASOS):
            if self.error and k == self.activo:
                filas.append(f'<div class="cc-step cc-err">✗ {nombre}</div>')
            elif i < ia or (self.final and not self.error):
                filas.append(f'<div class="cc-step cc-ok">⏺ {nombre}</div>')
            elif i == ia:
                giro = "✻✳✶✢"[int(time.time() * 3) % 4]
                filas.append(f'<div class="cc-step cc-run">{giro} {nombre}…</div>'
                             f'<div class="cc-step cc-sub">⎿ {html.escape(self.msg)}</div>')
            else:
                filas.append(f'<div class="cc-step cc-pend">○ {nombre}</div>')
        av = "".join(f'<div class="cc-step cc-sub">⚠ {html.escape(a)}</div>' for a in self.avisos[-4:])
        err = f'<div class="cc-step cc-err" style="margin-top:8px">✗ {html.escape(self.error)}</div>' if self.error else ""
        return (f'<div class="cc-panel"><div class="cc-row"><span>{NOMBRE_MOTOR} · {MOTOR_DETALLE}</span>'
                f'<span>⏱ {_fmt(time.time() - self.t0)}</span></div>'
                f'<div class="cc-bar"><div style="width:{self.pct}%"></div></div>'
                f'<div class="cc-row"><span>{self.pct}%</span><span>{html.escape(self.msg[:90])}</span></div>'
                f'<div style="margin-top:10px">{"".join(filas)}</div>{av}{err}{self.final or ""}</div>')

    def pintar(self):
        with self.lock:
            self.w.value = self._html()

    def _latido(self):
        while self.vivo:
            self.pintar()
            time.sleep(0.5)

    def iniciar(self):
        self.reset()
        self.vivo = True
        threading.Thread(target=self._latido, daemon=True).start()

    def detener(self):
        self.vivo = False
        self.pintar()

    # API que usa procesar()
    def paso(self, clave, pct, msg):
        self.activo, self.pct, self.msg = clave, max(self.pct, int(pct)), msg

    def progreso(self, pct, msg=None):
        self.pct = max(self.pct, min(99, int(pct)))
        if msg:
            self.msg = msg

    def aviso(self, msg):
        self.avisos.append(str(msg))


def _chip(t):
    c = {"Positivo": "cc-pos", "Negativo": "cc-neg"}.get(t, "cc-neu")
    return f'<span class="cc-chip {c}">{html.escape(str(t))}</span>'


def html_resultado(r, seg):
    k = r["resumen"]
    kpis = [(r["total"], "filas"), (r["unicas"], "únicas"), (r["duplicadas"], "duplicadas"),
            (k.get("grupos", 0), "grupos IA"), (len(r["revision"]), "a revisar"), (_fmt(seg), "tiempo")]
    kp = "".join(f'<div class="cc-kpi"><div class="n">{n}</div><div class="l">{l}</div></div>' for n, l in kpis)
    tot = sum(r["tonos"].values()) or 1
    tonos = " ".join(f'{_chip(t)}{n} ({n * 100 / tot:.0f}%)' for t, n in r["tonos"].most_common())
    subt = "".join(f"<tr><td>{html.escape(s)}</td><td>{n}</td></tr>" for s, n in r["subtemas"])
    rev = "".join(f'<tr><td>{d["ID Noticia"]}</td><td>{html.escape(d["Título"][:90])}</td><td>{_chip(d["Tono_IA"])}</td>'
                  f'<td>{html.escape(d["Subtema_IA"])}</td><td>{html.escape(d["Motivo"][:120])}</td></tr>'
                  for d in r["revision"][:25])
    tiempos = " · ".join(f"{n}: {s:.1f}s" for n, s in r["tiempos"])
    extra = []
    for clave, etq in (("del_consolidado", "del consolidado"), ("duplicadas_consolidado", "duplicadas vs consolidado"),
                       ("foto", "Foto"), ("cont_relacionado", "contenido relacionado"), ("unificados", "subtemas unificados")):
        if k.get(clave):
            extra.append(f"{k[clave]} {etq}")
    msr = (f'<div class="cc-sub">Medios sin región: {html.escape(", ".join(r["medios_sin_region"][:15]))}</div>'
           if r["medios_sin_region"] else "")
    return (f'<div style="margin-top:12px;border-top:1px solid #f0eee6;padding-top:10px">'
            f'<div class="cc-ok">⏺ Listo: <b>{html.escape(r["nombre"])}</b> (se descarga solo; copia en /content/resultados)</div>'
            f'<div class="cc-kpis">{kp}</div><div class="cc-sec">Tonos (sin duplicadas)</div><div>{tonos or "—"}</div>'
            f'<div class="cc-sub" style="padding-left:0;margin-top:4px">{" · ".join(extra)}</div>{msr}'
            f'<div class="cc-sec">Subtemas con más notas</div><table class="cc-tab"><tr><th>Subtema</th><th>Notas</th></tr>{subt}</table>'
            + (f'<div class="cc-sec">Casos dudosos (hoja «Revisar IA»)</div><table class="cc-tab"><tr><th>ID</th><th>Título</th>'
               f'<th>Tono</th><th>Subtema</th><th>Motivo</th></tr>{rev}</table>' if rev else "")
            + f'<div class="cc-sec">Tiempos</div><div class="cc-sub" style="padding-left:0">{tiempos}</div>'
            f'<div class="cc-sub" style="padding-left:0">{html.escape(costo_texto())}</div></div>')


def _archivo(up):
    v = up.value
    if not v:
        return None, None
    if isinstance(v, dict):  # ipywidgets 7
        nombre, info = next(iter(v.items()))
        return nombre, bytes(info["content"])
    item = v[0]  # ipywidgets 8
    if isinstance(item, dict):
        return item.get("name"), bytes(item["content"])
    return item.name, bytes(item.content)


def _lista(txt):
    return [x.strip() for x in re.split(r"[,;\n]", txt or "") if x.strip()]


def lanzar_interfaz():
    L = W.Layout
    est = {"description_width": "150px"}
    marca = W.Text(description="Marca *", placeholder="Ej.: Universidad Simón Bolívar", style=est, layout=L(width="98%"))
    alias = W.Textarea(description="Alias", placeholder="Separados por coma o salto de línea: Unisimón, la Simón Bolívar",
                       style=est, layout=L(width="98%", height="60px"))
    voceros = W.Textarea(description="Voceros", placeholder="José Consuegra, María Pérez",
                         style=est, layout=L(width="98%", height="60px"))
    reglas = W.Textarea(description="Reglas extra", placeholder="(Opcional) criterios propios del cliente: subtemas fijos, "
                        "qué cuenta como positivo, ejemplos…", style=est, layout=L(width="98%", height="70px"))
    for w in (marca, alias, voceros, reglas):
        w.add_class("cc-input")
    dossier = W.FileUpload(accept=".xlsx", multiple=False, description="Dossier .xlsx")
    ruta = W.Text(description="o ruta", placeholder="/content/Dossier.xlsx  (o /content/drive/MyDrive/…)", style=est,
                  layout=L(width="98%"))
    consol = W.FileUpload(accept=".xlsx", multiple=False, description="Consolidado (opc.)")
    umbral = W.FloatSlider(value=0.40, min=0.20, max=0.95, step=0.01, description="Similitud grupos",
                           style=est, layout=L(width="60%"), readout_format=".2f")
    max_filas = W.BoundedIntText(value=1000, min=10, max=20000, description="Máx. filas", style=est, layout=L(width="260px"))
    boletin = W.Checkbox(value=False, description="Formato boletín (FECHA INFORME / HORA B)", indent=False)
    etq_m = W.Text(value="1:00 p.m.", description="Boletín mañana", style=est, layout=L(width="300px"))
    etq_t = W.Text(value="6:00 p.m.", description="Boletín tarde", style=est, layout=L(width="300px"))
    corte_m = W.BoundedIntText(value=13, min=0, max=23, description="Corte mañana (h)", style=est, layout=L(width="260px"))
    corte_t = W.BoundedIntText(value=18, min=0, max=23, description="Corte tarde (h)", style=est, layout=L(width="260px"))
    caja_bol = W.VBox([W.HBox([etq_m, corte_m]), W.HBox([etq_t, corte_t])], layout=L(display="none"))
    boletin.observe(lambda c: setattr(caja_bol.layout, "display", "flex" if c["new"] else "none"), "value")
    boton = W.Button(description="▶  Procesar dossier", layout=L(width="240px", height="40px"))
    boton.add_class("cc-btn")
    panel_w = W.HTML()
    salida = W.Output()
    panel = Panel(panel_w)

    cabecera = W.HTML(CSS + f"""
      <div class="cc-head"><div class="t"><b>✻</b> Dossier · Limpieza + Tono y Subtema <span style="color:#73726c">({NOMBRE_MOTOR})</span></div>
      <div class="s">Lee el XLSX con sus enlaces incrustados, limpia, detecta duplicadas, arma «texto» con las menciones de la
      marca/alias/voceros, agrupa noticias iguales o similares y les pone el mismo tono y subtema.</div>
      <div class="s">{html.escape(MOTOR_DETALLE)}</div></div>""")

    def al_click(_):
        boton.disabled = True
        salida.clear_output()
        panel.iniciar()
        t0 = time.time()
        try:
            if not marca.value.strip():
                raise ErrorProceso("Escribe la marca del cliente.")
            nombre, datos = _archivo(dossier)
            if datos is None and ruta.value.strip():
                if not os.path.exists(ruta.value.strip()):
                    raise ErrorProceso(f"No existe la ruta {ruta.value.strip()}")
                nombre = os.path.basename(ruta.value.strip())
                with open(ruta.value.strip(), "rb") as fh:
                    datos = fh.read()
            if datos is None:
                raise ErrorProceso("Sube el dossier .xlsx o escribe su ruta.")
            if boletin.value and corte_m.value >= corte_t.value:
                raise ErrorProceso("El corte de la mañana debe ser menor que el de la tarde.")
            _, cons = _archivo(consol)
            cfg = {"marca": marca.value.strip(), "aliases": _lista(alias.value), "voceros": _lista(voceros.value),
                   "reglas": reglas.value, "umbral": float(umbral.value), "max_filas": int(max_filas.value),
                   "boletin": bool(boletin.value), "etq_m": etq_m.value.strip(), "etq_t": etq_t.value.strip(),
                   "corte_m": int(corte_m.value), "corte_t": int(corte_t.value), "consolidado": cons}
            reiniciar_uso()
            r = procesar(datos, nombre, cfg, panel)
            panel.pct, panel.msg, panel.activo = 100, "Completado", "excel"
            panel.final = html_resultado(r, time.time() - t0)
            panel.detener()
            with salida:
                try:
                    from google.colab import files
                    files.download(r["ruta"])
                except Exception:
                    print("Archivo guardado en", r["ruta"])
        except Exception as exc:
            panel.error = f"{type(exc).__name__}: {exc}" if not isinstance(exc, ErrorProceso) else str(exc)
            panel.detener()
            if not isinstance(exc, ErrorProceso):
                with salida:
                    import traceback
                    traceback.print_exc()
        finally:
            panel.vivo = False
            boton.disabled = False

    boton.on_click(al_click)
    caja = W.VBox([
        cabecera,
        W.HTML('<div class="cc-sec">Cliente</div>'), marca, alias, voceros, reglas,
        W.HTML('<div class="cc-sec">Archivos</div>'), W.HBox([dossier, consol]), ruta,
        W.HTML('<div class="cc-sec">Opciones</div>'), umbral, max_filas, boletin, caja_bol,
        W.HTML('<div style="height:8px"></div>'), boton, panel_w, salida,
    ])
    caja.add_class("cc-wrap")
    panel.pintar()
    display(caja)


lanzar_interfaz()
