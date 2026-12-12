#@title 📰 Limpieza y Clasificador Inteligente de Noticias · Open Source NO API (Modelo abierto + GPU) { display-mode: "form" }
# ==============================================================================
# LIMPIEZA + CLASIFICACIÓN CON MODELO ABIERTO EN LA GPU DE COLAB (sin API)
# - El modelo se descarga y se carga en SEGUNDO PLANO mientras llenas el formulario
#   (el encabezado muestra GB descargados, velocidad y cuándo queda listo).
# - Lotes multi-noticia: varias notas por prompt y varios prompts en paralelo en la GPU.
# - Hojas Regiones e Internet de Google Sheets por defecto (si no responden, sigue sin ellas).
# - Subtemas en español de Colombia: tildes y nombres propios.
# Secretos de Colab (🔑, opcionales): HF_TOKEN (descarga más rápida), REGIONES_CSV_URL, INTERNET_CSV_URL
# Entorno de ejecución → Cambiar tipo de entorno → GPU T4
# ==============================================================================
MOTOR = "gpu"
PAQUETES_MOTOR = [
    ("transformers", "4.51.0", "transformers>=4.51.0"),
    ("accelerate", None, "accelerate>=0.34.0"),
    ("sentence_transformers", None, "sentence-transformers>=3.0.0"),
    ("psutil", None, "psutil"),
]

import os
import re
import sys
import time
import types
import logging
import warnings
import subprocess
import importlib
import contextlib
import shutil
from io import StringIO, BytesIO

# Silenciar barras de descarga y logs antes de importar cualquier librería
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["HF_HUB_VERBOSITY"] = "error"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"
os.environ["ACCELERATE_LOG_LEVEL"] = "error"
os.environ["BITSANDBYTES_NOWELCOME"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TQDM_DISABLE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["HF_HUB_DISABLE_EXPERIMENTAL_WARNING"] = "1"
os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ["GIT_TERMINAL_PROMPT"] = "0"
warnings.filterwarnings("ignore")

REPO_GIT_URL = "https://github.com/johnathanacortesd/API_Defensoria_del_Pueblo.git"
REPO_LOCAL_DIR = os.environ.get("REPO_MOTOR_DIR", "/tmp/_motor_limpieza_noticias_os")

# Hojas oficiales por defecto para Región y Medio (Internet)
SHEETS_FORMULAS_ID = "159qUMQb9o0UQixi6zNC3iTN3oVof3vycKpdFQBBdCxg"
DEFAULT_REGIONES_CSV_URL = f"https://docs.google.com/spreadsheets/d/{SHEETS_FORMULAS_ID}/gviz/tq?tqx=out:csv&sheet=Regiones"
DEFAULT_INTERNET_CSV_URL = f"https://docs.google.com/spreadsheets/d/{SHEETS_FORMULAS_ID}/gviz/tq?tqx=out:csv&sheet=Internet"

PAQUETES_BASE = [
    ("openpyxl", None, "openpyxl>=3.1.2"),
    ("xlsxwriter", None, "xlsxwriter>=3.1.9"),
    ("python_calamine", None, "python-calamine>=0.2.0"),
    ("unidecode", None, "unidecode>=1.3.7"),
    ("rapidfuzz", None, "rapidfuzz>=3.8.0"),
    ("sklearn", None, "scikit-learn>=1.3.0"),
    ("requests", None, "requests>=2.31.0"),
]


def _version_tupla(txt):
    return tuple(int(x) for x in re.findall(r"\d+", str(txt))[:3])


def _pip_instalar(specs):
    """Instala solo lo que falta. Usa uv (segundos) y, si no está, pip."""
    if not specs:
        return
    if shutil.which("uv"):
        cmd = ["uv", "pip", "install", "--system", "-q", "-U"] + list(specs)
    else:
        cmd = [sys.executable, "-m", "pip", "install", "-qqq", "-U"] + list(specs)
    r = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if r.returncode != 0 and cmd[0] == "uv":
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-qqq", "-U"] + list(specs),
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    importlib.invalidate_caches()


def _faltantes(paquetes):
    a_instalar = []
    for mod, min_ver, spec in paquetes:
        try:
            m = importlib.import_module(mod)
            if min_ver and _version_tupla(getattr(m, "__version__", "0")) < _version_tupla(min_ver):
                a_instalar.append(spec)
        except ImportError:
            a_instalar.append(spec)
    return a_instalar



def _instalar_y_preparar():
    _pip_instalar(_faltantes(PAQUETES_BASE + PAQUETES_MOTOR))

    if not os.path.exists(os.path.join(REPO_LOCAL_DIR, "pipeline.py")):
        shutil.rmtree(REPO_LOCAL_DIR, ignore_errors=True)
        subprocess.check_call(
            ["git", "clone", "--depth", "1", "-q", REPO_GIT_URL, REPO_LOCAL_DIR],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
    if REPO_LOCAL_DIR not in sys.path:
        sys.path.insert(0, REPO_LOCAL_DIR)

    try:
        import openai  # noqa: F401
    except ImportError:
        _stub = types.ModuleType("openai")
        _stub.OpenAI = object
        sys.modules["openai"] = _stub


_T_INICIO_CELDA = time.time()
_instalar_y_preparar()

import gc
import hmac
import hashlib
import html
import json
import base64
import datetime
import threading
import traceback
import unicodedata
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
try:  # pandas 3: el repositorio asume columnas de texto tipo object
    pd.set_option("future.infer_string", False)
except Exception:  # noqa: BLE001
    pass
from sklearn.feature_extraction.text import TfidfVectorizer
from IPython.display import display, HTML, JSON

for _ln in ("transformers", "huggingface_hub", "sentence_transformers", "accelerate", "bitsandbytes",
            "limpieza_grill", "ai_analyzer", "urllib3", "httpx", "anthropic"):
    logging.getLogger(_ln).setLevel(logging.ERROR)

import pipeline
from catalogo_tono_tema import CRITERIOS_TONO
from analyzer_tono_tema import aplicar_prominencia

# Sin cliente predeterminado (sin Secretaría ni Defensoría)
pipeline.PATRONES_MENCION_EXTRA = ()
pipeline._DEP_SIGUIENTE = re.compile(
    r"^(?:la entidad|el organismo|ella|seg[uú]n la entidad|para la entidad|"
    r"de acuerdo con (?:el organismo|la entidad)|finalmente, la entidad|"
    r"en dicho momento, la entidad|adem[aá]s, la entidad|el documento)\b",
    re.I,
)
pipeline.MAX_FILAS_POR_DOSSIER = 50000

try:
    from google.colab import output as colab_output
    from google.colab import files as colab_files
    from google.colab import userdata as colab_userdata
    EN_COLAB = True
except ImportError:
    EN_COLAB = False
    colab_userdata = None


def _leer_secret_colab(nombre: str) -> str:
    """Lee un secreto de Colab (panel 🔑). Nunca se imprime."""
    if EN_COLAB and colab_userdata is not None:
        try:
            val = colab_userdata.get(nombre)
            if val and str(val).strip():
                return str(val).strip()
        except Exception:
            pass
    return (os.environ.get(nombre) or "").strip()


SYSTEM_MSG = (
    "Eres un analista senior de monitoreo de medios y reputación corporativa en Colombia. "
    "Escribes SIEMPRE en español de Colombia con ortografía impecable, TODAS las tildes "
    "(ej. política, alcaldía, Bogotá, Medellín, inversión, pública, gestión, contratación) "
    "y mayúsculas correctas en nombres propios. Respondes ÚNICAMENTE con JSON válido."
)

_ESTADO = {
    "raw_bytes": None,
    "nombre_archivo": None,
    "columnas": [],
    "ultimo_ruta_salida": None,
    "ultimo_nombre_salida": None,
    "regiones_url_default": _leer_secret_colab("REGIONES_CSV_URL") or DEFAULT_REGIONES_CSV_URL,
    "internet_url_default": _leer_secret_colab("INTERNET_CSV_URL") or DEFAULT_INTERNET_CSV_URL,
    "cache_mapas": {},
    "avisos": [],
}

# ==============================================================================
# DICCIONARIO ORTOGRÁFICO ESPAÑOL DE COLOMBIA (TILDES Y NOMBRES PROPIOS)
# (sin «meta», «valle» ni «cesar»: también son palabras comunes y se ponían en mayúscula)
# ==============================================================================
_TILDES_PROPIOS_CO = {
    "bogota": "Bogotá", "medellin": "Medellín", "ibague": "Ibagué", "cucuta": "Cúcuta",
    "popayan": "Popayán", "monteria": "Montería", "quibdo": "Quibdó", "inirida": "Inírida",
    "mitu": "Mitú", "choco": "Chocó", "quindio": "Quindío", "cordoba": "Córdoba",
    "bolivar": "Bolívar", "atlantico": "Atlántico", "boyaca": "Boyacá", "narino": "Nariño",
    "caqueta": "Caquetá", "guainia": "Guainía", "vaupes": "Vaupés", "amazonia": "Amazonía",
    "orinoquia": "Orinoquía", "urra": "Urrá", "tumaco": "Tumaco", "apartado": "Apartadó",
    "facatativa": "Facatativá", "zipaquira": "Zipaquirá", "fusagasuga": "Fusagasugá",
    "girardot": "Girardot", "sogamoso": "Sogamoso", "duitama": "Duitama", "ocana": "Ocaña",
    "magangue": "Magangué", "cienaga": "Ciénaga", "sahagun": "Sahagún", "cerete": "Cereté",
    "jamundi": "Jamundí", "yumbo": "Yumbo", "tulua": "Tuluá", "cartago": "Cartago",
    "envigado": "Envigado", "itagui": "Itagüí", "sabaneta": "Sabaneta", "rionegro": "Rionegro",
    "engrativa": "Engativá", "engativa": "Engativá", "fontibon": "Fontibón", "usaquen": "Usaquén",
    "ciudad bolivar": "Ciudad Bolívar", "san cristobal": "San Cristóbal", "los martires": "Los Mártires",
    "colombia": "Colombia", "antioquia": "Antioquia", "cundinamarca": "Cundinamarca",
    "santander": "Santander", "cauca": "Cauca", "tolima": "Tolima",
    "huila": "Huila", "casanare": "Casanare", "arauca": "Arauca",
    "putumayo": "Putumayo", "guaviare": "Guaviare", "sucre": "Sucre",
    "magdalena": "Magdalena", "guajira": "Guajira", "risaralda": "Risaralda", "caldas": "Caldas",
    "cali": "Cali", "barranquilla": "Barranquilla", "cartagena": "Cartagena",
    "bucaramanga": "Bucaramanga", "pereira": "Pereira", "manizales": "Manizales",
    "villavicencio": "Villavicencio", "neiva": "Neiva",
    "sincelejo": "Sincelejo", "valledupar": "Valledupar", "rioacha": "Riohacha", "riohacha": "Riohacha",
    "transmilenio": "TransMilenio", "ecopetrol": "Ecopetrol", "bancolombia": "Bancolombia",
    "procuraduria": "Procuraduría", "contraloria": "Contraloría", "fiscalia": "Fiscalía",
    "defensoria": "Defensoría", "registraduria": "Registraduría", "personeria": "Personería",
    "cancilleria": "Cancillería", "policia": "Policía",
}

_TILDES_COMUNES_ES = {
    "politica": "política", "politicas": "políticas", "politico": "político", "politicos": "políticos",
    "economica": "económica", "economicas": "económicas", "economico": "económico", "economicos": "económicos",
    "publica": "pública", "publicas": "públicas", "publicos": "públicos",
    "alcaldia": "alcaldía", "alcaldias": "alcaldías", "gobernacion": "gobernación",
    "secretaria": "secretaría", "ejercito": "ejército",
    "educacion": "educación", "inversion": "inversión",
    "gestion": "gestión", "atencion": "atención", "investigacion": "investigación",
    "contratacion": "contratación", "corrupcion": "corrupción", "licitacion": "licitación",
    "construccion": "construcción", "produccion": "producción", "inflacion": "inflación",
    "exportacion": "exportación", "innovacion": "innovación", "operacion": "operación",
    "recuperacion": "recuperación", "prevencion": "prevención", "proteccion": "protección",
    "sancion": "sanción", "suspension": "suspensión", "expansion": "expansión",
    "reduccion": "reducción", "aprobacion": "aprobación", "ampliacion": "ampliación",
    "modernizacion": "modernización", "financiacion": "financiación", "regulacion": "regulación",
    "participacion": "participación", "presentacion": "presentación", "actualizacion": "actualización",
    "implementacion": "implementación", "capacitacion": "capacitación", "evaluacion": "evaluación",
    "articulacion": "articulación", "movilizacion": "movilización", "judicializacion": "judicialización",
    "tecnologia": "tecnología", "tecnologias": "tecnologías",
    "energia": "energía", "energias": "energías", "mineria": "minería", "economia": "economía",
    "region": "región", "nacion": "nación", "comision": "comisión", "decision": "decisión",
    "reunion": "reunión", "eleccion": "elección", "coalicion": "coalición", "oposicion": "oposición",
    "credito": "crédito", "creditos": "créditos", "transito": "tránsito", "trafico": "tráfico",
    "electrica": "eléctrica", "electrico": "eléctrico", "medica": "médica", "medico": "médico",
    "juridica": "jurídica", "juridico": "jurídico", "academica": "académica", "academico": "académico",
    "turistica": "turística", "turistico": "turístico", "historica": "histórica", "historico": "histórico",
    "climatica": "climática", "climatico": "climático", "estrategica": "estratégica", "estrategico": "estratégico",
    "energetica": "energética", "energetico": "energético", "tecnologica": "tecnológica", "tecnologico": "tecnológico",
    "hidrica": "hídrica", "hidrico": "hídrico", "logistica": "logística", "estadistica": "estadística",
    "lider": "líder", "lideres": "líderes", "victima": "víctima", "victimas": "víctimas",
    "indigena": "indígena", "indigenas": "indígenas", "jovenes": "jóvenes", "ninos": "niños",
    "pais": "país", "paises": "países", "cafe": "café", "petroleo": "petróleo", "avion": "avión",
    "camara": "cámara", "codigo": "código", "deficit": "déficit", "indice": "índice",
    "analisis": "análisis", "dialogo": "diálogo", "dialogos": "diálogos",
    "escandalo": "escándalo", "polemica": "polémica", "tramite": "trámite", "tramites": "trámites",
    "via": "vía", "vias": "vías", "dia": "día", "dias": "días", "rio": "río", "rios": "ríos",
    "aerea": "aérea", "aereo": "aéreo", "ferrea": "férrea", "ferreo": "férreo",
    "agricola": "agrícola", "avicola": "avícola", "ecologica": "ecológica", "ecologico": "ecológico",
    "diplomatica": "diplomática", "diplomatico": "diplomático", "electronica": "electrónica", "electronico": "electrónico",
}

# Palabras que pueden seguir a «Alcaldía» / «Gobernación» sin insertar «de»
_NO_INSERTAR_DE = r"(?:de|del|mayor|local|distrital|municipal|departamental)\b"


def extraer_vocabulario_acentuado_dossier(rows) -> dict:
    """Aprende palabras con tilde directamente de los titulares y resúmenes reales del archivo."""
    conteo_formas = {}
    for r in rows[:600]:
        texto = f"{r.get('Título') or ''} {str(r.get('Resumen - Aclaracion') or '')[:600]}"
        for w in re.findall(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñ]{4,}", texto):
            if not any(c in w for c in "áéíóúÁÉÍÓÚñÑüÜ"):
                continue
            clave = normalizar_basico(w)
            if len(clave) >= 4:
                conteo_formas.setdefault(clave, Counter())[w.lower()] += 1
    ambiguas = {
        "esta", "este", "estos", "estas", "sera", "seran", "hacia", "como", "solo",
        "mas", "aun", "quien", "donde", "cuando", "cual", "publico", "anuncio",
        "inicio", "registro", "cambio", "apoyo", "logro", "rechazo", "avance",
        "estudio", "informe", "proyecto", "programa", "gobierno", "aumento",
    }
    vocab = {}
    for clave, counter in conteo_formas.items():
        if clave in ambiguas or clave in _TILDES_PROPIOS_CO or clave in _TILDES_COMUNES_ES:
            continue
        forma_top, freq = counter.most_common(1)[0]
        if freq >= 2 and (clave.endswith("cion") or clave.endswith("sion") or clave.endswith("ia")):
            vocab[clave] = forma_top
    return vocab


def restaurar_tildes_y_mayusculas_co(frase: str, vocab_dossier: dict = None) -> str:
    """Restaura tildes y mayúsculas colombianas sin alterar el sentido de la frase."""
    if not frase:
        return frase
    vocab_extra = vocab_dossier or {}
    texto = frase.strip()

    for bg_sin, bg_con in (("ciudad bolivar", "Ciudad Bolívar"), ("san cristobal", "San Cristóbal"), ("los martires", "Los Mártires")):
        texto = re.sub(rf"\b{re.escape(bg_sin)}\b", bg_con, texto, flags=re.IGNORECASE)

    def _reemplazar_palabra(m):
        orig = m.group(0)
        low = orig.lower()
        clave = normalizar_basico(low)
        if clave in _TILDES_PROPIOS_CO:
            return _TILDES_PROPIOS_CO[clave]
        if any(c in orig for c in "áéíóúÁÉÍÓÚñÑüÜ"):
            return orig
        if orig.isupper() and len(orig) > 1:
            return orig  # siglas: SENA, DIAN, ICBF…
        for dic in (_TILDES_COMUNES_ES, vocab_extra):
            if clave in dic:
                reemp = dic[clave]
                return reemp[0].upper() + reemp[1:] if orig[0].isupper() else reemp
        if len(low) >= 6 and low.endswith("cion"):
            reemp = low[:-4] + "ción"
            return reemp.capitalize() if orig[0].isupper() else reemp
        return orig

    texto = re.sub(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñ]+", _reemplazar_palabra, texto)
    texto = re.sub(r"\b[Aa]lcald[ií]a\s+(?!(?i:" + _NO_INSERTAR_DE + r"))([A-ZÁÉÍÓÚÑ][a-záéíóúñ]+)", r"Alcaldía de \1", texto)
    texto = re.sub(r"\b[Gg]obernaci[oó]n\s+(?!(?i:" + _NO_INSERTAR_DE + r"))([A-ZÁÉÍÓÚÑ][a-záéíóúñ]+)", r"Gobernación de \1", texto)
    texto = re.sub(r"\b[Aa]lcald[ií]a de ([A-ZÁÉÍÓÚÑ])", r"Alcaldía de \1", texto)
    texto = re.sub(r"\b[Gg]obernaci[oó]n de ([A-ZÁÉÍÓÚÑ])", r"Gobernación de \1", texto)
    return texto[0].upper() + texto[1:] if texto else texto

# ==============================================================================
# UTILIDADES DE TEXTO, MAPAS DE GOOGLE SHEETS Y COLUMNAS
# ==============================================================================
def limpiar_texto_entrada(val) -> str:
    if val is None:
        return ""
    if isinstance(val, dict):
        val = val.get("value") or ""
    try:
        if pd.isna(val):
            return ""
    except Exception:
        pass
    t = html.unescape(str(val))
    t = re.sub(r"[\r\t]+", " ", t)
    t = re.sub(r"[ ]{2,}", " ", t)
    return t.strip()


def normalizar_basico(texto: str) -> str:
    texto = limpiar_texto_entrada(texto)
    texto = unicodedata.normalize("NFKD", texto)
    texto = "".join(c for c in texto if not unicodedata.combining(c))
    return texto.lower().strip()


def normalizar_clave_dedup(texto: str) -> str:
    t = normalizar_basico(texto)
    t = re.sub(r"[^a-z0-9\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def normalizar_titulo_dedup(titulo: str) -> str:
    t = limpiar_texto_entrada(titulo)
    t = re.sub(r"\s*\|\s*[^\|]{2,45}$", "", t)
    return normalizar_clave_dedup(t)


STOPWORDS_ES = {
    "a", "al", "algo", "ante", "asi", "aun", "bajo", "cada", "como", "con", "contra",
    "cual", "cuando", "de", "del", "desde", "donde", "durante", "e", "el", "ella",
    "ellas", "ellos", "en", "entre", "era", "es", "esa", "esas", "ese", "eso", "esos",
    "esta", "estaba", "estado", "estan", "estas", "este", "esto", "estos", "fue",
    "fueron", "ha", "habia", "hace", "hacia", "han", "hasta", "hay", "la", "las",
    "le", "les", "lo", "los", "mas", "me", "mi", "mientras", "muy", "ni", "no", "nos",
    "o", "otra", "otras", "otro", "otros", "para", "pero", "por", "porque", "que",
    "quien", "quienes", "se", "sea", "segun", "ser", "sera", "si", "sido", "sin",
    "sobre", "son", "su", "sus", "tambien", "te", "tiene", "tienen", "todo", "todos",
    "tras", "tu", "un", "una", "unas", "uno", "unos", "y", "ya",
}


def tokens_significativos(texto: str, excluir: set = None) -> set:
    t = normalizar_clave_dedup(texto)
    ex = excluir or set()
    return {w for w in t.split() if len(w) > 2 and w not in STOPWORDS_ES and w not in ex}


def detectar_columnas_noticia(columnas):
    cols_norm = [(c, normalizar_basico(str(c))) for c in columnas]
    prefijos_ignorar = ("mencion en", "menciones", "tipo de", "tipo ", "aparece", "claves", "temas generales", "link", "url")

    def es_metadato(norm: str) -> bool:
        return any(norm.startswith(p) for p in prefijos_ignorar)

    def buscar_col(candidatos, excluir_cols):
        for cand in candidatos:
            for orig, norm in cols_norm:
                if orig not in excluir_cols and norm == cand:
                    return orig
        for cand in candidatos:
            for orig, norm in cols_norm:
                if orig not in excluir_cols and not es_metadato(norm) and norm.startswith(cand):
                    return orig
        for cand in candidatos:
            for orig, norm in cols_norm:
                if orig not in excluir_cols and not es_metadato(norm) and cand in norm:
                    return orig
        return ""

    col_titulo = buscar_col(["titulo", "titular", "title", "headline", "encabezado", "asunto"], set())
    col_resumen = buscar_col(
        ["resumen - aclaracion", "cuerpoes", "cuerpo_es", "cuerpo", "resumen", "summary", "body", "contenido", "texto", "bajada", "descripcion"],
        {col_titulo},
    )
    if not col_titulo and columnas:
        col_titulo = columnas[0]
    if not col_resumen:
        for c in columnas:
            if c != col_titulo:
                col_resumen = c
                break
        if not col_resumen:
            col_resumen = col_titulo or ""
    return col_titulo, col_resumen


def es_dossier_estandar(columnas) -> bool:
    normas = {pipeline.norm_key(c) for c in columnas}
    return bool(normas & {"noticiaid", "idnoticia"}) and bool(normas & {"medio", "tipodemedio"})


def _normalizar_url_sheets(url: str, nombre_hoja_defecto: str) -> str:
    """Convierte cualquier link de Google Sheets (/edit...) en URL CSV directa de la pestaña pedida."""
    u = (url or "").strip()
    if not u:
        return ""
    if "/edit" in u and "docs.google.com/spreadsheets/d/" in u:
        m = re.search(r"spreadsheets/d/([a-zA-Z0-9_-]+)", u)
        if m:
            return f"https://docs.google.com/spreadsheets/d/{m.group(1)}/gviz/tq?tqx=out:csv&sheet={nombre_hoja_defecto}"
    return u


def cargar_mapa_sheets(url: str, nombre_hoja_defecto: str) -> tuple:
    """Devuelve (mapa_exacto_lower, mapa_sin_tildes). Si la hoja no responde, avisa y sigue sin mapa."""
    u = _normalizar_url_sheets(url, nombre_hoja_defecto)
    if not u:
        return {}, {}
    if u in _ESTADO["cache_mapas"]:
        return _ESTADO["cache_mapas"][u]
    try:
        df = pd.read_csv(u, header=None, dtype=str).dropna(how="all")
    except Exception as e:
        _ESTADO["avisos"].append(f"No se pudo leer la hoja {nombre_hoja_defecto} ({type(e).__name__}); se siguió sin ese mapeo.")
        return {}, {}
    if df.shape[1] < 2:
        return {}, {}
    exacto, sin_tilde = {}, {}
    for k_raw, v_raw in zip(df.iloc[:, 0], df.iloc[:, 1]):
        if pd.isna(k_raw) or pd.isna(v_raw):
            continue
        k = re.sub(r"\s+", " ", str(k_raw).strip().lower())
        v = str(v_raw).strip()
        if not k or k in ("nan", "medio") or not v or v.lower() == "nan":
            continue
        exacto[k] = v
        sin_tilde.setdefault(normalizar_basico(k), v)
    _ESTADO["cache_mapas"][u] = (exacto, sin_tilde)
    return exacto, sin_tilde


def aplicar_mapas_region_e_internet(df: pd.DataFrame, reg_maps: tuple, int_maps: tuple) -> pd.DataFrame:
    """Garantiza el mapeo de Región y Medio (Internet) incluso si hay variaciones de tildes o espacios."""
    reg_exacto, reg_norm = reg_maps
    int_exacto, int_norm = int_maps
    if "Medio" not in df.columns:
        return df
    medios_raw = df["Medio"].astype(str).apply(lambda s: re.sub(r"\s+", " ", s.strip()))

    if reg_exacto:
        def _resolver_reg(m_str):
            kl = m_str.lower()
            if kl in reg_exacto:
                return reg_exacto[kl]
            return reg_norm.get(normalizar_basico(kl), "N/A")

        reg_calculada = medios_raw.map(_resolver_reg)
        if "Región" in df.columns:
            reg_prev = df["Región"].astype(str).str.strip()
            df["Región"] = np.where(
                (reg_calculada == "N/A") & (~reg_prev.isin(["", "nan", "None", "N/A"])),
                reg_prev, reg_calculada,
            )
        else:
            df["Región"] = reg_calculada

    if int_exacto and "Tipo de Medio" in df.columns:
        es_int = df["Tipo de Medio"].astype(str).str.strip().str.lower().isin(["internet", "online"])

        def _resolver_int(m_str):
            kl = m_str.lower()
            if kl in int_exacto:
                return int_exacto[kl]
            return int_norm.get(normalizar_basico(kl), m_str)
        df.loc[es_int, "Medio"] = medios_raw.loc[es_int].map(_resolver_int)
    return df


def construir_patrones_entidad(terminos):
    patrones = []
    for t in terminos:
        t_norm = normalizar_basico(t)
        if not t_norm:
            continue
        patrones.append((t.strip(), re.compile(r"(?<![a-z0-9])" + re.escape(t_norm) + r"(?![a-z0-9])")))
    return patrones


def dividir_oraciones(texto: str):
    if not isinstance(texto, str) or not texto.strip():
        return []
    partes = re.split(r"(?<=[\.\!\?\;\n])\s+", texto.strip())
    return [p.strip() for p in partes if p.strip()]


def extraer_contexto_compacto_llm(titulo: str, resumen: str, contexto_repo: str, patrones):
    """Contexto conciso (~650 chars) centrado en el titular y la mención exacta."""
    tit_s = limpiar_texto_entrada(titulo)
    res_s = limpiar_texto_entrada(resumen)
    ctx_s = limpiar_texto_entrada(contexto_repo)
    if ctx_s == "-":
        ctx_s = ""

    if ctx_s and len(ctx_s) >= 45:
        cuerpo_util = ctx_s[:620]
    else:
        oraciones = dividir_oraciones(res_s)
        idx_match = set()
        for idx, orac in enumerate(oraciones):
            o_norm = normalizar_basico(orac)
            if any(p.search(o_norm) for _, p in patrones):
                idx_match.add(idx)
                if idx + 1 < len(oraciones):
                    idx_match.add(idx + 1)
                if len(idx_match) >= 3:
                    break
        if idx_match:
            cuerpo_util = " ".join(oraciones[i] for i in sorted(idx_match))[:620]
        else:
            cuerpo_util = (" ".join(oraciones[:4]) if oraciones else res_s)[:550]

    partes = []
    if tit_s:
        partes.append(f"Titular: {tit_s}")
    if cuerpo_util:
        partes.append(f"Extracto: {cuerpo_util}")
    texto_final = "\n".join(partes) or "Sin contenido."
    if len(texto_final) > 760:
        texto_final = texto_final[:760].rsplit(" ", 1)[0] + "..."
    return tit_s, texto_final


def actualizar_progreso_ui(porcentaje: int, mensaje: str, fase: int = 1, sub_pct: int = None, sub_msg: str = ""):
    """Empuja el avance a la interfaz (solo desde el hilo principal, que es el del callback)."""
    if EN_COLAB and threading.current_thread() is threading.main_thread():
        try:
            payload = json.dumps({
                "pct": int(max(0, min(100, porcentaje))),
                "msg": str(mensaje or ""),
                "fase": int(fase),
                "sub_pct": None if sub_pct is None else int(max(0, min(100, sub_pct))),
                "sub_msg": str(sub_msg or ""),
            })
            colab_output.eval_js(f"window.actualizarProgreso && window.actualizarProgreso({payload});")
        except Exception:
            pass

# ==============================================================================
# MOTOR: MODELO ABIERTO EN GPU (descarga y carga en segundo plano)
# ==============================================================================
_HF_TOKEN = _leer_secret_colab("HF_TOKEN")
if _HF_TOKEN:
    os.environ["HF_TOKEN"] = _HF_TOKEN  # descargas más rápidas y sin límite anónimo; nunca se imprime

import torch
import transformers
from huggingface_hub import HfApi, snapshot_download
from huggingface_hub import utils as hf_utils
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import logging as transformers_logging


def _bloquear_barras_progreso():
    try:
        hf_utils.disable_progress_bars()
    except Exception:
        pass
    try:
        transformers_logging.set_verbosity_error()
        transformers_logging.disable_progress_bar()
    except Exception:
        pass
    for mod_name in ("tqdm", "tqdm.std", "tqdm.auto", "tqdm.notebook", "huggingface_hub.utils._tqdm"):
        try:
            m = importlib.import_module(mod_name)
            if hasattr(m, "tqdm"):
                orig_init = m.tqdm.__init__
                if not getattr(orig_init, "_silenciado", False):
                    def _hacer_init(fn):
                        def _nuevo_init(self, *args, **kwargs):
                            kwargs["disable"] = True
                            return fn(self, *args, **kwargs)
                        _nuevo_init._silenciado = True
                        return _nuevo_init
                    m.tqdm.__init__ = _hacer_init(orig_init)
        except Exception:
            pass


_bloquear_barras_progreso()

NOMBRE_MOTOR = "Modelo abierto en GPU"
PREFIJO_CB = "os"
NOMBRE_SALIDA_TAG = "OpenSource"
MODELO_EMB_ID = "intfloat/multilingual-e5-small"
UMBRAL_TEMAS_SIMILARES = 0.85   # E5: el mismo hecho ~0,88-0,95; hechos distintos ~0,75-0,83
LOTE_OPCIONES = [(4, "4 (Conservador)"), (8, "8 (Óptimo T4)"), (12, "12 (Turbo)"), (16, "16 (L4 / A100)")]
LOTE_DEFECTO = 8
# Páginas más cortas que en Haiku: cada prompt ocupa memoria de la GPU (caché KV) mientras genera
NOTAS_OPCIONES = [(5, "5 notas"), (8, "8 notas"), (10, "10 notas (Óptimo T4)"), (15, "15 notas (L4 / A100)")]
NOTAS_DEFECTO = 10
PROMPT_DETALLADO = True          # rúbricas de API_2_Grill: rol → tono, subtema preciso y compartido por hecho
REVISOR_CONSISTENCIA = True      # revisor con título y contexto de las notas candidatas
REVISOR_SOLO_MISMO_HECHO = True  # el modelo abierto solo corrige grupos que él mismo confirma como el mismo hecho
GRUPOS_POR_REVISION = 3          # grupos candidatos por prompt del revisor (prompts cortos para la T4)

CATALOGO_MODELOS = {
    "Qwen/Qwen3-4B-Instruct-2507": {
        "usar_4bit": False,
        "etiqueta": "Qwen3-4B-Instruct-2507 · FP16 (Recomendado T4: el más preciso y ágil · 8 GB)",
    },
    "Qwen/Qwen3-4B": {
        "usar_4bit": False,
        "etiqueta": "Qwen3-4B · FP16 (versión original · 8 GB)",
    },
    "Qwen/Qwen2.5-3B-Instruct": {
        "usar_4bit": False,
        "etiqueta": "Qwen2.5-3B-Instruct · FP16 (Ultra veloz para +1.500 notas · 6 GB)",
    },
    "Qwen/Qwen2.5-7B-Instruct": {
        "usar_4bit": True,
        "etiqueta": "Qwen2.5-7B-Instruct · 4-bit NF4 (descarga 15 GB la primera vez)",
    },
    "Qwen/Qwen3-8B": {
        "usar_4bit": True,
        "etiqueta": "Qwen3-8B · 4-bit NF4 (máxima capacidad · descarga 16 GB la primera vez)",
    },
}
MODELO_DEFECTO = "Qwen/Qwen3-4B-Instruct-2507"

GPU_DISPONIBLE = torch.cuda.is_available()
GPU_NOMBRE = torch.cuda.get_device_name(0) if GPU_DISPONIBLE else "No detectada (activa GPU T4)"
if GPU_DISPONIBLE:
    _gb = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
    GPU_NOMBRE = f"{GPU_NOMBRE} · {_gb:.0f} GB"
_DTYPE = torch.float16  # la T4 no tiene bf16 rápido
_KW_DTYPE = "dtype" if _version_tupla(transformers.__version__) >= (4, 56) else "torch_dtype"

BADGE_MOTOR_OK = GPU_DISPONIBLE
BADGE_MOTOR_TXT = f"🟢 GPU: {GPU_NOMBRE}" if GPU_DISPONIBLE else "⚠️ Sin GPU activa (activa T4)"
HERO_EYEBROW = "⚡ IA Open Source · Sin API · Español de Colombia · Apache 2.0"
HERO_DESC = ("El modelo se descarga y se carga en la GPU <strong>mientras llenas el formulario</strong> · "
             "Hojas <strong>Regiones</strong> e <strong>Internet</strong> de Google Sheets · "
             "Lotes multi-noticia en paralelo · Tildes y nombres propios de Colombia.")
ETIQUETA_SELECTOR_MODELO = "Modelo Open Source en GPU"

_LLM = {"model": None, "tok": None, "id": None, "emb": None}
_CARGA = {"deseado": None, "cargado": None, "ocupado": False, "msg": "En espera", "pct": None, "error": None, "t0": None}
_CARGA_LOCK = threading.Lock()


def _asegurar_bitsandbytes():
    try:
        import bitsandbytes  # noqa: F401
    except ImportError:
        _CARGA.update(msg="Instalando bitsandbytes (solo para modelos 4-bit)…", pct=None)
        _pip_instalar(["bitsandbytes>=0.43.0"])


def _tamano_repo(mid):
    try:
        info = HfApi().model_info(mid, files_metadata=True)
        return sum((s.size or 0) for s in info.siblings
                   if s.rfilename.endswith((".safetensors", ".json", ".txt", ".model", ".jinja")))
    except Exception:
        return 0


def _descargar_con_avance(mid):
    corto = mid.split("/")[-1]
    _CARGA.update(msg=f"Consultando {corto} en Hugging Face…", pct=0)
    total = _tamano_repo(mid)
    try:
        import psutil
        leer_bytes = lambda: psutil.net_io_counters().bytes_recv  # noqa: E731
    except Exception:
        leer_bytes = lambda: 0  # noqa: E731
    base = leer_bytes()
    res = {}

    def _dl():
        try:
            res["ruta"] = snapshot_download(
                mid, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"], max_workers=16)
        except Exception as e:  # noqa: BLE001
            res["err"] = e

    th = threading.Thread(target=_dl, daemon=True)
    th.start()
    t0 = time.time()
    while th.is_alive():
        rec = max(0, leer_bytes() - base)
        seg = max(0.5, time.time() - t0)
        if total and rec > 2e7:
            _CARGA.update(pct=int(min(99, 100 * rec / total)),
                          msg=f"Descargando {corto}: {rec / 1e9:.1f} de {total / 1e9:.1f} GB · {rec / 1e6 / seg:.0f} MB/s")
        elif rec <= 2e7:
            _CARGA.update(msg=f"Preparando {corto} (revisando caché)…")
        th.join(0.5)
    if "err" in res:
        raise res["err"]
    return res["ruta"]


def _liberar_modelo():
    if _LLM["model"] is not None:
        _LLM["model"] = None
        _LLM["tok"] = None
        _LLM["id"] = None
        gc.collect()
        torch.cuda.empty_cache()


def _cargar_en_gpu(mid):
    if not torch.cuda.is_available():
        raise RuntimeError("No se detectó GPU. En Colab: Entorno de ejecución → Cambiar tipo de entorno → GPU T4.")
    corto = mid.split("/")[-1]
    info = CATALOGO_MODELOS.get(mid, {"usar_4bit": True})
    usar_4bit = bool(info.get("usar_4bit"))
    if usar_4bit:
        _asegurar_bitsandbytes()
    ruta = _descargar_con_avance(mid)
    _liberar_modelo()

    _CARGA.update(msg=f"Cargando {corto} en la GPU ({'4-bit NF4' if usar_4bit else 'FP16'})…", pct=None)
    tok = AutoTokenizer.from_pretrained(ruta)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kw = {"device_map": {"": 0}, _KW_DTYPE: _DTYPE, "attn_implementation": "sdpa", "low_cpu_mem_usage": True}
    if usar_4bit:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    try:
        model = AutoModelForCausalLM.from_pretrained(ruta, **kw)
    except Exception:
        kw.pop("attn_implementation", None)
        model = AutoModelForCausalLM.from_pretrained(ruta, **kw)
    model.eval()
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None
    _LLM.update(model=model, tok=tok, id=mid)

    if _LLM["emb"] is None:
        _CARGA.update(msg=f"Cargando embeddings ({MODELO_EMB_ID.split('/')[-1]})…")
        from sentence_transformers import SentenceTransformer
        _LLM["emb"] = SentenceTransformer(MODELO_EMB_ID, device="cuda")

    _CARGA.update(msg=f"Calentando {corto}…")
    generar_lote_llm(['Responde solo {"ok": 1}'], max_new_tokens=4)
    libre = torch.cuda.mem_get_info()[0] / 1024 ** 3
    _CARGA.update(msg=f"{corto} listo en la GPU · {libre:.1f} GB libres · cargó en {time.time() - _CARGA['t0']:.0f} s", pct=100)


def _trabajador_carga():
    while True:
        with _CARGA_LOCK:
            mid = _CARGA["deseado"]
            if mid is None or (mid == _CARGA["cargado"] and _LLM["id"] == mid):
                _CARGA["ocupado"] = False
                return
        try:
            _CARGA.update(error=None, t0=time.time())
            _cargar_en_gpu(mid)
            _CARGA["cargado"] = mid
        except Exception as e:  # noqa: BLE001
            with _CARGA_LOCK:
                _CARGA.update(error=f"{type(e).__name__}: {e}", msg="Error al cargar el modelo", pct=None,
                              deseado=None, ocupado=False)
            return


def motor_precargar(modelo_id):
    """Pide un modelo; el hilo de fondo lo descarga y lo carga sin bloquear la interfaz."""
    if modelo_id not in CATALOGO_MODELOS:
        modelo_id = MODELO_DEFECTO
    if not GPU_DISPONIBLE:
        _CARGA.update(error="No hay GPU: Entorno de ejecución → Cambiar tipo de entorno → GPU T4.")
        return
    with _CARGA_LOCK:
        _CARGA["deseado"] = modelo_id
        if _CARGA["ocupado"]:
            return
        _CARGA.update(ocupado=True, error=None)
    threading.Thread(target=_trabajador_carga, daemon=True).start()


def motor_estado():
    listo = (_LLM["model"] is not None and _CARGA["deseado"] in (None, _LLM["id"]) and not _CARGA["ocupado"])
    return {"listo": bool(listo), "msg": _CARGA["msg"], "pct": _CARGA["pct"], "error": _CARGA["error"],
            "modelo": _LLM["id"] or _CARGA["deseado"] or ""}


def motor_preparar(modelo_id):
    """Bloquea (hilo principal) hasta que el modelo pedido esté en la GPU, mostrando el avance real."""
    if not torch.cuda.is_available():
        raise RuntimeError("No se detectó GPU activa. En Google Colab: Entorno de ejecución → "
                           "Cambiar tipo de entorno de ejecución → GPU T4.")
    if modelo_id not in CATALOGO_MODELOS:
        modelo_id = MODELO_DEFECTO
    if _LLM["id"] == modelo_id and not _CARGA["ocupado"]:
        return modelo_id
    motor_precargar(modelo_id)
    while True:
        if _CARGA["error"]:
            raise RuntimeError("El modelo no cargó: " + _CARGA["error"])
        if _LLM["id"] == modelo_id and not _CARGA["ocupado"]:
            return modelo_id
        pct = _CARGA["pct"]
        actualizar_progreso_ui(4 + int(0.2 * (pct or 0)), "Preparando el modelo en la GPU…", fase=1,
                               sub_pct=pct if pct is not None else 50, sub_msg=_CARGA["msg"])
        time.sleep(0.6)


def generar_lote_llm(prompts_usuario: list, max_new_tokens: int = 240, esquema=None) -> list:
    """Generación voraz en lote. Si la GPU se queda sin memoria, parte el lote a la mitad y reintenta."""
    tokenizer, model = _LLM["tok"], _LLM["model"]
    textos_chat = []
    for p in prompts_usuario:
        msgs = [{"role": "system", "content": SYSTEM_MSG}, {"role": "user", "content": p}]
        try:
            textos_chat.append(tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False))
        except TypeError:
            textos_chat.append(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
    try:
        # Sin truncar: cortar a la derecha borraba el final del prompt (la orden de responder)
        inputs = tokenizer(textos_chat, return_tensors="pt", padding=True).to(model.device)
        input_len = inputs.input_ids.shape[1]
        with torch.inference_mode():
            outputs = model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False,
                use_cache=True, pad_token_id=tokenizer.pad_token_id,
            )
        respuestas = tokenizer.batch_decode(outputs[:, input_len:], skip_special_tokens=True)
        del inputs, outputs
        return [re.sub(r"<think>.*?</think>", "", r, flags=re.DOTALL).strip() for r in respuestas]
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        gc.collect()
        if len(prompts_usuario) <= 1:
            raise
        mitad = len(prompts_usuario) // 2
        return (generar_lote_llm(prompts_usuario[:mitad], max_new_tokens, esquema)
                + generar_lote_llm(prompts_usuario[mitad:], max_new_tokens, esquema))


def similitud(textos_a, textos_b, consulta=False):
    """Matriz de similitud coseno con E5 (en la GPU)."""
    emb = _LLM["emb"]
    pa = "query: " if consulta else "passage: "
    va = emb.encode([pa + t for t in textos_a], normalize_embeddings=True, show_progress_bar=False, batch_size=64)
    vb = emb.encode(["passage: " + t for t in textos_b], normalize_embeddings=True, show_progress_bar=False, batch_size=64)
    return va @ vb.T


USO = {}


def motor_reiniciar_uso():
    USO.clear()
    if GPU_DISPONIBLE:
        torch.cuda.empty_cache()


def motor_resumen_costo():
    return "sin costo de API"

# ==============================================================================
# PROMPTS MULTI-NOTICIA + ESPAÑOL DE COLOMBIA
# ==============================================================================
def construir_prompt_paquete(paquete_items: list, cliente: str, criterio_key: str, temas_fijos: list, permitir_sueltos: bool) -> str:
    """Empaqueta varias noticias en un solo prompt JSON: reduce el costo de repetir instrucciones."""
    es_sector = "sector" in (criterio_key or "").lower() or "gremio" in (criterio_key or "").lower()
    if es_sector:
        regla_tono = (
            f"TONO (Favorabilidad para el sector/gremio '{cliente}'): "
            "'Positivo' (crecimiento, eventos, innovación, apoyo, cifras favorables al sector), "
            "'Negativo' (crítica, sanción o crisis atribuida al gremio/sector), "
            "'Neutro' (notas ajenas, precios informativos o crítica con respuesta equilibrada)."
        )
    else:
        regla_tono = (
            f"TONO (Aspectual estricto hacia '{cliente}', sus alias y voceros): "
            "'Positivo' (logro, gestión, alianza, estudio propio o acción favorable de la marca/vocero), "
            f"'Negativo' (crítica, sanción, demanda o cuestionamiento DIRIGIDO contra '{cliente}' o su vocero), "
            f"'Neutro' (mención informativa/de paso, o hecho grave donde '{cliente}' NO es responsable, "
            f"o crítica con respuesta de '{cliente}')."
        )

    if temas_fijos:
        lista_txt = "; ".join(f'"{t}"' for t in temas_fijos)
        regla_tema = (
            f"SUBTEMA/TEMA: Elige el tema EXACTO de esta lista: [{lista_txt}]. "
            + ("Solo si ninguno corresponde, redacta uno nuevo de 3 a 7 palabras en español de Colombia con todas las tildes."
               if permitir_sueltos else "Usa obligatoriamente uno de la lista exacta.")
        )
    else:
        regla_tema = (
            "SUBTEMA/TEMA: Frase nominal completa en español de Colombia de 3 a 7 palabras que resuma el HECHO concreto.\n"
            "- OBLIGATORIO usar todas las tildes, artículos/preposiciones naturales y mayúsculas en nombres propios/ciudades "
            "(BIEN: 'Alianza política para la Alcaldía de Bogotá', 'Inversión pública en vías de Antioquia'; "
            "MAL: 'Alianza politica para alcaldia bogota').\n"
            "- Sin verbo conjugado al inicio, sin copiar el titular completo y sin listas de palabras sueltas.\n"
            "- Noticias sobre el MISMO hecho deben llevar EXACTAMENTE el mismo subtema."
        )

    bloques = "\n\n".join(f"[ID {it['id']}]\n{it['ctx']}" for it in paquete_items)
    return (
        f"Clasifica cada noticia respecto al cliente '{cliente}'.\n"
        f"{regla_tono}\n{regla_tema}\n\n"
        f"NOTICIAS:\n{bloques}\n\n"
        "Responde ÚNICAMENTE con este JSON exacto, con un objeto por cada ID:\n"
        '{"resultados": [{"id": 1, "tono": "Positivo|Neutro|Negativo", "tema": "..."}]}'
    )


def extraer_json_seguro(texto: str):
    t = re.sub(r"```(?:json)?", "", str(texto or "")).replace("```", "").strip()
    m_obj = re.search(r"\{.*\}", t, re.DOTALL)
    if m_obj:
        try:
            return json.loads(m_obj.group(0))
        except json.JSONDecodeError:
            pass
    m_arr = re.search(r"\[.*\]", t, re.DOTALL)
    if m_arr:
        try:
            return {"resultados": json.loads(m_arr.group(0))}
        except json.JSONDecodeError:
            pass
    return {}


def limpiar_tema(tema: str, vocab_dossier: dict = None) -> str:
    if not tema:
        return "Mención informativa en medios"
    t = str(tema).strip()
    t = re.sub(r"^[\"\'\`\-\*\•\d\.\)\s]+", "", t)
    t = re.sub(r"[\"\'\`\.\;\:\!\?\,]+$", "", t)
    t = re.sub(r"\s+", " ", t).strip()
    if not t.split():
        return "Mención informativa en medios"
    if len(t.split()) < 3:
        t = f"Información sobre {t}"
        if len(t.split()) < 3:
            t = f"Noticia sobre {t}"
    return restaurar_tildes_y_mayusculas_co(t, vocab_dossier)


def normalizar_tono_salida(tono_raw: str) -> str:
    tr = str(tono_raw or "Neutro").strip().capitalize()
    if tr in ("Positivo", "Neutro", "Negativo"):
        return tr
    tl = tr.lower()
    return "Positivo" if "positiv" in tl else ("Negativo" if "negativ" in tl else "Neutro")


def resolver_tema_salida(tema_raw: str, contexto: str, temas_fijos: list, permitir_sueltos: bool, vocab_dossier: dict = None) -> str:
    tr = str(tema_raw or "").strip()
    if temas_fijos:
        norm_map = {normalizar_basico(t): t for t in temas_fijos}
        tn = normalizar_basico(tr)
        if tn in norm_map:
            return norm_map[tn]
        if not permitir_sueltos:
            sims = similitud([tr or contexto], temas_fijos, consulta=True)
            return temas_fijos[int(np.argmax(sims[0]))]
    return limpiar_tema(tr, vocab_dossier)

# ==============================================================================
# CONSOLIDACIÓN DE SUBTEMAS EQUIVALENTES + PULIDO ORTOGRÁFICO ES-CO
# ==============================================================================
def consolidar_temas(temas_por_grupo: list, pesos_por_grupo: list, max_temas: int = 25,
                     permitir_sueltos: bool = True, batch_size: int = 6, vocab_dossier: dict = None) -> list:
    conteo = Counter()
    for t, w in zip(temas_por_grupo, pesos_por_grupo):
        conteo[t] += w
    ordenados = [t for t, _ in conteo.most_common()]
    if len(ordenados) < 2:
        return temas_por_grupo

    # 1) Casi idénticos por palabras (sin IA)
    toks_map = {t: tokens_significativos(t) for t in ordenados}
    mapa_unif = {t: t for t in ordenados}
    for i, t_may in enumerate(ordenados):
        if mapa_unif[t_may] != t_may or len(toks_map[t_may]) < 2:
            continue
        for t_men in ordenados[i + 1:]:
            if mapa_unif[t_men] != t_men or len(toks_map[t_men]) < 2:
                continue
            if (len(toks_map[t_may] & toks_map[t_men]) / max(1, len(toks_map[t_may] | toks_map[t_men]))) >= 0.75:
                mapa_unif[t_men] = t_may

    temas_p1 = [mapa_unif[t] for t in temas_por_grupo]
    conteo_p1 = Counter()
    for t, w in zip(temas_p1, pesos_por_grupo):
        conteo_p1[t] += w
    unicos = [t for t, _ in conteo_p1.most_common()]

    # 2) Candidatos similares → el modelo decide si son el mismo hecho
    if len(unicos) >= 2:
        sim_mat = similitud(unicos, unicos)
        n_u = len(unicos)
        visitado = [False] * n_u
        clusters_candidatos = []
        for i in range(n_u):
            if visitado[i]:
                continue
            comp, cola = [i], [i]
            visitado[i] = True
            while cola:
                curr = cola.pop()
                for j in range(n_u):
                    if not visitado[j] and sim_mat[curr, j] >= UMBRAL_TEMAS_SIMILARES and len(comp) < 10:
                        visitado[j] = True
                        comp.append(j)
                        cola.append(j)
            if len(comp) >= 2:
                clusters_candidatos.append([unicos[idx] for idx in comp])

        if clusters_candidatos:
            prompts_c = []
            for cl in clusters_candidatos:
                lista_c = "\n".join(f"- {t} ({conteo_p1[t]})" for t in cl)
                prompts_c.append(
                    "Si varios de estos subtemas se refieren exactamente al MISMO hecho periodístico, "
                    "unifícalos hacia la mejor redacción de la lista (con tildes correctas en español de Colombia). "
                    "Si son hechos distintos, NO los unifiques.\n\n"
                    f"{lista_c}\n\n"
                    'Responde SOLO JSON con el texto exacto de cada variante: {"subtema_variante": "subtema_canonico"} (o {}).'
                )
            mapa_sem = {t: t for t in unicos}
            for b_ini in range(0, len(prompts_c), batch_size):
                resps = generar_lote_llm(prompts_c[b_ini:b_ini + batch_size], max_new_tokens=160)
                for cl, resp in zip(clusters_candidatos[b_ini:b_ini + batch_size], resps):
                    eq = extraer_json_seguro(resp)
                    set_cl = set(cl)
                    if isinstance(eq, dict):
                        for k, v in eq.items():
                            ks, vs = str(k).strip(), limpiar_tema(str(v).strip(), vocab_dossier)
                            if ks in set_cl and vs and ks != vs and 3 <= len(vs.split()) <= 8:
                                mapa_sem[ks] = vs
            # el canónico también queda con la redacción elegida
            for ks, vs in list(mapa_sem.items()):
                for k2, v2 in list(mapa_sem.items()):
                    if v2 == ks and ks != vs:
                        mapa_sem[k2] = vs
            temas_p1 = [mapa_sem.get(t, t) for t in temas_p1]

    conteo_p2 = Counter()
    for t, w in zip(temas_p1, pesos_por_grupo):
        conteo_p2[t] += w

    if not permitir_sueltos and len(conteo_p2) > max_temas:
        top_p = [t for t, _ in conteo_p2.most_common(max_temas)]
        excedentes = [t for t in conteo_p2 if t not in top_p]
        sims_te = similitud(excedentes, top_p, consulta=True)
        mapa_top = {exc: top_p[int(np.argmax(sims_te[idx]))] for idx, exc in enumerate(excedentes)}
        temas_p1 = [mapa_top.get(t, t) for t in temas_p1]
    return temas_p1


def pulir_ortografia_es_co_llm(temas_por_grupo: list, vocab_dossier: dict = None) -> list:
    """Revisión ortográfica de los subtemas únicos finales (bloques de 30, en paralelo)."""
    unicos = sorted({t for t in temas_por_grupo if t and t != "-"})
    if not unicos:
        return temas_por_grupo
    bloques = [unicos[i:i + 30] for i in range(0, len(unicos), 30)]
    prompts = []
    for blq in bloques:
        items_json = json.dumps([{"id": i + 1, "t": x} for i, x in enumerate(blq)], ensure_ascii=False)
        prompts.append(
            "Corrige la ortografía, tildes y gramática de estos subtemas periodísticos en ESPAÑOL DE COLOMBIA.\n"
            "REGLAS:\n"
            "1. Coloca TODAS las tildes faltantes (ej: política, alcaldía, Bogotá, Medellín, inversión, pública, contratación).\n"
            "2. Usa mayúsculas iniciales en nombres propios, ciudades, departamentos e instituciones (ej: 'Alcaldía de Bogotá').\n"
            "3. Agrega artículos/preposiciones si suena telegráfico (ej: 'Alianza politica para alcaldia bogota' -> 'Alianza política para la Alcaldía de Bogotá').\n"
            "4. Mantén entre 3 y 7 palabras exactas como frase nominal completa, sin cambiar el hecho noticioso.\n\n"
            f"ENTRADA:\n{items_json}\n\n"
            'Responde SOLO JSON: {"resultados": [{"id": 1, "t": "Subtema corregido"}]}'
        )
    mapa_pulido = {}
    try:
        resps = generar_lote_llm(prompts, max_new_tokens=650)
    except Exception:  # noqa: BLE001
        resps = [""] * len(prompts)
    for blq, resp in zip(bloques, resps):
        parsed = extraer_json_seguro(resp)
        lista_r = parsed.get("resultados") if isinstance(parsed, dict) else None
        if isinstance(lista_r, list):
            for obj in lista_r:
                try:
                    idx = int(obj.get("id", 0)) - 1
                except Exception:  # noqa: BLE001
                    continue
                corr = limpiar_tema(obj.get("t", ""), vocab_dossier)
                # solo se acepta si es el mismo subtema (no reescrito con otro sentido)
                if 0 <= idx < len(blq) and corr and 3 <= len(corr.split()) <= 8 and \
                        len(tokens_significativos(corr) & tokens_significativos(blq[idx])) >= max(1, len(tokens_significativos(blq[idx])) // 2):
                    mapa_pulido[blq[idx]] = corr
    for u in unicos:
        if u not in mapa_pulido:
            mapa_pulido[u] = restaurar_tildes_y_mayusculas_co(u, vocab_dossier)
    return [mapa_pulido.get(t, t) for t in temas_por_grupo]


def agrupar_noticias_similares(items_validos, terminos_cliente=None):
    n = len(items_validos)
    if n == 0:
        return []
    if n == 1:
        return [{"rep_idx": 0, "miembros": [0]}]

    excluir = set()
    for term in (terminos_cliente or []):
        for w in normalizar_clave_dedup(term).split():
            if len(w) > 2:
                excluir.add(w)

    titulos_norm = [normalizar_titulo_dedup(it["titulo"]) for it in items_validos]
    cuerpos_ref = [normalizar_clave_dedup(it.get("resumen", "")) for it in items_validos]
    tokens_tit = [tokens_significativos(titulos_norm[i], excluir) for i in range(n)]
    tit_filtrados = [" ".join(sorted(toks)) for toks in tokens_tit]
    res_filtrados = [" ".join(sorted(tokens_significativos(cuerpos_ref[i], excluir))) for i in range(n)]

    def _tfidf(docs):
        if not any(docs):
            return None
        try:
            return TfidfVectorizer(ngram_range=(1, 2), min_df=1).fit_transform(docs)
        except ValueError:
            return None

    tfidf_tit, tfidf_res = _tfidf(tit_filtrados), _tfidf(res_filtrados)
    grupos, rep_indices = [], []
    mapa_exacto_tit, mapa_exacto_res = {}, {}

    for i in range(n):
        t_norm, r_norm = titulos_norm[i], cuerpos_ref[i]
        if len(t_norm) >= 25 and t_norm in mapa_exacto_tit:
            grupos[mapa_exacto_tit[t_norm]]["miembros"].append(i)
            continue
        if len(r_norm) >= 60 and r_norm in mapa_exacto_res:
            grupos[mapa_exacto_res[r_norm]]["miembros"].append(i)
            continue

        asignado = False
        if rep_indices:
            mejor_g = -1
            if tfidf_tit is not None and len(tokens_tit[i]) >= 4:
                sims_t = (tfidf_tit[i] @ tfidf_tit[rep_indices].T).toarray()[0]
                cand_g = int(np.argmax(sims_t))
                if sims_t[cand_g] >= 0.85:
                    rep_i = rep_indices[cand_g]
                    if (len(tokens_tit[i] & tokens_tit[rep_i]) / max(1, len(tokens_tit[i] | tokens_tit[rep_i]))) >= 0.65:
                        mejor_g = cand_g
            if mejor_g == -1 and tfidf_res is not None and len(r_norm) >= 80:
                sims_r = (tfidf_res[i] @ tfidf_res[rep_indices].T).toarray()[0]
                cand_g = int(np.argmax(sims_r))
                if sims_r[cand_g] >= 0.90:
                    mejor_g = cand_g
            if mejor_g != -1:
                grupos[mejor_g]["miembros"].append(i)
                asignado = True

        if not asignado:
            g_id = len(grupos)
            if len(t_norm) >= 25:
                mapa_exacto_tit[t_norm] = g_id
            if len(r_norm) >= 60:
                mapa_exacto_res[r_norm] = g_id
            rep_indices.append(i)
            grupos.append({"rep_idx": i, "miembros": [i]})
    return grupos


def generar_temas_macro(subtemas_unicos: list, temas_fijos: list, permitir_sueltos: bool, vocab_dossier: dict = None) -> dict:
    if not subtemas_unicos:
        return {}
    if temas_fijos:
        lista_fijos = "\n".join(f"- {t}" for t in temas_fijos)
        regla = (
            f"Asigna cada subtema a UNO de estos temas predefinidos:\n{lista_fijos}\n"
            + ("Si alguno no encaja en absoluto, crea una categoría nominal de 2 a 5 palabras con tildes correctas."
               if permitir_sueltos else "Usa exclusivamente nombres exactos de la lista anterior.")
        )
    else:
        regla = (
            "Agrupa estos subtemas en entre 4 y 12 categorías temáticas generales (2 a 5 palabras, español de Colombia "
            "con todas las tildes, frases nominales claras para Power BI, sin usar 'Otros' ni 'General')."
        )
    bloques = [subtemas_unicos[i:i + 40] for i in range(0, len(subtemas_unicos), 40)]
    prompts = [
        f"{regla}\n\nSUBTEMAS:\n" + "\n".join(f"{i + 1}. {s}" for i, s in enumerate(blq))
        + '\n\nResponde SOLO JSON con el texto exacto de cada subtema: {"subtema_exacto": "Tema general"}'
        for blq in bloques
    ]
    resps = generar_lote_llm(prompts, max_new_tokens=750)
    mapa = {}
    norm_fijos = {normalizar_basico(t): t for t in temas_fijos}
    for blq, resp in zip(bloques, resps):
        data = extraer_json_seguro(resp) or {}
        data_norm = {normalizar_basico(k): v for k, v in data.items()} if isinstance(data, dict) else {}
        for s in blq:
            val = str(data_norm.get(normalizar_basico(s)) or "").strip()
            if temas_fijos and normalizar_basico(val) in norm_fijos:
                mapa[s] = norm_fijos[normalizar_basico(val)]
            elif val:
                mapa[s] = restaurar_tildes_y_mayusculas_co(val, vocab_dossier)
            else:
                mapa[s] = temas_fijos[0] if (temas_fijos and not permitir_sueltos) else s
    return mapa

# ==============================================================================
# CALLBACKS DE LA INTERFAZ HTML
# ==============================================================================
def cb_cargar_excel(nombre_archivo: str, data_b64: str):
    try:
        contenido = base64.b64decode(data_b64.split(",")[-1])
        cols_info = pipeline.leer_columnas_xlsx(contenido)
        if not cols_info:
            return JSON({"ok": False, "error": "No se pudieron leer las columnas del archivo .xlsx."})
        try:
            from python_calamine import CalamineWorkbook
            hoja = CalamineWorkbook.from_filelike(BytesIO(contenido)).get_sheet_by_index(0).to_python()
            n_filas = max(0, sum(1 for f in hoja if any(str(c).strip() for c in f)) - 1)
        except Exception:  # noqa: BLE001
            n_filas = int(len(pd.read_excel(BytesIO(contenido), engine="openpyxl")))
        if n_filas <= 0:
            return JSON({"ok": False, "error": "El archivo Excel no contiene filas de datos."})

        columnas = [lbl for lbl, _ in cols_info]
        col_titulo, col_resumen = detectar_columnas_noticia(columnas)
        _ESTADO.update(raw_bytes=contenido, nombre_archivo=nombre_archivo, columnas=columnas)
        return JSON({
            "ok": True, "filas": int(n_filas), "columnas": columnas,
            "col_titulo": col_titulo, "col_resumen": col_resumen,
            "modo_sugerido": "estandar" if es_dossier_estandar(columnas) else "personalizado",
        })
    except Exception as e:  # noqa: BLE001
        return JSON({"ok": False, "error": f"Error al leer el archivo Excel: {e}"})


def cb_descargar_colab():
    ruta = _ESTADO.get("ultimo_ruta_salida")
    if EN_COLAB and ruta and os.path.exists(ruta):
        colab_files.download(ruta)
        return JSON({"ok": True})
    return JSON({"ok": False, "error": "No hay archivo generado disponible."})


def _borrar_archivo_salida(retraso: float = 0.0):
    """Olvida el último Excel generado y lo borra de /content (con retraso: deja tiempo al respaldo de descarga)."""
    ruta = _ESTADO.get("ultimo_ruta_salida")
    if not ruta:
        return

    def _borrar():
        if _ESTADO.get("ultimo_ruta_salida") == ruta:
            _ESTADO.pop("ultimo_ruta_salida", None)
            _ESTADO.pop("ultimo_nombre_salida", None)
        try:
            os.remove(ruta)
        except OSError:
            pass
    if retraso:
        t = threading.Timer(retraso, _borrar)
        t.daemon = True
        t.start()
    else:
        _borrar()


def cb_limpiar_resultado(desde_colab=False):
    _borrar_archivo_salida(20.0 if desde_colab else 60.0)
    gc.collect()
    return JSON({"ok": True})


def cb_nuevo_cliente():
    _borrar_archivo_salida()
    for k in ("raw_bytes", "nombre_archivo", "columnas"):
        _ESTADO.pop(k, None)
    _ESTADO["avisos"] = []
    gc.collect()
    return JSON({"ok": True})


def cb_estado_motor():
    return JSON(motor_estado())


def cb_precargar(modelo_id):
    motor_precargar(str(modelo_id or MODELO_DEFECTO))
    return JSON(motor_estado())


def cb_procesar_noticias(config: dict):
    try:
        return JSON(_procesar_noticias(config))
    except Exception as e:  # noqa: BLE001
        donde = traceback.extract_tb(e.__traceback__)[-1]
        return JSON({"ok": False, "error": f"{e}", "detalle": f"{type(e).__name__} en {os.path.basename(donde.filename)}:{donde.lineno}"})


MAX_INTENTOS_CONTRASENA = 5
_INTENTOS_CONTRASENA = {"fallidos": 0}


def verificar_contrasena(texto: str):
    """None si se puede procesar; si no, el mensaje de error. Compara la huella scrypt en tiempo constante."""
    huella = str(globals().get("CONTRASENA_HUELLA") or "").strip()
    if not huella:
        return None
    if _INTENTOS_CONTRASENA["fallidos"] >= MAX_INTENTOS_CONTRASENA:
        return "Demasiados intentos fallidos. Vuelve a ejecutar la celda para intentarlo de nuevo."
    if not texto:
        return "Escribe la contraseña para procesar."
    try:
        _, sal_hex, esperado = huella.split("$")
        calculada = hashlib.scrypt(texto.encode("utf-8"), salt=bytes.fromhex(sal_hex), n=2 ** 14, r=8, p=1, dklen=32).hex()
    except ValueError:
        return "La huella de la contraseña en la celda no es válida."
    if hmac.compare_digest(calculada, esperado):
        _INTENTOS_CONTRASENA["fallidos"] = 0
        return None
    _INTENTOS_CONTRASENA["fallidos"] += 1
    time.sleep(1.5)
    quedan = MAX_INTENTOS_CONTRASENA - _INTENTOS_CONTRASENA["fallidos"]
    return (f"Contraseña incorrecta · quedan {quedan} intentos" if quedan
            else "Demasiados intentos fallidos. Vuelve a ejecutar la celda para intentarlo de nuevo.")


def _procesar_noticias(config: dict):
    raw_bytes = _ESTADO.get("raw_bytes")
    if not raw_bytes:
        return {"ok": False, "error": "Primero sube un archivo .xlsx."}
    error_clave = verificar_contrasena(str(config.get("contrasena") or ""))
    if error_clave:
        return {"ok": False, "error": error_clave, "es_clave": True}

    t0 = time.time()
    _ESTADO["avisos"] = []
    motor_reiniciar_uso()
    cliente = str(config.get("cliente") or "").strip()
    if not cliente:
        return {"ok": False, "error": "Ingresa el nombre de la Marca o Cliente Principal."}

    modelo_id = str(config.get("modelo") or MODELO_DEFECTO).strip()
    if modelo_id not in CATALOGO_MODELOS:
        modelo_id = MODELO_DEFECTO

    modo_estructura = str(config.get("modo_estructura") or "estandar")
    preservar_columnas = (modo_estructura == "personalizado")
    col_titulo = str(config.get("col_titulo") or "").strip()
    col_resumen = str(config.get("col_resumen") or "").strip()
    if preservar_columnas and col_titulo == col_resumen:
        return {"ok": False, "error": "La columna de Título y la de Cuerpo/Resumen deben ser diferentes."}

    aliases = [x.strip() for x in re.split(r"[,;\n]+", str(config.get("aliases") or "")) if x.strip()]
    voceros = [x.strip() for x in re.split(r"[,;\n]+", str(config.get("voceros") or "")) if x.strip()]
    temas_fijos = [x.strip() for x in re.split(r"[\n]+", str(config.get("temas_preestablecidos") or "")) if x.strip()]
    criterio_key = str(config.get("criterio") or list(CRITERIOS_TONO.keys())[0])
    permitir_sueltos = bool(config.get("permitir_sueltos", True))
    incluir_tema = bool(config.get("incluir_tema", False))
    incluir_prominencia = bool(config.get("incluir_prominencia", False))
    formato_boletin = bool(config.get("formato_boletin", False))
    max_temas = max(3, min(60, int(config.get("max_temas") or 25)))
    batch_paquetes = max(1, min(16, int(config.get("batch_size") or LOTE_DEFECTO)))
    notas_por_paquete = max(1, min(30, int(config.get("notas_por_paquete") or NOTAS_DEFECTO)))

    reg_url = str(config.get("regiones_url") or _ESTADO["regiones_url_default"] or DEFAULT_REGIONES_CSV_URL).strip()
    int_url = str(config.get("internet_url") or _ESTADO["internet_url_default"] or DEFAULT_INTERNET_CSV_URL).strip()
    ana_url = str(config.get("analizadas_url") or "").strip()

    # FASE 1: motor (en la GPU ya se fue cargando en segundo plano)
    actualizar_progreso_ui(4, f"Preparando {NOMBRE_MOTOR}…", fase=1, sub_pct=10, sub_msg="Verificando")
    modelo_usado = motor_preparar(modelo_id)

    # FASE 2: Limpieza, Regiones/Internet y duplicados
    actualizar_progreso_ui(26, "Cargando hojas Regiones e Internet desde Google Sheets…", fase=2, sub_pct=20,
                           sub_msg="Libro «fórmulas» (Regiones + Internet)")
    reg_maps = cargar_mapa_sheets(reg_url, "Regiones")
    int_maps = cargar_mapa_sheets(int_url, "Internet")

    actualizar_progreso_ui(29, "Extrayendo celdas e hipervínculos del Excel…", fase=2, sub_pct=45, sub_msg="Calamine / OpenPyXL")
    bytes_trabajo = raw_bytes
    if preservar_columnas or (
        col_titulo and col_resumen and col_titulo != col_resumen
        and (col_titulo != "Título" or col_resumen not in ("Resumen - Aclaracion", "CuerpoEs"))
    ):
        bytes_trabajo = pipeline.renombrar_columnas_xlsx(raw_bytes, col_titulo, col_resumen)

    df_loaded = pipeline.load_dossier_dataframe(bytes_trabajo)
    if df_loaded.empty:
        return {"ok": False, "error": "El archivo no contiene filas válidas para procesar."}

    omitidas_analizadas = 0
    if ana_url:
        ids_prev = pipeline.cargar_ids_analizados_desde_sheets(ana_url)
        df_loaded, omitidas_analizadas, _, _ = pipeline.filtrar_ids_analizados(df_loaded, ids_prev)
        if df_loaded.empty:
            return {"ok": False, "error": f"Todas las filas ({omitidas_analizadas}) ya figuraban en la hoja de analizadas."}

    columnas_entrada = [c for c in list(df_loaded.columns) if c]
    if preservar_columnas and "Medio" in columnas_entrada and "Región" not in columnas_entrada and reg_maps[0]:
        columnas_entrada.insert(columnas_entrada.index("Medio") + 1, "Región")

    medios_antes = df_loaded["Medio"].copy() if "Medio" in df_loaded.columns else None
    reg_antes = df_loaded["Región"].copy() if "Región" in df_loaded.columns else None

    actualizar_progreso_ui(33, f"Mapeando Región ({len(reg_maps[0])} medios) e Internet ({len(int_maps[0])} dominios)…",
                           fase=2, sub_pct=75, sub_msg="Tipos de medio, CPE, fechas y enlaces")
    df_norm = pipeline.normalize_dossier_dataframe(df_loaded, reg_maps[0], int_maps[0])
    if medios_antes is not None:
        df_temp = df_norm.copy()
        df_temp["Medio"] = medios_antes
        if reg_antes is not None:
            df_temp["Región"] = reg_antes
        df_temp = aplicar_mapas_region_e_internet(df_temp, reg_maps, int_maps)
        df_norm["Región"] = df_temp["Región"]
        df_norm["Medio"] = df_temp["Medio"]

    medios_con_region = int((df_norm["Región"].astype(str) != "N/A").sum()) if "Región" in df_norm.columns else 0

    rows = pipeline.detectar_duplicados_avanzado(pipeline.expand_menciones(df_norm), pipeline.KEY_MAP)
    rows = pipeline.preparar_contexto_sin_ia(rows, {
        "brand": cliente, "aliases": aliases, "voceros": voceros,
        "incluir_prominencia": incluir_prominencia, "formato_boletin": formato_boletin,
        "preservar_columnas": preservar_columnas,
    })
    pipeline.vaciar_clasificacion(rows)

    vocab_dossier = extraer_vocabulario_acentuado_dossier(rows)
    terminos = [cliente] + aliases + voceros
    patrones = construir_patrones_entidad(terminos)

    items_unicos = []
    for r_idx, row in enumerate(rows):
        if row.get("is_duplicate"):
            row["Tono_IA"] = "Duplicada"
            row["Subtema_IA"] = "-"
            row["Tema_IA"] = "-" if incluir_tema else ""
            continue
        res = row.get("Resumen - Aclaracion") or ""
        tit_s, ctx_llm = extraer_contexto_compacto_llm(row.get("Título") or "", res, row.get("Contexto analizado") or "", patrones)
        items_unicos.append({"row_idx": r_idx, "titulo": tit_s, "resumen": limpiar_texto_entrada(res)[:850], "contexto": ctx_llm})

    actualizar_progreso_ui(36, "Agrupando noticias iguales o similares…", fase=2, sub_pct=90,
                           sub_msg="Criterio del repositorio + títulos y contextos casi iguales")
    grupos, fuentes_grupo = agrupar_como_repo(rows, items_unicos, cliente, aliases, voceros, terminos)
    total_grupos = len(grupos)
    duplicadas_dossier = len(rows) - len(items_unicos)
    actualizar_progreso_ui(
        38, f"Limpieza lista: {len(items_unicos)} únicas ({total_grupos} grupos) · Región en {medios_con_region}/{len(df_norm)} filas.",
        fase=2, sub_pct=100, sub_msg=f"Ahorro por duplicadas y similares: {len(rows) - total_grupos} filas",
    )

    # FASE 3: Clasificación por paquetes multi-noticia
    tonos_grupo = ["Neutro"] * total_grupos
    temas_grupo = [""] * total_grupos
    pesos_grupo = [len(g["miembros"]) for g in grupos]

    def _tono_de(obj):
        rol = normalizar_basico(obj.get("rol") or "")
        if PROMPT_DETALLADO and rol in ROLES:
            return ROLES[rol]          # el tono sale del rol (rúbrica de API_2_Grill)
        return normalizar_tono_salida(obj.get("tono"))

    def _contexto_grupo(g):
        """Representante + titulares de las demás notas del grupo (ayuda a fijar el hecho)."""
        ctx = items_unicos[g["rep_idx"]]["contexto"]
        otros = []
        for m in g["miembros"][1:]:
            t = items_unicos[m]["titulo"]
            if t and t not in otros and t != items_unicos[g["rep_idx"]]["titulo"]:
                otros.append(t)
        if otros:
            ctx += "\nOtros titulares del mismo hecho: " + " | ".join(o[:110] for o in otros[:3])
        return ctx

    def _prompt(items_p):
        if PROMPT_DETALLADO:
            return construir_prompt_detallado(items_p, cliente, aliases, voceros, criterio_key, temas_fijos, permitir_sueltos)
        return construir_prompt_paquete(items_p, cliente, criterio_key, temas_fijos, permitir_sueltos)

    # Orden por parecido: las notas del mismo hecho quedan en la misma página/prompt
    ctx_grupos = [_contexto_grupo(g) for g in grupos]
    orden = ordenar_por_parecido([items_unicos[g["rep_idx"]]["titulo"] + " " + ctx_grupos[k] for k, g in enumerate(grupos)], terminos)
    grupos_ord = [(g_idx, ctx_grupos[g_idx]) for g_idx in orden]
    paquetes = []
    for p_ini in range(0, len(grupos_ord), notas_por_paquete):
        chunk = grupos_ord[p_ini:p_ini + notas_por_paquete]
        items_p = [{"id": k + 1, "g_idx": g_idx, "ctx": ctx} for k, (g_idx, ctx) in enumerate(chunk)]
        paquetes.append((items_p, _prompt(items_p)))

    total_tandas = max(1, (len(paquetes) + batch_paquetes - 1) // batch_paquetes)
    max_tok_paquete = (75 if PROMPT_DETALLADO else 55) * notas_por_paquete + 60
    esquema = ESQUEMA_CLASIFICACION if PROMPT_DETALLADO else None
    t_infer = time.time()
    grupos_listos = 0
    faltantes = []

    for tanda_i, b_ini in enumerate(range(0, len(paquetes), batch_paquetes), start=1):
        tanda = paquetes[b_ini:b_ini + batch_paquetes]
        resps = generar_lote_llm([x[1] for x in tanda], max_new_tokens=max_tok_paquete, esquema=esquema)
        for (items_p, _), resp in zip(tanda, resps):
            parsed = extraer_json_seguro(resp)
            lista_res = parsed.get("resultados") if isinstance(parsed, dict) else None
            mapa_id = {}
            if isinstance(lista_res, list):
                for obj in lista_res:
                    if isinstance(obj, dict) and "id" in obj:
                        try:
                            mapa_id[int(obj["id"])] = obj
                        except Exception:  # noqa: BLE001
                            pass
                if len(mapa_id) < len(items_p) and len(lista_res) == len(items_p):
                    for k_pos, obj in enumerate(lista_res, start=1):
                        if isinstance(obj, dict):
                            mapa_id.setdefault(k_pos, obj)
            for it in items_p:
                obj = mapa_id.get(it["id"])
                if obj and obj.get("tema"):
                    tonos_grupo[it["g_idx"]] = _tono_de(obj)
                    temas_grupo[it["g_idx"]] = resolver_tema_salida(obj.get("tema"), it["ctx"], temas_fijos, permitir_sueltos, vocab_dossier)
                else:
                    faltantes.append(it)

        grupos_listos += sum(len(x[0]) for x in tanda)
        elap = max(0.01, time.time() - t_infer)
        vel = grupos_listos / elap
        eta_s = int(max(0, total_grupos - grupos_listos) / vel) if vel > 0 else 0
        actualizar_progreso_ui(
            38 + int(46 * grupos_listos / max(1, total_grupos)),
            f"Clasificando con {NOMBRE_MOTOR} (tanda {tanda_i}/{total_tandas} · {notas_por_paquete} notas/prompt)…",
            fase=3, sub_pct=int(100 * grupos_listos / max(1, total_grupos)),
            sub_msg=f"{grupos_listos}/{total_grupos} grupos · {vel:.1f} noticias/s · ETA ~{eta_s // 60:02d}:{eta_s % 60:02d}",
        )

    if faltantes:
        actualizar_progreso_ui(84, f"Reintentando {len(faltantes)} notas una por una…", fase=3, sub_pct=100,
                               sub_msg="Respuestas incompletas del primer intento")
        prompts_f = [_prompt([{"id": 1, "ctx": it["ctx"]}]) for it in faltantes]
        paso_f = max(1, batch_paquetes * 2)
        for f_ini in range(0, len(prompts_f), paso_f):
            resps_f = generar_lote_llm(prompts_f[f_ini:f_ini + paso_f], max_new_tokens=140, esquema=esquema)
            for it, rf in zip(faltantes[f_ini:f_ini + paso_f], resps_f):
                pf = extraer_json_seguro(rf)
                lr = pf.get("resultados") if isinstance(pf, dict) else None
                obj = lr[0] if (isinstance(lr, list) and lr and isinstance(lr[0], dict)) else (pf if isinstance(pf, dict) else {})
                tonos_grupo[it["g_idx"]] = _tono_de(obj)
                temas_grupo[it["g_idx"]] = resolver_tema_salida(obj.get("tema"), it["ctx"], temas_fijos, permitir_sueltos, vocab_dossier)

    # FASE 4: Consistencia entre notas del mismo hecho + ortografía
    revisados = corregidos = 0
    if total_grupos > 1 and REVISOR_CONSISTENCIA and (not temas_fijos or permitir_sueltos):
        actualizar_progreso_ui(85, "Revisor de consistencia: notas parecidas con subtema o tono distinto…", fase=4, sub_pct=20,
                               sub_msg="Ve título y contexto y deja un solo subtema y tono por hecho")
        revisados, corregidos = revisar_consistencia(grupos, items_unicos, rows, tonos_grupo, temas_grupo, cliente, aliases,
                                                     voceros, criterio_key, terminos, batch_paquetes, vocab_dossier)
    if not temas_fijos and total_grupos > 0:
        if not REVISOR_CONSISTENCIA or not permitir_sueltos:
            actualizar_progreso_ui(87, "Unificando subtemas del mismo hecho…", fase=4, sub_pct=40, sub_msg="Candidatos por similitud; el modelo confirma")
            temas_grupo = consolidar_temas(temas_grupo, pesos_grupo, max_temas=max_temas, permitir_sueltos=permitir_sueltos,
                                           batch_size=max(2, batch_paquetes), vocab_dossier=vocab_dossier)
        actualizar_progreso_ui(90, "Revisando tildes y nombres propios (español de Colombia)…", fase=4, sub_pct=60,
                               sub_msg="Ortografía de los subtemas finales")
        temas_grupo = pulir_ortografia_es_co_llm(temas_grupo, vocab_dossier=vocab_dossier)

    for g_idx, g in enumerate(grupos):
        for m_idx in g["miembros"]:
            r_idx = items_unicos[m_idx]["row_idx"]
            rows[r_idx]["Tono_IA"] = tonos_grupo[g_idx]
            rows[r_idx]["Subtema_IA"] = temas_grupo[g_idx]

    actualizar_progreso_ui(92, "Pases finales del repositorio: misma nota, variantes y forma…", fase=4, sub_pct=80,
                           sub_msg="Sin IA: unifica rótulos de la misma noticia")
    pases = pases_finales_repo(rows, cliente, aliases) if not temas_fijos or permitir_sueltos else {}

    mapa_macro = {}
    if incluir_tema and total_grupos > 0:
        actualizar_progreso_ui(93, "Generando categorías Tema_IA generales…", fase=4, sub_pct=92, sub_msg="Agrupando subtemas")
        finales = sorted({r["Subtema_IA"] for r in rows if not r.get("is_duplicate") and r.get("Subtema_IA") not in (None, "", "-")})
        mapa_macro = generar_temas_macro(finales, temas_fijos, permitir_sueltos, vocab_dossier)
        for r in rows:
            if not r.get("is_duplicate"):
                r["Tema_IA"] = mapa_macro.get(r.get("Subtema_IA"), r.get("Subtema_IA"))

    partes_cons = [f"{total_grupos} grupos ({', '.join(f'{k}: {v}' for k, v in fuentes_grupo.items() if v) or 'sin uniones'})"]
    if REVISOR_CONSISTENCIA:
        partes_cons.append(f"revisor: {revisados} candidatos, {corregidos} grupos corregidos")
    if pases:
        partes_cons.append("pases finales: " + ", ".join(f"{k} {v}" for k, v in pases.items()))
    consistencia_txt = " · ".join(partes_cons)

    if incluir_prominencia:
        actualizar_progreso_ui(95, "Calculando Prominencia de marca…", fase=4, sub_pct=100, sub_msg="Exclusiva / Compartida / Referencial")
        rows = aplicar_prominencia(rows, pipeline.KEY_MAP, brand=cliente, aliases=aliases)

    # FASE 5: Exportación con formato oficial
    actualizar_progreso_ui(97, "Generando Excel con formato oficial e hipervínculos…", fase=5, sub_pct=75,
                           sub_msg="Región, Medio, Links, Contexto y texto")
    rows.sort(key=lambda r: (pipeline.norm_key(r.get("Título", "")), str(r.get("ID Noticia", ""))))

    ahora_bog = datetime.datetime.now(pipeline._zona_bogota())
    fecha_inf = ahora_bog.replace(tzinfo=None, hour=0, minute=0, second=0, microsecond=0)
    if formato_boletin:
        hora_b = pipeline.hora_boletin_bogota(ahora=ahora_bog)
        for r in rows:
            r["FECHA INFORME"] = fecha_inf
            r["HORA B"] = hora_b

    audiencia_antes = not pipeline._es_perfil_fenavi({"brand": cliente})
    incluir_tema_export = incluir_tema and not formato_boletin
    cols_export = pipeline.output_columns_for_export(
        include_ai=True, include_tema=incluir_tema_export, include_prominencia=incluir_prominencia,
        include_subtema=True, include_tipo_genero=False, audiencia_antes_de_tier=audiencia_antes,
    )
    if preservar_columnas:
        cols_export = pipeline._columnas_preservadas(
            columnas_entrada, include_ai=True, include_tema=incluir_tema_export, include_subtema=True,
            include_prominencia=incluir_prominencia, include_tipo_genero=False, audiencia_antes_de_tier=audiencia_antes,
        )
    if formato_boletin:
        cols_bol = pipeline.columnas_boletin(include_tipo_genero=False)
        cols_export = (list(cols_bol) + [c for c in cols_export if c not in cols_bol]) if preservar_columnas else list(cols_bol)
    if "FECHA INFORME" in cols_export:
        for r in rows:
            r["FECHA INFORME"] = fecha_inf

    xlsx_bytes = pipeline.generate_output_excel(rows, pipeline.KEY_MAP, columns_to_use=cols_export)

    clean_tag = re.sub(r"[^\w\s-]", "", unicodedata.normalize("NFKD", cliente).encode("ascii", "ignore").decode("ascii")).strip()
    brand_tag = re.sub(r"[-\s]+", "_", clean_tag) or "Cliente"
    nombre_salida = f"Dossier_{brand_tag}_{NOMBRE_SALIDA_TAG}_{ahora_bog.strftime('%Y%m%d_%H%M')}.xlsx"
    ruta_salida = os.path.join("/content", nombre_salida) if os.path.isdir("/content") else nombre_salida
    with open(ruta_salida, "wb") as f:
        f.write(xlsx_bytes)
    _ESTADO.update(ultimo_ruta_salida=ruta_salida, ultimo_nombre_salida=nombre_salida)

    xlsx_b64 = base64.b64encode(xlsx_bytes).decode("utf-8") if len(xlsx_bytes) <= 14 * 1024 * 1024 else ""
    filas_unicas = [r for r in rows if not r.get("is_duplicate")]
    conteo_tonos = Counter(r.get("Tono_IA", "Neutro") for r in filas_unicas)
    conteo_subtemas = Counter(r.get("Subtema_IA", "") for r in filas_unicas if r.get("Subtema_IA") and r.get("Subtema_IA") != "-")

    duracion = time.time() - t0
    dur_txt = f"{int(duracion // 60):02d}:{int(duracion % 60):02d}"
    actualizar_progreso_ui(100, "¡Limpieza y clasificación completadas!", fase=5, sub_pct=100, sub_msg=f"Listo en {dur_txt} · {nombre_salida}")
    return {
        "ok": True, "nombre_salida": nombre_salida, "xlsx_b64": xlsx_b64,
        "total_filas": len(rows), "unicas": len(filas_unicas), "duplicadas": duplicadas_dossier,
        "omitidas_analizadas": omitidas_analizadas, "grupos_unicos": total_grupos,
        "temas_unicos": len(conteo_subtemas), "regiones_mapeadas": medios_con_region,
        "incluir_tema": incluir_tema_export, "duracion": dur_txt, "modelo_usado": modelo_usado,
        "costo": motor_resumen_costo(), "avisos": list(_ESTADO["avisos"]), "consistencia": consistencia_txt,
        "tonos": {k: conteo_tonos.get(k, 0) for k in ("Positivo", "Neutro", "Negativo")},
        "top_temas": [{"tema": k, "cantidad": v} for k, v in conteo_subtemas.most_common(12)],
    }


if EN_COLAB:
    colab_output.register_callback(f"cb_cargar_excel_{PREFIJO_CB}", cb_cargar_excel)
    colab_output.register_callback(f"cb_procesar_noticias_{PREFIJO_CB}", cb_procesar_noticias)
    colab_output.register_callback(f"cb_descargar_colab_{PREFIJO_CB}", cb_descargar_colab)
    colab_output.register_callback(f"cb_estado_motor_{PREFIJO_CB}", cb_estado_motor)
    colab_output.register_callback(f"cb_precargar_{PREFIJO_CB}", cb_precargar)
    colab_output.register_callback(f"cb_limpiar_resultado_{PREFIJO_CB}", cb_limpiar_resultado)
    colab_output.register_callback(f"cb_nuevo_cliente_{PREFIJO_CB}", cb_nuevo_cliente)

# ==============================================================================
# AGRUPACIÓN Y CONSISTENCIA AL ESTILO API_2_GRILL
# 1) grupos = «noticias por evidencia» del repositorio + casi iguales (rapidfuzz)
# 2) los grupos se ordenan por parecido: las notas del mismo hecho caen en la misma página
# 3) revisor: ve título y contexto de los candidatos y deja un solo subtema y tono por hecho
# 4) pases finales del repositorio: misma nota, variantes del rótulo y forma (mayúsculas/tildes)
# ==============================================================================
import inspect

try:
    import analyzer_tono_tema as _ATT
except Exception:  # noqa: BLE001
    _ATT = None

UMBRAL_TITULO = 0.92      # mismos umbrales de API_2_Grill (motor_haiku.py)
UMBRAL_CONTEXTO = 0.85
UMBRAL_SUBTEMA = 0.90
MIN_CTX = 120
UMBRAL_REVISION_TEXTO = 0.35   # TF-IDF título+contexto (sin la marca): candidato a revisar
MAX_FILAS_CANDIDATO = 12

ROLES = {"gestion": "Positivo", "logro": "Positivo", "critica": "Negativo", "afectacion": "Negativo",
         "equilibrada": "Neutro", "referencial": "Neutro"}

RUBRICA_TONO = """El TONO mide cómo la noticia EVALÚA o deja al CLIENTE (la marca, sus alias o sus voceros). No es el ánimo general de la noticia ni la gravedad del asunto. Se decide en dos pasos.
Paso 1, el "rol": qué papel tiene el cliente en la nota.
- gestion: el cliente o su vocero HACE algo que la nota presenta a su favor: gestión, obra, programa, inversión, alianza, estudio, informe, pronunciamiento, o actúa frente a un problema.
- logro: la nota le atribuye un resultado o impacto favorable: reconocimiento, premio, cifra buena, respaldo o elogio de terceros.
- critica: hay crítica, denuncia, queja, sanción, investigación o cuestionamiento DIRIGIDO al cliente, a su administración, a sus funcionarios o a su vocero.
- afectacion: la nota le atribuye un hecho adverso que daña su imagen u operación: falla, crisis, escándalo, incumplimiento, pérdida.
- equilibrada: hay un señalamiento contra el cliente Y la nota trae su respuesta, descargo o versión.
- referencial: el cliente solo aparece mencionado: dato, antecedente, fuente citada entre varias, lugar, lista o contexto.
Paso 2, el "tono" sale del rol: gestion y logro = Positivo; critica y afectacion = Negativo; equilibrada y referencial = Neutro.
Comprobaciones:
- Un asunto grave (muertes, violencia, crisis, quejas contra otros) no es Negativo si el cliente no es el señalado ni el responsable. Si el cliente rechaza, alerta o se pronuncia sobre ese hecho, es Neutro o gestión, no Negativo.
- Lo que hace o dice un VOCERO en su cargo cuenta como del cliente. Si el cliente o su vocero denuncia o critica a OTRO, es su labor (gestion), no una crítica contra él.
- Una entidad con nombre parecido (otro país, otra ciudad, otra institución) no es el cliente: referencial.
- Ante duda entre Positivo o Negativo y Neutro, elige referencial (Neutro)."""

RUBRICA_SUBTEMA = """SUBTEMA: frase NOMINAL de 3 a 7 palabras, en español de Colombia con todas sus tildes, que nombra el HECHO de la nota.
1. Identifica el hecho principal (qué pasó), no el papel del cliente ni un párrafo lateral. Si el cliente solo opina sobre un asunto, el subtema es ese asunto.
2. Redáctalo como: sustantivo del hecho (Entrega, Denuncia, Convenio, Informe, Captura, Jornada…) + su objeto + el dato que lo distingue (actor, lugar, programa o población).
3. Prueba de precisión: si el rótulo le sirve igual a OTRA noticia distinta del lote, le falta el dato distintivo; si solo le sirve a UN medio (cita, cifra menor, anécdota), le sobra detalle. Dos notas del mismo hecho deben poder llevarlo palabra por palabra.
- NUNCA empieza con verbo (ni infinitivo, conjugado, gerundio o participio), con número ni con guion; sin comas ni punto final; no copia el titular; no es genérico ("Gestión de la alcaldía").
- Si la nota trata de un programa, plan u operación con NOMBRE PROPIO, el subtema es ese nombre ("Jóvenes a la E", "Metro de Bogotá").
Ejemplos: MAL "Denunció amenazas contra líderes en el Cauca" -> BIEN "Amenazas a líderes sociales del Cauca"; MAL "Jornada de salud" -> BIEN "Jornada de vacunación infantil en Soacha"."""

ESQUEMA_CLASIFICACION = {
    "type": "object",
    "properties": {"resultados": {"type": "array", "items": {
        "type": "object",
        "properties": {"id": {"type": "integer"},
                       "rol": {"type": "string", "enum": list(ROLES)},
                       "tono": {"type": "string", "enum": ["Positivo", "Neutro", "Negativo"]},
                       "tema": {"type": "string"}},
        "required": ["id", "rol", "tono", "tema"], "additionalProperties": False}}},
    "required": ["resultados"], "additionalProperties": False,
}

ESQUEMA_REVISION = {
    "type": "object",
    "properties": {
        "grupos": {"type": "array", "items": {
            "type": "object",
            "properties": {"grupo": {"type": "integer"}, "mismo_hecho": {"type": "boolean"}, "razon": {"type": "string"}},
            "required": ["grupo", "mismo_hecho", "razon"], "additionalProperties": False}},
        "correcciones": {"type": "array", "items": {
            "type": "object",
            "properties": {"id": {"type": "integer"}, "subtema": {"type": "string"},
                           "tono": {"type": "string", "enum": ["Positivo", "Neutro", "Negativo"]}},
            "required": ["id", "subtema", "tono"], "additionalProperties": False}},
    },
    "required": ["grupos", "correcciones"], "additionalProperties": False,
}


def _simple(t):
    return normalizar_clave_dedup(t)


class _Uniones:
    def __init__(self, n, tope=None):
        self.p = list(range(n))
        self.tam = [1] * n
        self.tope = tope

    def raiz(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def unir(self, a, b):
        ra, rb = self.raiz(a), self.raiz(b)
        if ra == rb or (self.tope and self.tam[ra] + self.tam[rb] > self.tope):
            return False
        if ra > rb:
            ra, rb = rb, ra
        self.p[rb] = ra
        self.tam[ra] += self.tam[rb]
        return True

    def componentes(self):
        comp = {}
        for i in range(len(self.p)):
            comp.setdefault(self.raiz(i), []).append(i)
        return list(comp.values())


def pares_similares(textos, umbral, minimo=1, scorer="ratio"):
    """Pares (a, b), a < b, con similitud rapidfuzz >= umbral (0-1). Igual que en API_2_Grill."""
    from rapidfuzz import fuzz, process
    idx = [i for i, t in enumerate(textos) if t and len(t) >= minimo]
    pares = set()
    if len(idx) < 2:
        return pares
    vals = [textos[i] for i in idx]
    fn = getattr(fuzz, scorer)
    for ini in range(0, len(vals), 256):
        m = process.cdist(vals[ini:ini + 256], vals, scorer=fn, score_cutoff=umbral * 100, workers=-1)
        for x, y in zip(*np.nonzero(m)):
            a, b = idx[ini + int(x)], idx[int(y)]
            if a < b:
                pares.add((a, b))
    return pares


def _contexto_fila(rows, it):
    ctx = str(rows[it["row_idx"]].get("Contexto analizado") or "").strip()
    return it["contexto"] if ctx in ("", "-") else ctx


def agrupar_como_repo(rows, items_unicos, cliente, aliases, voceros, terminos):
    """Grupos de notas que son la misma noticia: criterio del repositorio + casi iguales + TF-IDF."""
    n = len(items_unicos)
    if n == 0:
        return [], {}
    u = _Uniones(n)
    pos = {it["row_idx"]: k for k, it in enumerate(items_unicos)}
    fuentes = Counter()

    if _ATT is not None and hasattr(_ATT, "construir_grupos") and hasattr(_ATT, "noticias_por_evidencia"):
        try:
            km = pipeline.KEY_MAP
            kw = {"estricta": True}
            if "excluir_similitud" in inspect.signature(_ATT.construir_grupos).parameters and hasattr(_ATT, "tokens_marca"):
                vz = _ATT.expandir_voceros(list(voceros)) if hasattr(_ATT, "expandir_voceros") else list(voceros)
                kw["excluir_similitud"] = _ATT.tokens_marca(cliente, aliases, vz)
            _g, mapa = _ATT.construir_grupos(rows, km, **kw)
            for comp in _ATT.noticias_por_evidencia(rows, mapa, {}, km, cliente, aliases, voceros):
                ks = [pos[i] for i in comp if i in pos]
                for k in ks[1:]:
                    fuentes["repositorio"] += u.unir(ks[0], k)
        except Exception as e:  # noqa: BLE001
            _ESTADO["avisos"].append(f"La agrupación del repositorio falló ({type(e).__name__}); se usaron las otras señales.")

    tit = [_simple(it["titulo"]) for it in items_unicos]
    ctx = [_simple(_contexto_fila(rows, it))[:600] for it in items_unicos]
    for a, b in pares_similares(tit, UMBRAL_TITULO):
        fuentes["título casi igual"] += u.unir(a, b)
    for a, b in pares_similares(ctx, UMBRAL_CONTEXTO, minimo=MIN_CTX):
        fuentes["contexto casi igual"] += u.unir(a, b)
    for g in agrupar_noticias_similares(items_unicos, terminos_cliente=terminos):
        for m in g["miembros"][1:]:
            fuentes["TF-IDF"] += u.unir(g["miembros"][0], m)

    grupos = []
    for miembros in u.componentes():
        miembros.sort()
        rep = max(miembros, key=lambda k: (len(items_unicos[k]["contexto"]), -k))
        grupos.append({"rep_idx": rep, "miembros": [rep] + [m for m in miembros if m != rep]})
    return grupos, dict(fuentes)


def _sin_marca(texto, excluir):
    return " ".join(w for w in _simple(texto).split() if w not in excluir and w not in STOPWORDS_ES and len(w) > 2)


def _palabras_marca(terminos):
    ex = set()
    for t in terminos:
        ex.update(w for w in _simple(t).split() if len(w) > 2)
    return ex


def ordenar_por_parecido(textos, terminos=()):
    """Orden en que las notas parecidas quedan juntas (hojas de un dendrograma Ward sobre TF-IDF)."""
    n = len(textos)
    if n < 3:
        return list(range(n))
    try:
        from scipy.cluster.hierarchy import linkage, leaves_list
        from sklearn.preprocessing import normalize
        ex = _palabras_marca(terminos)
        docs = [_sin_marca(t, ex) or "vacio" for t in textos]
        X = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit_transform(docs)
        if X.shape[1] > 256 and n > 256:
            from sklearn.decomposition import TruncatedSVD
            X = TruncatedSVD(n_components=128, random_state=0).fit_transform(X)
        else:
            X = X.toarray()
        X = normalize(X)
        return [int(i) for i in leaves_list(linkage(X, method="ward"))]
    except Exception:  # noqa: BLE001
        return sorted(range(n), key=lambda i: _simple(textos[i]))


def construir_prompt_detallado(paquete_items, cliente, aliases, voceros, criterio_key, temas_fijos, permitir_sueltos):
    """Prompt con las rúbricas de API_2_Grill: rol → tono, y subtema preciso y compartido por hecho."""
    es_sector = "sector" in (criterio_key or "").lower() or "gremio" in (criterio_key or "").lower()
    cli = f"CLIENTE: {cliente}"
    if aliases:
        cli += f"\nALIAS (cuentan como el cliente): {', '.join(aliases)}"
    if voceros:
        cli += f"\nVOCEROS (lo que hacen o dicen en su cargo cuenta como del cliente): {', '.join(voceros)}"
    if es_sector:
        regla_tono = (f"TONO (favorabilidad para el sector/gremio '{cliente}'): Positivo si la nota favorece al sector "
                      "(crecimiento, innovación, cifras buenas); Negativo si atribuye crítica, sanción o crisis al sector; "
                      "Neutro si es informativa o ajena. En 'rol' usa gestion/logro para Positivo, critica/afectacion para "
                      "Negativo y referencial para Neutro.")
    else:
        regla_tono = RUBRICA_TONO
    if temas_fijos:
        regla_tema = ("SUBTEMA: elige el EXACTO de esta lista: [" + "; ".join(f'"{t}"' for t in temas_fijos) + "]. "
                      + ("Solo si ninguno corresponde, redacta uno nuevo con estas reglas:\n" + RUBRICA_SUBTEMA
                         if permitir_sueltos else "Usa obligatoriamente uno de la lista."))
    else:
        regla_tema = RUBRICA_SUBTEMA
    bloques = "\n\n".join(f"[ID {it['id']}]\n{it['ctx']}" for it in paquete_items)
    return (
        f"{cli}\n\n{regla_tono}\n\n{regla_tema}\n\n"
        "CONSISTENCIA: las noticias vienen ORDENADAS POR PARECIDO. Antes de clasificar, identifica cuáles cuentan "
        "el MISMO hecho (mismo evento, actores, lugar y momento) y dales EXACTAMENTE el mismo subtema, palabra por "
        "palabra, y el mismo tono. Mismo tema general o misma entidad NO es el mismo hecho.\n\n"
        f"NOTICIAS:\n{bloques}\n\n"
        'Responde SOLO JSON: {"resultados": [{"id": 1, "rol": "gestion|logro|critica|afectacion|equilibrada|referencial", '
        '"tono": "Positivo|Neutro|Negativo", "tema": "subtema"}]} con un objeto por cada ID.'
    )


PROMPT_REVISOR = (
    "Eres revisor de consistencia y precisión de los SUBTEMAS de una clasificación de noticias en español de Colombia.\n"
    "TAREA 1, mismo hecho. Para cada grupo decide si sus filas cuentan el MISMO hecho. Lo son solo si coinciden el "
    "mismo evento, los mismos actores, el mismo lugar y el mismo momento (fecha, edición o cifra). Mismo tema general, "
    "misma entidad o mismo medio NO es el mismo hecho. Nunca fusiones solo porque los subtemas comparten palabras.\n"
    "TAREA 2, subtema preciso. Si es el mismo hecho: todas las filas llevan UN solo subtema (reutiliza el mejor que ya "
    "exista antes de escribir otro) y un solo tono. Si no lo es: déjalas separadas; corrige solo si un subtema es "
    "genérico y le falta el dato que lo distingue (actor, lugar, programa).\n"
    + RUBRICA_SUBTEMA + "\n"
    "TAREA 3, tono del grupo. Solo cuando las filas del mismo hecho traen tonos distintos, elige el que sostiene el "
    "contexto con esta regla:\n" + RUBRICA_TONO + "\n"
    "En 'correcciones' incluye SOLO las filas cuyo subtema o tono cambia (con su subtema y tono finales)."
)


def revisar_consistencia(grupos, items_unicos, rows, tonos, temas, cliente, aliases, voceros, criterio_key,
                         terminos, batch, vocab_dossier):
    """Candidatos (sin IA) de grupos que podrían ser el mismo hecho con subtema/tono distinto → revisor."""
    n = len(grupos)
    if n < 2:
        return 0, 0
    ex = _palabras_marca(terminos)
    rep = [items_unicos[g["rep_idx"]] for g in grupos]
    tit = [_simple(r["titulo"]) for r in rep]
    ctx = [_simple(_contexto_fila(rows, r))[:600] for r in rep]
    sub = [_simple(t) for t in temas]
    u = _Uniones(n, tope=MAX_FILAS_CANDIDATO)
    for a, b in pares_similares(sub, UMBRAL_SUBTEMA):
        if sub[a] != sub[b]:
            u.unir(a, b)
    for a, b in pares_similares(sub, 0.85, scorer="token_set_ratio"):
        if sub[a] != sub[b]:
            u.unir(a, b)
    for a, b in pares_similares(ctx, UMBRAL_CONTEXTO, minimo=MIN_CTX):
        u.unir(a, b)
    for a, b in pares_similares(tit, UMBRAL_TITULO):
        u.unir(a, b)
    try:
        docs = [_sin_marca(r["titulo"] + " " + _contexto_fila(rows, r), ex) or "vacio" for r in rep]
        X = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit_transform(docs)
        S = (X @ X.T).tocoo()
        for a, b, v in sorted(zip(S.row, S.col, S.data), key=lambda t: -t[2]):
            if a < b and v >= UMBRAL_REVISION_TEXTO:
                u.unir(int(a), int(b))
    except ValueError:
        pass

    candidatos = [c for c in u.componentes()
                  if len(c) >= 2 and len({(tonos[i], sub[i]) for i in c}) > 1]
    if not candidatos:
        return 0, 0

    def fila(i):
        r = rep[i]
        return {"id": i, "tono": tonos[i], "subtema": temas[i], "titulo": r["titulo"][:160],
                "contexto": _contexto_fila(rows, r)[:300]}

    cli = f"CLIENTE: {cliente}" + (f" · ALIAS: {', '.join(aliases)}" if aliases else "") + \
          (f" · VOCEROS: {', '.join(voceros)}" if voceros else "")
    paginas = [candidatos[i:i + GRUPOS_POR_REVISION] for i in range(0, len(candidatos), GRUPOS_POR_REVISION)]
    prompts = []
    for pag in paginas:
        datos = [{"grupo": k, "filas": [fila(i) for i in c]} for k, c in enumerate(pag)]
        prompts.append(f"{cli}\n\n{PROMPT_REVISOR}\n\nGRUPOS:\n{json.dumps(datos, ensure_ascii=False)}\n\n"
                       'Responde SOLO JSON: {"grupos": [{"grupo": 0, "mismo_hecho": true, "razon": "una línea"}], '
                       '"correcciones": [{"id": 0, "subtema": "...", "tono": "Positivo|Neutro|Negativo"}]}')
    cambios = 0
    for ini in range(0, len(prompts), max(1, batch)):
        resps = generar_lote_llm(prompts[ini:ini + batch], max_new_tokens=1200, esquema=ESQUEMA_REVISION)
        for pag, resp in zip(paginas[ini:ini + batch], resps):
            data = extraer_json_seguro(resp)
            if not isinstance(data, dict):
                continue
            validos = {i for c in pag for i in c}
            if REVISOR_SOLO_MISMO_HECHO:
                confirmados = set()
                for gr in data.get("grupos") or []:
                    try:
                        if isinstance(gr, dict) and gr.get("mismo_hecho") is True and 0 <= int(gr.get("grupo")) < len(pag):
                            confirmados.update(pag[int(gr.get("grupo"))])
                    except Exception:  # noqa: BLE001
                        pass
                validos &= confirmados
            for cor in data.get("correcciones") or []:
                try:
                    i = int(cor.get("id"))
                except Exception:  # noqa: BLE001
                    continue
                if i not in validos:
                    continue
                nuevo_sub = limpiar_tema(str(cor.get("subtema") or temas[i]), vocab_dossier)
                nuevo_tono = normalizar_tono_salida(cor.get("tono") or tonos[i])
                if 3 <= len(nuevo_sub.split()) <= 9 and (nuevo_sub != temas[i] or nuevo_tono != tonos[i]):
                    temas[i], tonos[i] = nuevo_sub, nuevo_tono
                    cambios += 1
    return len(candidatos), cambios


def unificar_forma_subtemas(rows):
    """Mismo rótulo con otras mayúsculas o tildes = el mismo subtema (gana la forma más repetida)."""
    vivas = [r for r in rows if not r.get("is_duplicate") and str(r.get("Subtema_IA") or "").strip() not in ("", "-")]
    formas = {}
    for r in vivas:
        s = str(r["Subtema_IA"]).strip()
        formas.setdefault(_simple(s), Counter())[s] += 1
    cambios = 0
    for r in vivas:
        s = str(r["Subtema_IA"]).strip()
        c = formas[_simple(s)]
        if len(c) > 1:
            gan = max(c.items(), key=lambda kv: (kv[1], sum(ch in "áéíóúñ" for ch in kv[0].lower()), -len(kv[0])))[0]
            if s != gan:
                r["Subtema_IA"] = gan
                cambios += 1
    return cambios


def pases_finales_repo(rows, cliente, aliases):
    """Pases deterministas del repositorio sobre las filas ya etiquetadas."""
    km = pipeline.KEY_MAP
    hechos = {}
    pases = []
    if _ATT is not None:
        if hasattr(_ATT, "unificar_misma_nota_final"):
            pases.append(("misma nota", lambda: _ATT.unificar_misma_nota_final(rows, km)))
        if hasattr(_ATT, "unificar_variantes_final_filas"):
            pases.append(("variantes del rótulo", lambda: _ATT.unificar_variantes_final_filas(rows, km, cliente, aliases)))
    pases.append(("mayúsculas y tildes", lambda: unificar_forma_subtemas(rows)))
    for nombre, fn in pases:
        try:
            hechos[nombre] = int(fn() or 0)
        except Exception as e:  # noqa: BLE001
            _ESTADO["avisos"].append(f"Pase final «{nombre}» omitido ({type(e).__name__}).")
    return hechos

# ==============================================================================
# INTERFAZ HTML (misma para modelo abierto y Haiku)
# ==============================================================================
_PLANTILLA_HTML = r"""
<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8" />
<link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap" rel="stylesheet">
<style>
  :root {
    --bg: #f4f6fb; --surface: #ffffff; --surface-2: #f8fafc; --border: #e2e8f0; --border-strong: #cbd5e1;
    --text: #0f172a; --text-2: #475569; --muted: #64748b; --brand: #2563eb; --brand-dark: #1d4ed8;
    --brand-soft: #eff6ff; --accent: #0d9488; --pos: #059669; --pos-bg: #ecfdf5; --neu: #475569;
    --neu-bg: #f1f5f9; --neg: #dc2626; --neg-bg: #fef2f2; --warn: #b45309; --warn-bg: #fffbeb; --radius: 16px;
  }
  * { box-sizing: border-box; font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif; }
  body { margin: 0; padding: 10px; background: var(--bg); color: var(--text); -webkit-font-smoothing: antialiased; }
  .wrap { max-width: 1040px; margin: 0 auto; }

  .hero { background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 60%, #0f766e 100%); color: #fff; border-radius: 16px;
    padding: 12px 18px; margin-bottom: 10px; box-shadow: 0 8px 20px rgba(15,23,42,.12); }
  .hero-top { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px 14px; }
  .hero-eyebrow { display: inline-flex; align-items: center; gap: 6px; font-size: 11px; font-weight: 700; text-transform: uppercase;
    letter-spacing: .1em; background: rgba(255,255,255,.14); padding: 3px 9px; border-radius: 999px; margin-bottom: 5px; }
  .hero h1 { margin: 0; font-size: 17px; font-weight: 800; letter-spacing: -.02em; color: #FFFFFF !important; }
  .hero p { margin: 4px 0 0; font-size: 12px; color: rgba(255,255,255,.78); line-height: 1.4; }
  .badges { display: flex; gap: 6px; flex-wrap: wrap; }
  .badge { font-size: 11px; font-weight: 600; padding: 4px 10px; border-radius: 999px; white-space: nowrap; }
  .badge-ok { background: rgba(16,185,129,.22); color: #d1fae5; border: 1px solid rgba(110,231,183,.4); }
  .badge-warn { background: rgba(245,158,11,.25); color: #fef3c7; border: 1px solid rgba(252,211,77,.45); }
  .motor { margin-top: 8px; background: rgba(255,255,255,.10); border: 1px solid rgba(255,255,255,.18); border-radius: 10px; padding: 6px 11px; }
  .motor-line { display: flex; align-items: center; gap: 9px; font-size: 12.5px; font-weight: 600; color: #e2e8f0; }
  .motor-dot { width: 9px; height: 9px; border-radius: 50%; background: #fbbf24; flex-shrink: 0; animation: pulseW 1.4s infinite; }
  .motor-dot.ok { background: #34d399; animation: none; }
  .motor-dot.err { background: #f87171; animation: none; }
  @keyframes pulseW { 0% { opacity: 1; } 50% { opacity: .35; } 100% { opacity: 1; } }
  .motor-bar { height: 5px; border-radius: 999px; background: rgba(255,255,255,.15); margin-top: 7px; overflow: hidden; display: none; }
  .motor-bar div { height: 100%; width: 0%; background: linear-gradient(90deg, #60a5fa, #34d399); transition: width .4s ease; }
  .motor-bar.indet div { width: 35% !important; animation: indet 1.3s ease-in-out infinite; }
  @keyframes indet { 0% { margin-left: -35%; } 100% { margin-left: 100%; } }

  .grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
  @media (max-width: 780px) { .grid-2 { grid-template-columns: 1fr; } .badges { align-items: flex-start; } }
  .card { background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius); padding: 13px 16px;
    margin-bottom: 10px; box-shadow: 0 2px 8px rgba(15,23,42,.03); }
  .step-hdr { display: flex; align-items: center; gap: 9px; margin-bottom: 8px; }
  .step-num { width: 24px; height: 24px; border-radius: 8px; background: var(--brand-soft); color: var(--brand); font-weight: 800;
    font-size: 13px; display: flex; align-items: center; justify-content: center; border: 1px solid #bfdbfe; flex-shrink: 0; }
  .step-hdr h2 { margin: 0; font-size: 14px; font-weight: 700; color: var(--text); }
  .step-hdr span { font-size: 11.5px; color: var(--muted); margin-left: 6px; font-weight: 500; }

  .dropzone { border: 2px dashed var(--border-strong); border-radius: 12px; padding: 12px 12px; text-align: center; cursor: pointer;
    background: var(--surface-2); transition: all .18s ease; }
  .dropzone:hover, .dropzone.dragover { border-color: var(--brand); background: var(--brand-soft); }
  .dz-icon { font-size: 20px; margin-bottom: 2px; }
  .dz-title { font-size: 13.5px; font-weight: 600; color: var(--text); }
  .dz-title strong { color: var(--brand); }
  .dz-sub { font-size: 11.5px; color: var(--muted); margin-top: 3px; }
  .file-pill { display: none; margin-top: 8px; padding: 6px 10px; border-radius: 10px; background: var(--pos-bg);
    border: 1px solid #a7f3d0; color: var(--pos); font-size: 12.5px; font-weight: 600; }

  .mode-group { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
  .mode-opt { border: 1.5px solid var(--border); border-radius: 10px; padding: 7px 10px; cursor: pointer; background: var(--surface-2); transition: all .15s; }
  .mode-opt.selected { border-color: var(--brand); background: var(--brand-soft); }
  .mode-opt .m-title { font-size: 12.5px; font-weight: 700; color: var(--text); }
  .mode-opt .m-desc { font-size: 10.5px; color: var(--muted); margin-top: 2px; line-height: 1.3; }

  label.lbl { display: block; font-size: 11.5px; font-weight: 700; color: #334155; margin: 8px 0 4px; }
  .hint { font-size: 11px; color: var(--muted); font-weight: 400; margin-left: 4px; }
  input[type="text"], input[type="number"], input[type="password"], textarea, select { width: 100%; background: var(--surface-2); color: var(--text);
    border: 1px solid var(--border-strong); border-radius: 9px; padding: 7px 10px; font-size: 12.5px; outline: none;
    transition: border-color .18s, box-shadow .18s, background .18s; }
  input:focus, textarea:focus, select:focus { border-color: var(--brand); background: #fff; box-shadow: 0 0 0 3px rgba(37,99,235,.12); }
  textarea { resize: vertical; min-height: 40px; line-height: 1.4; }

  .checks-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; margin-top: 10px; }
  @media (max-width: 780px) { .checks-grid { grid-template-columns: 1fr 1fr; } }
  .chk-card { display: flex; align-items: flex-start; gap: 8px; padding: 7px 9px; background: var(--surface-2);
    border: 1px solid var(--border); border-radius: 10px; cursor: pointer; font-size: 12px; color: #334155; }
  .chk-card input { width: 16px; height: 16px; accent-color: var(--brand); margin-top: 2px; cursor: pointer; flex-shrink: 0; }
  .chk-card strong { display: block; color: var(--text); font-size: 12.2px; }
  .chk-card small { color: var(--muted); font-size: 11px; line-height: 1.3; display: block; margin-top: 1px; }

  details.adv { margin-top: 10px; background: var(--surface-2); border: 1px solid var(--border); border-radius: 10px; padding: 7px 12px; }
  details.adv summary { font-size: 12.5px; font-weight: 700; color: var(--text-2); cursor: pointer; }

  .btn-primary { margin-top: 10px; width: 100%; border: none; border-radius: 11px; padding: 11px 20px;
    background: linear-gradient(135deg, #2563eb 0%, #0d9488 100%); color: #fff; font-size: 14.5px; font-weight: 700; cursor: pointer;
    box-shadow: 0 6px 18px rgba(37,99,235,.25); transition: transform .1s, opacity .2s; }
  .btn-primary:hover:not(:disabled) { opacity: .94; }
  .btn-primary:active:not(:disabled) { transform: scale(.992); }
  .btn-primary:disabled { opacity: .45; cursor: not-allowed; box-shadow: none; }
  .run-row { display: flex; gap: 10px; align-items: flex-end; margin-top: 10px; }
  .run-row .btn-primary { margin-top: 0; flex: 1; }
  .clave-proc { width: 280px; flex-shrink: 0; }
  .clave-proc .lbl { margin-top: 0; }
  .clave-proc input { padding: 11px 12px; }
  .btn-sec { border: 1.5px solid var(--border-strong); background: #fff; color: var(--text-2); border-radius: 11px;
    padding: 11px 16px; font-size: 13.5px; font-weight: 700; cursor: pointer; white-space: nowrap; }
  .btn-sec:hover:not(:disabled) { border-color: var(--brand); color: var(--brand-dark); }
  .btn-sec:disabled { opacity: .45; cursor: not-allowed; }
  .alert-ok { display: none; margin-top: 10px; padding: 10px 14px; border-radius: 11px; background: var(--pos-bg);
    border: 1px solid #a7f3d0; color: #065f46; font-size: 12.5px; font-weight: 600; }
  .btn-note { font-size: 11px; color: var(--muted); text-align: center; margin-top: 5px; }
  .btn-note:empty { display: none; }

  .progress-panel { display: none; margin-top: 10px; background: #fff; border: 1px solid #bfdbfe; border-radius: 14px;
    padding: 11px 14px; box-shadow: 0 4px 16px rgba(37,99,235,.07); }
  .prog-top { display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; gap: 10px; }
  .prog-status { display: flex; align-items: center; gap: 8px; font-weight: 700; font-size: 13.5px; color: var(--text); }
  .pulse { width: 9px; height: 9px; border-radius: 50%; background: var(--brand); animation: pulseAnim 1.5s infinite; flex-shrink: 0; }
  .pulse.done { background: var(--pos); animation: none; }
  @keyframes pulseAnim { 0% { box-shadow: 0 0 0 0 rgba(37,99,235,.45); } 70% { box-shadow: 0 0 0 9px rgba(37,99,235,0); } 100% { box-shadow: 0 0 0 0 rgba(37,99,235,0); } }
  .prog-clock { font-size: 12px; font-weight: 700; color: var(--brand); background: var(--brand-soft); padding: 3px 10px; border-radius: 999px; font-variant-numeric: tabular-nums; }
  .stepper { display: grid; grid-template-columns: repeat(5, 1fr); gap: 6px; margin-bottom: 8px; }
  @media (max-width: 640px) { .stepper { grid-template-columns: repeat(2, 1fr); } }
  .st-item { font-size: 10.5px; font-weight: 700; text-align: center; padding: 4px 6px; border-radius: 8px; background: #f1f5f9; color: #64748b; border: 1px solid transparent; }
  .st-item.active { background: var(--brand-soft); color: var(--brand-dark); border-color: #93c5fd; }
  .st-item.done { background: var(--pos-bg); color: var(--pos); border-color: #86efac; }
  .bar-bg { width: 100%; height: 8px; background: #e2e8f0; border-radius: 999px; overflow: hidden; }
  .bar-fill { height: 100%; width: 0%; background: linear-gradient(90deg, #2563eb, #0d9488); transition: width .25s ease; }
  .bar-sub-fill { height: 100%; width: 0%; background: linear-gradient(90deg, #6366f1, #0ea5e9); transition: width .25s ease; }
  .bar-meta { display: flex; justify-content: space-between; font-size: 11.5px; color: var(--muted); margin-top: 5px; font-weight: 600; gap: 10px; }
  .sub-box { margin-top: 8px; padding-top: 8px; border-top: 1px dashed var(--border); display: none; }

  .alert-err { display: none; margin-top: 12px; padding: 11px 14px; border-radius: 11px; background: var(--neg-bg);
    border: 1px solid #fecaca; color: #b91c1c; font-size: 13px; font-weight: 500; }
  .alert-err small { display: block; color: #991b1b; opacity: .75; margin-top: 4px; font-size: 11.5px; }
  .alert-warn { display: none; margin: 0 0 10px; padding: 10px 14px; border-radius: 11px; background: var(--warn-bg);
    border: 1px solid #fde68a; color: var(--warn); font-size: 12.5px; font-weight: 500; }

  .results-wrap { display: none; border: 1.5px solid #86efac; }
  .dl-hero { display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 10px;
    background: linear-gradient(135deg, #ecfdf5, #f0fdfa); border: 1px solid #a7f3d0; border-radius: 12px; padding: 10px 12px; margin-bottom: 10px; }
  .dl-info { font-size: 12.5px; color: #065f46; font-weight: 600; min-width: 0; }
  .dl-info b { display: block; font-size: 13.5px; color: #064e3b; word-break: break-all; }
  .dl-info small { font-weight: 500; color: #047857; }
  .dl-bar { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  .btn-dl { display: inline-flex; align-items: center; gap: 8px; text-decoration: none; background: linear-gradient(135deg, #059669, #10b981);
    color: #fff; padding: 12px 22px; border-radius: 11px; font-size: 15px; font-weight: 800; box-shadow: 0 6px 16px rgba(5,150,105,.3);
    animation: latido 1.6s ease-in-out 3; }
  .btn-dl:hover { filter: brightness(1.06); }
  @keyframes latido { 0%,100% { transform: scale(1); } 50% { transform: scale(1.04); } }
  .btn-dl-sec { background: #fff; color: var(--brand-dark); border: 1px solid #bfdbfe; padding: 10px 14px; border-radius: 11px;
    font-size: 12.5px; font-weight: 700; cursor: pointer; }
  .res-row { display: grid; grid-template-columns: 1.25fr 1fr; gap: 10px; }
  @media (max-width: 780px) { .res-row { grid-template-columns: 1fr; } }
  .kpi-grid { display: grid; grid-template-columns: repeat(5, 1fr); gap: 6px; }
  .kpi { background: var(--surface-2); border: 1px solid var(--border); border-radius: 10px; padding: 7px 4px; text-align: center; }
  .kpi .v { font-size: 18px; font-weight: 800; color: var(--text); letter-spacing: -.02em; }
  .kpi .l { font-size: 9.5px; font-weight: 700; color: var(--muted); text-transform: uppercase; letter-spacing: .04em; margin-top: 1px; }
  .tone-bar-wrap { background: var(--surface-2); border: 1px solid var(--border); border-radius: 10px; padding: 8px 11px; }
  .tone-bar { display: flex; height: 10px; border-radius: 999px; overflow: hidden; background: #e2e8f0; gap: 2px; margin: 6px 0; }
  .tone-legend { display: flex; gap: 12px; flex-wrap: wrap; font-size: 11.5px; font-weight: 600; color: var(--text-2); }
  .dot-c { display: inline-block; width: 9px; height: 9px; border-radius: 3px; margin-right: 4px; }
  .cost-line { font-size: 11.5px; color: var(--text-2); margin-top: 8px; }
  .chips-wrap { display: flex; flex-wrap: wrap; gap: 5px; margin-top: 8px; }
  .chip { display: inline-flex; align-items: center; gap: 5px; background: var(--surface-2); border: 1px solid var(--border);
    border-radius: 8px; padding: 3px 8px; font-size: 11.5px; font-weight: 600; color: var(--text); }
  .chip b { background: var(--brand-soft); color: var(--brand-dark); padding: 0 6px; border-radius: 5px; font-size: 10.5px; }
</style>
</head>
<body>
<div class="wrap">
  <div class="hero">
    <div class="hero-top">
      <div style="flex:1; min-width:280px;">
        <div class="hero-eyebrow">__EYEBROW__</div><h1>📰 Limpieza, Duplicados y Clasificación</h1>
        <p>__DESC__</p>
      </div>
      <div class="badges">
        <div class="badge __BADGE_CLS__">__BADGE_TXT__</div>
        <div class="badge badge-ok">🗺️ Hojas Regiones + Internet</div>
      </div>
    </div>
    <div class="motor">
      <div class="motor-line"><span class="motor-dot" id="motorDot"></span><span id="motorTxt">Consultando __MOTOR__…</span></div>
      <div class="motor-bar" id="motorBar"><div id="motorFill"></div></div>
    </div>
  </div>

  <div class="grid-2">
    <div class="card">
      <div class="step-hdr">
        <div class="step-num">1</div>
        <div><h2>Archivo .xlsx</h2></div>
      </div>
      <div class="dropzone" id="dropzone">
        <input type="file" id="fileInput" accept=".xlsx" style="display:none" />
        <div class="dz-icon">📂</div>
        <div class="dz-title">Arrastra tu archivo <strong>.xlsx</strong> o <strong>haz clic para buscar</strong></div>
              </div>
      <div class="file-pill" id="fileInfo"></div>
      <div id="estructuraBox" style="display:none;">
        <div class="mode-group" style="margin-top:8px;">
          <div class="mode-opt selected" id="modeEstandar" onclick="seleccionarModo('estandar')">
            <div class="m-title">📋 Dossier Estándar</div>
            <div class="m-desc">Normaliza Medio, Región, CPE, Links, Duplicados, Contexto, texto y Audio.</div>
          </div>
          <div class="mode-opt" id="modePersonalizado" onclick="seleccionarModo('personalizado')">
            <div class="m-title">🗂 Conservar Columnas</div>
            <div class="m-desc">Mantiene tus columnas originales (incluyendo Región mapeada) + clasificación.</div>
          </div>
        </div>
        <div class="grid-2" style="gap:8px;">
          <div><label class="lbl">Columna de Título</label><select id="colTitulo"></select></div>
          <div><label class="lbl">Columna de Cuerpo / Resumen</label><select id="colResumen"></select></div>
        </div>
      </div>
    </div>

    <div class="card">
      <div class="step-hdr">
        <div class="step-num">2</div>
        <div><h2>Cliente, Alias y Voceros</h2></div>
      </div>
      <label class="lbl" style="margin-top:0;">Marca o Cliente Principal *</label>
      <input type="text" id="cliente" placeholder="Ej: Bancolombia, Ecopetrol, Alcaldía, Universidad..." />
      <label class="lbl">Alias o Variaciones <span class="hint">(separados por coma, punto y coma o línea)</span></label>
      <textarea id="aliases" placeholder="Ej: siglas, nombres cortos o variaciones atribuibles al cliente"></textarea>
      <label class="lbl">Voceros Oficiales <span class="hint">(opcional, separados por coma o línea)</span></label>
      <textarea id="voceros" placeholder="Ej: nombre y apellido de voceros o directivos"></textarea>
    </div>
  </div>

  <div class="card">
    <div class="step-hdr">
      <div class="step-num">3</div>
      <div><h2>__MOTOR__ · Tono y Temas<span>es-CO · sin temas predeterminados</span></h2></div>
    </div>
    <div class="grid-2">
      <div>
        <label class="lbl" style="margin-top:0;">__ETIQUETA_MODELO__</label>
        <select id="modelo" onchange="cambiarModelo()">__OPCIONES_MODELO__</select>
      </div>
      <div>
        <label class="lbl" style="margin-top:0;">Criterio Reputacional del Tono</label>
        <select id="criterio">
          <option value="Aspectual estricto (recomendado)" selected>Aspectual estricto (recomendado: solo crítica/logro directo al cliente)</option>
          <option value="Favorabilidad del sector (para gremios)">Favorabilidad del sector (para gremios, cámaras y asociaciones)</option>
        </select>
      </div>
    </div>
    <label class="lbl">Temas Predefinidos <span class="hint">(opcional — vacío = descubrimiento automático)</span></label>
    <textarea id="temasPre" style="min-height:40px;" rows="2" placeholder="Vacío = la IA genera los subtemas. O escribe uno por línea."></textarea>
    <div class="checks-grid">
          <label class="chk-card"><input type="checkbox" id="permitirSueltos" checked /><div><strong>Permitir temas sueltos</strong><small>Prioriza precisión si una nota no encaja en listas o top.</small></div></label>
          <label class="chk-card"><input type="checkbox" id="incluirTema" /><div><strong>Generar columna Tema_IA</strong><small>Añade categoría macro además de Tono_IA y Subtema_IA.</small></div></label>
          <label class="chk-card"><input type="checkbox" id="incluirProminencia" /><div><strong>Columna Prominencia</strong><small>Métrica Exclusiva, Compartida o Referencial.</small></div></label>
          <label class="chk-card"><input type="checkbox" id="formatoBoletin" /><div><strong>Formato Boletín</strong><small>Incluye FECHA INFORME, HORA B Bogotá y orden oficial.</small></div></label>
    </div>

    <details class="adv">
      <summary>⚙️ Ajustes avanzados (velocidad y hojas de Google Sheets)</summary>
      <div class="grid-2" style="margin-top:10px;">
        <div style="display:grid; grid-template-columns:1fr 1fr 1fr; gap:8px;">
          <div><label class="lbl">Máx. Subtemas</label><input type="number" id="maxTemas" value="25" min="3" max="60" /></div>
          <div><label class="lbl">Notas / Prompt</label>
            <select id="notasPorPaquete">__OPCIONES_NOTAS__</select></div>
          <div><label class="lbl">En paralelo</label><select id="batchSize">__OPCIONES_LOTE__</select></div>
        </div>
        <div><label class="lbl">URL CSV Hoja de IDs ya analizados <span class="hint">(opcional)</span></label>
          <input type="text" id="analizadasUrl" placeholder="Vacío = procesar todas las filas del archivo" /></div>
      </div>
      <div class="grid-2" style="margin-top:4px;">
        <div><label class="lbl">Hoja Regiones (Google Sheets)</label><input type="text" id="regionesUrl" value="__URL_REGIONES__" /></div>
        <div><label class="lbl">Hoja Internet (Google Sheets)</label><input type="text" id="internetUrl" value="__URL_INTERNET__" /></div>
      </div>
    </details>

    <div class="run-row">__CAMPO_CLAVE__
    <button class="btn-primary" id="btnProcesar" disabled onclick="iniciarProcesamiento()">🚀 Ejecutar limpieza y clasificación</button>
    <button class="btn-sec" id="btnNuevo" onclick="nuevoCliente()" title="Borra el archivo, los campos del cliente y el resultado">🧹 Nuevo cliente</button>
    </div>
    <div class="btn-note" id="btnNote">Sube un archivo .xlsx para empezar</div>

    <div class="progress-panel" id="progressWrap">
      <div class="prog-top">
        <div class="prog-status"><span class="pulse" id="progPulse"></span><span id="progressText">Iniciando...</span></div>
        <div style="display:flex; gap:8px; align-items:center;">
          <span class="prog-clock" id="elapsedClock">⏱ 00:00</span>
          <span style="font-size:12.5px; font-weight:800; color:var(--text);" id="progressPctLbl">0%</span>
        </div>
      </div>
      <div class="stepper">
        <div class="st-item" id="step1">1. __PASO1__</div>
        <div class="st-item" id="step2">2. Región y Dups</div>
        <div class="st-item" id="step3">3. Clasificación</div>
        <div class="st-item" id="step4">4. Tildes es-CO</div>
        <div class="st-item" id="step5">5. Excel Final</div>
      </div>
      <div class="bar-bg"><div class="bar-fill" id="progressFill"></div></div>
      <div class="sub-box" id="subProgressBox">
        <div class="bar-meta" style="margin-bottom:4px; margin-top:0;"><span id="subProgressText">Detalle...</span><span id="subProgressPctLbl">0%</span></div>
        <div class="bar-bg" style="height:7px;"><div class="bar-sub-fill" id="subProgressFill"></div></div>
      </div>
    </div>
    <div class="alert-err" id="alertErr"></div>
    <div class="alert-ok" id="alertOk"></div>
  </div>

  <div class="card results-wrap" id="resultsCard">
    <div class="dl-hero">
      <div class="dl-info">✅ Listo · <span id="resumenSubtitulo"></span><b id="dlNombre"></b><small>Si el botón verde no descarga, usa «Descargar vía Colab».</small></div>
      <div class="dl-bar" id="downloadContainer"></div>
    </div>
    <div class="alert-warn" id="alertWarn"></div>
    <div class="res-row">
      <div class="kpi-grid">
        <div class="kpi"><div class="v" id="kpiTotal">0</div><div class="l">Filas</div></div>
        <div class="kpi"><div class="v" style="color:var(--brand)" id="kpiUnicas">0</div><div class="l">Únicas</div></div>
        <div class="kpi"><div class="v" style="color:#d97706" id="kpiDups">0</div><div class="l">Duplicadas</div></div>
        <div class="kpi"><div class="v" style="color:var(--pos)" id="kpiRegiones">0</div><div class="l">Con región</div></div>
        <div class="kpi"><div class="v" style="color:var(--accent)" id="kpiTemas">0</div><div class="l">Subtemas</div></div>
      </div>
      <div class="tone-bar-wrap">
        <div style="font-size:11.5px; font-weight:700; color:var(--text-2);">Tono (noticias únicas)</div>
        <div class="tone-bar" id="toneBar"></div>
        <div class="tone-legend" id="toneLegend"></div>
      </div>
    </div>
    <div class="cost-line" id="costLine"></div>
    <div class="chips-wrap" id="temasChips"></div>
  </div>
</div>

<script>
  const PFX = '__PFX__';
  const cb = (n) => 'cb_' + n + '_' + PFX;
  const $ = (id) => document.getElementById(id);
  const dropzone = $('dropzone'), fileInput = $('fileInput'), btnProcesar = $('btnProcesar');
  let archivoListo = false, modoEstructura = 'estandar';
  let timerInterval = null, timerStart = 0, procesando = false, sondeo = null, motorListo = false;

  async function llamar(nombre, args) {
    const r = await google.colab.kernel.invokeFunction(cb(nombre), args || [], {});
    return r.data['application/json'];
  }
  function escHtml(s) { return String(s || '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;'); }
  function mmss(s) { return String(Math.floor(s / 60)).padStart(2, '0') + ':' + String(s % 60).padStart(2, '0'); }

  // ---------- estado del modelo (se consulta mientras el kernel está libre) ----------
  function pintarMotor(d) {
    const dot = $('motorDot'), bar = $('motorBar');
    dot.className = 'motor-dot' + (d.error ? ' err' : (d.listo ? ' ok' : ''));
    $('motorTxt').textContent = d.error ? ('⚠️ ' + d.error) : (d.msg || 'Preparando…');
    motorListo = !!d.listo;
    if (d.listo || d.error) { bar.style.display = 'none'; }
    else {
      bar.style.display = 'block';
      if (d.pct === null || d.pct === undefined) { bar.classList.add('indet'); }
      else { bar.classList.remove('indet'); $('motorFill').style.width = d.pct + '%'; }
    }
    actualizarNota();
  }
  async function consultarMotor() {
    sondeo = null;
    if (procesando) { sondeo = setTimeout(consultarMotor, 1500); return; }
    try {
      const d = await llamar('estado_motor');
      pintarMotor(d);
      if (!d.listo && !d.error) sondeo = setTimeout(consultarMotor, 900);
    } catch (e) { sondeo = setTimeout(consultarMotor, 2500); }
  }
  async function cambiarModelo() {
    try { pintarMotor(await llamar('precargar', [$('modelo').value])); } catch (e) {}
    if (!sondeo) consultarMotor();
  }
  function actualizarNota() {
    const n = $('btnNote');
    if (procesando) { n.textContent = ''; return; }
    if (!archivoListo) n.textContent = 'Sube un archivo .xlsx para empezar';
    else if (!motorListo) n.textContent = 'Puedes ejecutar ya: la limpieza arranca y la clasificación espera a que el modelo termine de cargar';
    else n.textContent = '';
  }

  // ---------- formulario ----------
  function seleccionarModo(m) {
    modoEstructura = m;
    $('modeEstandar').classList.toggle('selected', m === 'estandar');
    $('modePersonalizado').classList.toggle('selected', m === 'personalizado');
  }
  function iniciarReloj() {
    timerStart = Date.now();
    if (timerInterval) clearInterval(timerInterval);
    timerInterval = setInterval(() => { $('elapsedClock').textContent = '⏱ ' + mmss(Math.floor((Date.now() - timerStart) / 1000)); }, 500);
  }
  function detenerReloj() { if (timerInterval) { clearInterval(timerInterval); timerInterval = null; } }

  dropzone.addEventListener('click', () => fileInput.click());
  dropzone.addEventListener('dragover', (e) => { e.preventDefault(); dropzone.classList.add('dragover'); });
  dropzone.addEventListener('dragleave', () => dropzone.classList.remove('dragover'));
  dropzone.addEventListener('drop', (e) => { e.preventDefault(); dropzone.classList.remove('dragover'); if (e.dataTransfer.files.length) manejarArchivo(e.dataTransfer.files[0]); });
  fileInput.addEventListener('change', (e) => { if (e.target.files.length) manejarArchivo(e.target.files[0]); });

  function mostrarError(msg, detalle) {
    const el = $('alertErr');
    el.innerHTML = '⚠️ ' + escHtml(msg) + (detalle ? '<small>' + escHtml(detalle) + '</small>' : '');
    el.style.display = 'block';
  }
  function limpiarError() { $('alertErr').style.display = 'none'; }

  window.actualizarProgreso = function(info) {
    $('progressWrap').style.display = 'block';
    $('progressFill').style.width = info.pct + '%';
    $('progressText').textContent = info.msg;
    $('progressPctLbl').textContent = info.pct + '%';
    $('progPulse').classList.toggle('done', info.pct === 100);
    for (let i = 1; i <= 5; i++) {
      const el = $('step' + i);
      el.classList.remove('active', 'done');
      if (i < info.fase || info.pct === 100) el.classList.add('done');
      else if (i === info.fase) el.classList.add('active');
    }
    const subBox = $('subProgressBox');
    if (info.sub_pct !== null && info.sub_pct !== undefined) {
      subBox.style.display = 'block';
      $('subProgressFill').style.width = info.sub_pct + '%';
      $('subProgressText').textContent = info.sub_msg || '';
      $('subProgressPctLbl').textContent = info.sub_pct + '%';
    } else { subBox.style.display = 'none'; }
  };

  // ---------- después de descargar: se borra el resultado ----------
  function limpiarResultadoUI() {
    $('resultsCard').style.display = 'none';
    $('downloadContainer').innerHTML = '';   // suelta el Excel (base64) que guardaba el botón
    $('temasChips').innerHTML = '';
    $('alertWarn').style.display = 'none';
    $('progressWrap').style.display = 'none';
  }
  function mostrarOk(html) { const el = $('alertOk'); el.innerHTML = html; el.style.display = html ? 'block' : 'none'; }
  function trasDescarga(desdeColab) {
    setTimeout(async () => {
      limpiarResultadoUI();
      try { await llamar('limpiar_resultado', [!!desdeColab]); } catch (e) {}
      mostrarOk('✅ Excel descargado. El resultado se borró de la pantalla y se borra de Colab en un minuto. ' +
        'Para otro cliente pulsa «🧹 Nuevo cliente».' +
        (desdeColab ? '' : ' <a href="#" onclick="descargarViaColab(); return false;">¿No se descargó? Descargar vía Colab</a>'));
    }, 1500);
  }
  async function descargarViaColab() {
    try {
      const r = await llamar('descargar_colab');
      if (r && r.ok) trasDescarga(true); else mostrarError((r && r.error) || 'No se pudo iniciar la descarga directa.');
    } catch (err) { mostrarError('No se pudo iniciar la descarga directa: ' + err); }
  }

  // ---------- nuevo cliente: borra archivo, campos y resultado ----------
  async function nuevoCliente() {
    if (procesando) return;
    fileInput.value = '';
    $('fileInfo').style.display = 'none'; $('fileInfo').textContent = '';
    $('estructuraBox').style.display = 'none';
    $('colTitulo').innerHTML = ''; $('colResumen').innerHTML = '';
    ['cliente', 'aliases', 'voceros', 'temasPre', 'analizadasUrl', 'claveProceso'].forEach(id => { if ($(id)) $(id).value = ''; });
    $('permitirSueltos').checked = true;
    ['incluirTema', 'incluirProminencia', 'formatoBoletin'].forEach(id => { $(id).checked = false; });
    seleccionarModo('estandar');
    archivoListo = false; btnProcesar.disabled = true;
    limpiarResultadoUI(); limpiarError(); mostrarOk('');
    try { await llamar('nuevo_cliente'); } catch (e) {}
    actualizarNota();
    window.scrollTo({ top: 0, behavior: 'smooth' });
  }

  async function manejarArchivo(file) {
    limpiarError(); mostrarOk('');
    if (!file.name.toLowerCase().endsWith('.xlsx')) { mostrarError('Selecciona un archivo con extensión .xlsx'); return; }
    const infoEl = $('fileInfo');
    infoEl.style.display = 'block';
    infoEl.textContent = '⏳ Analizando estructura de ' + file.name + '...';
    const reader = new FileReader();
    reader.onload = async (ev) => {
      try {
        const data = await llamar('cargar_excel', [file.name, ev.target.result]);
        if (!data.ok) { mostrarError(data.error); infoEl.style.display = 'none'; return; }
        seleccionarModo(data.modo_sugerido || 'estandar');
        const modoLbl = data.modo_sugerido === 'estandar' ? 'Dossier estándar detectado' : 'Tabla personalizada detectada';
        infoEl.textContent = '✅ ' + file.name + ' · ' + data.filas + ' filas · ' + data.columnas.length + ' columnas (' + modoLbl + ')';
        const selT = $('colTitulo'), selR = $('colResumen');
        selT.innerHTML = ''; selR.innerHTML = '';
        data.columnas.forEach(c => { selT.add(new Option(c, c, false, c === data.col_titulo)); selR.add(new Option(c, c, false, c === data.col_resumen)); });
        $('estructuraBox').style.display = 'block';
        archivoListo = true;
        btnProcesar.disabled = false;
        actualizarNota();
      } catch (err) { infoEl.style.display = 'none'; mostrarError('Error comunicando con Colab: ' + err); }
    };
    reader.readAsDataURL(file);
  }

  async function iniciarProcesamiento() {
    limpiarError(); mostrarOk('');
    if (!archivoListo) { mostrarError('Primero sube un archivo .xlsx.'); return; }
    const cliente = $('cliente').value.trim();
    if (!cliente) { mostrarError('Debes ingresar el nombre de la Marca o Cliente Principal.'); $('cliente').focus(); return; }
    const campoClave = $('claveProceso');
    if (campoClave && !campoClave.value) { mostrarError('Escribe la contraseña para procesar.'); campoClave.focus(); return; }
    btnProcesar.disabled = true; $('btnNuevo').disabled = true;
    procesando = true;
    actualizarNota();
    $('resultsCard').style.display = 'none';
    iniciarReloj();
    window.actualizarProgreso({ pct: 2, msg: 'Iniciando…', fase: 1, sub_pct: 5, sub_msg: 'Preparando configuración' });
    const config = {
      modelo: $('modelo').value, modo_estructura: modoEstructura,
      col_titulo: $('colTitulo').value, col_resumen: $('colResumen').value,
      cliente: cliente, aliases: $('aliases').value, voceros: $('voceros').value,
      temas_preestablecidos: $('temasPre').value, criterio: $('criterio').value,
      permitir_sueltos: $('permitirSueltos').checked, incluir_tema: $('incluirTema').checked,
      incluir_prominencia: $('incluirProminencia').checked, formato_boletin: $('formatoBoletin').checked,
      max_temas: parseInt($('maxTemas').value || '25', 10),
      notas_por_paquete: parseInt($('notasPorPaquete').value || '__NOTAS_DEFECTO__', 10),
      batch_size: parseInt($('batchSize').value || '8', 10),
      contrasena: campoClave ? campoClave.value : '',
      analizadas_url: $('analizadasUrl').value, regiones_url: $('regionesUrl').value, internet_url: $('internetUrl').value,
    };
    let data = null;
    try { data = await llamar('procesar_noticias', [config]); }
    catch (err) { data = { ok: false, error: 'Error durante el procesamiento: ' + err }; }
    detenerReloj();
    procesando = false;
    btnProcesar.disabled = false; $('btnNuevo').disabled = false;
    consultarMotor();
    if (!data.ok && data.es_clave) { $('progressWrap').style.display = 'none'; mostrarError(data.error); $('claveProceso').focus(); actualizarNota(); return; }
    if (!data.ok) { $('progPulse').classList.add('done'); mostrarError(data.error, data.detalle); actualizarNota(); return; }

    window.actualizarProgreso({ pct: 100, msg: '¡Limpieza y clasificación completadas!', fase: 5, sub_pct: 100, sub_msg: 'Listo en ' + data.duracion + ' · ' + data.nombre_salida });
    $('resumenSubtitulo').textContent = data.duracion + ' · ' + data.modelo_usado + ' · ' + data.grupos_unicos + ' grupos';
    $('dlNombre').textContent = data.nombre_salida;
    $('progressWrap').style.display = 'none';
    $('kpiTotal').textContent = data.total_filas;
    $('kpiUnicas').textContent = data.unicas;
    $('kpiDups').textContent = data.duplicadas;
    $('kpiRegiones').textContent = data.regiones_mapeadas;
    $('kpiTemas').textContent = data.temas_unicos;
    $('costLine').textContent = '💳 ' + data.costo + (data.consistencia ? ' · 🧩 ' + data.consistencia : '') + (data.omitidas_analizadas ? ' · ' + data.omitidas_analizadas + ' filas omitidas (ya analizadas)' : '');
    const warn = $('alertWarn');
    if (data.avisos && data.avisos.length) { warn.innerHTML = data.avisos.map(a => '⚠️ ' + escHtml(a)).join('<br>'); warn.style.display = 'block'; }
    else warn.style.display = 'none';

    const t = data.tonos, totT = Math.max(1, t.Positivo + t.Neutro + t.Negativo);
    const p = (v) => (100 * v / totT).toFixed(1);
    $('toneBar').innerHTML =
      (t.Positivo ? '<div style="width:' + p(t.Positivo) + '%; background:#059669;"></div>' : '') +
      (t.Neutro ? '<div style="width:' + p(t.Neutro) + '%; background:#64748b;"></div>' : '') +
      (t.Negativo ? '<div style="width:' + p(t.Negativo) + '%; background:#dc2626;"></div>' : '');
    $('toneLegend').innerHTML =
      '<span><i class="dot-c" style="background:#059669;"></i>Positivo: ' + t.Positivo + ' (' + p(t.Positivo) + '%)</span>' +
      '<span><i class="dot-c" style="background:#64748b;"></i>Neutro: ' + t.Neutro + ' (' + p(t.Neutro) + '%)</span>' +
      '<span><i class="dot-c" style="background:#dc2626;"></i>Negativo: ' + t.Negativo + ' (' + p(t.Negativo) + '%)</span>';

    let dlHtml = '';
    if (data.xlsx_b64) {
      const href = 'data:application/vnd.openxmlformats-officedocument.spreadsheetml.sheet;base64,' + data.xlsx_b64;
      dlHtml += '<a class="btn-dl" href="' + href + '" download="' + escHtml(data.nombre_salida) + '" onclick="trasDescarga(false)">⬇️ Descargar Excel</a>';
    }
    dlHtml += '<button class="btn-dl-sec" onclick="descargarViaColab()">💾 Descargar vía Colab</button>';
    $('downloadContainer').innerHTML = dlHtml;
    $('temasChips').innerHTML = data.top_temas.map(x => '<div class="chip">' + escHtml(x.tema) + ' <b>' + x.cantidad + '</b></div>').join('');
    $('resultsCard').style.display = 'block';
    $('resultsCard').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    actualizarNota();
  }

  consultarMotor();
</script>
</body>
</html>
"""


def _html_interfaz():
    opciones_modelo = "\n".join(
        f'<option value="{html.escape(mid)}" {"selected" if mid == MODELO_DEFECTO else ""}>{html.escape(info["etiqueta"])}</option>'
        for mid, info in CATALOGO_MODELOS.items())
    opciones_lote = "".join(
        f'<option value="{v}" {"selected" if v == LOTE_DEFECTO else ""}>{html.escape(t)}</option>' for v, t in LOTE_OPCIONES)
    reemplazos = {
        "__EYEBROW__": HERO_EYEBROW,
        "__DESC__": HERO_DESC,
        "__BADGE_CLS__": "badge-ok" if BADGE_MOTOR_OK else "badge-warn",
        "__BADGE_TXT__": html.escape(BADGE_MOTOR_TXT),
        "__MOTOR__": html.escape(NOMBRE_MOTOR),
        "__ETIQUETA_MODELO__": html.escape(ETIQUETA_SELECTOR_MODELO),
        "__OPCIONES_MODELO__": opciones_modelo,
        "__OPCIONES_LOTE__": opciones_lote,
        "__OPCIONES_NOTAS__": "".join(
            f'<option value="{v}" {"selected" if v == NOTAS_DEFECTO else ""}>{html.escape(t)}</option>' for v, t in NOTAS_OPCIONES),
        "__NOTAS_DEFECTO__": str(NOTAS_DEFECTO),
        "__URL_REGIONES__": html.escape(_ESTADO["regiones_url_default"]),
        "__URL_INTERNET__": html.escape(_ESTADO["internet_url_default"]),
        "__PASO1__": "Modelo GPU" if MOTOR == "gpu" else "API Haiku",
        "__PFX__": PREFIJO_CB,
        "__CAMPO_CLAVE__": ('<div class="clave-proc"><label class="lbl">🔒 Contraseña para procesar *</label>'
                            '<input type="password" id="claveProceso" autocomplete="new-password" '
                            'placeholder="Pídesela a quien administra" /></div>')
                           if str(globals().get("CONTRASENA_HUELLA") or "").strip() else "",
    }
    salida = _PLANTILLA_HTML
    for k, v in reemplazos.items():
        salida = salida.replace(k, v)
    return salida


display(HTML(_html_interfaz()))
motor_precargar(MODELO_DEFECTO)   # en la GPU: la descarga y la carga empiezan ya, en segundo plano
