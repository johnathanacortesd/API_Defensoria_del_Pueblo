# Celdas de Google Colab — Limpieza + Tono y Subtema

Dos celdas independientes. Cada una se pega completa en **una sola celda** de Colab y se ejecuta.

| Archivo | Clasifica con | Entorno |
|---|---|---|
| `celda_1_haiku.py` | Claude Haiku 5.5 (`claude-haiku-5-5`) por API | CPU o GPU |
| `celda_2_modelo_abierto_gpu.py` | Qwen3-4B-Instruct-2507 (Apache-2.0, uso comercial) en la GPU con transformers; vLLM opcional | **T4 GPU** (gratis) o superior |

Las dos replican la app (lectura con hipervínculos incrustados, limpieza, menciones,
duplicadas, «Contexto analizado», «texto», Link Ext / Web Ext / Audio, formato boletín opcional)
**sin el cliente Defensoría por defecto**: la marca, los alias y los voceros se escriben en el formulario.

## Secretos de Colab (sin claves en el código)

1. En Colab, abre el panel lateral **🔑 Secretos** (icono de llave, a la izquierda).
2. **+ Agregar nuevo secreto** y crea:

| Nombre | Valor | Celda |
|---|---|---|
| `ANTHROPIC_API_KEY` | tu API key de Anthropic (Console → API Keys) | 1 (obligatorio) |
| `HF_TOKEN` | token de lectura de Hugging Face (huggingface.co → Settings → Access Tokens) | 2 |
| `REGIONES_CSV_URL` | (opcional) URL CSV de la hoja de regiones, la misma de la app | 1 y 2 |
| `INTERNET_CSV_URL` | (opcional) URL CSV de la hoja de medios de internet | 1 y 2 |

3. Activa el interruptor **«Acceso del notebook»** de cada secreto.
4. Las celdas los leen con `google.colab.userdata.get(...)`; nunca se imprimen.

No pegues la clave en el código ni en el chat; si alguna quedó expuesta, revócala y crea otra.

## Cómo agrupa y clasifica

1. Reglas locales (sin IA): duplicadas (mismo Medio + Web Ext; Radio/TV mismo medio + hora),
   notas ya clasificadas en el consolidado del día (opcional), **Foto** (Neutro / Foto) y
   **contenido relacionado** en Internet (No aplica / Cont relacionado).
2. TF-IDF (scikit-learn, ya viene en Colab: sin descargas) agrupa las noticias iguales o similares
   sin contar la marca, los alias ni los voceros (umbral ajustable, 0,40 por defecto: la misma nota
   replicada da ~0,85; el mismo hecho redactado distinto ~0,4; temas distintos ~0).
3. El modelo clasifica **un representante por grupo** (con los titulares de los demás) y todo el grupo
   recibe el mismo tono y subtema.
4. Pase de unificación: los subtemas que son el mismo hecho quedan con el mismo nombre
   (el tono puede variar entre grupos distintos, como en la skill). Subtemas de más de 8 palabras se acortan.
5. Los casos dudosos van a la hoja **«Revisar IA»** del Excel.

## Arranque rápido

- Solo se instala lo que Colab no trae, con `uv` (segundos). Nada de PyTorch ni modelos de embeddings.
- Celda 2: por defecto usa `transformers` (ya instalado) y Qwen3-4B-Instruct-2507 en fp16 (~8 GB, cabe en la T4).
  La opción «vLLM» clasifica más rápido en dossiers grandes, pero instala vLLM (~2-4 min la primera vez).
