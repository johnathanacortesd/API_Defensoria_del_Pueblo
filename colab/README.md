# Celdas de Google Colab: limpieza + tono y subtema

Dos celdas con **la misma interfaz y la misma limpieza** (la del repositorio: hipervínculos incrustados,
Región e Internet desde Google Sheets, duplicadas, «Contexto analizado», «texto», formato boletín).
Cada archivo se pega completo en **una sola celda** de Colab y se ejecuta.

| Archivo | Clasifica con | Entorno |
|---|---|---|
| `celda_1_haiku.py` | Claude Haiku 5.5 (`claude-haiku-5-5`) por API: modo Rápido o Preciso | CPU (sin GPU) |
| `celda_2_modelo_abierto_gpu.py` | Qwen3-4B-Instruct-2507 (Apache-2.0) u otro Qwen del menú, sin API | **GPU T4** o superior |

La marca, los alias y los voceros se escriben en el formulario (sin cliente por defecto).

## Secretos de Colab (sin claves en el código)

1. En Colab, abre el panel **🔑 Secretos** (icono de llave, a la izquierda).
2. **+ Agregar nuevo secreto**:

| Nombre | Valor | Celda |
|---|---|---|
| `ANTHROPIC_API_KEY` | tu API key de Anthropic (console.anthropic.com → API Keys) | 1 (si no usas contraseña) |
| `HF_TOKEN` | token de lectura de Hugging Face (huggingface.co → Settings → Access Tokens) | 2 (opcional: descarga más rápida) |
| `REGIONES_CSV_URL` | (opcional) otra hoja de Regiones; por defecto usa la del libro «fórmulas» | 1 y 2 |
| `INTERNET_CSV_URL` | (opcional) otra hoja de Internet | 1 y 2 |

3. Activa **«Acceso del notebook»** en cada secreto.
4. Las celdas los leen con `google.colab.userdata.get(...)` y nunca los imprimen.

Si una clave quedó expuesta (en un chat, en el código o en una captura), revócala y crea otra.

## Proteger la celda de Haiku con contraseña

Así solo quien conozca la contraseña puede usar la API key, aunque tenga el notebook. La contraseña no se
guarda en ningún lado (ni en el código ni en los Secretos).

1. Pega `celda_0_cifrar_api_key.py` en una celda aparte y ejecútala una vez. Pide la API key y una contraseña
   de 12 caracteres o más, en campos ocultos, e imprime un texto que empieza por `v1$`.
2. Pega ese texto en el campo **CLAVE_API_CIFRADA** del formulario de la celda de Haiku y borra la celda auxiliar
   (o su salida).
3. Al ejecutar la celda de Haiku aparece un candado arriba: se escribe la contraseña y se pulsa **Desbloquear**.
   Hasta entonces no se puede ejecutar. La API key se descifra solo en la memoria de esa sesión.

Cómo funciona: la contraseña se convierte en una llave con scrypt y esa llave cifra la API key (Fernet, AES).
Sin la contraseña el texto cifrado no sirve, aunque alguien quite el candado del código. Con el campo vacío la
celda vuelve a leer `ANTHROPIC_API_KEY` de los Secretos, sin contraseña.

- Tras 5 intentos fallidos se bloquea hasta reiniciar el entorno. Es un freno, no la protección: la protección es
  la contraseña larga, porque el texto cifrado queda a la vista de quien vea la celda.
- Quien tenga la contraseña puede usar la clave sin límite. Para quitarle el acceso a alguien, revoca la API key
  en la consola de Anthropic, crea otra y cífrala con una contraseña nueva.
- Pon un límite de gasto a la API key en la consola de Anthropic.

## Qué cambió frente a la versión anterior de la celda de GPU

- **El modelo carga en segundo plano** apenas se ejecuta la celda; el encabezado muestra GB descargados,
  velocidad y cuándo queda listo. Se puede pulsar «Ejecutar» antes: la clasificación espera al modelo.
- Modelo por defecto **Qwen3-4B-Instruct-2507** (más preciso que Qwen3-4B en modo sin razonamiento).
  `bitsandbytes` solo se instala si eliges un modelo 4-bit. Instalación con `uv`, solo de lo que falta.
- 8 prompts en paralelo por defecto (antes 4) y sin truncar el prompt (cortaba la orden de responder).
- Cada grupo de notas similares se clasifica con los titulares de las demás notas del grupo.
- Correcciones: las reglas de tono ahora sí incluyen el nombre del cliente (antes llegaba `'{cliente}'`
  literal), «Alcaldía Mayor/Local» ya no se vuelve «Alcaldía de Mayor», «meta», «valle» y «cesar» ya no se
  ponen en mayúscula, las siglas (DIAN, SENA) se respetan, y si Google Sheets no responde el proceso sigue
  con un aviso en vez de fallar.
- Compatible con pandas 3 si Colab lo actualiza.

## Noticias iguales o similares: mismo tono y subtema (como API_2_Grill)

1. **Grupos con el criterio del repositorio**: `construir_grupos` + `noticias_por_evidencia` de
   `analyzer_tono_tema.py`, más títulos (≥ 0,92) y contextos (≥ 0,85) casi iguales con rapidfuzz,
   los mismos umbrales de `motor_haiku.py` en API_2_Grill. Cada grupo se clasifica una sola vez.
2. **Orden por parecido**: los grupos se ordenan por similitud antes de armar los prompts, así las notas del
   mismo hecho llegan juntas al modelo.
3. **Rúbricas de Grill en las dos celdas**: tono por *rol* del cliente y subtema preciso, compartido palabra por
   palabra entre notas del mismo hecho. Haiku: páginas de 25 notas con salida JSON garantizada. GPU: páginas
   de 10 notas (caben en la memoria de la T4).
4. **Revisor de consistencia (las dos celdas)**: busca, sin IA, notas parecidas con subtema o tono distinto y
   se las muestra al modelo con título y contexto; si son el mismo hecho, deja un solo subtema y un solo tono.
   En la GPU solo se aplican las correcciones de grupos que el modelo confirma como el mismo hecho.
5. **Pases finales del repositorio** (sin IA, en las dos celdas): misma nota por pasajes compartidos,
   variantes del rótulo y mayúsculas/tildes.

El resumen de cada corrida (grupos, candidatos revisados, correcciones y pases) aparece bajo los resultados.

## Celda de Haiku

- **Rápido**: sin razonamiento, esfuerzo bajo (lo más económico). **Preciso**: razonamiento adaptativo.
- Las peticiones van en paralelo; los resultados muestran llamadas, tokens y costo aproximado.
