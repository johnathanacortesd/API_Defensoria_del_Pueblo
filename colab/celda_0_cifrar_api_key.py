#@title 🔐 Cifrar la API key de Anthropic con una contraseña (se corre una sola vez) { display-mode: "form" }
# ==============================================================================
# Genera el texto para CLAVE_API_CIFRADA de la celda de Haiku.
# - Pide la API key y la contraseña con campos ocultos: no quedan en el código ni en los Secretos.
# - Imprime solo el texto cifrado. Sin la contraseña no se puede recuperar la API key.
# - Usa una contraseña larga (12 caracteres o más): el texto cifrado queda a la vista de quien vea la celda.
# Después: copia el texto en CLAVE_API_CIFRADA de la celda de Haiku y borra la salida de esta celda.
# ==============================================================================
import base64
import getpass
import hashlib
import os

from cryptography.fernet import Fernet

LARGO_MINIMO = 12

api_key = getpass.getpass("API key de Anthropic (sk-ant-…): ").strip()
if not api_key.startswith("sk-ant-"):
    raise SystemExit("Eso no parece una API key de Anthropic (debe empezar por sk-ant-).")
contrasena = getpass.getpass(f"Contraseña nueva ({LARGO_MINIMO} caracteres o más): ")
if len(contrasena) < LARGO_MINIMO:
    raise SystemExit(f"La contraseña debe tener al menos {LARGO_MINIMO} caracteres.")
if getpass.getpass("Repite la contraseña: ") != contrasena:
    raise SystemExit("Las contraseñas no coinciden. Vuelve a correr la celda.")

sal = os.urandom(16)
llave = hashlib.scrypt(contrasena.encode("utf-8"), salt=sal, n=2 ** 15, r=8, p=1, maxmem=64 * 1024 * 1024, dklen=32)
token = Fernet(base64.urlsafe_b64encode(llave)).encrypt(api_key.encode("utf-8"))
texto = "v1$" + base64.urlsafe_b64encode(sal).decode("ascii") + "$" + token.decode("ascii")
del api_key, contrasena, llave

print("✅ Copia este texto completo en el campo CLAVE_API_CIFRADA de la celda de Haiku:\n")
print(texto)
print("\nLuego borra la salida de esta celda (no es secreto, pero no hace falta dejarlo aquí).")
