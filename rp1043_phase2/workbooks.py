"""Use the installed reader or the verified offline wheel in the project cache."""
from hashlib import sha256
from pathlib import Path
import sys

try:
    import xlrd
except ModuleNotFoundError as exc:
    if exc.name != "xlrd":
        raise
    wheel = Path(__file__).resolve().parent / ".local" / "xlrd-2.0.2-py2.py3-none-any.whl"
    if not wheel.is_file():
        raise ModuleNotFoundError("Install requirements.txt to read the original workbooks.") from exc
    if sha256(wheel.read_bytes()).hexdigest() != "ea762c3d29f4cca48d82df517b6d89fbce4db3107f9d78713e48cd321d5c9aa9":
        raise ValueError("The offline xlrd wheel checksum has changed.")
    sys.path.insert(0, str(wheel))
    import xlrd
