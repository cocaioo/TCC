"""Arquivos internos do portal e documentos agregados publicados."""

import csv
import io
import json
import os
import re
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("TCC_DATA_DIR", ROOT / "data" / "portal")).resolve()
PRIVATE = DATA / "privado"
PUBLIC = DATA / "publicado"
FRONTEND = ROOT / "frontend"
MAX_CSV_BYTES = 10 * 1024 * 1024

if DATA.is_relative_to(FRONTEND) or FRONTEND.is_relative_to(DATA):
    raise RuntimeError("O armazenamento do portal precisa ficar separado do front-end.")


def agora():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def novo_id():
    return uuid4().hex


def id_valido(value):
    return re.fullmatch(r"[0-9a-f]{32}", value) is not None


def gravar_json(path, value):
    temporary = path.with_name(f".{path.name}.{novo_id()}")
    try:
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def ler_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def marcar_andamento(identifier, state):
    folder = PUBLIC / ".andamento"
    key = sha256(identifier.encode("ascii")).hexdigest()
    path = folder / f"{key}.json"
    if state is None:
        path.unlink(missing_ok=True)
        return
    folder.mkdir(parents=True, exist_ok=True)
    gravar_json(path, {"estado": state})


def andamento_publico():
    states = set()
    for path in (PUBLIC / ".andamento").glob("*.json"):
        try:
            states.add(ler_json(path)["estado"])
        except FileNotFoundError:
            continue
    return next((state for state in ("processando", "revisao", "publicacao", "falhou") if state in states), "inativo")


def receber_csv(content):
    try:
        text = content.decode("utf-8-sig")
        if "\0" in text or not text.strip():
            raise ValueError
        dialect = csv.Sniffer().sniff(text[:8192], delimiters=",;\t")
        records = csv.reader(io.StringIO(text, newline=""), dialect, strict=True)
        header = next(records)
        if len(header) < 2 or any(not name.strip() for name in header):
            raise ValueError
        if not any(len(row) == len(header) and any(field.strip() for field in row) for row in records):
            raise ValueError
    except (UnicodeDecodeError, csv.Error, StopIteration, ValueError) as exc:
        raise ValueError("Envie um CSV em UTF-8 com cabeçalho e pelo menos uma linha de dados.") from exc

    protocol = novo_id()
    parent = PRIVATE / "envios"
    parent.mkdir(parents=True, exist_ok=True)
    record = {"protocolo": protocol, "recebido_em": agora(), "estado": "pendente de revisão",
              "aviso": "pendente"}
    with TemporaryDirectory(prefix=".recebendo-", dir=parent) as tmp:
        folder = Path(tmp) / protocol
        folder.mkdir()
        (folder / "recebido.csv").write_bytes(content)
        gravar_json(folder / "envio.json", record)
        folder.rename(parent / protocol)
    marcar_andamento(protocol, "revisao")
    return record
