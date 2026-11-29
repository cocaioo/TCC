"""Notificação do pesquisador por SMTP, com estado registrado no envio."""

import os
import smtplib
import ssl
from email.message import EmailMessage

from .storage import DATA, PRIVATE, gravar_json, ler_json


def configuracao_smtp():
    if os.getenv("TCC_SMTP_HOST"):
        return {field.lower(): os.getenv(f"TCC_SMTP_{field}") for field in
                ("HOST", "FROM", "TO", "PORT", "STARTTLS", "USER")}
    path = DATA / "smtp.json"
    return ler_json(path) if path.is_file() else {}


def notificar(protocolo):
    path = PRIVATE / "envios" / protocolo / "envio.json"
    record = ler_json(path)
    if record["aviso"] == "enviado":
        return "enviado"

    config = configuracao_smtp()
    host, sender, recipient, user = (config.get(field) for field in ("host", "from", "to", "user"))
    password = os.getenv("TCC_SMTP_PASSWORD")
    if not all((host, sender, recipient)):
        record["aviso"] = "SMTP não configurado"
    elif user and not password:
        record["aviso"] = "SMTP aguardando senha"
    else:
        message = EmailMessage()
        message["From"] = sender
        message["To"] = recipient
        message["Subject"] = "Novo envio para o estudo de sepse neonatal"
        message.set_content(f"Foi recebido um CSV para revisão. Protocolo: {protocolo}\n")
        try:
            with smtplib.SMTP(host, int(config.get("port") or 587), timeout=15) as smtp:
                if config.get("starttls") is None or str(config["starttls"]) == "1":
                    smtp.starttls(context=ssl.create_default_context())
                if user:
                    smtp.login(user, password)
                smtp.send_message(message)
            record["aviso"] = "enviado"
        except (OSError, smtplib.SMTPException, ValueError, KeyError):
            record["aviso"] = "falha no envio"
    gravar_json(path, record)
    return record["aviso"]
