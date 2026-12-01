"""Rotas públicas e entrada de CSV para o ambiente de pesquisa."""

import argparse
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from getpass import getpass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

from .notificacoes import notificar
from .storage import FRONTEND, MAX_CSV_BYTES, PUBLIC, andamento_publico, ler_json, receber_csv

PAGES = {"/": "index.html", "/index.html": "index.html",
         "/resultados": "resultados.html", "/resultados.html": "resultados.html",
         "/metodologia": "metodologia-v1.html", "/metodologia-v1.html": "metodologia-v1.html"}
ASSETS = {"/assets/portal.css": ("assets/portal.css", "text/css; charset=utf-8"),
          "/assets/envio.js": ("assets/envio.js", "text/javascript; charset=utf-8"),
          "/assets/resultados.js": ("assets/resultados.js", "text/javascript; charset=utf-8")}
REPORT_ROUTE = re.compile(r"/api/rodadas/([a-f0-9]{32})(?:/graficos/([a-z_]+\.png))?")


class Portal(BaseHTTPRequestHandler):
    def setup(self):
        self.request.settimeout(30)
        super().setup()

    def send_data(self, status, body, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, status, data):
        self.send_data(status, json.dumps(data, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def send_file(self, path, content_type):
        if path.is_file():
            self.send_data(200, path.read_bytes(), content_type)
        else:
            self.send_json(404, {"erro": "Conteúdo não encontrado."})

    def do_GET(self):
        path = urlsplit(self.path).path
        if path in PAGES:
            self.send_file(FRONTEND / PAGES[path], "text/html; charset=utf-8")
        elif path == "/metodologia/v1":
            self.send_response(302)
            self.send_header("Location", "/metodologia-v1.html")
            self.end_headers()
        elif path in ASSETS:
            name, content_type = ASSETS[path]
            self.send_file(FRONTEND / name, content_type)
        elif path == "/api/config":
            self.send_json(200, {"envio_disponivel": self.server.envio_disponivel})
        elif path in ("/api/rodadas", "/api/andamento"):
            entries = [ler_json(file)["rodada"] for file in PUBLIC.glob("*/relatorio.json")]
            rounds = sorted(entries, key=lambda record: record["publicada_em"], reverse=True)
            payload = {"estado": andamento_publico(), "rodadas": rounds} if path == "/api/andamento" else rounds
            self.send_json(200, payload)
        elif match := REPORT_ROUTE.fullmatch(path):
            self.send_report(*match.groups())
        else:
            self.send_json(404, {"erro": "Conteúdo não encontrado."})

    def send_report(self, rodada, graphic):
        folder = PUBLIC / rodada
        report = folder / "relatorio.json"
        if graphic is None:
            self.send_file(report, "application/json; charset=utf-8")
        elif report.is_file() and graphic in ler_json(report)["graficos"].values():
            self.send_file(folder / graphic, "image/png")
        else:
            self.send_json(404, {"erro": "Conteúdo não encontrado."})

    def do_POST(self):
        if self.path != "/api/envios" or not self.server.envio_disponivel:
            self.send_json(404, {"erro": "Envio indisponível neste endereço."})
            return
        origin = self.headers.get("Origin")
        if origin and urlsplit(origin).netloc != self.headers.get("Host"):
            self.send_json(403, {"erro": "Envie o arquivo pela página do portal."})
            return
        if self.headers.get_content_type() != "text/csv" or self.headers.get("Transfer-Encoding"):
            self.send_json(415, {"erro": "Selecione um arquivo CSV."})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                raise ValueError("O arquivo está vazio.")
            if length > MAX_CSV_BYTES:
                self.send_json(413, {"erro": "O arquivo CSV deve ter até 10 MB."})
                return
            content = self.rfile.read(length)
            if len(content) != length:
                raise ValueError("O envio foi interrompido. Tente novamente.")
            record = receber_csv(content)
        except ValueError as exc:
            self.send_json(400, {"erro": str(exc)})
            return
        except TimeoutError:
            self.send_json(408, {"erro": "O envio demorou demais. Tente novamente."})
            return
        except OSError:
            self.send_json(500, {"erro": "O arquivo não pôde ser armazenado. Tente novamente."})
            return
        protocol = record["protocolo"]
        self.server.notificacoes.submit(notificar, protocol)
        self.send_json(201, {"protocolo": protocol, "estado": record["estado"]})


def main():
    parser = argparse.ArgumentParser(description="Portal de pesquisa neonatal.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--publico", action="store_true", help="servir páginas e resultados com o upload desabilitado")
    parser.add_argument("--senha-smtp", action="store_true", help="pedir a senha SMTP sem exibi-la no terminal")
    args = parser.parse_args()
    if args.senha_smtp and not os.getenv("TCC_SMTP_PASSWORD"):
        if not sys.stdin.isatty():
            parser.error("Execute --senha-smtp em um terminal interativo.")
        os.environ["TCC_SMTP_PASSWORD"] = getpass("Senha de app da conta remetente: ").strip().replace(" ", "")
    with ThreadPoolExecutor(max_workers=1) as notifications, ThreadingHTTPServer((args.host, args.port), Portal) as server:
        server.envio_disponivel = not args.publico
        server.notificacoes = notifications
        print(f"Portal disponível em http://{args.host}:{args.port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
