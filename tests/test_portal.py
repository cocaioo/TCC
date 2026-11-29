"""Regressões do portal no limite HTTP e no início de uma rodada."""

import json
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from threading import Thread

import pytest

from backend import analise, notificacoes, servidor, storage


def test_envio_registra_protocolo_e_aviso_sem_expor_csv(tmp_path, monkeypatch):
    private = tmp_path / "privado"
    monkeypatch.setattr(storage, "PRIVATE", private)
    monkeypatch.setattr(storage, "PUBLIC", tmp_path / "publicado")
    monkeypatch.setattr(notificacoes, "PRIVATE", private)
    monkeypatch.setattr(servidor, "PUBLIC", tmp_path / "publicado")
    monkeypatch.setenv("TCC_SMTP_HOST", "smtp.example.test")
    monkeypatch.setenv("TCC_SMTP_FROM", "portal@example.test")
    monkeypatch.setenv("TCC_SMTP_TO", "pesquisa@example.test")
    monkeypatch.setenv("TCC_SMTP_STARTTLS", "0")
    monkeypatch.delenv("TCC_SMTP_USER", raising=False)
    messages = []

    class SMTP:
        def __init__(self, host, port, timeout):
            assert host == "smtp.example.test"

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def send_message(self, message):
            messages.append(message)

    monkeypatch.setattr(notificacoes.smtplib, "SMTP", SMTP)
    csv = b"id_prontuario,sepse_tardia,x0\nregistro-sintetico,1,0.7\n"
    with ThreadPoolExecutor(max_workers=1) as executor, ThreadingHTTPServer(("127.0.0.1", 0), servidor.Portal) as server:
        server.notificacoes = executor
        server.envio_disponivel = True
        thread = Thread(target=server.serve_forever)
        thread.start()

        def request(method, route, body=None):
            client = HTTPConnection("127.0.0.1", server.server_port, timeout=4)
            try:
                client.request(method, route, body, headers={"Content-Type": "text/csv"})
                response = client.getresponse()
                return response.status, response.read()
            finally:
                client.close()

        try:
            assert request("POST", "/api/envios", b"invalido\n")[0] == 400
            status, raw = request("POST", "/api/envios", csv)
            assert status == 201
            protocolo = json.loads(raw)["protocolo"]
            assert request("GET", "/api/rodadas") == (200, b"[]")
            andamento = json.loads(request("GET", "/api/andamento")[1])
            assert andamento == {"estado": "revisao", "rodadas": []}
            assert request("GET", f"/privado/envios/{protocolo}/recebido.csv")[0] == 404
            server.envio_disponivel = False
            assert request("POST", "/api/envios", csv)[0] == 404
            assert json.loads(request("GET", "/api/andamento")[1]) == andamento
        finally:
            server.shutdown()
            thread.join()

    stored = private / "envios" / protocolo
    assert (stored / "recebido.csv").read_bytes() == csv
    assert storage.ler_json(stored / "envio.json")["aviso"] == "enviado"
    assert len(messages) == 1
    assert protocolo in messages[0].get_content()
    assert "registro-sintetico" not in messages[0].as_string()
    assert not list(messages[0].iter_attachments())


def test_falha_na_entrada_fica_registrada(tmp_path, monkeypatch):
    monkeypatch.setattr(analise, "PRIVATE", tmp_path / "privado")
    monkeypatch.setattr(storage, "PUBLIC", tmp_path / "publicado")
    csv = tmp_path / "preparado.csv"
    csv.write_text("id_prontuario,sepse_tardia,x0\nmesmo,0,0.3\nmesmo,1,0.4\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="Falha na etapa entrada"):
        analise.executar(csv, sintetica=True)

    [status] = (tmp_path / "privado" / "rodadas").glob("*/execucao.json")
    record = storage.ler_json(status)
    assert (record["status"], record["etapa"]) == ("falhou", "entrada")
    assert storage.andamento_publico() == "falhou"
    assert "identificador preenchido e único" in (status.parent / "execucao.log").read_text(encoding="utf-8")


def test_execucao_troca_revisao_por_processamento_e_publicacao(tmp_path, monkeypatch):
    private = tmp_path / "privado"
    monkeypatch.setattr(analise, "PRIVATE", private)
    monkeypatch.setattr(storage, "PRIVATE", private)
    monkeypatch.setattr(storage, "PUBLIC", tmp_path / "publicado")
    content = b"id_prontuario,sepse_tardia,x0\nS1,0,0.3\nS2,1,0.4\n"
    upload = storage.receber_csv(content)
    protocolo = upload["protocolo"]
    csv = private / "envios" / protocolo / "recebido.csv"
    assert storage.andamento_publico() == "revisao"

    def stage(*_args, **_kwargs):
        assert storage.andamento_publico() == "processando"

    monkeypatch.setattr(analise.subprocess, "run", stage)
    rodada = analise.executar(csv, protocolo=protocolo, sintetica=True)
    assert storage.andamento_publico() == "publicacao"
    storage.marcar_andamento(rodada, None)
    assert storage.andamento_publico() == "inativo"
