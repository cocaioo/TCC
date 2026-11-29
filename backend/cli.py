"""Operações de pesquisa executadas pelo terminal."""

import argparse
import json
from pathlib import Path

from .analise import executar, gerar_sintetica
from .notificacoes import notificar
from .publicacao import publicar
from .storage import PRIVATE, id_valido, ler_json


def listar_envios():
    uploads = [ler_json(path) for path in (PRIVATE / "envios").glob("*/envio.json")]
    rounds = [ler_json(path) for path in (PRIVATE / "rodadas").glob("*/execucao.json")]
    latest = {}
    for record in sorted(rounds, key=lambda record: record["iniciada_em"]):
        latest[record["protocolo"]] = record
    for upload in uploads:
        if rodada := latest.get(upload["protocolo"]):
            upload.update(estado=rodada["status"], ultima_rodada=rodada["id"])
    return sorted(uploads, key=lambda record: record["recebido_em"], reverse=True)


def main():
    parser = argparse.ArgumentParser(description="Operações internas do portal de pesquisa.")
    commands = parser.add_subparsers(dest="command", required=True)

    synthetic = commands.add_parser("gerar-sintetica", help="gerar CSV sem dados clínicos")
    synthetic.add_argument("destino", type=Path)

    analysis = commands.add_parser("analisar", help="executar o pipeline com um CSV preparado")
    analysis.add_argument("entrada", type=Path)
    analysis.add_argument("--protocolo")
    analysis.add_argument("--sintetica", action="store_true")
    analysis.add_argument("--grade", choices=("enxuta", "completa"), default="enxuta")
    analysis.add_argument("--n-jobs", type=int, default=1)

    publication = commands.add_parser("publicar", help="publicar as saídas agregadas de uma rodada concluída")
    publication.add_argument("rodada")
    publication.add_argument("--conclusao", help="texto revisado da conclusão pública")

    commands.add_parser("envios", help="listar protocolos internos e estado dos avisos")
    commands.add_parser("rodadas", help="listar análises internas e a etapa atual")

    notification = commands.add_parser("notificar", help="tentar novamente enviar o aviso de um protocolo")
    notification.add_argument("protocolo")

    args = parser.parse_args()
    try:
        if args.command == "gerar-sintetica":
            gerar_sintetica(args.destino)
        elif args.command == "analisar":
            executar(args.entrada, args.protocolo, args.sintetica, args.grade, args.n_jobs)
        elif args.command == "publicar":
            print(publicar(args.rodada, args.conclusao))
        elif args.command == "notificar":
            if not id_valido(args.protocolo):
                raise ValueError("Protocolo inválido.")
            print(notificar(args.protocolo))
        elif args.command == "envios":
            print(json.dumps(listar_envios(), ensure_ascii=False, indent=2))
        else:
            records = [ler_json(path) for path in sorted((PRIVATE / "rodadas").glob("*/execucao.json"))]
            print(json.dumps(records, ensure_ascii=False, indent=2))
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
