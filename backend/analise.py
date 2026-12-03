"""Execução manual e isolada das etapas de pesquisa."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from .storage import PRIVATE, ROOT, agora, gravar_json, id_valido, marcar_andamento, novo_id


def executar(entrada, protocolo=None, sintetica=False, grade="enxuta", n_jobs=1):
    from modelos import DESBALANCEAMENTO

    if protocolo and (not id_valido(protocolo) or not (PRIVATE / "envios" / protocolo / "envio.json").is_file()):
        raise ValueError("Protocolo de envio inexistente.")
    if not entrada.is_file():
        raise ValueError("CSV preparado não encontrado.")

    rodada = novo_id()
    folder = PRIVATE / "rodadas" / rodada
    folder.mkdir(parents=True)
    prepared = folder / "preparado.csv"
    results = folder / "artefatos"
    train = folder / "treino.csv"
    test = folder / "teste.csv"
    meta = {"id": rodada, "protocolo": protocolo, "iniciada_em": agora(), "sintetica": sintetica,
            "grade": grade, "seed": 42, "metodologia": "v1", "status": "em execução", "etapa": "entrada"}
    status = folder / "execucao.json"
    gravar_json(status, meta)
    print(f"Rodada: {rodada}", flush=True)

    def etapa(name, script, *args):
        meta["etapa"] = name
        gravar_json(status, meta)
        print(f"  {name}", flush=True)
        environment = {**os.environ, "PYTHONIOENCODING": "utf-8", "OMP_NUM_THREADS": "1",
                       "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
        with (folder / "execucao.log").open("ab") as log:
            log.write(f"\n--- {name} ---\n".encode("utf-8"))
            log.flush()
            subprocess.run([sys.executable, str(ROOT / script), *map(str, args)], cwd=ROOT, env=environment,
                           stdout=log, stderr=subprocess.STDOUT, check=True)

    try:
        marcar_andamento(rodada, "processando")
        if protocolo:
            marcar_andamento(protocolo, None)
        shutil.copyfile(entrada, prepared)
        validar_preparado(prepared)
        etapa("divisão", "divisao.py", "--entrada", prepared, "--saida-dir", folder)
        for mode in DESBALANCEAMENTO:
            etapa(f"validação ({mode})", "validacao.py", "--treino", train, "--saida-dir", results,
                  "--grade", grade, "--desbalanceamento", mode, "--n-jobs", n_jobs)
        etapa("avaliação", "avaliacao.py", "--resultados-dir", results, "--teste", test, "--grade", grade)
        etapa("explicação", "explicacao.py", "--resultados-dir", results, "--treino", train,
              "--teste", test, "--grade", grade)
    except (Exception, KeyboardInterrupt) as exc:
        meta.update(status="falhou", encerrada_em=agora())
        gravar_json(status, meta)
        with (folder / "execucao.log").open("a", encoding="utf-8") as log:
            log.write(f"\n{type(exc).__name__}: {exc}\n")
        marcar_andamento(rodada, "falhou")
        raise RuntimeError(f"Falha na etapa {meta['etapa']}. Consulte {folder / 'execucao.log'}.") from exc

    meta.update(status="concluída", etapa="concluída", encerrada_em=agora())
    marcar_andamento(rodada, "publicacao")
    gravar_json(status, meta)
    print(f"Rodada concluída e disponível para revisão: {folder}", flush=True)
    return rodada


def validar_preparado(path):
    import numpy as np

    from divisao import COL_ID, carregar, separar_x_y

    table = carregar(path)
    ids = table[COL_ID]
    if ids.isna().any() or ids.duplicated().any():
        raise ValueError("O CSV preparado precisa ter um identificador preenchido e único por registro.")
    features, outcome = separar_x_y(table)
    if features.empty or outcome.nunique() != 2:
        raise ValueError("O CSV preparado precisa ter preditores e as duas classes do desfecho.")
    if len(features.select_dtypes(include="number").columns) != len(features.columns):
        raise ValueError("Todos os preditores do CSV preparado devem ser numéricos.")
    if not np.isfinite(features.to_numpy(dtype=float)).all():
        raise ValueError("O CSV preparado contém valores ausentes ou infinitos.")


def gerar_sintetica(destino):
    import pandas as pd
    from sklearn.datasets import make_classification

    from divisao import COL_ALVO, COL_ID

    features, outcome = make_classification(n_samples=260, n_features=6, n_informative=4, n_redundant=1,
                                            weights=[0.72], flip_y=0.04, random_state=42)
    table = pd.DataFrame(features, columns=[f"x{i}" for i in range(features.shape[1])])
    table.insert(0, COL_ID, [f"S{i:04d}" for i in range(len(table))])
    table[COL_ALVO] = outcome
    path = Path(destino)
    with path.open("x", encoding="utf-8", newline="") as file:
        table.to_csv(file, index=False)
