"""Monta uma publicação a partir de resultados agregados revisados."""

import csv
import shutil
import tempfile
from pathlib import Path

from .storage import PRIVATE, PUBLIC, agora, gravar_json, id_valido, ler_json, marcar_andamento

METRICAS = ("f1", "auroc", "acuracia", "precisao", "recall", "especificidade")


def linhas(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def publicar(rodada, conclusao=None):
    from divisao import COL_ALVO
    from modelos import DESBALANCEAMENTO, MODELOS, SEM_PESOS

    if not id_valido(rodada):
        raise ValueError("Identificador de rodada inválido.")
    folder = PRIVATE / "rodadas" / rodada
    path = folder / "execucao.json"
    if not path.is_file():
        raise ValueError("Rodada inexistente.")
    meta = ler_json(path)
    if meta["status"] != "concluída":
        raise ValueError("A rodada precisa estar concluída.")
    if not meta["sintetica"] and not (conclusao and conclusao.strip()):
        raise ValueError("Escreva a conclusão revisada com --conclusao antes de publicar.")

    artifacts = folder / "artefatos"
    grade = meta["grade"]
    raw = ler_json(artifacts / f"vencedor_{grade}.json")
    winner = {key: raw[key] for key in ("modelo", "modo", "limiar", "confusao")}
    winner.update({key: {metric: raw[key][metric] for metric in METRICAS}
                   for key in ("teste", "teste_ic95", "validacao_aninhada")})
    vp, fn, fp, vn = (winner["confusao"][key] for key in ("vp", "fn", "fp", "vn"))
    winner["teste_limiar"] = {
        "f1": 2 * vp / (2 * vp + fp + fn),
        "auroc": winner["teste"]["auroc"],
        "acuracia": (vp + vn) / (vp + fn + fp + vn),
        "precisao": vp / (vp + fp) if vp + fp else 0,
        "recall": vp / (vp + fn),
        "especificidade": vn / (vn + fp),
    }
    tests = linhas(artifacts / f"avaliacao_teste_{grade}.csv")
    validation = {}
    for mode in DESBALANCEAMENTO:
        rows = linhas(artifacts / f"comparacao_{grade}_{mode}.csv")
        if {row["modelo"] for row in rows} != set(MODELOS):
            raise ValueError(f"Comparação incompleta no modo {mode}.")
        for row in rows:
            validation[mode, row["modelo"]] = row
    if len(tests) != len(validation) or {(row["modo"], row["modelo"]) for row in tests} != validation.keys():
        raise ValueError("A avaliação final não cobre todas as combinações validadas.")

    comparisons = []
    for row in tests:
        mode, model = row["modo"], row["modelo"]
        cv = validation[mode, model]
        comparisons.append({"modelo": model, "modo": mode,
                            "pesos_aplicados": mode == "class_weight" and model not in SEM_PESOS,
                            "validacao": {m: float(cv[m]) for m in METRICAS},
                            "teste": {m: float(row[m]) for m in METRICAS},
                            "hiperparametros": cv["melhores_params"]})

    def count(split):
        rows = linhas(folder / f"{split}.csv")
        return {"n": len(rows), "casos": sum(int(row[COL_ALVO]) for row in rows)}

    train, test = count("treino"), count("teste")
    importance = [{"variavel": row["variavel"], "valor": float(row["shap_medio_absoluto"])}
                  for row in linhas(artifacts / f"importancia_shap_{grade}.csv")]
    graphics = {f"{stage}_{mode}": f"roc_{stage}_{grade}_{mode}.png"
                for stage in ("oof", "teste") for mode in DESBALANCEAMENTO}
    report = {"rodada": {"id": rodada, "publicada_em": agora(), "executada_em": meta["encerrada_em"],
                        "sintetica": meta["sintetica"], "metodologia": meta["metodologia"],
                        "grade": grade, "seed": meta["seed"], "treino": train, "teste": test},
              "conclusao": (conclusao or "").strip(), "vencedor": winner,
              "comparacoes": comparisons, "shap": importance, "graficos": graphics}

    PUBLIC.mkdir(parents=True, exist_ok=True)
    destination = PUBLIC / rodada
    if destination.exists():
        raise ValueError("Rodada já publicada.")
    with tempfile.TemporaryDirectory(prefix=".publicando-", dir=PUBLIC) as tmp:
        staging = Path(tmp) / rodada
        staging.mkdir()
        for name in graphics.values():
            shutil.copyfile(artifacts / name, staging / name)
        gravar_json(staging / "relatorio.json", report)
        staging.rename(destination)
    marcar_andamento(rodada, None)
    return destination
