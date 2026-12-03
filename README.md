# Predição de sepse neonatal tardia com aprendizado de máquina

Pipeline de aprendizado de máquina para estimar a probabilidade de **sepse neonatal tardia** (CID-10 A41.9 / P36) em
recém-nascidos internados em Unidade de Terapia Intensiva Neonatal (UTIN), a partir de dados do prontuário eletrônico
(SOUL MV). O desenho do estudo está em `Projeto_sepse_07_07.pdf` e segue o processo KDD (Descoberta de Conhecimento em
Bases de Dados).

## Escopo atual

O repositório contém só a parte do pipeline que **não depende dos dados**: a divisão e a validação cruzada
estratificadas, o catálogo dos 8 algoritmos do Quadro 4, as grades de hiperparâmetros, o tratamento do desbalanceamento,
as métricas do Quadro 5, a avaliação final e a explicação com SHAP.

Não há base de dados versionada no repositório. Os testes geram dados genéricos em memória e podem gravar arquivos em
diretórios temporários. Os dados reais dependem de aprovação em comitê de ética, do
conector com o prontuário e de definições de desenho ainda em aberto (ver `docs/entendimento-do-projeto.md`). O
**pré-processamento** (limpeza, valores ausentes, codificação e escolha das variáveis) depende desses dados e ainda não
existe: o pipeline tem um espaço reservado para ele, e até lá espera uma tabela já numérica e sem ausentes.

O [relatório técnico](docs/relatorio-tecnico.pdf) resume a implementação e as questões do estudo. O
[material de estudo](docs/material-de-estudo.pdf) explica os conceitos; suas fontes editáveis estão na pasta `docs/`.

## Módulos

| Módulo | O que faz |
|---|---|
| `divisao.py` | Lê a tabela (uma linha por recém-nascido, identificador `id_prontuario` e desfecho `sepse_tardia` 0/1) e divide em treino (80%) e teste (20%), estratificado pelo desfecho |
| `modelos.py` | Catálogo dos 8 algoritmos (RL, NB, KNN, DT, RF, GB, XGBoost, MLP), duas grades de hiperparâmetros por algoritmo, três modos de desbalanceamento (nenhum, pesos de classe, SMOTE) e montagem dos pipelines |
| `validacao.py` | Busca em grade (`GridSearchCV`) e validação cruzada estratificada com 5 dobras, simples e aninhada, só com o treino |
| `avaliacao.py` | Escolhe o melhor modelo pela validação antes de ler o teste, calcula intervalos de 95% por bootstrap e gera curvas ROC e matriz de confusão |
| `explicacao.py` | Valores SHAP do melhor modelo, modelo final salvo (pipeline e descrição em JSON) e função `prever` |

## Princípios metodológicos

- O teste deve permanecer reservado até a avaliação final. O código permite execuções repetidas e `explicacao.py` volta a ler o teste.
- Na validação, o pipeline ajusta transformações fornecidas, pesos e SMOTE usando o treino de cada rodada. Os testes
  verificam alguns cenários de vazamento; a seleção e o preparo dos dados de entrada ainda precisam evitar outros.
- O desempenho é estimado pela busca simples e pela validação cruzada aninhada, usada para comparar os algoritmos.
  Selecionar o melhor entre várias alternativas também pode favorecer uma estimativa de validação otimista.
- O F1-score calculado com `predict` é a métrica principal de seleção; acurácia, precisão, sensibilidade,
  especificidade e AUROC também são registradas.
- Nos modelos sem suporte a pesos de classe no scikit-learn (KNN, NB e MLP), esse modo não aplica ajuste; o SMOTE cobre
  os 8 modelos e roda só no treino de cada ajuste.

## Como executar

### Portal de pesquisa

O portal da [issue #1](https://github.com/cocaioo/TCC/issues/1) tem três páginas sem login.
`frontend/` contém as páginas e os recursos do navegador. `backend/` contém o servidor,
os avisos por e-mail, a execução das rodadas e a publicação. Os scripts Python na raiz
continuam sendo o pipeline de pesquisa e podem ser executados separadamente.

Da raiz do projeto, inicie o portal e abra [http://127.0.0.1:8000](http://127.0.0.1:8000):

```powershell
.venv\Scripts\python.exe -m backend.servidor
```

Em outro terminal, gere um CSV de demonstração, envie-o na página **Enviar dados** e copie
o protocolo retornado. O pesquisador encontra o arquivo recebido em
`data/portal/privado/envios/<protocolo>/recebido.csv`.

```powershell
New-Item -ItemType Directory -Force data | Out-Null
.venv\Scripts\python.exe -m backend.cli gerar-sintetica data/demo-portal.csv
.venv\Scripts\python.exe -m backend.cli envios
.venv\Scripts\python.exe -m backend.cli analisar data/demo-portal.csv --sintetica --protocolo PROTOCOLO
```

Use o protocolo exibido no lugar de `PROTOCOLO`. Nesse exemplo o CSV sintético já está preparado.
Em uma análise real, envie ao comando o caminho do CSV preparado pelo pesquisador. O terminal
mostra o identificador e a etapa atual da rodada. A análise independe da aba do navegador.
Use `python -m backend.cli rodadas` para consultar o estado de outro terminal e
`data/portal/privado/rodadas/<rodada>/execucao.log` para ver detalhes de uma falha.

Após revisar a rodada, publique-a explicitamente:

```powershell
.venv\Scripts\python.exe -m backend.cli publicar RODADA
```

Use o identificador exibido no lugar de `RODADA`. Para uma rodada real, forneça também
`--conclusao "Conclusão revisada do teste reservado"`. A página **Resultados** lê somente os
artefatos agregados publicados em `data/portal/publicado/`. Ela não tem rotas para os arquivos privados.

Para os avisos por e-mail, configure no processo que serve o formulário
`TCC_SMTP_HOST`, `TCC_SMTP_FROM` e `TCC_SMTP_TO`. A porta padrão é 587 e o STARTTLS
fica ativo. Se necessário, defina `TCC_SMTP_PORT`, `TCC_SMTP_USER` e `TCC_SMTP_PASSWORD`.
O estado do aviso aparece em `backend.cli envios`. Para repetir uma tentativa, execute
`python -m backend.cli notificar PROTOCOLO` no mesmo ambiente de configuração.

Como alternativa às variáveis de configuração, use `data/portal/smtp.json` (ou
`smtp.json` dentro de `TCC_DATA_DIR`) com as chaves `host`, `port`, `from`, `to`
e `user`. O arquivo local fica fora do Git. Em contas que usam senha de app, inicie
com `python -m backend.servidor --senha-smtp` para informar a senha sem eco no terminal,
ou disponibilize `TCC_SMTP_PASSWORD` no ambiente do serviço. O SMTP autenticado
envia apenas o protocolo do envio.

A página de resultados acompanha a revisão, o processamento e a publicação.
O status público informa somente a fase geral. As rodadas já publicadas continuam
disponíveis durante uma nova análise.

No ambiente institucional, defina `TCC_DATA_DIR` para apontar para o armazenamento protegido.
Use `backend.servidor --publico` na instância de consulta para desabilitar o upload e dê a essa
instância acesso apenas às publicações e ao front-end. O servidor local serve em loopback por padrão.

### Pipeline de pesquisa

Os comandos são para Windows (PowerShell), a partir da pasta do projeto. Veja o [guia de execução](docs/execucao.md) para contratos, saídas e limitações.

```powershell
# Criar o ambiente virtual e instalar as dependências
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt

# Listar o catálogo de modelos (combinações das grades e ajuste de desbalanceamento de cada algoritmo)
.venv\Scripts\python.exe modelos.py --listar

# Testes automáticos
.venv\Scripts\python.exe -m pytest
```

Os testes usam uma tabela numérica genérica, criada na memória por `tests/dados_genericos.py`, sem nenhum significado
clínico. Ela serve só para verificar a mecânica do pipeline; alguns testes gravam arquivos temporários e nenhum número
dela é resultado do estudo.

Quando houver dados reais e pré-processamento, a sequência de execução será: `divisao.py` (gera treino e teste),
`validacao.py` (uma vez por modo de desbalanceamento), `avaliacao.py` e `explicacao.py`. Cada um tem `--help`.

## Estrutura

```
divisao.py                 leitura da tabela e divisão treino/teste
modelos.py                 catálogo dos 8 algoritmos, grades de hiperparâmetros e montagem dos pipelines
validacao.py               busca em grade e validação cruzada (simples e aninhada)
avaliacao.py               avaliação final no teste, curvas ROC e matriz de confusão
explicacao.py              valores SHAP do vencedor, modelo final salvo e função prever
tests/                     testes automáticos (pytest), um arquivo por módulo
docs/                      entendimento do projeto, relatório técnico e material de estudo
Projeto_sepse_07_07.pdf    projeto de pesquisa (arquivo local, ignorado pelo git)
requirements.txt           dependências
```

A pasta `data/` está no `.gitignore`. Mantenha dados privados fora do controle de versão; essa regra não impede uma
inclusão forçada ou o armazenamento em outra pasta.
