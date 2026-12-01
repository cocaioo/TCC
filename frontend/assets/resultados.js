const get = id => document.getElementById(id);
const metricas = {
  f1: "F1", auroc: "AUROC", acuracia: "Acurácia", precisao: "Precisão",
  recall: "Sensibilidade", especificidade: "Especificidade"
};
const modelos = {
  RL: "Regressão logística", NB: "Naive Bayes", KNN: "K-vizinhos mais próximos",
  DT: "Árvore de decisão", RF: "Random Forest", GB: "Gradient Boosting",
  XGBoost: "XGBoost", MLP: "Rede neural MLP"
};
const modos = {nenhum: "Sem ajuste", class_weight: "Pesos de classe", smote: "SMOTE"};
const decimal = new Intl.NumberFormat("pt-BR", {minimumFractionDigits: 3, maximumFractionDigits: 3});
const percent = new Intl.NumberFormat("pt-BR", {style: "percent", maximumFractionDigits: 1});
const date = new Intl.DateTimeFormat("pt-BR", {dateStyle: "medium", timeStyle: "short"});
const stage = get("stage");
const mode = get("mode");
const roundSelect = get("round");
let report;
let pending;
let roundIds = [];
let checking = false;

const progress = {
  inativo: ["Aguardando dados", "Os resultados aparecerão após o processamento e a publicação."],
  revisao: ["Aguardando revisão dos dados", "O pesquisador prepara a base antes de iniciar a análise."],
  processando: ["Processando dados", "A análise está em andamento. Esta página se atualiza automaticamente."],
  publicacao: ["Aguardando publicação", "A análise terminou e os resultados aguardam revisão."],
  falhou: ["Resultados ainda indisponíveis", "A última análise não foi concluída."]
};

function set(id, text) {
  get(id).textContent = text;
}

function addRow(body, label, values) {
  const row = body.insertRow();
  const header = document.createElement("th");
  header.scope = "row";
  header.textContent = label;
  row.append(header);
  for (const value of values) row.insertCell().textContent = value;
  return row;
}

function metric(metricName, value) {
  return metricName === "recall" ? percent.format(value) : decimal.format(value);
}

function interval(metricName, values) {
  return values.map(value => metric(metricName, value)).join(" a ");
}

function graphic(key) {
  return "/api/rodadas/" + report.rodada.id + "/graficos/" + report.graficos[key];
}

function comparison() {
  if (!report) return;
  const source = stage.value;
  const adjustment = mode.value;
  const label = stage.selectedOptions[0].textContent + " · " + modos[adjustment];
  set("comparison-caption", label);
  const body = get("comparison");
  body.replaceChildren();
  const rows = report.comparacoes.filter(row => row.modo === adjustment);
  rows.sort((first, second) => second.validacao.f1 - first.validacao.f1);
  for (const row of rows) {
    const name = modelos[row.modelo];
    const winner = report.vencedor.modelo === row.modelo && report.vencedor.modo === adjustment;
    const unsupported = adjustment === "class_weight" && !row.pesos_aplicados;
    const suffix = (winner ? " · selecionado" : "") + (unsupported ? " · sem suporte a pesos" : "");
    const tableRow = addRow(body, name + suffix, Object.keys(metricas).map(key => metric(key, row[source][key])));
    tableRow.classList.toggle("winner", winner);
    const details = document.createElement("details");
    const summary = document.createElement("summary");
    const params = document.createElement("p");
    summary.textContent = "Ver parâmetros";
    params.textContent = row.hiperparametros;
    details.append(summary, params);
    tableRow.insertCell().append(details);
  }
  const validation = source === "validacao";
  const rocLabel = (validation ? "Previsões fora da dobra no treino" : "Teste reservado") + " · " + modos[adjustment];
  get("roc").src = graphic((validation ? "oof_" : "teste_") + adjustment);
  get("roc").alt = "Curvas ROC dos oito modelos. " + rocLabel + ".";
  set("roc-caption", rocLabel + (validation ? ". O gráfico reúne as previsões fora da dobra." : "."));
}

function display() {
  const {rodada, vencedor, conclusao, shap} = report;
  const {vp, fn, vn, fp} = vencedor.confusao;
  const positives = vp + fn;
  const negatives = vn + fp;
  const sensitivity = vp / positives;
  const total = rodada.treino.n + rodada.teste.n;
  const proportion = (rodada.treino.casos + rodada.teste.casos) / total;
  const selection = modelos[vencedor.modelo] + " · " + modos[vencedor.modo];
  const ci = interval("recall", vencedor.teste_ic95.recall);
  set("round-meta", (rodada.sintetica ? "Demonstração com dados sintéticos · " : "") +
    total + " registros (" + rodada.treino.n + " treino / " + rodada.teste.n + " teste) · " +
    percent.format(proportion) + " de casos na coorte · executada em " + date.format(new Date(rodada.executada_em)) +
    " · publicada em " + date.format(new Date(rodada.publicada_em)) + " · grade " + rodada.grade +
    " · semente " + rodada.seed);
  get("method-link").href = "/metodologia/" + encodeURIComponent(rodada.metodologia);
  set("method-link", "Consultar metodologia " + rodada.metodologia + " aplicada à rodada");
  set("answer", modelos[vencedor.modelo] + " detectou " + vp + " de " + positives + " casos no teste reservado. " +
    fn + " casos passaram despercebidos e houve " + fp + " falsos alertas entre " + negatives + " controles.");
  set("conclusion", rodada.sintetica
    ? "Resultado de demonstração com dados sintéticos. " + conclusao : conclusao);
  set("winner", selection);
  set("sensitivity", percent.format(sensitivity));
  set("sensitivity-ci", "IC 95% de " + ci);
  set("missed", fn + " de " + positives);
  set("matrix-caption", selection + " · Teste reservado · alerta acima de " + decimal.format(vencedor.limiar));
  for (const [id, value] of Object.entries(vencedor.confusao)) set(id, value);

  const intervals = get("intervals");
  intervals.replaceChildren();
  for (const [key, label] of Object.entries(metricas)) {
    const estimate = vencedor.teste_limiar[key];
    addRow(intervals, label, [metric(key, estimate), interval(key, vencedor.teste_ic95[key])]);
  }

  const importance = get("importance");
  importance.replaceChildren();
  const maxImportance = shap.reduce((limit, row) => Math.max(limit, row.valor), 0);
  for (const row of shap) {
    const entry = addRow(importance, row.variavel, [decimal.format(row.valor)]);
    const meter = document.createElement("meter");
    meter.max = maxImportance || 1;
    meter.value = row.valor;
    meter.setAttribute("aria-hidden", "true");
    entry.cells[1].prepend(meter);
  }
  stage.value = "teste";
  mode.value = vencedor.modo;
  comparison();
  get("report").hidden = false;
}

async function loadRound(id) {
  pending?.abort();
  const current = new AbortController();
  pending = current;
  get("report").hidden = true;
  set("results-error", "");
  set("results-status", "Carregando rodada…");
  try {
    const response = await fetch("/api/rodadas/" + encodeURIComponent(id), {signal: current.signal});
    if (!response.ok) throw new Error();
    const data = await response.json();
    if (pending !== current) return;
    report = data;
    display();
    set("results-status", "");
  } catch {
    if (!current.signal.aborted) {
      set("results-status", "");
      set("results-error", "Não foi possível carregar esta rodada. Selecione outra ou atualize a página.");
    }
  }
}

stage.addEventListener("change", comparison);
mode.addEventListener("change", comparison);
roundSelect.addEventListener("change", () => {
  const url = new URL(window.location.href);
  url.searchParams.set("rodada", roundSelect.value);
  history.replaceState(null, "", url);
  loadRound(roundSelect.value);
});

async function refreshResults() {
  if (checking) return;
  checking = true;
  try {
    const response = await fetch("api/andamento");
    if (response.status === 404) {
      clearInterval(refreshTimer);
      set("results-status", "A consulta de rodadas requer o servidor de pesquisa.");
      return;
    }
    if (!response.ok) throw new Error();
    const {estado, rodadas} = await response.json();
    const [title, description] = progress[estado] ?? progress.inativo;
    const panel = get("progress-panel");
    panel.hidden = Boolean(rodadas.length) && (estado === "inativo" || estado === "falhou");
    get("progress-spinner").hidden = !["revisao", "processando"].includes(estado);
    if (get("progress-title").textContent !== title) {
      set("progress-title", title);
      set("progress-description", description);
    }

    const ids = rodadas.map(item => item.id);
    if (ids.join() !== roundIds.join()) {
      const before = roundSelect.value;
      roundSelect.replaceChildren();
      for (const item of rodadas) {
        const label = (item.sintetica ? "Demonstração" : "Rodada") + " · " +
          date.format(new Date(item.publicada_em)) + " · " + item.id.slice(0, 8);
        roundSelect.add(new Option(label, item.id));
      }
      const requested = new URLSearchParams(window.location.search).get("rodada");
      if (ids.includes(requested)) roundSelect.value = requested;
      roundIds = ids;
      get("round-control").hidden = !ids.length;
      if (roundSelect.value && roundSelect.value !== before) loadRound(roundSelect.value);
      if (!ids.length) {
        pending?.abort();
        get("report").hidden = true;
      }
    }
    if (!ids.length) set("results-status", "");
  } catch {
    if (!roundIds.length) set("results-status", "Não foi possível consultar a análise. Tentando novamente…");
  } finally {
    checking = false;
  }
}

const refreshTimer = setInterval(refreshResults, 5000);
refreshResults();
