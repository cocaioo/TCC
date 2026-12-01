const field = document.getElementById("arquivo");
const form = document.getElementById("upload");
const drop = document.getElementById("drop");
const submit = document.getElementById("submit");
const selected = document.getElementById("selected");
const error = document.getElementById("upload-error");
const receipt = document.getElementById("receipt");
const availability = document.getElementById("availability");
let file;
let submitting = false;

function choose(candidate) {
  if (submitting) return;
  file = undefined;
  error.textContent = "";
  receipt.hidden = true;
  if (candidate) {
    if (!/\.csv$/i.test(candidate.name) || !candidate.size) {
      error.textContent = "Selecione um arquivo CSV com conteúdo.";
    } else if (candidate.size > 10 * 1024 * 1024) {
      error.textContent = "O arquivo CSV deve ter até 10 MB.";
    } else {
      file = candidate;
    }
  }
  selected.textContent = file ? "Selecionado: " + file.name : "";
  submit.disabled = !file;
}

field.addEventListener("change", () => choose(field.files[0]));
drop.addEventListener("dragover", event => {
  event.preventDefault();
  drop.classList.add("drag");
});
drop.addEventListener("dragleave", () => drop.classList.remove("drag"));
drop.addEventListener("drop", event => {
  event.preventDefault();
  drop.classList.remove("drag");
  if (submitting) return;
  field.value = "";
  choose(event.dataTransfer.files[0]);
});

form.addEventListener("submit", async event => {
  event.preventDefault();
  if (!file || submitting) return;
  submitting = true;
  submit.disabled = field.disabled = true;
  submit.textContent = "Enviando…";
  error.textContent = "";
  try {
    const response = await fetch("api/envios", {
      method: "POST",
      headers: {"Content-Type": "text/csv"},
      body: file
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.erro);
    document.getElementById("protocol").textContent = result.protocolo;
    receipt.hidden = false;
    field.value = selected.textContent = "";
    file = undefined;
  } catch (exception) {
    error.textContent = exception instanceof TypeError
      ? "O envio falhou. Verifique a conexão e tente novamente."
      : exception.message;
  } finally {
    submitting = field.disabled = false;
    submit.disabled = !file;
    submit.textContent = "Enviar CSV";
  }
});

try {
  const response = await fetch("api/config");
  if (!response.ok && response.status !== 404) throw new Error();
  const config = response.ok ? await response.json() : {envio_disponivel: false};
  form.hidden = !config.envio_disponivel;
  availability.textContent = config.envio_disponivel ? "" : "Envio disponível no ambiente de pesquisa.";
} catch {
  availability.textContent = "Não foi possível verificar o envio. Atualize a página para tentar novamente.";
}
