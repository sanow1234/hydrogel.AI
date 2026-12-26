"use strict";

// The default view includes every observation; filters only apply after user interaction.
const observationRows = Array.from(document.querySelectorAll("#observation-table tbody tr"));
const filters = {
  split: document.getElementById("filter-split"),
  model: document.getElementById("filter-model"),
  dataset: document.getElementById("filter-dataset"),
  search: document.getElementById("filter-search"),
};
function filterObservations() {
  const search = filters.search.value.trim().toLowerCase();
  let count = 0;
  for (const row of observationRows) {
    const visible = (!filters.split.value || row.dataset.split === filters.split.value)
      && (!filters.model.value || row.dataset.model === filters.model.value)
      && (!filters.dataset.value || row.dataset.dataset === filters.dataset.value)
      && (!search || row.textContent.toLowerCase().includes(search));
    row.hidden = !visible;
    if (visible) count++;
  }
  document.getElementById("row-count").textContent = `${count} / ${observationRows.length}개 표시`;
}
for (const element of Object.values(filters)) element.addEventListener("input", filterObservations);
document.getElementById("reset-filters").addEventListener("click", () => {
  Object.values(filters).forEach(element => { element.value = ""; });
  filterObservations();
});

// 학습 및 평가 상세 정보는 필요한 항목만 펼친다.
const panels = Array.from(document.querySelectorAll(".detail-panel"));
const toggleDetails = document.getElementById("toggle-details");
function updateDetailsButton() {
  toggleDetails.textContent = panels.every(panel => panel.open) ? "모두 접기" : "모두 펼치기";
}
toggleDetails.addEventListener("click", () => {
  const open = !panels.every(panel => panel.open);
  panels.forEach(panel => { panel.open = open; });
  updateDetailsButton();
});
panels.forEach(panel => panel.addEventListener("toggle", updateDetailsButton));
function openLinkedPanel() {
  const target = document.getElementById(location.hash.slice(1));
  if (target instanceof HTMLDetailsElement) target.open = true;
}
document.querySelectorAll(".sidebar nav a").forEach(link => {
  link.addEventListener("click", () => {
    const target = document.querySelector(link.getAttribute("href"));
    if (target instanceof HTMLDetailsElement) target.open = true;
  });
});
window.addEventListener("hashchange", openLinkedPanel);
openLinkedPanel();

const modelColors = { A: "#176fa5", B: "#00977d", C: "#ba7425", D: "#8054ad" };
const splitLabels = { random: "무작위", concentration: "농도별" };
const modelNames = ["A", "B", "C", "D"];
const format = (number, precision = 6) => Number(number).toPrecision(precision);

function renderBars(predictions) {
  const chart = document.getElementById("prediction-bars");
  const values = predictions.map(row => row.predicted_conductance_S);
  const scale = Math.max(...values.map(Math.abs)) || 1;
  const normalized = values.map(value => value / scale);
  const lower = Math.min(0, ...normalized);
  const upper = Math.max(0, ...normalized) || (lower === 0 ? 1 : 0);
  const span = upper - lower || 1;
  const zero = -lower / span * 100;
  chart.replaceChildren();
  chart.style.setProperty("--zero", `${zero}%`);
  for (const model of modelNames) {
    const group = document.createElement("div");
    group.className = "bar-model";
    const name = document.createElement("strong");
    name.textContent = `Model ${model}`;
    group.append(name);
    const bars = document.createElement("div");
    bars.className = "bar-pair";
    for (const method of ["random", "concentration"]) {
      const item = predictions.find(row => row.model === model && row.split_method === method);
      const line = document.createElement("div");
      line.className = "bar-line";
      const label = document.createElement("span");
      label.className = "bar-label";
      label.textContent = splitLabels[method];
      const track = document.createElement("div");
      track.className = "bar-track";
      const bar = document.createElement("i");
      bar.className = `bar-fill ${method}`;
      const value = item.predicted_conductance_S / scale;
      bar.style.left = `${(Math.min(0, value) - lower) / span * 100}%`;
      bar.style.width = `${Math.abs(value) / span * 100}%`;
      track.append(bar);
      const number = document.createElement("span");
      number.className = "bar-value";
      number.textContent = `${format(item.predicted_conductance_S, 7)} S`;
      number.title = String(item.predicted_conductance_S);
      line.append(label, track, number);
      bars.append(line);
    }
    group.append(bars);
    chart.append(group);
  }
}

let lastPrediction = null;
function drawCurve(canvas, method, result, inputFrequency, bounds) {
  const rect = canvas.getBoundingClientRect();
  if (!rect.width || !rect.height) return;
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.round(rect.width * ratio);
  canvas.height = Math.round(rect.height * ratio);
  const context = canvas.getContext("2d");
  context.setTransform(ratio, 0, 0, ratio, 0, 0);
  const width = rect.width, height = rect.height;
  const left = 69, right = width - 18, top = 18, bottom = height - 48;
  const frequencies = result.frequency_Hz;
  const xMin = Math.log10(frequencies[0]), xMax = Math.log10(frequencies[frequencies.length - 1]);
  const x = value => left + (Math.log10(value) - xMin) / (xMax - xMin) * (right - left);
  const y = value => bottom - (value - bounds.min) / (bounds.max - bounds.min) * (bottom - top);
  context.clearRect(0, 0, width, height);
  context.font = "11px Segoe UI, Arial, sans-serif";
  context.fillStyle = "#53677b";
  context.strokeStyle = "#e3e9ef";
  context.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const value = bounds.min + (bounds.max - bounds.min) * i / 4;
    const pos = y(value);
    context.beginPath(); context.moveTo(left, pos); context.lineTo(right, pos); context.stroke();
    context.textAlign = "right"; context.textBaseline = "middle";
    context.fillText(format(value, 4), left - 7, pos);
  }
  for (let i = 0; i <= 4; i++) {
    const frequency = 10 ** (xMin + (xMax - xMin) * i / 4);
    const pos = left + (right - left) * i / 4;
    context.beginPath(); context.moveTo(pos, top); context.lineTo(pos, bottom); context.stroke();
    context.textBaseline = "top"; context.textAlign = i === 0 ? "left" : i === 4 ? "right" : "center";
    context.fillText(format(frequency, 3), pos, bottom + 6);
  }
  context.textAlign = "center";
  context.fillText("주파수 (Hz, log scale)", (left + right) / 2, bottom + 25);
  context.save(); context.translate(12, (top + bottom) / 2); context.rotate(-Math.PI / 2);
  context.textAlign = "center"; context.textBaseline = "middle"; context.fillText("컨덕턴스 (S)", 0, 0); context.restore();
  context.save(); context.strokeStyle = "#64748b"; context.setLineDash([4, 4]);
  context.beginPath(); context.moveTo(x(inputFrequency), top); context.lineTo(x(inputFrequency), bottom); context.stroke(); context.restore();
  for (const curve of result.curves.filter(item => item.split_method === method)) {
    context.strokeStyle = modelColors[curve.model]; context.lineWidth = 2;
    context.beginPath();
    curve.predictions_S.forEach((value, index) => {
      const px = x(frequencies[index]), py = y(value);
      if (index === 0) context.moveTo(px, py); else context.lineTo(px, py);
    });
    context.stroke();
    const point = result.predictions.find(item => item.split_method === method && item.model === curve.model);
    context.fillStyle = modelColors[curve.model]; context.strokeStyle = "white"; context.lineWidth = 1.5;
    context.beginPath(); context.arc(x(inputFrequency), y(point.predicted_conductance_S), 4.5, 0, 2 * Math.PI); context.fill(); context.stroke();
  }
}

function renderCurves(result, inputFrequency) {
  const values = result.curves.flatMap(curve => curve.predictions_S);
  const minimum = Math.min(...values), maximum = Math.max(...values);
  const padding = (maximum - minimum) * 0.05 || Math.abs(maximum) * 0.05 || 1e-12;
  const bounds = {min: minimum - padding, max: maximum + padding};
  for (const method of ["random", "concentration"])
    drawCurve(document.getElementById(`curve-${method}`), method, result, inputFrequency, bounds);
}
window.addEventListener("resize", () => {
  if (lastPrediction && !document.getElementById("prediction-results").hidden)
    renderCurves(lastPrediction.result, lastPrediction.frequency);
});

const predictionForm = document.getElementById("prediction-form");
const staticDataElement = document.getElementById("static-model-data");
const staticModelData = staticDataElement ? JSON.parse(staticDataElement.textContent) : null;
predictionForm.addEventListener("submit", async event => {
  event.preventDefault();
  const message = document.getElementById("prediction-message");
  const button = predictionForm.querySelector("button");
  const rows = document.querySelectorAll("#prediction-output tbody tr");
  document.getElementById("prediction-results").hidden = true;
  lastPrediction = null;
  for (const row of rows) for (let column = 1; column <= 2; column++) {
    row.cells[column].textContent = "—";
    row.cells[column].removeAttribute("title");
  }
  button.disabled = true;
  message.textContent = "예측값을 계산하고 있습니다.";
  try {
    const values = Object.fromEntries(new FormData(predictionForm));
    let result;
    if (staticModelData) {
      result = globalThis.HydrogelPrediction.predict(staticModelData, Number(values.concentration), Number(values.frequency));
    } else {
      const response = await fetch("/api/predict", {
        method: "POST", headers: {"Content-Type": "application/json"},
        body: JSON.stringify({concentration: Number(values.concentration), frequency: Number(values.frequency)}),
      });
      result = await response.json();
      if (!response.ok) throw new Error(result.error || "예측값을 계산할 수 없습니다.");
    }
    for (const row of rows) {
      for (const [index, method] of ["random", "concentration"].entries()) {
        const item = result.predictions.find(value => value.model === row.cells[0].textContent && value.split_method === method);
        row.cells[index + 1].textContent = `${Number(item.predicted_conductance_S).toPrecision(9)} S`;
        row.cells[index + 1].title = String(item.predicted_conductance_S);
      }
    }
    message.textContent = `입력 ${values.concentration} M · ${values.frequency} Hz / 무작위: ${result.conditions.random} / 농도별: ${result.conditions.concentration}`;
    lastPrediction = {result, frequency: Number(values.frequency)};
    renderBars(result.predictions);
    document.getElementById("prediction-results").hidden = false;
    requestAnimationFrame(() => renderCurves(result, Number(values.frequency)));
  } catch (error) {
    message.textContent = `예측 오류: ${error.message}`;
  } finally {
    button.disabled = false;
  }
});

const trainButton = document.getElementById("train-button");
const trainingMessage = document.getElementById("training-message");
let trainingTimer = null;
async function checkTraining() {
  try {
    const response = await fetch("/api/train/status");
    if (!response.ok) throw new Error("학습 상태를 확인할 수 없습니다.");
    const state = await response.json();
    if (state.status === "running") {
      trainingMessage.textContent = state.message;
      trainButton.disabled = true;
      trainingTimer = setTimeout(checkTraining, 1200);
    } else if (state.status === "complete") {
      trainingMessage.textContent = state.message;
      location.reload();
    } else {
      trainingMessage.textContent = state.message;
      trainButton.disabled = false;
    }
  } catch (error) {
    trainingMessage.textContent = error.message;
    trainButton.disabled = false;
  }
}
if (trainButton) trainButton.addEventListener("click", async () => {
  clearTimeout(trainingTimer);
  trainButton.disabled = true;
  trainingMessage.textContent = "학습을 시작하고 있습니다.";
  try {
    const response = await fetch("/api/train", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({start: true})});
    const state = await response.json();
    if (!response.ok) throw new Error(state.error || "학습을 시작할 수 없습니다.");
    trainingMessage.textContent = state.message;
    await checkTraining();
  } catch (error) {
    trainingMessage.textContent = error.message;
    trainButton.disabled = false;
  }
});
if (trainButton) fetch("/api/train/status").then(response => response.ok ? response.json() : null).then(state => {
  if (state?.status === "running") checkTraining();
}).catch(() => {});
