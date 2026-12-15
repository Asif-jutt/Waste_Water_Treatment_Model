const $ = (id) => document.getElementById(id);
const PHASES = ["PROCESSPHASE_INLET", "PROCESSPHASE_OUTLET"];
const HDR = { "Content-Type": "application/json" };
// Edit this map with the correct engineering unit of each sensor. Unlisted names use the guess below.
const UNITS = {};
const unitOf = (n) => UNITS[n] ?? (/NH4|NO3|NO2|PO4|O2|COD|TSS|SS$/i.test(n) ? "mg/L" : /TEMP/i.test(n) ? "°C" : /FLOW|^Q/i.test(n) ? "m³/h" : /PH$/i.test(n) ? "pH" : "");
let meta, csvText = "", sampleIndex = 0;
const charts = {};

async function api(url, options) {
  const res = await fetch(url, options);
  let data;
  try { data = await res.json(); } catch { throw new Error("Server error (" + res.status + ")."); }
  if (!res.ok) throw new Error(data.error || "Request failed.");
  return data;
}

function mk(id, cfg) {
  if (charts[id]) charts[id].destroy();
  charts[id] = new Chart($(id), cfg);
}

function buildInputs() {
  $("inputs").innerHTML = meta.sensors.map((name) => {
    const r = meta.ranges[name], u = unitOf(name);
    const label = `${name}${u ? ` <span class="unit">(${u})</span>` : ""}`;
    if (PHASES.includes(name)) {
      return `<label class="field">${label}<select id="${name}"><option value="1">1</option><option value="2">2</option></select></label>`;
    }
    return `<label class="field">${label}<span class="hint">Training range ${(+r.min).toFixed(2)} to ${(+r.max).toFixed(2)}</span><span class="pair">
      <input type="range" id="${name}_r" min="${r.min}" max="${r.max}" step="any" aria-label="${name} slider">
      <input type="number" id="${name}" step="any" required></span></label>`;
  }).join("");
  const cont = meta.sensors.filter((n) => !PHASES.includes(n));
  cont.forEach((n) => {
    $(n + "_r").oninput = () => { $(n).value = (+$(n + "_r").value).toFixed(3); };
    $(n).oninput = () => { $(n + "_r").value = $(n).value; };
  });
  $("sweepVar").innerHTML = cont.map((n) => `<option value="${n}">${n}${unitOf(n) ? " (" + unitOf(n) + ")" : ""}</option>`).join("");
}

function fill(values) {
  meta.sensors.forEach((n) => {
    const v = values[n];
    if (PHASES.includes(n)) { $(n).value = String(Math.round(v)); return; }
    $(n).value = +(+v).toFixed(4);
    $(n + "_r").value = v;
  });
  $("datetime").value = values.datetime;
  clearResult();
}

function clearResult() {
  $("pred").textContent = $("base").textContent = "--";
  $("diff").textContent = "";
  $("warnings").innerHTML = "";
  $("error").textContent = "";
}

function reset() {
  const v = {};
  meta.sensors.forEach((n) => (v[n] = meta.ranges[n].median));
  v.datetime = meta.samples[0].datetime;
  fill(v);
}

function getBody() {
  const body = { datetime: $("datetime").value };
  meta.sensors.forEach((n) => (body[n] = $(n).value));
  return body;
}

const predict = (body) => api("/api/predict", { method: "POST", headers: HDR, body: JSON.stringify(body) });

$("form").onsubmit = async (e) => {
  e.preventDefault();
  clearResult();
  $("go").disabled = true;
  $("go").textContent = "Predicting...";
  try {
    const out = await predict(getBody());
    $("pred").textContent = out.prediction.toFixed(2);
    $("base").textContent = out.baseline.toFixed(2);
    const d = out.prediction - out.baseline;
    $("diff").textContent = `Final model is ${Math.abs(d).toFixed(2)} mg/L ${d >= 0 ? "above" : "below"} the baseline.`;
    out.warnings.forEach((w) => {
      const li = document.createElement("li");
      li.textContent = w;
      $("warnings").appendChild(li);
    });
  } catch (err) {
    $("error").textContent = err.message;
  }
  $("go").disabled = false;
  $("go").textContent = "Predict";
};

$("upload").onclick = async () => {
  const file = $("file").files[0];
  $("table").innerHTML = "";
  $("download").hidden = true;
  if (!file) { $("batchMsg").textContent = "Choose a CSV file first."; return; }
  const fd = new FormData();
  fd.append("file", file);
  $("batchMsg").textContent = "Working...";
  $("upload").disabled = true;
  try {
    const out = await api("/api/predict-batch", { method: "POST", body: fd });
    csvText = out.csv;
    $("batchMsg").textContent = `${out.count} rows predicted (showing up to 100). ${out.warnings.join(" ")}`;
    const table = $("table");
    const head = table.insertRow();
    ["Date and time", "Predicted T1_NH4 (mg/L)"].forEach((t) => {
      const th = document.createElement("th"); th.textContent = t; head.appendChild(th);
    });
    out.preview.forEach((r) => {
      const tr = table.insertRow();
      tr.insertCell().textContent = r.datetime;
      tr.insertCell().textContent = r.predicted_T1_NH4;
    });
    $("download").hidden = false;
  } catch (err) {
    $("batchMsg").textContent = err.message;
  }
  $("upload").disabled = false;
};

$("download").onclick = () => {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([csvText], { type: "text/csv" }));
  a.download = "predictions.csv";
  a.click();
  URL.revokeObjectURL(a.href);
};

$("sweepGo").onclick = async () => {
  const n = $("sweepVar").value, r = meta.ranges[n], base = getBody(), N = 15;
  $("sweepGo").disabled = true;
  $("sweepText").textContent = "Running sweep...";
  try {
    const xs = Array.from({ length: N }, (_, i) => r.min + ((r.max - r.min) * i) / (N - 1));
    const ys = await Promise.all(xs.map((x) => predict({ ...base, [n]: x }).then((o) => o.prediction)));
    mk("sweep", {
      type: "line",
      data: { labels: xs.map((x) => x.toFixed(2)), datasets: [{ label: "Predicted T1_NH4 (mg/L)", data: ys, borderColor: "#0f8b8d", backgroundColor: "#0f8b8d33", fill: true, tension: .25 }] },
      options: {
        maintainAspectRatio: false, scales: {
          x: { title: { display: true, text: n + (unitOf(n) ? " (" + unitOf(n) + ")" : "") } },
          y: { title: { display: true, text: "T1_NH4 (mg/L)" } }
        }
      },
    });
    const d = ys[N - 1] - ys[0];
    $("sweepText").textContent = `Raising ${n} from its minimum to its maximum ${d >= 0 ? "increases" : "decreases"} predicted NH4 by ${Math.abs(d).toFixed(2)} mg/L with all other inputs held constant. This is the model's learned association, not proof of causation.`;
  } catch (err) {
    $("sweepText").textContent = err.message;
  }
  $("sweepGo").disabled = false;
};

function drawAnalysis() {
  const m = meta.metrics, b = meta.baseline_metrics;
  const rows = [["R²", "r2", ""], ["RMSE", "rmse", " mg/L"], ["MAE", "mae", " mg/L"], ["sMAPE", "smape", "%"]];
  $("metrics").innerHTML = rows.map(([l, k, u]) => `<div class="card">${l}<b>${m[k].toFixed(3)}${u}</b></div>`).join("");
  $("compare").innerHTML = "<tr><th>Metric</th><th>Ridge baseline</th><th>Final model</th></tr>" +
    rows.map(([l, k, u]) => `<tr><td>${l}</td><td>${b[k].toFixed(3)}${u}</td><td>${m[k].toFixed(3)}${u}</td></tr>`).join("");

  const pts = meta.test_points, all = pts.flat();
  const lo = Math.min(...all), hi = Math.max(...all);
  const res = pts.map(([a, p]) => ({ x: p, y: p - a }));
  const rv = res.map((r) => r.y), mean = rv.reduce((s, v) => s + v, 0) / rv.length;
  const sd = Math.sqrt(rv.reduce((s, v) => s + (v - mean) ** 2, 0) / rv.length);
  const rmin = Math.min(...rv), rmax = Math.max(...rv), B = 15, w = (rmax - rmin) / B || 1;
  const bins = Array(B).fill(0);
  rv.forEach((v) => bins[Math.min(B - 1, Math.floor((v - rmin) / w))]++);

  if (!window.Chart) return;
  Chart.defaults.color = document.body.classList.contains("dark") ? "#93adc2" : "#5a7184";
  const ax = (x, y) => ({ x: { title: { display: true, text: x } }, y: { title: { display: true, text: y } } });
  mk("scatter", {
    type: "scatter", data: {
      datasets: [
        { label: "Test samples", data: pts.map(([x, y]) => ({ x, y })), backgroundColor: "#0f8b8d99" },
        { type: "line", label: "Perfect prediction", data: [{ x: lo, y: lo }, { x: hi, y: hi }], borderColor: "#d64545", pointRadius: 0 }]
    },
    options: { maintainAspectRatio: false, scales: ax("Actual (mg/L)", "Predicted (mg/L)") }
  });
  mk("resid", {
    type: "scatter", data: {
      datasets: [
        { label: "Residual", data: res, backgroundColor: "#0f8b8d99" },
        { type: "line", label: "Zero error", data: [{ x: lo, y: 0 }, { x: hi, y: 0 }], borderColor: "#d64545", pointRadius: 0 }]
    },
    options: { maintainAspectRatio: false, scales: ax("Predicted (mg/L)", "Predicted minus actual (mg/L)") }
  });
  mk("hist", {
    type: "bar", data: {
      labels: bins.map((_, i) => (rmin + w * (i + .5)).toFixed(2)),
      datasets: [{ label: "Samples", data: bins, backgroundColor: "#0f8b8d" }]
    },
    options: { maintainAspectRatio: false, scales: ax("Residual (mg/L)", "Count") }
  });
  mk("importance", {
    type: "bar", data: {
      labels: meta.importance.map((i) => i[0]),
      datasets: [{ label: "Drop in R² when shuffled", data: meta.importance.map((i) => i[1]), backgroundColor: "#0f8b8d" }]
    },
    options: { indexAxis: "y", maintainAspectRatio: false, scales: { y: { ticks: { autoSkip: false } } } }
  });

  const top = [...meta.importance].sort((a, c) => c[1] - a[1]).slice(0, 3).map((i) => i[0]);
  const gain = b.rmse > 0 ? (100 * (1 - m.rmse / b.rmse)).toFixed(0) : "0";
  $("interp").innerHTML = `
    <p><b>Accuracy.</b> R² = ${m.r2.toFixed(3)} and RMSE = ${m.rmse.toFixed(2)} mg/L on held-out data. The final model cuts RMSE by about ${gain}% compared with the linear Ridge baseline, which suggests NH4 depends on the inputs in a nonlinear way.</p>
    <p><b>Parity and residuals.</b> Points close to the red diagonal are accurate. Residuals have mean ${mean.toFixed(3)} mg/L and standard deviation ${sd.toFixed(2)} mg/L. A mean near zero means little systematic bias. A funnel shape in the residual plot would mean errors grow at high NH4, typical of shock loads that sensors capture poorly.</p>
    <p><b>Drivers.</b> The most influential inputs are ${top.join(", ")}. In nitrification, ammonium removal rate depends on dissolved oxygen, temperature, hydraulic load and the aeration phase, so signals tied to these should rank high. Importance shows predictive usefulness, not causation.</p>
    <p><b>Sensitivity.</b> The sweep above moves one input across its training range while holding others fixed. Real plant variables are correlated, so large single-variable moves may describe conditions the plant never reaches.</p>`;
}

$("theme").onclick = () => {
  const dark = document.body.classList.toggle("dark");
  $("theme").textContent = dark ? "Light mode" : "Dark mode";
  if (meta) drawAnalysis();
};

(async () => {
  try {
    meta = await api("/api/metadata");
  } catch (err) {
    $("modelName").textContent = "Could not load model: " + err.message;
    return;
  }
  $("modelName").textContent = "Model: " + meta.model_name;
  $("dataInfo").textContent = `Dataset: Agtrup BlueKolding plant data, ${meta.n_train} training and ${meta.n_test} test records.`;
  buildInputs();
  reset();
  $("sample").onclick = () => fill(meta.samples[sampleIndex++ % meta.samples.length]);
  $("reset").onclick = reset;
  drawAnalysis();
  $("sweepGo").click();
})();