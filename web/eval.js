(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const esc = (s) =>
    String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const dash = "\u2014";
  const pct = (v) => (v == null ? dash : (v * 100).toFixed(1) + "%");
  const plain = (v) => (v == null || v === "" ? dash : String(v));
  const lossFmt = (v) => (v == null ? dash : Number(v).toFixed(3));

  const state = {
    data: null,
    selected: [],
  };

  function kpi(value, label, sub, tone) {
    return `<div class="kpi tone-${tone}">
      <div class="kpi-value">${value}</div>
      <div class="kpi-label">${esc(label)}</div>
      <div class="kpi-sub">${sub}</div></div>`;
  }

  function bestIds(rows, getter, higher) {
    let best = null;
    const ids = new Set();
    for (const row of rows) {
      const value = getter(row);
      if (value == null || Number.isNaN(value)) continue;
      if (best == null || (higher ? value > best : value < best)) {
        best = value;
        ids.clear();
        ids.add(row.id);
      } else if (value === best) {
        ids.add(row.id);
      }
    }
    return ids;
  }

  function isSelected(kind, id) {
    return state.selected.some((item) => item.kind === kind && item.id === id);
  }

  function epochsText(row) {
    if (row.epochs_ran == null && row.epochs == null) return dash;
    if (row.epochs_ran == null) return `${dash} / ${row.epochs}`;
    if (row.epochs != null && row.epochs !== row.epochs_ran) return `${row.epochs_ran} / ${row.epochs}`;
    return String(row.epochs_ran);
  }

  function metricCell(text, best, note) {
    return `<td class="${best ? "metric-best" : ""}"${best ? ' title="Best in this column"' : ""}>${text}${note || ""}</td>`;
  }

  function runCell(row, sub) {
    return `<td class="run-cell"><div class="run-id">${esc(row.id)}</div>${sub ? `<div class="run-sub">${esc(sub)}</div>` : ""}</td>`;
  }

  function checkCell(row) {
    const checked = isSelected(row.kind, row.id) ? " checked" : "";
    return `<td class="check-col"><input type="checkbox" aria-label="Compare ${esc(row.id)}"${checked} /></td>`;
  }

  function renderDetectors(rows) {
    const body = $("detector-body");
    if (!rows.length) {
      body.innerHTML = `<tr><td colspan="9" class="muted">No YOLO runs under runs/.</td></tr>`;
      return;
    }
    const precision = bestIds(rows, (row) => row.metrics && row.metrics.precision, true);
    const recall = bestIds(rows, (row) => row.metrics && row.metrics.recall, true);
    const map50 = bestIds(rows, (row) => row.metrics && row.metrics.map50, true);
    const map5095 = bestIds(rows, (row) => row.metrics && row.metrics.map50_95, true);
    body.innerHTML = rows.map((row) => {
      const metrics = row.metrics;
      const selected = isSelected(row.kind, row.id) ? " is-selected" : "";
      let note = "";
      if (metrics && metrics.best_map50_95 != null && metrics.map50_95 != null
          && Math.abs(metrics.best_map50_95 - metrics.map50_95) > 0.00005) {
        note = `<div class="metric-note">best ${pct(metrics.best_map50_95)} @ ${plain(metrics.best_epoch)}</div>`;
      }
      const sub = [row.model, row.batch != null ? `batch ${row.batch}` : ""].filter(Boolean).join(" · ");
      return `<tr class="row${selected}" data-kind="${esc(row.kind)}" data-id="${esc(row.id)}">
        ${checkCell(row)}
        ${runCell(row, sub)}
        <td>${esc(epochsText(row))}</td>
        <td>${esc(plain(row.imgsz))}</td>
        ${metricCell(pct(metrics && metrics.precision), precision.has(row.id))}
        ${metricCell(pct(metrics && metrics.recall), recall.has(row.id))}
        ${metricCell(pct(metrics && metrics.map50), map50.has(row.id))}
        ${metricCell(pct(metrics && metrics.map50_95), map5095.has(row.id), note)}
        <td>${row.weights ? "Yes" : "No"}</td>
      </tr>`;
    }).join("");
  }

  function renderEmbedders(rows) {
    const body = $("embedder-body");
    if (!rows.length) {
      body.innerHTML = `<tr><td colspan="9" class="muted">No embedding runs under runs/.</td></tr>`;
      return;
    }
    const loss = bestIds(rows, (row) => row.final_ema_loss, false);
    const recall = bestIds(rows, (row) => row.final_batch_recall1, true);
    body.innerHTML = rows.map((row) => {
      const selected = isSelected(row.kind, row.id) ? " is-selected" : "";
      return `<tr class="row${selected}" data-kind="${esc(row.kind)}" data-id="${esc(row.id)}">
        ${checkCell(row)}
        ${runCell(row, row.base_model)}
        <td>${esc(plain(row.steps))}</td>
        ${metricCell(lossFmt(row.final_ema_loss), loss.has(row.id))}
        ${metricCell(pct(row.final_batch_recall1), recall.has(row.id))}
        <td>${esc(plain(row.train_skus))}</td>
        <td>${esc(plain(row.train_images))}</td>
        <td>${esc(plain(row.sampler))}</td>
        <td>${esc(plain(row.loss))}</td>
      </tr>`;
    }).join("");
  }

  function renderKpis(data) {
    const summary = data.summary || {};
    const map50 = summary.best_map50 || {};
    const recall = summary.best_batch_recall1 || {};
    $("kpis").innerHTML = [
      kpi(plain(summary.n_detectors), "YOLO runs", "detectors with results or weights", "info"),
      kpi(plain(summary.n_embedders), "Embedders", "checkpoints with train_info.json", "info"),
      kpi(plain(summary.n_predicts), "Predict dumps", "annotated shelves under runs/detect", "info"),
      kpi(pct(map50.value), "Best mAP50", esc(map50.id || "no detector metrics yet"), map50.value == null ? "info" : "ok"),
      kpi(pct(recall.value), "Best batch recall", esc(recall.id || "no embedder recall yet"), recall.value == null ? "info" : "ok"),
    ].join("");
  }

  function figure(image, caption) {
    const text = caption || image.label || image.name;
    return `<figure class="plot">
      <img src="${esc(image.url)}" alt="${esc(text)}" loading="lazy" data-full="${esc(image.url)}" data-caption="${esc(text)}" />
      <figcaption>${esc(text)}</figcaption>
    </figure>`;
  }

  function splitImages(images) {
    const plots = [];
    const batches = new Map();
    for (const image of images || []) {
      if (image.role === "val_labels" || image.role === "val_pred") {
        if (!batches.has(image.batch)) batches.set(image.batch, {});
        batches.get(image.batch)[image.role] = image;
      } else {
        plots.push(image);
      }
    }
    return { plots, batches: [...batches.entries()].sort((a, b) => a[0] - b[0]) };
  }

  function columnMeta(row) {
    if (row.kind === "yolo_train") {
      const metrics = row.metrics || {};
      return `P ${pct(metrics.precision)} · R ${pct(metrics.recall)} · mAP50 ${pct(metrics.map50)} · mAP50-95 ${pct(metrics.map50_95)}`;
    }
    return `loss ${lossFmt(row.final_ema_loss)} · recall@1 ${pct(row.final_batch_recall1)} · ${plain(row.loss)} · ${plain(row.sampler)}`;
  }

  function renderCompare() {
    const host = $("compare");
    if (!state.data || !state.selected.length) {
      host.className = "compare-empty";
      host.innerHTML = "Select a detector or an embedder above.";
      return;
    }
    const pools = {
      yolo_train: new Map(state.data.detectors.map((row) => [row.id, row])),
      embedder: new Map(state.data.embedders.map((row) => [row.id, row])),
    };
    const rows = state.selected
      .map((item) => pools[item.kind] && pools[item.kind].get(item.id))
      .filter(Boolean);
    host.className = "compare-grid";
    host.innerHTML = rows.map((row) => {
      const { plots, batches } = splitImages(row.images);
      const plotHtml = plots.length
        ? plots.map((image) => figure(image)).join("")
        : `<p class="muted">No plots saved for this run.</p>`;
      const valHtml = batches.map(([batch, pair]) => {
        const left = pair.val_labels ? figure(pair.val_labels, `Val batch ${batch} labels`) : `<figure class="plot"><div class="predict-empty">No labels</div></figure>`;
        const right = pair.val_pred ? figure(pair.val_pred, `Val batch ${batch} predictions`) : `<figure class="plot"><div class="predict-empty">No predictions</div></figure>`;
        return `<div class="val-pair">${left}${right}</div>`;
      }).join("");
      return `<div class="compare-col">
        <h3>${esc(row.id)}</h3>
        <p class="compare-meta">${esc(columnMeta(row))}</p>
        ${plotHtml}
        ${valHtml ? `<div class="val-block">${valHtml}</div>` : ""}
      </div>`;
    }).join("");
  }

  function renderPredicts(rows) {
    $("predict-count").textContent = String(rows.length);
    const host = $("predicts");
    if (!rows.length) {
      host.innerHTML = `<p class="muted">No predict folders under runs/detect.</p>`;
      return;
    }
    host.innerHTML = rows.map((row) => {
      const image = row.images && row.images[0];
      if (!image) {
        return `<div class="predict-card">
          <div class="predict-empty">No annotated image</div>
          <span class="predict-name">${esc(row.name)}</span>
        </div>`;
      }
      const caption = `${row.id} — ${image.name}`;
      return `<button type="button" class="predict-card" data-full="${esc(image.url)}" data-caption="${esc(caption)}">
        <img src="${esc(image.url)}" alt="${esc(caption)}" loading="lazy" />
        <span class="predict-name">${esc(row.name)}</span>
      </button>`;
    }).join("");
  }

  function render() {
    const data = state.data;
    if (data.generated_at) $("generated").textContent = `updated ${data.generated_at.replace("T", " ")}`;
    renderKpis(data);
    renderDetectors(data.detectors || []);
    renderEmbedders(data.embedders || []);
    renderCompare();
    renderPredicts(data.predicts || []);
    $("status").classList.add("hidden");
  }

  function toggle(kind, id, on) {
    if (on) {
      state.selected = state.selected.filter((item) => item.kind === kind && item.id !== id);
      state.selected.push({ kind, id });
      if (state.selected.length > 2) state.selected.shift();
    } else {
      state.selected = state.selected.filter((item) => !(item.kind === kind && item.id === id));
    }
    renderDetectors(state.data.detectors || []);
    renderEmbedders(state.data.embedders || []);
    renderCompare();
  }

  function bindTable(tableId) {
    const table = $(tableId);
    table.addEventListener("click", (ev) => {
      const row = ev.target.closest("tr[data-id]");
      if (!row || ev.target.closest("input, a, button")) return;
      const box = row.querySelector("input[type=checkbox]");
      if (!box) return;
      box.checked = !box.checked;
      toggle(row.dataset.kind, row.dataset.id, box.checked);
    });
    table.addEventListener("change", (ev) => {
      const box = ev.target.closest("input[type=checkbox]");
      if (!box) return;
      const row = box.closest("tr[data-id]");
      if (!row) return;
      toggle(row.dataset.kind, row.dataset.id, box.checked);
    });
  }

  function openLightbox(url, caption) {
    $("lightbox-img").src = url;
    $("lightbox-img").alt = caption || "";
    $("lightbox-caption").textContent = caption || "";
    $("lightbox").classList.remove("hidden");
  }

  function closeLightbox() {
    $("lightbox").classList.add("hidden");
    $("lightbox-img").src = "";
  }

  async function load() {
    $("status").classList.remove("hidden", "error");
    $("status").textContent = "Loading runs\u2026";
    try {
      const response = await fetch("/api/eval/runs");
      if (!response.ok) {
        let detail = response.statusText;
        try { detail = (await response.json()).detail || detail; } catch (_) {}
        throw new Error(detail);
      }
      state.data = await response.json();
      const live = new Set();
      for (const row of state.data.detectors || []) live.add(`yolo_train:${row.id}`);
      for (const row of state.data.embedders || []) live.add(`embedder:${row.id}`);
      state.selected = state.selected.filter((item) => live.has(`${item.kind}:${item.id}`));
      render();
    } catch (err) {
      $("status").classList.remove("hidden");
      $("status").classList.add("error");
      $("status").textContent = err.message || "Could not load runs.";
    }
  }

  bindTable("detector-table");
  bindTable("embedder-table");
  $("compare").addEventListener("click", (ev) => {
    const image = ev.target.closest("img[data-full]");
    if (!image) return;
    openLightbox(image.dataset.full, image.dataset.caption || image.alt);
  });
  $("predicts").addEventListener("click", (ev) => {
    const card = ev.target.closest("[data-full]");
    if (!card) return;
    openLightbox(card.dataset.full, card.dataset.caption || "");
  });
  $("lightbox-close").addEventListener("click", closeLightbox);
  $("lightbox").addEventListener("click", (ev) => {
    if (ev.target.id === "lightbox") closeLightbox();
  });
  document.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape") closeLightbox();
  });
  $("refresh-btn").addEventListener("click", load);
  load();
})();
