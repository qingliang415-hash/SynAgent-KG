async function fetchJSON(url, options = {}) {
  const res = await fetch(url, options);
  const data = await res.json();
  if (!res.ok) {
    throw new Error(data.detail || JSON.stringify(data));
  }
  return data;
}

function renderHealth(meta) {
  const badge = document.getElementById("healthBadge");
  badge.textContent = meta.llm_enabled
    ? `Backend ready | LLM: ${meta.llm_provider} / ${meta.llm_model}`
    : `Backend ready | LLM disabled`;
}

function populateDatalists(meta) {
  const drugList = document.getElementById("drugList");
  const cellLineList = document.getElementById("cellLineList");
  drugList.innerHTML = meta.drugs.map(x => `<option value="${x}"></option>`).join("");
  cellLineList.innerHTML = meta.cell_lines.map(x => `<option value="${x}"></option>`).join("");
}

function renderPrediction(prediction) {
  const box = document.getElementById("predictionBox");
  box.innerHTML = `
    <div class="kpi-grid">
      <div class="kpi"><div class="label">Synergy score</div><div class="value">${prediction.synergy_score.toFixed(4)}</div></div>
      <div class="kpi"><div class="label">Label score</div><div class="value">${prediction.synergy_label_score.toFixed(4)}</div></div>
      <div class="kpi"><div class="label">Predicted label</div><div class="value">${prediction.synergy_label}</div></div>
      <div class="kpi"><div class="label">Has structure</div><div class="value">${prediction.has_structure ? "yes" : "no"}</div></div>
    </div>
  `;
}

function renderEvidence(evidence) {
  const box = document.getElementById("evidenceBox");
  const litHtml = (evidence.literature || []).map(item => `
    <div class="claim-item">
      <div><strong>${item.title}</strong></div>
      <div>${item.snippet}</div>
      <div class="refs">${JSON.stringify(item.meta || {})}</div>
    </div>
  `).join("");

  box.innerHTML = `
    <div class="section-block">
      <h3>Drug A targets</h3>
      ${(evidence.drug_a_targets || []).map(x => `<span class="pill">${x}</span>`).join("") || '<span class="empty-state">No mapped targets.</span>'}
    </div>
    <div class="section-block">
      <h3>Drug B targets</h3>
      ${(evidence.drug_b_targets || []).map(x => `<span class="pill">${x}</span>`).join("") || '<span class="empty-state">No mapped targets.</span>'}
    </div>
    <div class="section-block">
      <h3>Drug A motifs</h3>
      ${(evidence.drug_a_motifs || []).map(x => `<span class="pill">${x}</span>`).join("") || '<span class="empty-state">No motifs.</span>'}
    </div>
    <div class="section-block">
      <h3>Drug B motifs</h3>
      ${(evidence.drug_b_motifs || []).map(x => `<span class="pill">${x}</span>`).join("") || '<span class="empty-state">No motifs.</span>'}
    </div>
    <div class="section-block">
      <h3>Cell line</h3>
      <div>${evidence.cell_line_name} | present in mapping: ${evidence.cell_line_present ? "yes" : "no"}</div>
    </div>
    <div class="section-block">
      <h3>Literature evidence</h3>
      ${litHtml || '<div class="empty-state">No local literature evidence loaded.</div>'}
    </div>
  `;
}

function renderClaimList(title, items) {
  if (!items || items.length === 0) {
    return `<div class="section-block"><h3>${title}</h3><div class="empty-state">No items.</div></div>`;
  }
  return `
    <div class="section-block">
      <h3>${title}</h3>
      ${items.map(item => `
        <div class="claim-item">
          <div>${item.claim}</div>
          <div class="refs">Sources: ${(item.evidence_source_ids || []).join(", ")} | Refs: ${(item.evidence_refs || []).join(", ")}</div>
        </div>
      `).join("")}
    </div>
  `;
}

function renderExplanation(explanation) {
  const box = document.getElementById("explanationBox");
  if (!explanation) {
    box.innerHTML = '<div class="empty-state">Explanation was not requested.</div>';
    return;
  }
  const refs = (explanation.references || []).map(item => `
    <div class="claim-item">
      <div><strong>${item.source_id}</strong> | ${item.title}</div>
      <div>${item.snippet}</div>
      <div class="refs">${JSON.stringify(item.meta || {})}</div>
    </div>
  `).join("");

  box.innerHTML = `
    <div class="section-block">
      <h3>Summary</h3>
      <div>${explanation.summary}</div>
    </div>
    ${renderClaimList("Mechanistic hypothesis", explanation.mechanistic_hypothesis)}
    ${renderClaimList("Supporting axes", explanation.supporting_axes)}
    ${renderClaimList("Caveats", explanation.caveats)}
    ${renderClaimList("Suggested validation", explanation.suggested_validation)}
    <div class="section-block">
      <h3>References</h3>
      ${refs || '<div class="empty-state">No references returned.</div>'}
    </div>
  `;
}

async function init() {
  try {
    const meta = await fetchJSON('/api/meta');
    renderHealth(meta);
    populateDatalists(meta);
  } catch (err) {
    document.getElementById('healthBadge').textContent = `Backend error: ${err.message}`;
  }
}

async function runPrediction() {
  const drugA = document.getElementById('drugA').value.trim();
  const drugB = document.getElementById('drugB').value.trim();
  const cellLine = document.getElementById('cellLine').value.trim();
  const explain = document.getElementById('explain').checked;

  const predictionBox = document.getElementById('predictionBox');
  const evidenceBox = document.getElementById('evidenceBox');
  const explanationBox = document.getElementById('explanationBox');

  predictionBox.innerHTML = '<div class="empty-state">Running prediction...</div>';
  evidenceBox.innerHTML = '<div class="empty-state">Preparing evidence...</div>';
  explanationBox.innerHTML = '<div class="empty-state">Generating explanation...</div>';

  try {
    const data = await fetchJSON('/api/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ drug_a: drugA, drug_b: drugB, cell_line: cellLine, explain })
    });
    renderPrediction(data.prediction);
    renderEvidence(data.structured_evidence);
    renderExplanation(data.explanation);
  } catch (err) {
    const html = `<div class="error">${err.message}</div>`;
    predictionBox.innerHTML = html;
    evidenceBox.innerHTML = html;
    explanationBox.innerHTML = html;
  }
}

document.getElementById('predictBtn').addEventListener('click', runPrediction);
init();
