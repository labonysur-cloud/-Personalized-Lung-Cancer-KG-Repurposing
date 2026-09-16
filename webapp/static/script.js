/* =================================================================
   BGLC-KG Platform – Main JavaScript
   All data is fetched from real API routes backed by the pipeline CSVs.
   ================================================================= */

'use strict';

// ── Global State ──────────────────────────────────────────────────────────
const STATE = {
    drugs: [],
    drugPage: 1,
    drugPageSize: 30,
    drugFilter: '',
    drugSortCol: 'Max_Phase',
    drugSortDir: 'desc',
    graphNetwork: null,
    graphData: null,
    graphPhysics: true,
    activeFilters: new Set(['Drug', 'Target', 'Variant', 'Pathway', 'Disease']),
};


// ═══════════════════════════════════════════════════════════════════════════
// INIT
// ═══════════════════════════════════════════════════════════════════════════
document.addEventListener('DOMContentLoaded', () => {
    loadDashboard();
    setupTabListeners();
    setupInferenceForm();
    setupGeneTemplates();
    setupDrugSearch();
    setupDrugSort();
    setupGraphControls();
});


// ═══════════════════════════════════════════════════════════════════════════
// TAB LISTENERS – lazy-load graph & drug table on first visit
// ═══════════════════════════════════════════════════════════════════════════
let graphLoaded = false;
let drugsLoaded = false;

function setupTabListeners() {
    document.getElementById('tab-graph-btn')?.addEventListener('click', () => {
        if (!graphLoaded) { graphLoaded = true; loadKgGraph(); }
    });
    document.getElementById('tab-drugs-btn')?.addEventListener('click', () => {
        if (!drugsLoaded) { drugsLoaded = true; loadDrugLibrary(); }
    });
}


// ═══════════════════════════════════════════════════════════════════════════
// DASHBOARD – KG Summary + Figures
// ═══════════════════════════════════════════════════════════════════════════
async function loadDashboard() {
    try {
        const [summaryRes, figuresRes] = await Promise.all([
            fetch('/api/kg/summary'),
            fetch('/api/kg/figures'),
        ]);

        if (summaryRes.ok) {
            const data = await summaryRes.json();
            renderSummaryStats(data);
        }
        if (figuresRes.ok) {
            const data = await figuresRes.json();
            renderFigureGallery(data.figures || []);
        }
    } catch (err) {
        console.error('Dashboard load error:', err);
    }
}

function renderSummaryStats(data) {
    // Stat cards
    setText('stat-nodes',    fmt(data.nodes));
    setText('stat-edges',    fmt(data.edges));
    setText('stat-drugs',    fmt(data.drugs));
    setText('stat-samples',  fmt(data.samples));
    setText('stat-variants', fmt(data.variants));
    setText('stat-pathways', fmt(data.pathways));

    // Audit badge
    if (data.real_data_only) {
        document.getElementById('audit-badge')?.classList.remove('d-none');
    }

    // Node type bars
    renderCountBars('node-type-bars', data.node_types || {}, {
        Drug: '#2980b9', Target: '#27ae60', Variant: '#e67e22',
        Pathway: '#8e44ad', Disease: '#c0392b', Cell_Line: '#7f8c8d',
        Sample: '#95a5a6',
    });

    // Edge relation bars
    renderCountBars('edge-type-bars', data.relation_counts || {}, {
        HAS_MUTATION:    '#e67e22',
        INDICATED_FOR:   '#2980b9',
        TARGETS:         '#27ae60',
        INTERACTS_WITH:  '#8e44ad',
        IN_GENE:         '#f39c12',
        PART_OF_PATHWAY: '#9b59b6',
        TESTED_IN_GDSC2: '#7f8c8d',
    });

    // Data source list
    renderSourceList(data.data_sources || []);
}

function renderCountBars(containerId, counts, colorMap) {
    const container = document.getElementById(containerId);
    if (!container) return;
    const max = Math.max(...Object.values(counts), 1);
    container.innerHTML = Object.entries(counts).map(([label, count]) => {
        const pct = Math.round((count / max) * 100);
        const color = colorMap[label] || '#adb5bd';
        return `
        <div class="count-bar-wrap">
            <div class="count-bar-label">
                <span>${label}</span>
                <span class="badge" style="background:${color}">${fmt(count)}</span>
            </div>
            <div class="progress" style="height:8px;border-radius:4px;">
                <div class="progress-bar" role="progressbar"
                     style="width:${pct}%;background:${color};border-radius:4px;transition:width 0.6s ease;"
                     aria-valuenow="${count}" aria-valuemin="0" aria-valuemax="${max}"></div>
            </div>
        </div>`;
    }).join('');
}

function renderSourceList(sources) {
    const el = document.getElementById('data-sources-list');
    if (!el) return;
    el.innerHTML = sources.map(s => `
        <div class="col-sm-6 col-md-4">
            <div class="source-card">
                <span class="source-icon"><i class="bi ${escapeHtml(s.icon)}"></i></span>
                <div>
                    <div class="source-name">${escapeHtml(s.name)}</div>
                    <div class="source-count">records</div>
                </div>
                <span class="source-records">${fmt(s.records)}</span>
            </div>
        </div>`).join('');
}

function renderFigureGallery(figures) {
    const gallery = document.getElementById('figures-gallery');
    const badge   = document.getElementById('figure-count-badge');
    if (!gallery) return;
    if (badge) badge.textContent = figures.length;

    if (!figures.length) {
        gallery.innerHTML = '<div class="col-12 text-muted text-center">No figures found in static/figures/</div>';
        return;
    }

    gallery.innerHTML = figures.map(fig => `
        <div class="col-6 col-md-4 col-xl-3">
            <div class="figure-card" onclick="lightbox('${fig.url}', '${escapeHtml(fig.title)}')">
                <img src="${fig.url}" alt="${escapeHtml(fig.title)}" loading="lazy">
                <div class="fig-title">${escapeHtml(fig.title)}</div>
            </div>
        </div>`).join('');
}

// ── Lightbox (simple overlay) ──
function lightbox(url, title) {
    const existing = document.getElementById('bglc-lightbox');
    if (existing) existing.remove();
    const div = document.createElement('div');
    div.id = 'bglc-lightbox';
    div.style.cssText = `
        position:fixed;inset:0;background:rgba(0,0,0,.88);z-index:9999;
        display:flex;flex-direction:column;align-items:center;justify-content:center;cursor:zoom-out;`;
    div.innerHTML = `
        <p style="color:#fff;font-weight:600;margin-bottom:12px;max-width:90vw;text-align:center;">${escapeHtml(title)}</p>
        <img src="${url}" style="max-width:92vw;max-height:85vh;border-radius:8px;box-shadow:0 8px 40px rgba(0,0,0,.5);">`;
    div.onclick = () => div.remove();
    document.body.appendChild(div);
}


// ═══════════════════════════════════════════════════════════════════════════
// GRAPH EXPLORER
// ═══════════════════════════════════════════════════════════════════════════
async function loadKgGraph() {
    try {
        const res  = await fetch('/api/kg/graph');
        const data = await res.json();
        if (data.error) throw new Error(data.error);

        STATE.graphData = data;
        renderGraph(data);

        const s = data.stats || {};
        setText('graph-stats-label',
            `Showing ${fmt(s.nodes_shown)} nodes / ${fmt(s.edges_shown)} edges ` +
            `(of ${fmt(s.nodes_total)} total nodes, ${fmt(s.edges_total)} total edges)`);
    } catch (err) {
        console.error('Graph load error:', err);
        document.getElementById('kg-graph-loading').innerHTML =
            `<p class="text-danger">Error loading graph: ${escapeHtml(err.message)}</p>`;
    }
}

function renderGraph(data) {
    const container = document.getElementById('kg-graph');
    if (!container) return;

    document.getElementById('kg-graph-loading').style.display = 'none';
    container.style.display = 'block';

    const nodes = new vis.DataSet(data.nodes);
    const edges = new vis.DataSet(data.edges);

    const options = {
        physics: {
            enabled: true,
            barnesHut: {
                gravitationalConstant: -8000,
                centralGravity: 0.3,
                springLength: 100,
                springConstant: 0.04,
                damping: 0.09,
            },
            stabilization: { iterations: 200, fit: true },
        },
        layout:  { improvedLayout: false },
        interaction: {
            hover: true,
            tooltipDelay: 100,
            navigationButtons: true,
            keyboard: true,
        },
        edges: {
            smooth:  { type: 'continuous' },
            font:    { size: 9, color: '#aaa', align: 'middle' },
            scaling: { min: 1, max: 3 },
        },
        nodes: {
            borderWidth: 1.5,
            shadow: { enabled: true, size: 4, x: 2, y: 2, color: 'rgba(0,0,0,0.4)' },
        },
    };

    const network = new vis.Network(container, { nodes, edges }, options);
    STATE.graphNetwork = network;

    // Node click → detail panel
    network.on('click', params => {
        if (params.nodes.length > 0) {
            const nodeId   = params.nodes[0];
            const nodeData = data.nodes.find(n => n.id === nodeId);
            if (nodeData) renderNodeDetail(nodeData);
        }
    });
}

function renderNodeDetail(node) {
    const card = document.getElementById('node-detail-card');
    const body = document.getElementById('node-detail-body');
    if (!card || !body) return;
    card.classList.remove('d-none');

    const colorStyle = `color:${node.color?.background || '#333'};font-weight:700;`;

    body.innerHTML = `
        <div class="row">
            <div class="col-sm-4">
                <div class="detail-row">
                    <div class="detail-key">Node ID</div>
                    <div class="detail-val small">${escapeHtml(node.id)}</div>
                </div>
            </div>
            <div class="col-sm-4">
                <div class="detail-row">
                    <div class="detail-key">Type</div>
                    <div class="detail-val" style="${colorStyle}">${escapeHtml(node.group || '')}</div>
                </div>
            </div>
            <div class="col-sm-4">
                <div class="detail-row">
                    <div class="detail-key">Label</div>
                    <div class="detail-val">${escapeHtml(node.label || '')}</div>
                </div>
            </div>
        </div>`;
}

// ── Graph Controls ──
function setupGraphControls() {
    document.getElementById('graph-fit-btn')?.addEventListener('click', () => {
        STATE.graphNetwork?.fit({ animation: { duration: 800, easingFunction: 'easeInOutQuad' } });
    });

    document.getElementById('graph-physics-btn')?.addEventListener('click', function () {
        STATE.graphPhysics = !STATE.graphPhysics;
        STATE.graphNetwork?.setOptions({ physics: { enabled: STATE.graphPhysics } });
        this.innerHTML = `<i class="bi bi-${STATE.graphPhysics ? 'pause' : 'play'}-circle"></i> Physics`;
    });

    // Node type filter checkboxes
    document.querySelectorAll('.node-filter').forEach(cb => {
        cb.addEventListener('change', applyGraphFilter);
    });

    // Graph search
    document.getElementById('graph-search')?.addEventListener('input', function () {
        const q = this.value.toLowerCase().trim();
        if (!STATE.graphNetwork || !STATE.graphData) return;
        if (!q) { STATE.graphNetwork.unselectAll(); return; }
        const matches = STATE.graphData.nodes.filter(n =>
            (n.label || '').toLowerCase().includes(q) ||
            (n.id    || '').toLowerCase().includes(q)
        ).map(n => n.id);
        if (matches.length) STATE.graphNetwork.selectNodes(matches);
    });
}

function applyGraphFilter() {
    if (!STATE.graphNetwork || !STATE.graphData) return;
    const checked = new Set(
        [...document.querySelectorAll('.node-filter:checked')].map(cb => cb.value)
    );
    // Update node visibility via hidden flag trick
    const visibleNodes = STATE.graphData.nodes.filter(n => checked.has(n.group));
    const visibleIds   = new Set(visibleNodes.map(n => n.id));
    const visibleEdges = STATE.graphData.edges.filter(e =>
        visibleIds.has(e.from) && visibleIds.has(e.to)
    );
    // Rebuild datasets
    const allNodes  = STATE.graphNetwork.body.data.nodes;
    const allEdges  = STATE.graphNetwork.body.data.edges;
    allNodes.clear(); allEdges.clear();
    allNodes.add(visibleNodes);
    allEdges.add(visibleEdges);
}


// ═══════════════════════════════════════════════════════════════════════════
// DRUG LIBRARY
// ═══════════════════════════════════════════════════════════════════════════
async function loadDrugLibrary() {
    try {
        const res  = await fetch('/api/kg/drugs');
        const data = await res.json();
        STATE.drugs = data.drugs || [];
        setText('drug-count-badge', `${fmt(STATE.drugs.length)} drugs`);
        renderDrugTable();
    } catch (err) {
        console.error('Drug library load error:', err);
    }
}

function renderDrugTable() {
    const q      = STATE.drugFilter.toLowerCase();
    let filtered = STATE.drugs.filter(d =>
        !q ||
        (d.Drug_ChEMBL_ID  || '').toLowerCase().includes(q) ||
        (d.Pref_Name       || '').toLowerCase().includes(q) ||
        (d.Seed_Targets    || '').toLowerCase().includes(q) ||
        (d.Molecule_Type   || '').toLowerCase().includes(q)
    );

    // Sort
    filtered.sort((a, b) => {
        const va = a[STATE.drugSortCol] ?? '';
        const vb = b[STATE.drugSortCol] ?? '';
        const n  = parseFloat(va);
        if (!isNaN(n)) {
            return STATE.drugSortDir === 'asc' ? n - parseFloat(vb) : parseFloat(vb) - n;
        }
        return STATE.drugSortDir === 'asc'
            ? String(va).localeCompare(String(vb))
            : String(vb).localeCompare(String(va));
    });

    const total  = filtered.length;
    const pages  = Math.ceil(total / STATE.drugPageSize);
    const page   = Math.min(STATE.drugPage, pages || 1);
    const start  = (page - 1) * STATE.drugPageSize;
    const slice  = filtered.slice(start, start + STATE.drugPageSize);

    const tbody = document.getElementById('drug-table-body');
    if (!tbody) return;

    tbody.innerHTML = slice.map(d => {
        const phase = parseFloat(d.Max_Phase) || 0;
        const pClass = phase >= 4 ? 'phase-4' : phase >= 3 ? 'phase-3' : phase >= 2 ? 'phase-2' : phase >= 1 ? 'phase-1' : 'phase-0';
        const phaseLabel = phase > 0 ? `Phase ${phase}` : 'Preclinical';
        const smiles = d.Canonical_SMILES || '';
        return `
        <tr>
            <td class="text-monospace small text-muted">${escapeHtml(d.Drug_ChEMBL_ID || '')}</td>
            <td class="fw-semibold">${escapeHtml(d.Pref_Name || d.Drug_ChEMBL_ID || '')}</td>
            <td><span class="badge bg-light text-dark border">${escapeHtml(d.Molecule_Type || '—')}</span></td>
            <td><span class="phase-badge ${pClass}">${phaseLabel}</span></td>
            <td class="small text-muted">${escapeHtml(d.OT_Clinical_Stage || '—')}</td>
            <td>
                ${d.Seed_Targets
                    ? d.Seed_Targets.split(',').map(t => `<span class="badge me-1" style="background:#27ae60">${escapeHtml(t.trim())}</span>`).join('')
                    : '<span class="text-muted">—</span>'}
            </td>
            <td class="small">${d.Molecular_Weight ? parseFloat(d.Molecular_Weight).toFixed(1) : '—'}</td>
            <td class="small">${d.ALogP ? parseFloat(d.ALogP).toFixed(2) : '—'}</td>
            <td class="smiles-cell" title="${escapeHtml(smiles)}">${escapeHtml(smiles) || '—'}</td>
        </tr>`;
    }).join('') || '<tr><td colspan="9" class="text-center text-muted py-3">No drugs match filter.</td></tr>';

    // Pagination info
    setText('drug-pagination-info', `Showing ${start + 1}–${Math.min(start + STATE.drugPageSize, total)} of ${fmt(total)} drugs`);

    // Pagination buttons
    const pagEl = document.getElementById('drug-pagination');
    if (pagEl) {
        pagEl.innerHTML = '';
        const maxBtns = 7;
        let startP = Math.max(1, page - Math.floor(maxBtns / 2));
        let endP   = Math.min(pages, startP + maxBtns - 1);
        if (endP - startP < maxBtns - 1) startP = Math.max(1, endP - maxBtns + 1);

        if (page > 1) addPageBtn(pagEl, '‹', page - 1);
        for (let p = startP; p <= endP; p++) addPageBtn(pagEl, p, p, p === page);
        if (page < pages) addPageBtn(pagEl, '›', page + 1);
    }
}

function addPageBtn(container, label, page, active = false) {
    const btn = document.createElement('button');
    btn.className = 'page-btn' + (active ? ' active' : '');
    btn.textContent = label;
    btn.onclick = () => { STATE.drugPage = page; renderDrugTable(); };
    container.appendChild(btn);
}

function setupDrugSearch() {
    document.getElementById('drug-search')?.addEventListener('input', function () {
        STATE.drugFilter = this.value;
        STATE.drugPage   = 1;
        renderDrugTable();
    });

    document.getElementById('drug-export-btn')?.addEventListener('click', exportDrugsCsv);
}

function setupDrugSort() {
    document.querySelectorAll('#drug-table th.sortable').forEach(th => {
        th.addEventListener('click', function () {
            const col = this.dataset.col;
            if (STATE.drugSortCol === col) {
                STATE.drugSortDir = STATE.drugSortDir === 'asc' ? 'desc' : 'asc';
            } else {
                STATE.drugSortCol = col;
                STATE.drugSortDir = 'desc';
            }
            STATE.drugPage = 1;
            renderDrugTable();
        });
    });
}

function exportDrugsCsv() {
    if (!STATE.drugs.length) return;
    const keys = Object.keys(STATE.drugs[0]);
    const rows = [keys.join(','), ...STATE.drugs.map(d =>
        keys.map(k => `"${(d[k] ?? '').toString().replace(/"/g, '""')}"`).join(',')
    )];
    const blob = new Blob([rows.join('\n')], { type: 'text/csv' });
    const url  = URL.createObjectURL(blob);
    const a    = document.createElement('a');
    a.href = url; a.download = 'bglc_kg_drugs.csv'; a.click();
    URL.revokeObjectURL(url);
}


// ═══════════════════════════════════════════════════════════════════════════
// PATIENT INFERENCE FORM
// ═══════════════════════════════════════════════════════════════════════════
function setupInferenceForm() {
    document.getElementById('prediction-form')?.addEventListener('submit', async function (e) {
        e.preventDefault();
        const patientId = document.getElementById('patientId').value.trim();
        const genes     = document.getElementById('genes').value.trim();
        if (!patientId || !genes) return;

        setVisible('placeholder', false);
        setVisible('results-container', false);
        setVisible('loading', true);
        document.getElementById('run-btn').disabled = true;

        try {
            const res = await fetch('/api/predict', {
                method:  'POST',
                headers: { 'Content-Type': 'application/json' },
                body:    JSON.stringify({ patientId, genes }),
            });
            if (!res.ok) throw new Error(`HTTP ${res.status}`);
            const data = await res.json();
            renderInferenceResults(data);
            setVisible('results-container', true);
        } catch (err) {
            console.error('Prediction error:', err);
            alert(`Error: ${err.message}`);
            setVisible('placeholder', true);
        } finally {
            setVisible('loading', false);
            document.getElementById('run-btn').disabled = false;
        }
    });
}

function setupGeneTemplates() {
    document.querySelectorAll('.gene-template').forEach(btn => {
        btn.addEventListener('click', function () {
            document.getElementById('genes').value = this.dataset.genes;
        });
    });
}

function renderInferenceResults(data) {
    // Header
    const header = document.getElementById('result-header');
    if (header) {
        header.textContent =
            `Patient: ${data.patient_id} · Mutations: ${(data.mutations_detected || []).join(', ')}`;
    }

    // Predictions Table
    const tbody = document.getElementById('drugs-table-body');
    if (tbody) {
        tbody.innerHTML = (data.predictions || []).map((p, i) => {
            const score    = (p.final_score || 0) * 100;
            const barWidth = score.toFixed(1);
            return `
            <tr>
                <td><span class="rank-badge">${i + 1}</span></td>
                <td class="fw-bold text-primary">${escapeHtml(p.drug_name)}</td>
                <td class="small text-muted">${escapeHtml(p.chembl_id || '—')}</td>
                <td><span class="badge" style="background:#27ae60">${escapeHtml(p.target || '—')}</span></td>
                <td class="small">${escapeHtml(p.action_type || '—')}</td>
                <td class="small">${escapeHtml(p.clinical_stage || '—')}</td>
                <td>
                    <div class="score-bar-wrap">
                        <div class="score-bar">
                            <div class="score-bar-fill" style="width:${barWidth}%"></div>
                        </div>
                        <small class="fw-bold">${score.toFixed(1)}%</small>
                    </div>
                </td>
            </tr>`;
        }).join('') || '<tr><td colspan="7" class="text-muted text-center py-3">No candidates found for these genes.</td></tr>';
    }

    // XAI Paths
    const xaiContainer = document.getElementById('xai-container');
    if (xaiContainer) {
        xaiContainer.innerHTML = '';
        const xaiPaths = data.xai_paths || [];
        if (!xaiPaths.length) {
            xaiContainer.innerHTML = '<p class="text-muted">No mechanistic paths available.</p>';
            return;
        }
        xaiPaths.forEach(xai => {
            const header = document.createElement('h6');
            header.className = 'fw-bold text-dark mt-2 mb-2';
            header.innerHTML = `<span class="badge me-2" style="background:#1a2e4a">${xai.rank}</span>${escapeHtml(xai.drug)} → ${escapeHtml(xai.target || '')}`;
            xaiContainer.appendChild(header);

            (xai.paths || []).forEach((path, idx) => {
                const box = document.createElement('div');
                box.className = 'xai-path-box';
                box.innerHTML = `<span class="path-label">Evidence Pathway ${idx + 1}</span>${escapeHtml(path)}`;
                xaiContainer.appendChild(box);
            });
        });
    }
}

// ── Rank badge style (reuse from old) ──
const rankStyle = document.createElement('style');
rankStyle.textContent = `.rank-badge{display:inline-flex;align-items:center;justify-content:center;
    width:24px;height:24px;border-radius:50%;background:#e9ecef;
    color:#1a2e4a;font-weight:700;font-size:.78rem;}`;
document.head.appendChild(rankStyle);


// ═══════════════════════════════════════════════════════════════════════════
// UTILITIES
// ═══════════════════════════════════════════════════════════════════════════
function fmt(n) {
    return Number(n).toLocaleString();
}

function setText(id, text) {
    const el = document.getElementById(id);
    if (el) el.textContent = text;
}

function setVisible(id, visible) {
    const el = document.getElementById(id);
    if (!el) return;
    if (visible) { el.classList.remove('d-none'); }
    else         { el.classList.add('d-none'); }
}

function escapeHtml(s) {
    return String(s ?? '')
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#39;');
}
