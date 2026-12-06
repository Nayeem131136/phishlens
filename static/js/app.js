const $ = (id) => document.getElementById(id);
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
const steps = ['Validating URL…', 'Extracting domain features…', 'Running 6 models…', 'Computing SHAP…'];
let timer;

async function api(path, opts) {
  const r = await fetch(path, opts);
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(data.error || (r.status === 429 ? 'Too many requests – wait a moment.' : 'Server error.'));
  return data;
}
function ticker(node, to, ms = 1100) {                      // Magic UI "number ticker"
  const t0 = performance.now();
  const tick = (t) => { const p = Math.min((t - t0) / ms, 1); node.textContent = (to * (1 - Math.pow(1 - p, 3))).toFixed(1).replace(/\.0$/, ''); if (p < 1) requestAnimationFrame(tick); };
  requestAnimationFrame(tick);
}
function bars(box, rows, build) { box.replaceChildren(...rows.map(build)); requestAnimationFrame(() => requestAnimationFrame(() => box.querySelectorAll('[data-w]').forEach((b) => (b.style.width = b.dataset.w + '%')))); }

async function analyse(url) {
  const go = $('go'); go.disabled = true;
  $('result').hidden = false; $('out').hidden = true; $('loading').hidden = false;
  let i = 0; $('loadmsg').textContent = steps[0];
  timer = setInterval(() => ($('loadmsg').textContent = steps[Math.min(++i, steps.length - 1)]), 500);
  $('result').scrollIntoView({ behavior: 'smooth', block: 'start' });
  try { render(await api('/api/analyze', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ url }) })); }
  catch (e) { $('loadmsg').textContent = '⚠️ ' + e.message; $('loading').querySelector('.spinner').hidden = true; return finish(go, true); }
  finish(go);
}
function finish(go, keep) { clearInterval(timer); go.disabled = false; if (!keep) $("loading").hidden = true; $("loading").querySelector(".spinner").hidden = !!keep; }

function render(d) {
  const e = d.ensemble, v = $('verdict');
  const kind = e.verdict === 'PHISHING' ? 'bad' : e.verdict === 'LEGITIMATE' ? 'good' : 'warn';
  v.className = 'verdict ' + kind;
  $('vtitle').textContent = { bad: 'Likely phishing', good: 'Looks legitimate', warn: 'Uncertain' }[kind];
  $('vbadge').textContent = d.known_domain ? 'Known domain' : 'Domain analysis';
  $('vurl').textContent = d.url;
  $('vmeta').textContent = kind === 'warn' ? 'The models disagree. Treat this link with caution.'
    : `${e.phishing_votes} of ${e.total} models flag it as phishing` + (d.known_domain ? ' · domain is on the known-sites list' : '');
  $('arc').style.strokeDashoffset = 326.7;
  setTimeout(() => ($('arc').style.strokeDashoffset = 326.7 * (1 - e.risk_score / 100)), 60);
  ticker($('risk'), e.risk_score);

  $('notes').replaceChildren(...d.notes.map((n) => el('li', '', n)));
  bars($('models'), d.models, (m) => {
    const bad = m.p_phishing > 0.5, row = el('div', 'm'), name = el('span', '', m.name); name.append(el('i', '', m.family));
    const t = el('div', 'bar-t'), b = el('b'); b.dataset.w = (m.p_phishing * 100).toFixed(1); b.style.background = bad ? 'var(--bad)' : 'var(--good)'; t.append(b);
    row.append(name, t, el('span', '', Math.round(m.p_phishing * 100) + '%')); return row;
  });
  bars($('shap'), d.shap, (x) => {
    const row = el('div', 's'), top = el('div', 'top'); top.append(el('span', '', x.label), el('span', '', (x.impact > 0 ? '+' : '') + x.impact.toFixed(2)));
    const t = el('div', 'bar-t'), b = el('b'); b.dataset.w = (x.strength * 100).toFixed(0); b.style.background = x.direction === 'phishing' ? 'var(--bad)' : 'var(--good)'; t.append(b);
    row.append(top, t, el('div', 'val', 'value: ' + x.value)); return row;
  });
  $('loading').hidden = true; $('out').hidden = false;
  const out = $('out'); out.className = 'fade'; void out.offsetWidth;
}

async function init() {
  $('go').addEventListener('click', () => { const u = $('url').value.trim(); if (u) analyse(u); else $('url').focus(); });
  $('url').addEventListener('keydown', (e) => e.key === 'Enter' && $('go').click());
  try {
    const ex = await api('/api/examples');
    $('chips').replaceChildren(...ex.map((x) => { const c = el('button', 'chip', x.url.replace(/^https?:\/\/(www\.)?/, '').slice(0, 34)); c.type = 'button'; c.title = x.url; c.onclick = () => { $('url').value = x.url; analyse(x.url); }; return c; }));
    const g = await api('/api/insights');
    bars($('g-shap'), g.importance, (x) => { const r = el('div', 's'), t = el('div', 'bar-t'), b = el('b'); b.dataset.w = (x.value * 100).toFixed(0); b.style.background = 'linear-gradient(90deg,var(--acc),var(--acc2))'; t.append(b); const top = el('div', 'top'); top.append(el('span', '', x.label)); r.append(top, t); return r; });
    const names = { rf: 'Random Forest', xgb: 'XGBoost', lgb: 'LightGBM', lr: 'Logistic Regression', knn: 'KNN', mlp: 'Neural Net', ensemble: 'Ensemble' };
    $('g-metrics').replaceChildren(...Object.keys(names).filter((k) => g.metrics[k]).map((k) => { const tr = el('tr'); tr.append(el('td', '', names[k]), el('td', '', (g.metrics[k].accuracy * 100).toFixed(1) + '%'), el('td', '', (g.metrics[k].f1_phishing * 100).toFixed(1) + '%')); return tr; }));
    $('g-note').textContent = `Measured on ${g.metrics._meta.test.toLocaleString()} held-out URLs from the PhiUSIIL dataset. Real-world performance will be lower.`;
  } catch (_) { /* non-critical */ }
}
init();
