'use strict';
const $ = id => document.getElementById(id);
const canvas = $('mesh'), ctx = canvas.getContext('2d');
const SVG = 'http://www.w3.org/2000/svg';
const BANDS = 12;
// Viridis (sequential) and blue-white-red (signed fields), both colour-blind safe.
const SEQUENTIAL = ['#440154', '#482878', '#3e4989', '#31688e', '#26828e', '#1f9e89', '#35b779', '#6ece58', '#b5de2b', '#fde725'];
const DIVERGING = ['#2166ac', '#67a9cf', '#d1e5f0', '#f7f7f7', '#fddbc7', '#ef8a62', '#b2182b'];
const FIELDS = {
  mag: {name: '|u|', unit: 'µm'}, ux: {name: 'ux', unit: 'µm'}, uy: {name: 'uy', unit: 'µm'}, damage: {name: 'D', unit: ''},
};

let examples = [], example = null, frames = null, current = 0;
let view = {scale: 1, cx: 0, cy: 0}, baseAmp = 0, ranges = {};
let probed = null, pinned = false, request = null, timer = null;

const fmt = (v, digits = 4) => {
  if (v === 0) return '0';
  const a = Math.abs(v);
  return new Intl.NumberFormat('fr-FR', a >= 1e6 || a < 1e-3
    ? {notation: 'scientific', maximumSignificantDigits: digits}
    : {maximumSignificantDigits: digits}).format(v);
};

/* Server */
async function api(url, options) {
  let response;
  try {
    response = await fetch(url, options);
  } catch (e) {
    if (e.name === 'AbortError') throw e;
    throw new Error('Serveur local injoignable. Vérifiez que « python3 ui/server.py » est lancé.');
  }
  let body;
  try {
    body = await response.json();
  } catch (e) {
    if (e.name === 'AbortError') throw e;
    throw new Error(`Réponse du serveur illisible (HTTP ${response.status}).`);
  }
  if (!response.ok) throw new Error(body?.error || `Erreur HTTP ${response.status}.`);
  return body;
}

const isPair = p => Array.isArray(p) && p.length === 2 && p.every(Number.isFinite);

function checkExample(e) {
  const ok = e && typeof e.id === 'string' && [e.load_um, e.min_um, e.max_um].every(Number.isFinite)
    && Array.isArray(e.nodes) && e.nodes.length && e.nodes.every(isPair)
    && Array.isArray(e.cells) && e.cells.every(c => Array.isArray(c) && c.length > 2 && c.every(i => Number.isInteger(i) && i >= 0 && i < e.nodes.length));
  if (!ok) throw new Error('La description d’un exemple reçue du serveur est invalide.');
}

function checkFrames(body, n) {
  const list = body?.frames;
  const ok = Array.isArray(list) && list.length && list.every(f => Number.isFinite(f.displacement_um) && Number.isFinite(f.force_n)
    && Array.isArray(f.u_um) && f.u_um.length === n && f.u_um.every(isPair)
    && (f.damage === null || (Array.isArray(f.damage) && f.damage.length === n && f.damage.every(Number.isFinite))));
  if (!ok) throw new Error('Résultat incomplet ou non numérique reçu du serveur ; rien n’est affiché.');
  return list;
}

function showError(message, retry = false) {
  $('error-text').textContent = message;
  $('retry').hidden = !retry;
  $('error').hidden = !message;
}

async function loadExamples() {
  showError('');
  $('status').textContent = '';
  try {
    const body = await api('/api/examples');
    if (!Array.isArray(body.examples) || !body.examples.length) throw new Error('Le serveur ne propose aucun exemple.');
    body.examples.forEach(checkExample);
    examples = body.examples;
  } catch (e) {
    $('examples-state').textContent = 'Aucun exemple disponible.';
    showError(e.message, true);
    return;
  }
  $('examples-state').remove();
  for (const e of examples) {
    const label = document.createElement('label');
    label.className = 'example';
    const input = Object.assign(document.createElement('input'), {type: 'radio', name: 'example', value: e.id});
    input.addEventListener('change', () => select(e));
    label.append(input, e.title);
    $('examples').append(label);
  }
  const params = new URLSearchParams(location.search);
  const wanted = examples.find(e => e.id === params.get('exemple')) || examples[0];
  [...document.getElementsByName('example')].find(i => i.value === wanted.id).checked = true;
  const load = parseFloat(params.get('charge'));
  select(wanted, load >= wanted.min_um && load <= wanted.max_um ? load : wanted.load_um);
}

/* Inputs */
function select(e, load = e.load_um) {
  example = e;
  $('description').textContent = e.description;
  const range = $('load-range'), number = $('load-number');
  Object.assign(range, {min: e.min_um, max: e.max_um, step: 'any', value: load, disabled: false});
  Object.assign(number, {min: e.min_um, max: e.max_um, value: load, disabled: false});
  $('load-bounds').textContent = `De ${fmt(e.min_um)} à ${fmt(e.max_um)} µm`;
  $('node').max = e.nodes.length - 1;
  $('node').value = '';
  $('node').disabled = false;
  probed = null; pinned = false;
  invalidate();
  fit();
}

// Any change of input discards results, including a request still in flight.
function invalidate() {
  request?.abort();
  request = null;
  stop();
  frames = null; current = 0; baseAmp = 0;
  showError('');
  $('status').textContent = '';
  $('history').hidden = true;
  $('rows').replaceChildren();
  $('curve').replaceChildren();
  $('field').value = 'mesh';
  $('field').disabled = true;
  $('amp').disabled = true;
  $('cancel').hidden = true;
  $('view-title').textContent = 'Maillage';
  canvas.setAttribute('aria-label', `Maillage de « ${example.title} » : ${example.nodes.length} nœuds, ${example.cells.length} éléments, non déformé`);
  validateLoad();
  draw();
}

function validateLoad() {
  const value = $('load-number').valueAsNumber;
  const ok = value >= example.min_um && value <= example.max_um;
  $('load-number').setAttribute('aria-invalid', !ok);
  $('solve').disabled = !ok || !!request;
  if (ok) history.replaceState(null, '', '?' + new URLSearchParams({exemple: example.id, charge: value}));
  return ok;
}

$('load-range').addEventListener('input', () => {
  // Six significant digits keeps the number readable without leaving the bounds.
  const v = Math.min(example.max_um, Math.max(example.min_um, +(+$('load-range').value).toPrecision(6)));
  $('load-number').value = v;
  invalidate();
});
$('load-number').addEventListener('input', () => {
  if ($('load-number').value !== '') $('load-range').value = $('load-number').value;
  invalidate();
});

$('setup').addEventListener('submit', async event => {
  event.preventDefault();
  if (!example || !validateLoad()) return;
  invalidate();
  const controller = request = new AbortController();
  const load = $('load-number').valueAsNumber;
  $('solve').disabled = true;
  $('cancel').hidden = false;
  $('status').textContent = 'Calcul en cours…';
  try {
    const body = await api('/api/solve', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({id: example.id, load_um: load}), signal: controller.signal,
    });
    if (request !== controller) return;
    showResults(checkFrames(body, example.nodes.length));
  } catch (e) {
    if (request !== controller) return;
    $('status').textContent = '';
    showError(`Le calcul a échoué. ${e.message}`);
  } finally {
    if (request === controller) {
      request = null;
      $('cancel').hidden = true;
      validateLoad();
    }
  }
});
$('cancel').addEventListener('click', () => {
  invalidate();
  $('status').textContent = 'Calcul annulé.';
});

/* Results */
function values(frame, field) {
  if (field === 'damage') return frame.damage;
  if (field === 'mag') return frame.u_um.map(u => Math.hypot(u[0], u[1]));
  return frame.u_um.map(u => u[field === 'ux' ? 0 : 1]);
}

function showResults(list) {
  frames = list;
  const hasDamage = list.every(f => f.damage);
  // One scale per field over all steps, so colours stay comparable during playback.
  ranges = {};
  let umax = 0;
  for (const field of ['mag', 'ux', 'uy']) {
    let lo = Infinity, hi = -Infinity;
    for (const f of list) for (const v of values(f, field)) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
    if (field === 'mag') { umax = hi; ranges.mag = [0, hi]; }
    else { const m = Math.max(-lo, hi); ranges[field] = lo < 0 ? [-m, m] : [0, m]; }
  }
  ranges.damage = [0, 1];
  const [x0, x1, y0, y1] = bounds();
  baseAmp = umax > 0 ? 0.08 * Math.hypot(x1 - x0, y1 - y0) / (umax / 1000) : 0;
  $('amp').value = 1;
  $('amp').disabled = !baseAmp;
  $('field').disabled = false;
  $('field').querySelector('[value=damage]').disabled = !hasDamage;
  $('field').value = hasDamage ? 'damage' : 'mag';
  $('view-title').textContent = 'Déformée';
  $('history').hidden = false;
  current = list.length - 1;
  $('step').max = current;
  for (const id of ['play', 'prev', 'next', 'step']) $(id).disabled = list.length < 2;
  $('rows').replaceChildren(...list.map((f, i) => {
    const row = document.createElement('tr');
    for (const text of [i + 1, fmt(f.displacement_um), fmt(f.force_n), f.damage ? fmt(f.damage.reduce((a, b) => Math.max(a, b), -Infinity), 3) : 'élastique'])
      row.append(Object.assign(document.createElement('td'), {textContent: text}));
    return row;
  }));
  $('status').textContent = `Calcul terminé : ${list.length} pas.${hasDamage ? '' : ' Modèle élastique, sans endommagement.'}`;
  showStep(current);
}

function showStep(i) {
  current = Math.max(0, Math.min(frames.length - 1, i));
  const f = frames[current];
  $('step').value = current;
  $('step-out').textContent = `Pas ${current + 1} sur ${frames.length}`;
  $('step').setAttribute('aria-valuetext', `Pas ${current + 1}, ${fmt(f.displacement_um)} micromètres, ${fmt(f.force_n)} newtons`);
  [...$('rows').children].forEach((row, k) => {
    if (k === current) row.setAttribute('aria-current', 'true');
    else row.removeAttribute('aria-current');
  });
  canvas.setAttribute('aria-label', `Déformée de « ${example.title} » au pas ${current + 1} sur ${frames.length}. Valeurs par nœud sous le graphique.`);
  draw();
  drawCurve();
}

function stop() {
  clearInterval(timer);
  timer = null;
  $('play').textContent = 'Lecture';
}
$('play').addEventListener('click', () => {
  if (timer) return stop();
  if (current === frames.length - 1) showStep(0);
  $('play').textContent = 'Pause';
  timer = setInterval(() => {
    showStep(current + 1);
    if (current === frames.length - 1) stop();
  }, Math.max(80, Math.min(500, 6000 / frames.length)));
});
$('prev').addEventListener('click', () => { stop(); showStep(current - 1); });
$('next').addEventListener('click', () => { stop(); showStep(current + 1); });
$('step').addEventListener('input', () => { stop(); showStep(+$('step').value); });
$('field').addEventListener('change', draw);
$('edges').addEventListener('change', draw);
$('amp').addEventListener('input', draw);

/* Mesh view */
function bounds() {
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  for (const [x, y] of example.nodes) {
    x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y);
  }
  return [x0, x1, y0, y1];
}

function fit() {
  if (!example) return;
  const [x0, x1, y0, y1] = bounds();
  const w = canvas.clientWidth, h = canvas.clientHeight;
  view = {scale: 0.8 * Math.min(w / (x1 - x0 || 1), h / (y1 - y0 || 1)), cx: (x0 + x1) / 2, cy: (y0 + y1) / 2};
  draw();
}

const amplification = () => frames ? baseAmp * $('amp').value : 0;

function screenPoints() {
  const k = amplification() / 1000, u = frames?.[current].u_um;
  const w = canvas.clientWidth, h = canvas.clientHeight;
  return example.nodes.map(([x, y], i) => [
    w / 2 + (x + (u ? k * u[i][0] : 0) - view.cx) * view.scale,
    h / 2 - (y + (u ? k * u[i][1] : 0) - view.cy) * view.scale,
  ]);
}

function color(stops, t) {
  const p = t * (stops.length - 1), i = Math.min(stops.length - 2, Math.floor(p)), f = p - i;
  const rgb = h => [1, 3, 5].map(k => parseInt(h.slice(k, k + 2), 16));
  const a = rgb(stops[i]), b = rgb(stops[i + 1]);
  return `rgb(${a.map((v, k) => Math.round(v + f * (b[k] - v))).join(',')})`;
}

// Keep the part of a polygon of [x, y, value] where sign * (value - level) >= 0.
function clip(poly, level, sign) {
  const out = [];
  poly.forEach((a, i) => {
    const b = poly[(i + 1) % poly.length];
    const da = sign * (a[2] - level), db = sign * (b[2] - level);
    if (da >= 0) out.push(a);
    if (da * db < 0) {
      const t = da / (da - db);
      out.push([a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), level]);
    }
  });
  return out;
}

function trace(path, poly) {
  poly.forEach((p, i) => path[i ? 'lineTo' : 'moveTo'](p[0], p[1]));
  path.closePath();
}

function draw() {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  if (!example) return;
  $('amp-out').textContent = `×${fmt(amplification(), 3)}`;
  const points = screenPoints();
  const field = $('field').value;
  const data = frames && field !== 'mesh' ? values(frames[current], field) : null;
  $('legend').hidden = !data;
  if (data) {
    let [lo, hi] = ranges[field];
    const uniform = hi <= lo;
    if (uniform) hi = lo + 1;
    const stops = lo < 0 ? DIVERGING : SEQUENTIAL;
    const paths = Array.from({length: BANDS}, () => new Path2D());
    const width = (hi - lo) / BANDS;
    const band = v => Math.max(0, Math.min(BANDS - 1, Math.floor((v - lo) / width)));
    for (const cell of example.cells) {
      for (let i = 1; i < cell.length - 1; i++) {
        const tri = [cell[0], cell[i], cell[i + 1]].map(n => [points[n][0], points[n][1], data[n]]);
        const vs = tri.map(p => p[2]);
        const first = band(Math.min(...vs)), last = band(Math.max(...vs));
        for (let b = first; b <= last; b++) {
          let poly = tri;
          if (b > first) poly = clip(poly, lo + b * width, 1);
          if (b < last) poly = clip(poly, lo + (b + 1) * width, -1);
          if (poly.length > 2) trace(paths[b], poly);
        }
      }
    }
    const colors = paths.map((_, b) => color(stops, (b + 0.5) / BANDS));
    ctx.lineWidth = 0.7;
    paths.forEach((path, b) => {
      ctx.fillStyle = ctx.strokeStyle = colors[b];
      ctx.fill(path);
      ctx.stroke(path);
    });
    legend(field, lo, hi, colors, uniform);
  }
  const outline = new Path2D();
  for (const cell of example.cells) trace(outline, cell.map(n => points[n]));
  if (!data) { ctx.fillStyle = '#e4e9ee'; ctx.fill(outline); }
  if ($('edges').checked) {
    ctx.strokeStyle = data ? 'rgba(10,16,24,.4)' : '#5d6a78';
    ctx.lineWidth = 0.7;
    ctx.stroke(outline);
  }
  if (probed !== null) {
    const [x, y] = points[probed];
    for (const [width, style] of [[4, '#fff'], [2, '#000']]) {
      ctx.beginPath(); ctx.arc(x, y, 6, 0, 2 * Math.PI);
      ctx.lineWidth = width; ctx.strokeStyle = style; ctx.stroke();
    }
  }
  readout();
}

function legend(field, lo, hi, colors, uniform) {
  const {name, unit} = FIELDS[field];
  $('legend-title').textContent = unit ? `${name} (${unit})` : name;
  $('legend-bar').style.background = `linear-gradient(to top, ${colors.map((c, b) => `${c} ${100 * b / BANDS}% ${100 * (b + 1) / BANDS}%`).join(',')})`;
  const ticks = uniform ? [lo] : [4, 3, 2, 1, 0].map(k => lo + k * (hi - lo) / 4);
  $('legend-ticks').replaceChildren(...ticks.map(v => Object.assign(document.createElement('li'), {textContent: fmt(v, 3)})));
}

function readout() {
  const items = [];
  if (probed === null) {
    items.push(['Inspection', 'survolez le maillage ou saisissez un nœud']);
  } else {
    const [x, y] = example.nodes[probed];
    items.push(['Position', `(${fmt(x)} ; ${fmt(y)}) mm`]);
    if (frames) {
      const f = frames[current], [ux, uy] = f.u_um[probed];
      items.push(['ux', `${fmt(ux)} µm`], ['uy', `${fmt(uy)} µm`], ['|u|', `${fmt(Math.hypot(ux, uy))} µm`]);
      if (f.damage) items.push(['D', fmt(f.damage[probed], 3)]);
    }
    if (document.activeElement !== $('node')) $('node').value = probed;
  }
  $('probe').replaceChildren(...items.map(([term, value]) => {
    const div = document.createElement('div');
    div.append(Object.assign(document.createElement('dt'), {textContent: term}), Object.assign(document.createElement('dd'), {textContent: value}));
    return div;
  }));
}

function zoom(factor, x = canvas.clientWidth / 2, y = canvas.clientHeight / 2) {
  const [x0, x1, y0, y1] = bounds();
  const base = Math.min(canvas.clientWidth / (x1 - x0 || 1), canvas.clientHeight / (y1 - y0 || 1));
  const scale = Math.max(base * 0.2, Math.min(base * 60, view.scale * factor));
  const dx = x - canvas.clientWidth / 2, dy = y - canvas.clientHeight / 2;
  view.cx += dx / view.scale - dx / scale;
  view.cy -= dy / view.scale - dy / scale;
  view.scale = scale;
  draw();
}

function pan(dx, dy) {
  view.cx -= dx / view.scale;
  view.cy += dy / view.scale;
  draw();
}

function nodeAt(x, y) {
  const points = screenPoints();
  for (const cell of example.cells) {
    let inside = false;
    for (let i = 0, j = cell.length - 1; i < cell.length; j = i++) {
      const a = points[cell[i]], b = points[cell[j]];
      if ((a[1] > y) !== (b[1] > y) && x < a[0] + (y - a[1]) / (b[1] - a[1]) * (b[0] - a[0])) inside = !inside;
    }
    if (inside) {
      const d = n => Math.hypot(points[n][0] - x, points[n][1] - y);
      return cell.reduce((best, n) => d(n) < d(best) ? n : best);
    }
  }
  return null;
}

let drag = null;
canvas.addEventListener('pointerdown', e => {
  canvas.setPointerCapture(e.pointerId);
  drag = {x: e.offsetX, y: e.offsetY, moved: false};
});
canvas.addEventListener('pointermove', e => {
  if (!example) return;
  if (drag) {
    const dx = e.offsetX - drag.x, dy = e.offsetY - drag.y;
    if (drag.moved || Math.hypot(dx, dy) > 4) {
      drag = {x: e.offsetX, y: e.offsetY, moved: true};
      pan(dx, dy);
    }
  } else if (!pinned) {
    const node = nodeAt(e.offsetX, e.offsetY);
    if (node !== probed) { probed = node; if (node === null) $('node').value = ''; draw(); }
  }
});
canvas.addEventListener('pointerup', e => {
  if (drag && !drag.moved && example) {
    probed = nodeAt(e.offsetX, e.offsetY);
    pinned = probed !== null;
    if (!pinned) $('node').value = '';
    draw();
  }
  drag = null;
});
canvas.addEventListener('pointercancel', () => { drag = null; });
canvas.addEventListener('wheel', e => {
  e.preventDefault();
  if (example) zoom(Math.exp(-e.deltaY * 0.0015), e.offsetX, e.offsetY);
}, {passive: false});
canvas.addEventListener('keydown', e => {
  const moves = {ArrowLeft: [30, 0], ArrowRight: [-30, 0], ArrowUp: [0, 30], ArrowDown: [0, -30]};
  if (!example || e.ctrlKey || e.metaKey) return;
  if (moves[e.key]) pan(...moves[e.key]);
  else if (e.key === '+' || e.key === '=') zoom(1.25);
  else if (e.key === '-') zoom(0.8);
  else if (e.key === '0') fit();
  else return;
  e.preventDefault();
});
$('zoom-in').addEventListener('click', () => example && zoom(1.25));
$('zoom-out').addEventListener('click', () => example && zoom(0.8));
$('zoom-fit').addEventListener('click', fit);
$('node').addEventListener('input', () => {
  const n = $('node').valueAsNumber;
  pinned = Number.isInteger(n) && n >= 0 && n < example.nodes.length;
  probed = pinned ? n : null;
  draw();
});

/* Force-displacement curve */
function drawCurve() {
  const svg = $('curve');
  svg.replaceChildren();
  if (!frames) return;
  const w = svg.clientWidth, h = svg.clientHeight, m = {l: 76, r: 16, t: 26, b: 42};
  svg.setAttribute('viewBox', `0 0 ${w} ${h}`);
  const add = (tag, attrs, text) => {
    const el = document.createElementNS(SVG, tag);
    for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
    if (text !== undefined) el.textContent = text;
    svg.append(el);
    return el;
  };
  const extent = key => {
    let lo = 0, hi = 0;
    for (const f of frames) { lo = Math.min(lo, f[key]); hi = Math.max(hi, f[key]); }
    return [lo, hi === lo ? lo + 1 : hi];
  };
  const [x0, x1] = extent('displacement_um'), [y0, y1] = extent('force_n');
  const sx = v => m.l + (v - x0) / (x1 - x0) * (w - m.l - m.r);
  const sy = v => h - m.b - (v - y0) / (y1 - y0) * (h - m.t - m.b);
  for (let k = 0; k <= 4; k++) {
    const x = x0 + k * (x1 - x0) / 4, y = y0 + k * (y1 - y0) / 4;
    add('line', {class: 'grid', x1: m.l, x2: w - m.r, y1: sy(y), y2: sy(y)});
    add('text', {x: m.l - 6, y: sy(y) + 4, 'text-anchor': 'end'}, fmt(y, 3));
    if (w > 450 || k % 2 === 0)
      add('text', {x: sx(x), y: h - m.b + 17, 'text-anchor': k === 4 ? 'end' : 'middle'}, fmt(x, 3));
  }
  add('line', {class: 'axis', x1: m.l, x2: w - m.r, y1: sy(0), y2: sy(0)});
  add('line', {class: 'axis', x1: sx(0), x2: sx(0), y1: m.t, y2: h - m.b});
  add('text', {x: 4, y: 14}, 'Force (N)');
  add('text', {x: w - m.r, y: h - 6, 'text-anchor': 'end'}, 'Déplacement (µm)');
  add('polyline', {class: 'line', points: frames.map(f => `${sx(f.displacement_um)},${sy(f.force_n)}`).join(' ')});
  frames.forEach((f, i) => {
    if (i !== current && frames.length <= 60) add('circle', {cx: sx(f.displacement_um), cy: sy(f.force_n), r: 3});
  });
  const f = frames[current];
  add('circle', {class: 'current', cx: sx(f.displacement_um), cy: sy(f.force_n), r: 6});
  svg.onclick = e => {
    const box = svg.getBoundingClientRect();
    const d = k => Math.hypot(sx(frames[k].displacement_um) - (e.clientX - box.left), sy(frames[k].force_n) - (e.clientY - box.top));
    stop();
    showStep(frames.reduce((best, _, k) => d(k) < d(best) ? k : best, 0));
  };
}

/* Startup */
$('open-help').addEventListener('click', () => $('help').showModal());
$('retry').addEventListener('click', loadExamples);
new ResizeObserver(draw).observe(canvas);
new ResizeObserver(drawCurve).observe($('curve'));
loadExamples();
