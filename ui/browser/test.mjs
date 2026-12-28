// Browser test of ui/static, driven through the Chrome DevTools Protocol.
// No package to install: needs Node 22+ and a local Chrome or Chromium.
//   node ui/browser/test.mjs                                   fixture server, all scenarios
//   node ui/browser/test.mjs --url http://127.0.0.1:PORT/      real server, every example, nothing intercepted
// Do not wrap the real mode in flock /tmp/catory-heavy.lock: the server takes it for each solve.
import {spawn} from 'node:child_process';
import {existsSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync} from 'node:fs';
import {createServer} from 'node:http';
import {homedir, tmpdir} from 'node:os';
import {join} from 'node:path';
import assert from 'node:assert/strict';

const args = process.argv.slice(2);
const option = name => args.includes(name) ? args[args.indexOf(name) + 1] : undefined;
const realUrl = option('--url');
const shots = option('--screenshots'); // optional existing directory

/* Fixture server: a 4 x 1 strip with distinct values at every node and step. */
const nodes = [0, 1].flatMap(j => [0, 1, 2, 3, 4].map(i => [i * 25, j * 20]));
const cells = [0, 1, 2, 3].flatMap(i => [[i, i + 1, i + 6], [i, i + 6, i + 5]]);
let failNextSolve = null; // [status, message]
function fixtures() {
  const types = {'/': ['index.html', 'text/html'], '/assets/app.js': ['assets/app.js', 'text/javascript'], '/assets/style.css': ['assets/style.css', 'text/css']};
  const json = (res, code, body) => { res.writeHead(code, {'Content-Type': 'application/json'}); res.end(JSON.stringify(body)); };
  return createServer((req, res) => {
    const path = new URL(req.url, 'http://x').pathname;
    if (path === '/api/examples') return json(res, 200, {examples: ['Bande A', 'Bande B'].map((title, k) =>
      ({id: `s${k}`, title, description: 'Fixture de test.', load_um: 100, min_um: 10, max_um: 200, nodes, cells}))});
    if (path === '/api/solve') {
      let body = '';
      req.on('data', c => { body += c; });
      return req.on('end', () => {
        if (failNextSolve) { const [code, error] = failNextSolve; failNextSolve = null; return json(res, code, {error}); }
        const load = JSON.parse(body).load_um;
        json(res, 200, {frames: [1, 2, 3, 4, 5].map(s => ({
          displacement_um: load * s / 5, force_n: [300, 520, 610, 480, 250][s - 1],
          u_um: nodes.map(([x, y]) => [y * s / 40, -load * s / 5 * x / 100]),
          damage: nodes.map(([x]) => s / 5 * x / 100),
        }))});
      });
    }
    if (!types[path]) { res.writeHead(404); return res.end(); }
    res.writeHead(200, {'Content-Type': `${types[path][1]}; charset=utf-8`});
    res.end(readFileSync(new URL(`../static/${types[path][0]}`, import.meta.url)));
  });
}

/* Browser */
function findChrome() {
  if (process.env.CHROME) return process.env.CHROME;
  const cache = join(homedir(), '.cache/ms-playwright');
  const cached = existsSync(cache) ? readdirSync(cache).filter(d => d.startsWith('chromium_headless_shell-')).sort().reverse()
    .map(d => join(cache, d, 'chrome-headless-shell-linux64/chrome-headless-shell')) : [];
  const found = [...cached, '/usr/bin/chromium', '/usr/bin/chromium-browser', '/usr/bin/google-chrome'].find(existsSync);
  assert.ok(found, 'Aucun Chrome/Chromium local : indiquez son chemin dans la variable CHROME.');
  return found;
}

const sleep = ms => new Promise(r => setTimeout(r, ms));
const profile = mkdtempSync(join(tmpdir(), 'catory-ui-'));
let chrome, server, socket;
// A crash outside main() skips its cleanup: never leave our own browser running.
process.on('exit', () => chrome?.kill());

async function main() {
  let url = realUrl;
  if (!url) {
    server = fixtures();
    await new Promise(r => server.listen(0, '127.0.0.1', r));
    url = `http://127.0.0.1:${server.address().port}/`;
  }
  // --no-sandbox: the page is local, and several Linux setups forbid the sandbox to headless shells.
  chrome = spawn(findChrome(), ['--headless', '--no-sandbox', '--remote-debugging-port=0', `--user-data-dir=${profile}`, 'about:blank']);
  const endpoint = await new Promise((resolve, reject) => {
    let log = '';
    chrome.stderr.on('data', d => { log += d; const m = log.match(/DevTools listening on (ws:\S+)/); if (m) resolve(m[1]); });
    chrome.on('error', reject);
    chrome.on('exit', () => reject(new Error(`Chrome arrêté : ${log.slice(-500)}`)));
  });
  socket = new WebSocket(endpoint);
  await new Promise((r, j) => { socket.onopen = r; socket.onerror = j; });
  let id = 0, session;
  const pending = new Map(), requests = [], problems = [], solves = [];
  socket.onmessage = ({data}) => {
    const m = JSON.parse(data);
    if (m.id) {
      const {resolve, reject} = pending.get(m.id);
      return m.error ? reject(new Error(m.error.message)) : resolve(m.result);
    }
    if (m.method === 'Network.requestWillBeSent') requests.push(m.params.request.url);
    if (m.method === 'Network.responseReceived' && m.params.response.url.endsWith('/api/solve'))
      solves.push({id: m.params.requestId, status: m.params.response.status, done: false});
    if (m.method === 'Network.loadingFinished') for (const s of solves) if (s.id === m.params.requestId) s.done = true;
    if (m.method === 'Runtime.exceptionThrown') problems.push(m.params.exceptionDetails.exception?.description);
    if (m.method === 'Log.entryAdded' && m.params.entry.source === 'security') problems.push(m.params.entry.text);
  };
  const cdp = (method, params = {}) => new Promise((resolve, reject) => {
    pending.set(++id, {resolve, reject});
    socket.send(JSON.stringify({id, method, params, sessionId: session}));
  });
  const {targetId} = await cdp('Target.createTarget', {url: 'about:blank'});
  session = (await cdp('Target.attachToTarget', {targetId, flatten: true})).sessionId;
  for (const domain of ['Page', 'Runtime', 'Network', 'Log']) await cdp(`${domain}.enable`);

  const js = async expression => {
    const r = await cdp('Runtime.evaluate', {expression, returnByValue: true, awaitPromise: true});
    if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description);
    return r.result.value;
  };
  const until = async (expression, label, timeout = 10000) => {
    for (const end = Date.now() + timeout; Date.now() < end; await sleep(50)) if (await js(expression)) return;
    throw new Error(`Délai dépassé : ${label}`);
  };
  const viewport = async (width, height) => {
    await cdp('Emulation.setDeviceMetricsOverride', {width, height, deviceScaleFactor: 1, mobile: width < 600});
    await sleep(200);
  };
  const shot = async name => {
    if (shots) writeFileSync(join(shots, `${name}.png`), (await cdp('Page.captureScreenshot')).data, 'base64');
  };
  // Real key events, so focus order and native control behaviour are what a keyboard user gets.
  const CODES = {Tab: 9, Enter: 13, Escape: 27, ' ': 32, End: 35, Home: 36, ArrowLeft: 37, ArrowUp: 38, ArrowRight: 39, ArrowDown: 40, '+': 187, '0': 48};
  const key = async (name, modifiers = 0) => {
    const text = name === 'Enter' ? '\r' : name.length === 1 ? name : undefined;
    const base = {key: name, windowsVirtualKeyCode: CODES[name], modifiers};
    await cdp('Input.dispatchKeyEvent', {...base, type: text ? 'keyDown' : 'rawKeyDown', text});
    await cdp('Input.dispatchKeyEvent', {...base, type: 'keyUp'});
  };
  const focused = selector => js(`document.activeElement.matches(${JSON.stringify(selector)})`);
  const tabTo = async selector => {
    for (let i = 0; i < 40; i++) {
      if (await focused(selector)) {
        assert.ok(await js(`getComputedStyle(document.activeElement).outlineStyle !== 'none'`), `focus visible sur ${selector}`);
        return;
      }
      await key('Tab');
    }
    assert.fail(`${selector} inatteignable avec Tab`);
  };
  const retype = async text => {
    await js('document.activeElement.select()');
    await cdp('Input.insertText', {text});
  };
  const state = () => js(`(() => { const q = id => document.getElementById(id); return {
    error: q('error').hidden ? '' : q('error-text').textContent, history: !q('history').hidden, legend: getComputedStyle(q('legend')).visibility === 'visible' && !q('legend').hidden,
    field: q('field').value, fieldDisabled: q('field').disabled, rows: q('rows').children.length, curve: q('curve').childElementCount,
    probe: q('probe').textContent, step: q('step').value }; })()`);
  const pixels = () => js(`document.getElementById('mesh').toDataURL()`);
  const passed = label => console.log(`ok - ${label}`);

  // A real server: run the whole journey once per example it offers.
  const targets = realUrl
    ? (await (await fetch(new URL('api/examples', url))).json()).examples.map(e => [e.id, new URL(`?exemple=${encodeURIComponent(e.id)}`, url).href])
    : [['fixtures', url]];
  for (const [name, target] of targets) {
  if (realUrl) console.log(`# ${name}`);
  await cdp('Page.navigate', {url: 'about:blank'});
  await sleep(200);
  await viewport(1280, 900);
  await cdp('Page.navigate', {url: target});
  await until(`location.href !== 'about:blank' && document.readyState === 'complete'`, 'page');
  await until(`document.getElementById('solve')?.disabled === false`, 'chargement des exemples');

  /* Keyboard journey */
  await tabTo('input[name=example]');
  if (!realUrl) {
    await key('ArrowDown');
    assert.ok(await js(`location.search.includes('exemple=s1')`), 'flèche : deuxième exemple sélectionné');
    await key('ArrowUp');
    await tabTo('#load-number');
    await retype('120');
    assert.ok(await js(`location.search.includes('charge=120')`));
  }
  const undeformed = await pixels();
  await tabTo('#solve');
  await key('Enter');
  await until(`!document.getElementById('history').hidden || !document.getElementById('error').hidden`, 'calcul', 600000);
  assert.equal((await state()).error, '', 'le calcul réussit');
  for (let i = 0; i < 100 && !solves.at(-1)?.done; i++) await sleep(50);
  const {frames} = JSON.parse((await cdp('Network.getResponseBody', {requestId: solves.at(-1).id})).body);
  assert.equal((await state()).rows, frames.length);
  passed(`parcours clavier jusqu'au calcul (${frames.length} pas)`);

  /* Fields and curve stay in step. Expected values come from the server response. */
  const number = text => Number(text.replace(/[\s\u00a0\u202f]/g, '').replace(',', '.').replace('−', '-').replace(/×10|E/, 'e'));
  const close = (shown, value, label) => assert.ok(Math.abs(number(shown) - value) <= Math.max(1e-9, Math.abs(value) * 6e-3), `${label} : ${shown} au lieu de ${value}`);
  const node = frames[0].u_um.length - 1;
  await tabTo('#node');
  await cdp('Input.insertText', {text: String(node)});
  const checkStep = async k => {
    const view = await js(`(() => {
      const current = document.querySelector('#curve circle.current');
      return {step: document.getElementById('step').value,
        marked: [...document.querySelectorAll('#rows [aria-current]')].map(r => r.getAttribute('aria-current')),
        row: [...document.querySelectorAll('#rows tr')].findIndex(r => r.getAttribute('aria-current') === 'true'),
        probe: Object.fromEntries([...document.querySelectorAll('#probe div')].map(d => [d.firstChild.textContent, d.lastChild.textContent])),
        point: [+current.getAttribute('cx'), +current.getAttribute('cy')],
        line: document.querySelector('#curve polyline').getAttribute('points').split(' ').map(p => p.split(',').map(Number))}; })()`);
    assert.equal(+view.step, k);
    assert.equal(view.row, k, 'ligne courante du tableau');
    assert.deepEqual(view.marked, ['true'], 'une seule ligne marquée aria-current="true"');
    assert.deepEqual(view.point, view.line[k], 'repère de la courbe sur le bon pas');
    close(view.probe.ux.replace(' µm', ''), frames[k].u_um[node][0], `ux au pas ${k + 1}`);
    close(view.probe.uy.replace(' µm', ''), frames[k].u_um[node][1], `uy au pas ${k + 1}`);
    if (frames[k].damage) close(view.probe.D, frames[k].damage[node], `D au pas ${k + 1}`);
  };
  const last = frames.length - 1;
  await checkStep(last);
  const lastPixels = await pixels();
  if (last > 0) {
    await tabTo('#step');
    await key('Home');
    await checkStep(0);
    assert.notEqual(await pixels(), lastPixels, 'le champ dessiné suit le pas');
    await key('ArrowRight');
    await checkStep(1);
    // Lecture sits before the slider in the tab order: go back with Shift+Tab.
    for (let i = 0; i < 10 && !await focused('#play'); i++) await key('Tab', 8);
    assert.ok(await focused('#play'), 'Lecture atteignable avec Maj+Tab');
    await key('Enter');
    await until(`document.getElementById('step').value === '${last}' && document.getElementById('play').textContent === 'Lecture'`, 'fin de lecture', 120000);
    await checkStep(last);
    // Mouse click on a curve point selects that step.
    const point = await js(`(() => { const svg = document.getElementById('curve'); svg.scrollIntoView({block: 'center'});
      const [x, y] = svg.querySelector('polyline').getAttribute('points').split(' ')[1].split(',').map(Number);
      const box = svg.getBoundingClientRect(); return {x: box.x + x, y: box.y + y}; })()`);
    for (const type of ['mousePressed', 'mouseReleased']) await cdp('Input.dispatchMouseEvent', {type, ...point, button: 'left', clickCount: 1});
    await checkStep(1);
  }
  passed('champs, tableau et courbe synchronisés (clavier, lecture, clic sur la courbe)');

  await js(`document.getElementById('open-help').focus()`);
  await key('Enter');
  assert.ok(await js(`document.getElementById('help').open`), 'notice ouverte au clavier');
  await key('Escape');
  await until(`!document.getElementById('help').open`, 'fermeture de la notice');
  assert.ok(await focused('#open-help'), 'le focus revient au bouton Notice');
  await js(`document.getElementById('mesh').focus()`);
  const before = await pixels();
  await key('+');
  assert.notEqual(await pixels(), before, 'zoom au clavier');
  await key('0');
  passed('notice et zoom au clavier');

  await shot(`${name}-bureau`);

  /* Narrow screens, with results on screen */
  for (const width of [390, 320]) {
    await viewport(width, 844);
    const layout = await js(`(() => ({overflow: document.documentElement.scrollWidth - innerWidth,
      // Each control must stay inside its panel, not merely inside the window (the scrollbar hides part of it).
      outside: [...document.querySelectorAll('header button, form, main section, main section :is(button, select, input, canvas, svg, #legend)')]
        .filter(e => e.checkVisibility()).filter(e => { const r = e.getBoundingClientRect();
          const box = (e.parentElement.closest('section, form, header') ?? document.documentElement).getBoundingClientRect();
          return r.left < box.left - 0.5 || r.right > box.right + 0.5; })
        .map(e => e.id || e.tagName),
      mesh: document.getElementById('mesh').getBoundingClientRect().height}))()`);
    assert.ok(layout.overflow <= 0, `débordement horizontal à ${width} px : ${layout.overflow}`);
    assert.deepEqual(layout.outside, [], `éléments hors écran à ${width} px`);
    assert.ok(layout.mesh >= 300, 'maillage lisible');
    await shot(`${name}-${width}`);
  }
  passed('rendu étroit à 390 et 320 px sans débordement');
  await viewport(1280, 900);

  /* 422: the same inputs, solved again, must leave nothing from the previous success. */
  if (realUrl) {
    console.log('non exécuté - erreurs 422 et 503 : un serveur réel ne permet pas de les provoquer sans interception');
  } else {
    for (const [status, message] of [[422, 'Pas de convergence (fixture).'], [503, 'Solveur occupé (fixture), réessayez.']]) {
      if (status === 503) { // Get a result back on screen before the second failure.
        await tabTo('#solve');
        await key('Enter');
        await until(`!document.getElementById('history').hidden`, 'nouveau calcul');
      }
      await js(`document.getElementById('node').value = ''; document.getElementById('node').dispatchEvent(new Event('input'))`);
      assert.ok((await state()).history, 'un résultat est affiché avant l’échec');
      failNextSolve = [status, message];
      await js(`document.getElementById('load-number').focus()`);
      await tabTo('#solve');
      await key('Enter');
      await until(`!document.getElementById('error').hidden`, `erreur ${status}`);
      const after = await state();
      assert.equal(solves.at(-1).status, status);
      assert.ok(after.error.includes(message), `message du serveur affiché : ${after.error}`);
      assert.deepEqual([after.history, after.legend, after.field, after.fieldDisabled, after.rows, after.curve],
        [false, false, 'mesh', true, 0, 0], 'aucun résultat obsolète');
      assert.ok(!/ux|uy|\|u\|/.test(after.probe), 'aucune valeur obsolète à l’inspection');
      assert.equal(await js(`document.getElementById('solve').disabled`), false, 'nouvel essai possible');
      // Refit: the page scrollbar narrowed the canvas while results were on screen.
      await js(`document.getElementById('zoom-fit').click()`);
      assert.equal(await pixels(), undeformed, 'le maillage redessiné est identique au maillage initial');
      await shot(`erreur-${status}`);
      passed(`erreur ${status} sans résultat obsolète`);
    }
  }

  }

  const origin = new URL(url).origin;
  assert.deepEqual(requests.filter(r => /^(https?|wss?):/.test(r) && new URL(r).origin !== origin), [], 'aucune requête externe');
  assert.deepEqual(problems, [], 'aucune exception ni violation de sécurité');
  passed('hors ligne, sans exception');
}

try {
  await main();
  console.log(`PASS (${realUrl ? 'serveur réel' : 'fixtures'})`);
} catch (error) {
  console.error(`FAIL : ${error.message}`);
  process.exitCode = 1;
} finally {
  socket?.close();
  server?.closeAllConnections();
  server?.close();
  if (chrome && chrome.exitCode === null) {
    chrome.kill();
    await new Promise(r => chrome.once('exit', r));
  }
  rmSync(profile, {recursive: true, force: true, maxRetries: 3});
}
