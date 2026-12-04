// Copyright 2026 Shaun Ansari
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// The viewer page (index.html): opens a GLB from a file picker, drag and drop, or ?file=<url>,
// draws it with the flat renderer, and lets you orbit, walk, drive and fly through it (see the Help panel).
// Address options: ?file=<url>, ?msaa=1 (no multisampling), ?occlusion=0 (no occlusion culling).
// A file opened with a file handle (the picker, a drop, or "Reopen"), or served by the helper at /file, is watched:
// when it is saved again the new version replaces the old one (src/core/watch.js decides when the file is
// settled and src/platform/live.js finds the change; the frame swaps the scene in).
// It is a thin shell: everything it draws with lives in src/core and src/render.

import { requestGpu, NoWebGpuError, TimestampRing } from '../platform/gpu.js';
import { loadShaders } from '../platform/shaders.js';
import { createCanvasTarget } from '../platform/canvas.js';
import { wireFileInputs, fileParameter, checkFileUrl, canPickHandle, pickHandle } from '../platform/files.js';
import { wireInput } from '../platform/input.js';
import { openSource } from '../platform/source.js';
import { loadGlb } from '../core/gltf.js';
import { createFileWatcher, binReadMs, reloadFailureText } from './reloadfile.js';
import { handleLive, serverLive } from '../platform/live.js';
import { saveHandle, loadHandle, allowRead } from '../platform/handlestore.js';
import { createFrame, TIMED_PASSES } from '../core/frame.js';
import { createFlatRenderer, FLAT_WGSL } from '../render/flat/index.js';
import { createFrameTimer } from './frametimer.js';
import { wireCameraList } from './cameralist.js';
import { renderGpuPanel, loadPreference } from './gpupanel.js';

const $ = (id) => document.getElementById(id);
const app = { gpu: null, frame: null, last: null, error: null, ready: null, watch: null, reloads: [], lastReload: null };
window.polarisApp = app; // for measurements and tests of the page

function showMessage(title, lines, bad = false) {
  const box = $('message');
  box.textContent = '';
  box.className = bad ? 'bad' : '';
  const h = document.createElement('h2');
  h.textContent = title;
  box.append(h);
  for (const l of lines) { const p = document.createElement('p'); p.textContent = l; box.append(p); }
  box.style.display = 'block';
}
const hideMessage = () => { $('message').style.display = 'none'; };

/** Lines in the warning box (bottom left): a software GPU, GPU errors. Each text once, at most 4. */
const notices = [];
function addNotice(text) {
  if (notices.includes(text) || notices.length >= 4) return;
  notices.push(text);
  const w = $('warn');
  w.textContent = notices.join('\n');
  w.style.display = 'block';
}

function toggle(button, panel, on) {
  button.addEventListener('click', () => {
    const show = panel.style.display === 'none' || panel.style.display === '';
    panel.style.display = show ? 'block' : 'none';
    button.setAttribute('aria-pressed', String(show));
    if (on) on(show);
  });
}

function phaseText(p, title = '') {
  const row = (k, v) => `${k.padEnd(12)}${v.toFixed(1).padStart(8)} ms`;
  return [
    ...(title ? [title] : []),
    row('read', p.read), row('parse', p.parse), row('model', p.model), row('upload', p.upload),
    row('clusters', p.clusters), row('first frame', p.firstFrame), row('total', p.total),
  ].join('\n');
}

/** The Load times panel after a reload: from the change being seen to the first frame of the new version. */
function reloadText(r) {
  const row = (k, v) => `${k.padEnd(12)}${v.toFixed(1).padStart(8)} ms`;
  return [
    'last reload',
    row('detect (max)', r.detectMs), row('stable', r.stableMs), row('read', r.readMs), row('parse', r.parseMs),
    row('tables', r.tablesMs), row('upload', r.uploadMs), row('clusters', r.clustersMs), row('first frame', r.firstFrameMs),
    row('total', r.totalMs),
    `(${r.checkMs.toFixed(0)} ms of reading and parsing the JSON overlaps "stable"; the rows after it overlap too)`,
  ].join('\n');
}

let openCount = 0; // each open takes a number; an open that is no longer the latest stops what it was doing

// ----------------------------------------------------------------------- watching

/** The status chip and the pause button: what the page is doing about the file's changes. */
function renderWatch() {
  const chip = $('watch');
  const pause = $('pauseBtn');
  const w = app.watch;
  if (!w) {
    pause.hidden = true;
    if (!app.notWatched) { chip.hidden = true; return; }
    chip.hidden = false;
    chip.dataset.kind = 'dim';
    chip.textContent = `Not watched: ${app.notWatched.short}`;
    chip.title = app.notWatched.long;
    return;
  }
  const watcher = w.watcher;
  const stats = w.live.stats;
  const cost = stats.calls ? ` One look at the file takes ${(stats.totalMs / stats.calls).toFixed(2)} ms on average (${stats.calls} so far, slowest ${stats.maxMs.toFixed(1)} ms).` : '';
  chip.hidden = false;
  pause.hidden = false;
  pause.textContent = watcher.paused ? 'Resume watching' : 'Pause watching';
  pause.setAttribute('aria-pressed', String(watcher.paused));
  let text;
  let kind;
  let detail = `${w.live.how}.${cost}`;
  if (watcher.paused) { text = 'Watching paused'; kind = 'dim'; }
  else if (watcher.missing) { text = 'File missing, still watching'; kind = 'bad'; detail = `The file cannot be found. It is looked for again and, when it comes back, reloaded. ${detail}`; }
  else if (watcher.state === 'settling') { text = 'Changed, waiting for the file to settle...'; kind = 'busy'; }
  else if (watcher.state === 'reloading') { text = 'Reloading...'; kind = 'busy'; }
  else if (watcher.error) { text = 'Reload failed, still watching'; kind = 'bad'; detail = `${watcher.error.message} ${detail}`; }
  else { text = 'Watching'; kind = 'ok'; }
  chip.dataset.kind = kind;
  chip.textContent = text;
  chip.title = detail;
}

/** Show why a reload failed (`error`: an Error), or hide the message (no error). */
const reloadMsg = (error) => {
  const box = $('reloadMsg');
  box.textContent = '';
  if (!error) { box.style.display = 'none'; return; }
  const { head, tail } = reloadFailureText(error);
  const b = document.createElement('b');
  b.textContent = head;
  box.append(b, `${error.message || String(error)}${tail}`);
  box.style.display = 'block';
};

function stopWatching() {
  const w = app.watch;
  app.watch = null;
  if (w) { w.off(); w.watcher.stop(); }
}

/** Why a file is not watched, for the chip (short) and its tooltip (long). */
function notWatched(kind) {
  const open = 'Use the Open GLB button (in Chrome or Edge), or drop the file on the page, and it is watched.';
  return {
    handle: { short: 'the browser gave no file handle', long: `This file came from a plain file chooser or a browser that does not hand out file handles, so the page cannot ask again whether it changed. ${open}` },
    address: { short: 'not the file started with start-polaris', long: `Only the file given to start-polaris.cmd, or one opened with a file handle, is watched. ${open}` },
    server: { short: 'this server does not report changes', long: `This page's server does not tell the page when the file changes (only start-polaris does). ${open}` },
  }[kind];
}

/**
 * Start watching the file that was just opened. `how`: { handle } for a file handle, { url } for an address.
 * `baseline`: the size and time of the version that is on screen.
 */
async function startWatching({ handle, url, label, baseline }) {
  stopWatching();
  app.notWatched = null;
  let live = null;
  if (handle) live = handleLive(handle);
  else if (url) {
    const isServed = new URL(url, location.href).pathname === '/file';
    if (isServed) live = await serverLive(url);
    app.notWatched = live ? null : notWatched(isServed ? 'server' : 'address');
  } else app.notWatched = notWatched('handle');
  if (!live) { renderWatch(); return; }
  const watcher = createFileWatcher({
    live,
    frame: app.frame,
    isCurrent: () => app.watch === entry,
    onReloaded: (r) => showReload(entry, r),
    binPartBytes: () => app.binPartBytes,
  });
  const entry = { live, watcher, label, off: () => {} };
  app.watch = entry;
  for (const ev of ['state', 'change', 'error']) watcher.on(ev, () => { renderWatch(); });
  watcher.on('error', (e) => reloadMsg(e.error));
  watcher.on('reload', () => reloadMsg(null));
  entry.off = live.subscribe((since) => watcher.notify(since));
  await watcher.start(baseline);
  renderWatch();
}

/** Show a finished reload: the numbers, the title, the Load times panel. */
function showReload(entry, r) {
  const info = r.info;
  app.lastReload = r;
  app.reloads.push(r);
  if (app.fillCameras) app.fillCameras();
  $('title').textContent = `${entry.label}: ${info.nodes.toLocaleString('en-US')} nodes, ${info.triangles.toLocaleString('en-US')} triangles, ${info.clusters.toLocaleString('en-US')} clusters, reloaded in ${r.totalMs.toFixed(0)} ms`;
  $('phases').textContent = reloadText(r);
  hideMessage();
}

/**
 * Open a File or a URL: read, parse, build the model, upload, draw the first frame. Returns the
 * phase times. A newer open replaces one that is still running (the engine finishes the load it
 * has begun, then loads the newer file); a URL must be on this page's own origin.
 * `opts.handle` (a file handle, or a promise of one): the file is watched and reloaded when it is saved again.
 */
async function openInput(input, label, opts = {}) {
  const frame = app.frame;
  const mine = ++openCount;
  const latest = () => mine === openCount;
  const t0 = performance.now();
  hideMessage();
  reloadMsg(null);
  stopWatching();
  app.notWatched = null;
  renderWatch();
  if (typeof input === 'string') {
    const checked = checkFileUrl(input);
    if (checked.error) {
      const shown = input.length > 200 ? `${input.slice(0, 200)}...` : input;
      $('title').textContent = 'Not opening that address';
      showMessage('Not opening that address', [shown, checked.error], true);
      throw new Error(checked.error);
    }
    input = checked.url;
  }
  $('title').textContent = `Opening ${label}...`;
  try {
    // the size and time of the version being opened: a change made while it loads is a change to reload
    let baseline = null;
    if (typeof input === 'string') {
      const live = new URL(input, location.href).pathname === '/file' ? await serverLive(input) : null;
      if (live) { try { baseline = await live.stat(); } catch { baseline = null; } }
    } else if (typeof input.lastModified === 'number') baseline = { size: input.size, lastModified: input.lastModified };
    const source = await openSource(input);
    const { model, glb, bin, phases } = await loadGlb(source, { readBin: true, streamBin: true, binPartBytes: app.binPartBytes });
    if (!latest()) throw new Error('replaced by a newer open');
    const tLoaded = performance.now();
    const marks = {};
    const info = await frame.load(model, bin, (n, ms) => { marks[n] = ms; });
    if (!latest()) throw new Error('replaced by a newer open');
    const t1 = performance.now();
    frame.renderFrame();
    await frame.whenIdle();
    const t2 = performance.now();
    const p = {
      read: phases.readMs + binReadMs(bin), // the BIN is read while the model is built and the first parts go up, so the rows overlap
      parse: phases.decodeMs + phases.parseMs,
      model: phases.buildMs + phases.boundsMs + marks.plan + marks.tables,
      upload: marks.binUpload + marks.upload,
      clusters: marks.clusters,
      firstFrame: t2 - t1,
      total: t2 - t0,
      loadedAt: tLoaded - t0,
    };
    app.last = { phases: p, info, warnings: model.warnings.slice(), name: label, bytes: source.size };
    if (app.fillCameras) { app.fillCameras(); app.input.release(); app.input.leaveLock(); document.querySelectorAll('[data-mode]').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.mode === frame.flycam.mode))); }
    $('title').textContent = `${label}: ${info.nodes.toLocaleString('en-US')} nodes, ${info.triangles.toLocaleString('en-US')} triangles, ${info.clusters.toLocaleString('en-US')} clusters, opened in ${(p.total).toFixed(0)} ms`;
    $('phases').textContent = phaseText(p, 'last open');
    if (info.skipped.length) console.warn(`${info.skipped.length} primitive(s) not drawn:`, info.skipped.slice(0, 5));
    // from here on the file is watched, where it can be
    const handle = opts.handle ? await opts.handle : null;
    if (handle) saveHandle(handle);
    if (latest()) {
      try {
        await startWatching({ handle, url: typeof input === 'string' ? input : null, label, baseline });
      } catch (e) { // the picture is up; only the watching could not be set up
        app.notWatched = { short: 'could not be set up', long: `Watching could not be set up: ${e && e.message ? e.message : e}` };
        renderWatch();
      }
    }
    return p;
  } catch (e) {
    if (latest()) { // a failure of an open that was replaced says nothing about the file now shown
      app.error = e;
      $('title').textContent = `Could not open ${label}`;
      showMessage(`Could not open ${label}`, [e && e.message ? e.message : String(e)], true);
    }
    throw e;
  }
}

async function start() {
  const preference = loadPreference();
  const gpuPanel = $('gpu');
  toggle($('gpuBtn'), gpuPanel);
  toggle($('phasesBtn'), $('phases'));
  let gpu;
  try {
    gpu = await requestGpu({ preference, onError: (m) => addNotice(`GPU error: ${m}`) });
  } catch (e) {
    const text = e instanceof NoWebGpuError ? e.message : `WebGPU failed: ${e && e.message}`;
    app.error = e;
    renderGpuPanel(gpuPanel, { gpu: null, error: text, preference });
    showMessage('This page needs WebGPU', [text, 'The Stats page does not need WebGPU and still works.'], true);
    $('title').textContent = 'No WebGPU';
    app.ready = Promise.resolve(false);
    return;
  }
  app.gpu = gpu;
  renderGpuPanel(gpuPanel, { gpu, error: null, preference });
  if (gpu.fallback) addNotice(gpu.warnings[0]);
  gpu.device.lost.then((info) => { showMessage('The GPU device was lost', [info.message || info.reason, 'Reload the page.'], true); });

  const shaders = await loadShaders([FLAT_WGSL]); // the core's files and those of each registered renderer
  const canvas = $('canvas');
  const { format, target, resize } = createCanvasTarget(canvas, gpu.device);
  const timing = gpu.timestamps ? new TimestampRing(gpu.device, TIMED_PASSES) : null;
  const probeTiming = gpu.timestamps ? new TimestampRing(gpu.device, ['cull', 'draw']) : null;
  const options = new URLSearchParams(location.search);
  const frame = await createFrame({
    device: gpu.device, shaders, format, msaa: options.get('msaa') === '1' ? 1 : 4, occlusion: options.get('occlusion') !== '0', timing, probeTiming, mem: gpu.mem,
    onNotice: addNotice,
    renderers: { flat: createFlatRenderer },
  });
  app.frame = frame;
  frame.setTarget(target);
  await frame.warm();
  frame.start({ request: (fn) => requestAnimationFrame(fn), cancel: (id) => cancelAnimationFrame(id) });
  new ResizeObserver(() => { if (resize()) frame.setTarget(target); }).observe(canvas);

  // camera modes: buttons and the 1 2 3 4 keys; Home (button, Home key, H) is the start view
  const modeButtons = [...document.querySelectorAll('[data-mode]')];
  const syncMode = () => { for (const b of modeButtons) b.setAttribute('aria-pressed', String(b.dataset.mode === frame.flycam.mode)); };
  const chooseMode = (mode) => { frame.setMode(mode); syncMode(); };
  const goHome = () => { if (frame.home()) syncMode(); };
  // the keys, the buttons and Home all go through the input, which gives the mouse capture back when the mode becomes orbit
  for (const b of modeButtons) b.addEventListener('click', () => app.input.chooseMode(b.dataset.mode));
  app.input = wireInput(canvas, { mode: () => frame.flycam.mode, flycam: frame.flycam, onMode: chooseMode, onHome: goHome, onChange: () => frame.wake() });
  frame.intents = app.input;
  app.chooseMode = app.input.chooseMode;
  syncMode();

  const timer = createFrameTimer($('timer'), frame);
  toggle($('timerBtn'), $('timer'), (on) => timer.show(on));
  toggle($('helpBtn'), $('help'));
  $('home').addEventListener('click', () => app.input.goHome());
  const cameraList = wireCameraList($('cameras'), (i) => frame.useCameraAt(i));
  app.fillCameras = () => cameraList.fill(frame.cameraNames()); // the cameras of the open file, by node name
  app.fillCameras();
  wireFileInputs({ input: $('file'), dropTarget: document.body, onFile: (f, handle) => openInput(f, f.name, { handle }).catch(() => {}) });
  // Open GLB: the picker that gives a file handle where there is one (the file is then watched), else the plain file input
  $('openBtn').addEventListener('click', async () => {
    if (!canPickHandle()) { $('file').click(); return; }
    try {
      const picked = await pickHandle();
      if (picked) openInput(picked.file, picked.file.name, { handle: picked.handle }).catch(() => {});
    } catch (e) {
      showMessage('Could not open the file picker', [e && e.message ? e.message : String(e), 'Falling back to the plain file chooser: the file will not be watched.'], true);
      $('file').click();
    }
  });
  $('pauseBtn').addEventListener('click', () => {
    const w = app.watch;
    if (!w) return;
    if (w.watcher.paused) w.watcher.resume(); else w.watcher.pause();
    renderWatch();
  });
  $('reloadMsg').addEventListener('click', () => reloadMsg(null));
  document.body.addEventListener('dragover', () => document.body.classList.add('dragging'));
  for (const ev of ['dragleave', 'drop']) document.body.addEventListener(ev, () => document.body.classList.remove('dragging'));
  app.openInput = openInput;
  app.ready = Promise.resolve(true);

  const url = fileParameter();
  if (url) await openInput(url, url.split('/').pop() || url).catch(() => {});
  else offerReopen();
}

/** After a page reload: one click opens, and watches, the file that was open last time (the browser may ask once to allow it). */
async function offerReopen() {
  const handle = await loadHandle();
  if (!handle) return;
  const button = $('reopen');
  button.textContent = `Reopen ${handle.name}`;
  button.hidden = false;
  button.addEventListener('click', async () => {
    button.hidden = true;
    if (!(await allowRead(handle))) {
      showMessage(`Could not reopen ${handle.name}`, ['The browser did not allow reading the file. Use Open GLB to choose it again.'], true);
      return;
    }
    try {
      const file = await handle.getFile();
      openInput(file, file.name, { handle }).catch(() => {});
    } catch (e) {
      showMessage(`Could not reopen ${handle.name}`, [e && e.message ? e.message : String(e), 'The file may have been moved or deleted. Use Open GLB to choose it again.'], true);
    }
  }, { once: true });
}

start().catch((e) => { app.error = e; showMessage('Something went wrong', [e && e.message ? e.message : String(e)], true); });
