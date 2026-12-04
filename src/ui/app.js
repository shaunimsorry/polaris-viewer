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
// It is a thin shell: everything it draws with lives in src/core and src/render.

import { requestGpu, NoWebGpuError, TimestampRing } from '../platform/gpu.js';
import { loadShaders } from '../platform/shaders.js';
import { createCanvasTarget } from '../platform/canvas.js';
import { wireFileInputs, fileParameter, checkFileUrl } from '../platform/files.js';
import { wireInput } from '../platform/input.js';
import { openSource } from '../platform/source.js';
import { loadGlb } from '../core/gltf.js';
import { createFrame, TIMED_PASSES } from '../core/frame.js';
import { createFlatRenderer } from '../render/flat/index.js';
import { createFrameTimer } from './frametimer.js';
import { wireCameraList } from './cameralist.js';
import { renderGpuPanel, loadPreference } from './gpupanel.js';

const $ = (id) => document.getElementById(id);
const app = { gpu: null, frame: null, last: null, error: null, ready: null };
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

function phaseText(p) {
  const row = (k, v) => `${k.padEnd(12)}${v.toFixed(1).padStart(8)} ms`;
  return [
    row('read', p.read), row('parse', p.parse), row('model', p.model), row('upload', p.upload),
    row('clusters', p.clusters), row('first frame', p.firstFrame), row('total', p.total),
  ].join('\n');
}

let openCount = 0; // each open takes a number; an open that is no longer the latest stops what it was doing

/**
 * Open a File or a URL: read, parse, build the model, upload, draw the first frame. Returns the
 * phase times. A newer open replaces one that is still running (the engine finishes the load it
 * has begun, then loads the newer file); a URL must be on this page's own origin.
 */
async function openInput(input, label) {
  const frame = app.frame;
  const mine = ++openCount;
  const latest = () => mine === openCount;
  const t0 = performance.now();
  hideMessage();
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
    const source = await openSource(input);
    const { model, glb, bin, phases } = await loadGlb(source, { readBin: true });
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
      read: phases.readMs + phases.binMs,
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
    $('phases').textContent = phaseText(p);
    if (info.skipped.length) console.warn(`${info.skipped.length} primitive(s) not drawn:`, info.skipped.slice(0, 5));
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

  const shaders = await loadShaders();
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
  wireFileInputs({ input: $('file'), dropTarget: document.body, onFile: (f) => openInput(f, f.name).catch(() => {}) });
  document.body.addEventListener('dragover', () => document.body.classList.add('dragging'));
  for (const ev of ['dragleave', 'drop']) document.body.addEventListener(ev, () => document.body.classList.remove('dragging'));
  app.openInput = openInput;
  app.ready = Promise.resolve(true);

  const url = fileParameter();
  if (url) await openInput(url, url.split('/').pop() || url).catch(() => {});
}

start().catch((e) => { app.error = e; showMessage('Something went wrong', [e && e.message ? e.message : String(e)], true); });
