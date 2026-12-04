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

// The frame timer overlay: the view mode shown, GPU milliseconds per pass (timestamp queries, when the adapter
// has them; the core's passes as stages, and a line for every other pass the view mode names, however many), CPU milliseconds per frame, and clusters in the frustum and drawn (with occlusion: drawn
// before the depth pyramid and after it, and the GPU time of the pyramid), and the fly camera: the
// mode, the speed, the eye height above the ground, and what the ground probe cost (its GPU time and
// the time from asking to the answer). It reads `frame.stats()` twice a second; it does not make the
// frame loop run.

import { isBroken } from '../core/testhooks.js';

/** The passes the core times itself; every other name in `gpuMs` belongs to the view mode shown. */
const CORE_PASSES = ['cull', 'draw', 'pyramid0', 'pyramid', 'cull2', 'draw2', 'index', 'index2'];

const fmt = (v, digits = 2) => (v === null || v === undefined || Number.isNaN(v) ? 'n/a' : v.toFixed(digits));
const fmtInt = (v) => (v === null || v === undefined ? 'n/a' : v.toLocaleString('en-US'));

/**
 * The rows of the overlay, `[label, text]`, from `frame.stats()`. The GPU time of a stage is the sum
 * of its passes that ran in the last timed frame; a stage none of whose passes ran shows a dash, not
 * 0 (`gpuMs[name]` is null for a pass that did not run, and missing before the first timed frame).
 * @param {object} s the stats of a frame
 * @returns {[string, string][]}
 */
export function timerRows(s) {
  const gpu = s.gpuMs;
  const none = 'n/a (no timestamp-query)';
  const asZero = isBroken('frametimer-missing-pass-as-zero'); // planted break: a pass that did not run counts as 0
  const stage = (names, digits = 2) => {
    if (!gpu) return none;
    const ran = names.map((n) => gpu[n]).filter((v) => typeof v === 'number');
    if (ran.length === 0 && !asZero) return '—';
    return `${fmt(ran.reduce((a, b) => a + b, 0), digits)} ms`;
  };
  const c = s.clusters;
  const fly = s.fly || null;
  const probe = s.probe || null;
  const probeAsZero = isBroken('frametimer-probe-missing-as-zero'); // planted break: a probe that did not run counts as 0
  const probeMs = (v, digits) => (typeof v === 'number' ? `${fmt(v, digits)} ms` : probeAsZero ? `${fmt(0, digits)} ms` : '—');
  // the passes of the shown view mode that are not the core's own (shadow maps, the composite ...): one line each, named as the frame names
  // them, for the passes that ran in the last timed frame; a pass of a mode that is not shown has no time and no line
  const extra = !gpu || isBroken('frametimer-extra-passes-hidden') ? [] : Object.keys(gpu).filter((n) => !CORE_PASSES.includes(n) && typeof gpu[n] === 'number'); // planted break: only the core's passes are listed
  const ran = !gpu ? [] : Object.keys(gpu).filter((n) => typeof gpu[n] === 'number');
  return [
    ['View', s.viewMode ? (s.preparing ? `${s.viewMode} (${s.preparing} preparing)` : s.viewMode) : '—'],
    ['Mode', fly ? fly.mode : '—'],
    ['Speed', fly && fly.speed > 0 ? `${fmt(fly.speed * (fly.fast ? 10 : 1), 1)} m/s` : '—'],
    ['Eye above ground', fly && typeof fly.eyeAboveGround === 'number' ? `${fmt(fly.eyeAboveGround, 2)} m` : '—'],
    ['Probe GPU', probeMs(probe && probe.gpuMs, 3)],
    ['Probe round trip', probeMs(probe && probe.roundTripMs, 1)],
    ['GPU cull', stage(['cull', 'cull2'])],
    ...(s.occlusion ? [['GPU pyramid', stage(['pyramid0', 'pyramid'], 3)]] : []),
    ['GPU draw', stage(['draw', 'draw2'])],
    // vertex reuse: the passes that lay out the index stream (cull.js); a row only when one ran, so a page without reuse shows what it did before
    ...(gpu && !isBroken('frametimer-index-row-missing') && ['index', 'index2'].some((n) => typeof gpu[n] === 'number') ? [['GPU index', stage(['index', 'index2'], 3)]] : []), // planted break: the row is never shown
    ...extra.map((n) => [`GPU ${n}`, `${fmt(gpu[n], 3)} ms`]),
    ...(gpu && ran.length ? [['GPU total', `${fmt(ran.reduce((a, n) => a + gpu[n], 0))} ms`]] : []),
    ['CPU / frame', `${fmt(s.cpuAvgMs)} ms`],
    ['Clusters', fmtInt(c.total)],
    ['In frustum', fmtInt(c.inFrustum)],
    ...(s.occlusion
      ? [['Drawn, phase 1', fmtInt(c.phase1)], ['Drawn, phase 2', fmtInt(c.phase2)], ['Visible', fmtInt(c.visible)]]
      : [['Drawn', fmtInt(c.drawn)]]),
    ['GPU memory', s.gpuBytes === null ? 'n/a' : `${(s.gpuBytes / 1048576).toFixed(1)} MB`],
    ['Frames drawn', fmtInt(s.frames)],
  ];
}

/**
 * @param {HTMLElement} el the overlay element
 * @param {{ stats: () => object }} frame
 * @returns {{ show(on: boolean): void, update(): void, dispose(): void }}
 */
export function createFrameTimer(el, frame) {
  let timer = null;

  function update() {
    const rows = timerRows(frame.stats());
    el.textContent = '';
    for (const [k, v] of rows) {
      const row = document.createElement('div');
      row.className = 'row';
      for (const text of [k, v]) {
        const span = document.createElement('span');
        span.textContent = text;
        row.appendChild(span);
      }
      el.appendChild(row);
    }
  }

  return {
    show(on) {
      el.style.display = on ? 'block' : 'none';
      if (on && timer === null) { update(); timer = setInterval(update, 500); }
      if (!on && timer !== null) { clearInterval(timer); timer = null; }
    },
    update,
    dispose() { if (timer !== null) clearInterval(timer); timer = null; },
  };
}
