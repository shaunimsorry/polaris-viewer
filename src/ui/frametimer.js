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

// The frame timer overlay: GPU milliseconds per pass (timestamp queries, when the adapter
// has them), CPU milliseconds per frame, and clusters in the frustum and drawn (with occlusion: drawn
// before the depth pyramid and after it, and the GPU time of the pyramid). It reads
// `frame.stats()` twice a second; it does not make the frame loop run.

const fmt = (v, digits = 2) => (v === null || v === undefined || Number.isNaN(v) ? 'n/a' : v.toFixed(digits));
const fmtInt = (v) => (v === null || v === undefined ? 'n/a' : v.toLocaleString('en-US'));

/**
 * @param {HTMLElement} el the overlay element
 * @param {{ stats: () => object }} frame
 * @returns {{ show(on: boolean): void, update(): void, dispose(): void }}
 */
export function createFrameTimer(el, frame) {
  let timer = null;

  function update() {
    const s = frame.stats();
    const gpu = s.gpuMs;
    const none = 'n/a (no timestamp-query)';
    const sum = (a, b) => (gpu && gpu[a] !== undefined ? gpu[a] + (gpu[b] || 0) : null);
    const c = s.clusters;
    const rows = [
      ['GPU cull', gpu ? `${fmt(sum('cull', 'cull2'))} ms` : none],
      ...(s.occlusion ? [['GPU pyramid', gpu ? `${fmt(sum('pyramid', 'none'), 3)} ms` : none]] : []),
      ['GPU draw', gpu ? `${fmt(sum('draw', 'draw2'))} ms` : none],
      ['CPU / frame', `${fmt(s.cpuAvgMs)} ms`],
      ['Clusters', fmtInt(c.total)],
      ['In frustum', fmtInt(c.inFrustum)],
      ...(s.occlusion
        ? [['Drawn, phase 1', fmtInt(c.phase1)], ['Drawn, phase 2', fmtInt(c.phase2)], ['Visible', fmtInt(c.visible)]]
        : [['Drawn', fmtInt(c.drawn)]]),
      ['GPU memory', s.gpuBytes === null ? 'n/a' : `${(s.gpuBytes / 1048576).toFixed(1)} MB`],
      ['Frames drawn', fmtInt(s.frames)],
    ];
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
