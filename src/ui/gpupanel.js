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

// The GPU panel: which GPU the browser gave, its key limits and features, and the
// "GPU preference" setting. A page cannot pick a particular GPU; the preference is a hint
// the browser may ignore, applied the next time the page loads.

export const PREFERENCE_KEY = 'polaris.gpuPreference';
const PREFERENCES = [['high-performance', 'High performance'], ['low-power', 'Power saving']];

/** The saved preference, or 'high-performance'. */
export function loadPreference() {
  try {
    const v = localStorage.getItem(PREFERENCE_KEY);
    if (PREFERENCES.some(([k]) => k === v)) return v;
  } catch { /* storage may be blocked */ }
  return 'high-performance';
}

function savePreference(v) {
  try { localStorage.setItem(PREFERENCE_KEY, v); } catch { /* storage may be blocked */ }
}

const KEY_LIMITS = [
  'maxTextureDimension2D', 'maxBufferSize', 'maxStorageBufferBindingSize',
  'maxStorageBuffersPerShaderStage', 'maxStorageBuffersInVertexStage', 'maxComputeWorkgroupSize',
];

function el(tag, text, className) {
  const e = document.createElement(tag);
  if (text !== undefined) e.textContent = text;
  if (className) e.className = className;
  return e;
}

function table(rows) {
  const t = el('table');
  for (const [k, v] of rows) {
    const tr = el('tr');
    tr.append(el('td', k), el('td', v));
    t.append(tr);
  }
  return t;
}

/**
 * Fill `root`.
 * @param {HTMLElement} root
 * @param {{ gpu: object | null, error: string | null, preference: string }} state
 *   gpu: the result of requestGpu, or null when there is none (then `error` says why)
 */
export function renderGpuPanel(root, { gpu, error, preference }) {
  root.textContent = '';
  root.append(el('h3', 'Graphics adapter'));
  if (gpu === null) {
    root.append(el('div', error || 'No WebGPU adapter.', 'warn'));
  } else {
    const i = gpu.info;
    const rows = [
      ['Vendor', i.vendor || 'unknown'],
      ['Architecture', i.architecture || 'unknown'],
      ['Device', i.device || 'unknown'],
      ['Description', i.description || 'unknown'],
      ['Software (fallback) adapter', gpu.fallback ? 'YES, slow' : 'no'],
      ['GPU timing (timestamp-query)', gpu.timestamps ? 'available' : 'not available'],
    ];
    root.append(table(rows));
    if (gpu.fallback) root.append(el('div', gpu.warnings[0], 'warn'));
    root.append(el('h3', 'Key limits'));
    root.append(table(KEY_LIMITS.filter((k) => gpu.limits[k] !== undefined).map((k) => [k, Array.isArray(gpu.limits[k]) ? gpu.limits[k].join(', ') : Number(gpu.limits[k]).toLocaleString('en-US')])));
    root.append(el('h3', 'Features'));
    root.append(el('div', gpu.features.join(', ') || 'none', 'dim'));
  }

  root.append(el('h3', 'GPU preference'));
  const select = el('select');
  for (const [k, label] of PREFERENCES) {
    const o = el('option', label);
    o.value = k;
    o.selected = k === preference;
    select.append(o);
  }
  const note = el('div', '', 'dim');
  const setNote = (saved) => { note.textContent = saved ? 'Saved. It takes effect when the page is reloaded.' : ''; };
  select.addEventListener('change', () => { savePreference(select.value); setNote(true); });
  root.append(select, note);
  const how = el('div', undefined, 'dim');
  how.append(
    el('p', 'A web page cannot pick a specific GPU. This setting is only a hint to the browser, and it may not change anything on a machine with one GPU.'),
    el('p', 'To choose a GPU outside the page: on Windows, open Settings, System, Display, Graphics, add the browser (Chrome or Edge) and set its preference to High performance or Power saving; then restart the browser. Chrome also has adapter choices at chrome://gpu and in its chrome://flags page.'),
  );
  root.append(how);
}
