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

// The stats page (stats.html): open a GLB and see what is in it, without a GPU. Counts, the
// top-level node tree with counts per group, the materials, the warnings of the reader, the
// extras keys, and how long each load phase took. It reads only the JSON of the file.

import { openSource } from '../platform/source.js';
import { wireFileInputs, fileParameter } from '../platform/files.js';
import { loadGlb } from '../core/gltf.js';
import { buildGraph, totals, groupTotals } from '../core/scenegraph.js';

const $ = (id) => document.getElementById(id);
const n = (v) => v.toLocaleString('en-US');
const ms = (v) => `${v.toFixed(1)} ms`;

function el(tag, text, className) {
  const e = document.createElement(tag);
  if (text !== undefined) e.textContent = text;
  if (className) e.className = className;
  return e;
}

function section(root, title) {
  const s = el('section');
  s.append(el('h2', title));
  root.append(s);
  return s;
}

function table(headers, rows) {
  const t = el('table');
  const head = el('tr');
  headers.forEach((h, i) => { const th = el('th', h); if (i > 0) th.className = 'num'; head.append(th); });
  t.append(head);
  for (const r of rows) {
    const tr = el('tr');
    r.forEach((v, i) => { const td = typeof v === 'object' && v instanceof Node ? v : el('td', String(v)); if (i > 0 && !(v instanceof Node)) td.className = 'num'; tr.append(td); });
    t.append(tr);
  }
  return t;
}

/** Keys used in the `extras` objects of nodes, and how many nodes carry each. */
export function extrasKeys(model) {
  const counts = new Map();
  for (const node of model.nodes) {
    const e = node.extras;
    if (e && typeof e === 'object' && !Array.isArray(e)) for (const k of Object.keys(e)) counts.set(k, (counts.get(k) || 0) + 1);
  }
  return [...counts.entries()].sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : 1));
}

function swatch(rgba) {
  const td = el('td');
  const s = el('span', '', 'swatch');
  const c = rgba.slice(0, 3).map((v) => Math.round(255 * (v <= 0.0031308 ? 12.92 * v : 1.055 * v ** (1 / 2.4) - 0.055)));
  s.style.background = `rgb(${c[0]}, ${c[1]}, ${c[2]})`;
  td.append(s);
  return td;
}

/** Fill `root` with the stats of a loaded file. */
export function renderStats(root, { name, size, model, graph, phases, wall }) {
  root.textContent = '';
  const t = totals(model, graph);
  const c = model.counts;
  const head = section(root, name);
  head.append(el('p', `${n(size)} bytes, glTF ${model.asset.version}${model.asset.generator ? `, written by ${model.asset.generator}` : ''}`, 'dim'));

  const counts = section(root, 'Counts');
  counts.append(table(['', 'count'], [
    ['Nodes (in the scene shown)', n(t.nodes)],
    ['Nodes (in the file)', n(c.nodes)],
    ['Meshes', n(c.meshes)],
    ['Primitives (in the file)', n(c.primitives)],
    ['Accessors', n(c.accessors)],
    ['Materials', n(c.materials)],
    ['Triangles (every use of a mesh counted)', n(t.triangles)],
    ['Vertices (every use of a mesh counted)', n(t.vertices)],
    ['Instances (nodes whose mesh is shared)', n(t.instances)],
    ['Shared meshes', n(t.sharedMeshes)],
    ['Cameras', n(c.cameras)],
    ['Textures / images', `${n(c.textures)} / ${n(c.images)}`],
  ]));

  const groups = groupTotals(model, graph);
  const tree = section(root, `Top-level nodes (${n(groups.length)})`);
  tree.append(table(['node', 'children', 'nodes', 'mesh nodes', 'triangles', 'instances'], groups.map((g) => [
    g.name || `(node ${g.node})`, n(g.children), n(g.nodes), n(g.meshNodes), n(g.triangles), n(g.instances),
  ])));

  const mats = section(root, `Materials (${n(model.materials.length)})`);
  mats.append(table(['name', 'colour', 'alpha', 'double sided'], model.materials.map((m) => [
    m.name || `(material ${m.index})`, swatch(m.pbrMetallicRoughness.baseColorFactor), m.alphaMode, m.doubleSided ? 'yes' : 'no',
  ])));

  const w = section(root, `Warnings from the reader (${n(model.warnings.length)})`);
  if (model.warnings.length === 0) w.append(el('p', 'none', 'dim'));
  else { const ul = el('ul'); for (const m of model.warnings) ul.append(el('li', m)); w.append(ul); }

  const keys = extrasKeys(model);
  const ex = section(root, `Extras keys on nodes (${n(keys.length)})`);
  if (keys.length === 0) ex.append(el('p', 'none', 'dim'));
  else ex.append(table(['key', 'nodes'], keys.map(([k, v]) => [k, n(v)])));

  const ph = section(root, 'Load phases');
  ph.append(table(['phase', 'time'], [
    ['read (open, header, JSON bytes)', ms(phases.readMs)],
    ['decode (UTF-8)', ms(phases.decodeMs)],
    ['parse (JSON)', ms(phases.parseMs)],
    ['model (validate, build)', ms(phases.buildMs)],
    ['scene graph (world matrices, counts)', ms(phases.graphMs)],
    ['total', ms(wall)],
  ]));
}

async function openInput(input, label) {
  const root = $('result');
  root.textContent = `Reading ${label}...`;
  const t0 = performance.now();
  try {
    const source = await openSource(input);
    const { model, phases } = await loadGlb(source);
    const g0 = performance.now();
    const graph = buildGraph(model);
    const graphMs = performance.now() - g0;
    renderStats(root, { name: label, size: source.size, model, graph, phases: { ...phases, graphMs }, wall: performance.now() - t0 });
    window.polarisStats = { counts: model.counts, totals: totals(model, graph), warnings: model.warnings.length };
  } catch (e) {
    root.textContent = '';
    const box = el('div', e && e.message ? e.message : String(e), 'error');
    root.append(el('h2', `Could not open ${label}`), box);
  }
}

wireFileInputs({ input: $('file'), dropTarget: document.body, onFile: (f) => openInput(f, f.name) });
const url = fileParameter();
if (url) openInput(url, url.split('/').pop() || url);
