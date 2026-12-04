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

// The Info tab of the right panel (N): the selected object's name, path, key, materials with a swatch, extras as a table, triangles, box size,
// the point that was clicked and its distance from the eye, and the buttons Hide, Isolate, Frame, Copy key (and Show all). The container is
// `#info` in index.html; this fills it.
//
// Mounting the tab also wires what makes a selection: the click handlers (src/ui/select.js) and the outline pass (src/core/outline.js), both of
// which work with the right panel closed. The buttons call the registry's actions `object.hide`, `object.isolate` and `object.showAll`.

import { createOutline } from '../core/outline.js';
import { describeNode } from '../core/objects.js';
import { keyIndex } from '../core/selection.js';
import { visibilityOf } from '../core/visibility.js';
import { isBroken } from '../core/testhooks.js';
import { frameKeys, wireSelect } from './select.js';

const STYLE_ID = 'polaris-info-style';
const CSS = `
.polaris-info .info-empty { color: var(--dim); }
.polaris-info h3 { margin: 2px 0 2px; font-size: 14px; overflow-wrap: anywhere; }
.polaris-info .info-sub { color: var(--dim); margin: 0 0 6px; }
.polaris-info dl { margin: 6px 0; display: grid; grid-template-columns: max-content 1fr; gap: 2px 10px; }
.polaris-info dt { color: var(--dim); }
.polaris-info dd { margin: 0; overflow-wrap: anywhere; }
.polaris-info .swatch { display: inline-block; width: 11px; height: 11px; border: 1px solid var(--line); border-radius: 3px; margin-right: 5px; vertical-align: -1px; }
.polaris-info h4 { margin: 10px 0 3px; font-size: 13px; }
.polaris-info table.extras { border-collapse: collapse; width: 100%; }
.polaris-info table.extras th, .polaris-info table.extras td { text-align: left; vertical-align: top; padding: 1px 8px 1px 0; overflow-wrap: anywhere; }
.polaris-info table.extras th { color: var(--dim); font-weight: normal; white-space: nowrap; }
.polaris-info .info-buttons { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 10px; }
.polaris-info .info-note { color: var(--dim); margin-top: 6px; min-height: 1.4em; }
`;

function ensureStyle(doc) {
  if (doc.getElementById(STYLE_ID)) return;
  const s = doc.createElement('style');
  s.id = STYLE_ID;
  s.textContent = CSS;
  doc.head.append(s);
}

/** A number in metres for the panel: three decimals, trailing zeros dropped. */
const metres = (v) => `${Number(v.toFixed(Math.abs(v) >= 1000 ? 1 : 3))}`;

/** A value of the extras as one cell of the table: text as it is, anything else as JSON, cut at 300 characters. */
function cell(v) {
  const t = typeof v === 'string' ? v : JSON.stringify(v);
  return t.length > 300 ? `${t.slice(0, 300)}...` : t;
}

/** The rows `[name, text]` of a node's extras: an object's members, or the one value. */
export function extrasRows(extras) {
  if (extras === null || extras === undefined) return [];
  if (typeof extras === 'object' && !Array.isArray(extras)) return Object.entries(extras).map(([k, v]) => [k, cell(v)]);
  return [['value', cell(extras)]];
}

/**
 * Fill the Info tab.
 * @param {HTMLElement} el the tab's container
 * @param {object} ctx the panel context (src/ui/panelcontext.js): the frame, the key registry, the picker and the selection (the picker may arrive later)
 * @returns {{ dispose(): void, refresh(): void, outline: object | null, select: object }}
 */
export function mountInfo(el, ctx) {
  const doc = el.ownerDocument;
  ensureStyle(doc);
  el.classList.add('polaris-info');
  const frame = ctx.frame;
  const keys = ctx.keys;
  const selection = ctx.selection;
  const make = (tag, props = {}, ...kids) => { const n = doc.createElement(tag); Object.assign(n, props); n.append(...kids); return n; };

  const select = wireSelect(ctx, { onPick: () => refresh() });
  let outline = null;
  if (selection && frame.device) {
    outline = createOutline(frame, selection);
    outline.ready.catch((e) => { if (typeof ctx.notice === 'function') ctx.notice(`The selection outline is not available: ${e.message}`); });
  }
  const vis = visibilityOf(frame);

  // the page of the tab
  const empty = make('p', { className: 'info-empty', textContent: 'Click an object to see what it is.' });
  const body = make('div', { hidden: true });
  const title = make('h3');
  const sub = make('p', { className: 'info-sub' });
  const list = make('dl');
  const extrasHead = make('h4', { textContent: 'Extras' });
  const extrasTable = make('table', { className: 'extras' });
  const note = make('div', { className: 'info-note', role: 'status' });
  const button = (label, title2, action) => {
    const b = make('button', { type: 'button', className: 'btn', textContent: label, title: title2 });
    b.addEventListener('click', action);
    return b;
  };
  const hideBtn = button('Hide', 'Hide the selected objects (Show all brings them back)', () => keys.dispatch('object.hide', { button: hideBtn }));
  const isolateBtn = button('Isolate', 'Hide everything except the selected objects', () => keys.dispatch('object.isolate', { button: isolateBtn }));
  const frameBtn = button('Frame', 'Put the selected objects in the middle of the view', () => { if (selection) frameKeys(ctx, selection.keys()); });
  const copyBtn = button('Copy key', 'Copy the identity key of the object', () => copyKey());
  const showAllBtn = button('Show all', 'Show every object again', () => keys.dispatch('object.showAll', { button: showAllBtn }));
  const buttons = make('div', { className: 'info-buttons', role: 'group' }, hideBtn, isolateBtn, frameBtn, copyBtn, showAllBtn);
  buttons.setAttribute('aria-label', 'Actions on the selection');
  body.append(title, sub, list, extrasHead, extrasTable, buttons, note);
  el.append(empty, body);

  let shown = null; // the key whose facts are on the page
  let current = null; // its facts
  let distanceEl = null;
  let noteTimer = null;
  let disposed = false;

  function row(name, ...content) {
    const dt = make('dt', { textContent: name });
    const dd = make('dd', {}, ...content);
    list.append(dt, dd);
    return dd;
  }

  function showNote(text) {
    if (disposed) return; // the copy finished after the panel was taken down
    note.textContent = text;
    if (noteTimer !== null) clearTimeout(noteTimer);
    noteTimer = setTimeout(() => { noteTimer = null; note.textContent = ''; }, 2500);
  }

  function copyKey() {
    if (!current) return;
    const text = current.key;
    const done = () => showNote('Key copied.');
    const fallback = () => {
      const t = make('textarea', { value: text });
      t.style.position = 'fixed';
      t.style.opacity = '0';
      doc.body.append(t);
      t.select();
      try { doc.execCommand('copy'); done(); } catch { showNote('The browser did not allow copying.'); }
      t.remove();
    };
    const clip = typeof navigator !== 'undefined' ? navigator.clipboard : null;
    if (clip && clip.writeText) clip.writeText(text).then(done, fallback); else fallback();
  }

  /** The distance from the eye of the clicked point, now. */
  function updateDistance() {
    const pick = select.last();
    if (!distanceEl || !pick || pick.key !== shown) return;
    const e = frame.camera.eye;
    distanceEl.textContent = `${metres(Math.hypot(pick.position[0] - e[0], pick.position[1] - e[1], pick.position[2] - e[2]))} m`;
  }

  function refresh() {
    if (!selection) return;
    if (shown !== null && isBroken('info-shows-stale-node')) return; // planted break: the panel keeps the first object it showed
    const scene = frame.scene;
    const active = selection.active;
    const node = active === null ? undefined : keyIndex(scene).get(active);
    const d = node === undefined ? null : describeNode(scene, node);
    if (d === null) {
      shown = null;
      current = null;
      distanceEl = null;
      empty.hidden = false;
      body.hidden = true;
      for (const b of [hideBtn, isolateBtn, frameBtn, copyBtn]) b.disabled = true;
      return;
    }
    shown = active;
    current = d;
    empty.hidden = true;
    body.hidden = false;
    for (const b of [hideBtn, isolateBtn, frameBtn, copyBtn]) b.disabled = false;
    const more = selection.size - 1;
    title.textContent = d.name === '' ? '(no name)' : d.name;
    const state = vis.state(node);
    sub.textContent = [more > 0 ? `and ${more} more selected` : '', state === 'off' ? 'hidden' : state === 'mixed' ? 'partly hidden' : ''].filter(Boolean).join(', ');
    sub.hidden = sub.textContent === '';
    list.textContent = '';
    row('Path', d.path.map((n, i) => (n === '' ? `#${i}` : n)).join(' / '));
    row('Key', d.key);
    const mats = row('Material');
    if (d.materials.length === 0) mats.textContent = d.hasMesh ? 'none' : 'none (no mesh here or below)';
    d.materials.forEach((m, i) => {
      if (i) mats.append(doc.createElement('br'));
      const swatch = make('span', { className: 'swatch' });
      swatch.style.background = m.css;
      swatch.setAttribute('aria-hidden', 'true');
      mats.append(swatch, m.name === '' ? (m.index < 0 ? 'default' : `#${m.index}`) : m.name);
    });
    if (d.moreMaterials > 0) mats.append(`, and ${d.moreMaterials} more`);
    const tri = d.hasMesh ? d.triangles : d.subtreeTriangles;
    row('Triangles', `${tri.toLocaleString('en-US')}${d.hasMesh && d.children > 0 ? ` (${d.subtreeTriangles.toLocaleString('en-US')} with what is below)` : ''}`);
    if (d.children > 0) row('Children', String(d.children));
    row('Size', d.box ? `${d.box.size.map(metres).join(' x ')} m` : 'no bounds');
    const pick = select.last();
    distanceEl = null;
    if (pick && pick.key === active) {
      row('Clicked point', `${pick.position.map(metres).join(', ')} m`);
      distanceEl = row('Distance');
      updateDistance();
    }
    const rows = extrasRows(d.extras);
    extrasHead.hidden = extrasTable.hidden = rows.length === 0;
    extrasTable.textContent = '';
    for (const [k, v] of rows) extrasTable.append(make('tr', {}, make('th', { textContent: k, scope: 'row' }), make('td', { textContent: v })));
  }

  const offs = [frame.on('selection', refresh), frame.on('swap', refresh), frame.on('visibility', refresh)];
  if (typeof ctx.onFrame === 'function') offs.push(ctx.onFrame(updateDistance));
  refresh();
  if (!selection) empty.textContent = 'Selecting objects needs the page to have a selection: not available here.';

  return {
    refresh,
    outline,
    select,
    dispose() {
      disposed = true;
      for (const off of offs) off();
      select.dispose();
      if (outline) outline.dispose();
      if (noteTimer !== null) clearTimeout(noteTimer);
      empty.remove();
      body.remove();
      el.classList.remove('polaris-info');
    },
  };
}
