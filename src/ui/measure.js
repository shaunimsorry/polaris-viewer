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

// The measure readout (bottom centre) and the line over the picture (view modes design, sections 5.1, 5.3 and 6.3).
//
// With Measure on (the button, or M) the first click is point A and the second is point B; a third click starts a new measurement.
// A line joins the two points over the picture with a label of the distance, and the readout at the bottom centre gives the distance in
// metres to the millimetre and the differences along the three axes, named and signed as the axis preset chosen names them (src/core/axes.js;
// the picture and the file are glTF's whatever the preset). Clear and Esc end a measurement; so does turning Measure off, or a file being
// shown in place of this one (the points belong to the file they were picked in; a new version of the same file keeps them, they are f64 world
// positions). A click on the sky is ignored. Nothing is picked while the mouse is captured (Walk, Drive, Free; choosing Measure gives it back, the
// page does that).
//
// A point is exact to a millimetre far from the origin: the pick (src/core/pick.js) gives the triangle that was hit, and the point is made again in
// f64 from it (`triangleOf` reads the three local positions back, `refineHit` meets the f64 ray through the pixel with the triangle's plane placed
// by the node's f64 world matrix); the GPU's own f32 world positions and depth would be up to 2 mm out at 20 km. When that cannot be done (the read
// fails, the ray is parallel to the plane, or the refined point is not near the triangle: `refineHit`), the GPU's point is used and the readout says
// "(approx.)". The line and the label are a page overlay (an SVG that takes no pointer), drawn from the f64 points after every frame the picture
// draws, so they follow the camera; the line is cut to the picture, and the label sits on the part that shows, never under the readout. They are not
// part of the picture (a still does not have them). The overlay is hidden from screen readers; the readout text (not the Clear button) is the
// `role="status"` region.
//
// Measure takes the click before Select does: the handlers for `select` and `select.extend` are registered after Select's, and so come first,
// and return `true` while Measure is on (src/ui/keys.js: the newest handler first, the first to return `true` takes the click).
//
// Orthographic views (a later job) need a projection of their own in `project`.
// The container is `#measure` in index.html.

import { isBroken } from '../core/testhooks.js';
import { refineHit } from '../core/pick.js';
import { axisNames, toPreset } from '../core/axes.js';
import { axisSettings } from './axis.js';
import { canvasPoint } from './select.js';

const SVG = 'http://www.w3.org/2000/svg';
const INK = '#ffd23f';

/**
 * Where world point `p` (f64) is seen by `camera`, from the camera-relative position (the eye taken away first, in f64): `ndcX` to the right and `ndcY`
 * up, both -1..1 across the picture, and `along`, the distance along the view direction (negative behind the eye).
 * @param {object} camera a Camera (eye, forward, right, up, fovY)
 * @param {number} aspect width over height of the picture
 * @param {number[]} p
 */
export function project(camera, aspect, p) {
  const rel = [p[0] - camera.eye[0], p[1] - camera.eye[1], p[2] - camera.eye[2]];
  return viewOf(camera, aspect, rel);
}

function viewOf(camera, aspect, rel) {
  const f = camera.forward;
  const r = camera.right;
  const u = camera.up;
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const along = dot(rel, f);
  const ty = Math.tan(camera.fovY / 2);
  const tx = ty * aspect;
  return { ndcX: dot(rel, r) / (along * tx), ndcY: dot(rel, u) / (along * ty), along, x: dot(rel, r), y: dot(rel, u) };
}

/**
 * The part of the segment A-B that is in front of the camera's near plane and inside the picture, as two projected ends, or null when none of it is.
 * @returns {{ a: { ndcX: number, ndcY: number }, b: { ndcX: number, ndcY: number } } | null}
 */
export function projectSegment(camera, aspect, a, b) {
  const rel = (p) => [p[0] - camera.eye[0], p[1] - camera.eye[1], p[2] - camera.eye[2]];
  let ra = rel(a);
  let rb = rel(b);
  const f = camera.forward;
  const along = (v) => v[0] * f[0] + v[1] * f[1] + v[2] * f[2];
  const near = camera.near;
  const da = along(ra);
  const db = along(rb);
  if (da < near && db < near) return null;
  if ((da < near || db < near) && !isBroken('measure-near-clip-skipped')) { // planted break: an end behind the camera is projected as it is
    const t = (near - da) / (db - da); // where the segment crosses the near plane
    const cut = [0, 1, 2].map((k) => ra[k] + (rb[k] - ra[k]) * t);
    if (da < near) ra = cut; else rb = cut;
  }
  const va = viewOf(camera, aspect, ra);
  const vb = viewOf(camera, aspect, rb);
  if (isBroken('measure-segment-unclipped')) return { a: va, b: vb }; // planted break: the line runs on past the edge of the picture
  // a line in space is a line on the picture (both ends are in front of the eye now): cut it to the square -1..1 (Liang-Barsky)
  const dx = vb.ndcX - va.ndcX;
  const dy = vb.ndcY - va.ndcY;
  let t0 = 0;
  let t1 = 1;
  for (const [p, q] of [[-dx, va.ndcX + 1], [dx, 1 - va.ndcX], [-dy, va.ndcY + 1], [dy, 1 - va.ndcY]]) {
    if (p === 0) { if (q < 0) return null; continue; }
    const r = q / p;
    if (p < 0) { if (r > t1) return null; if (r > t0) t0 = r; } else { if (r < t0) return null; if (r < t1) t1 = r; }
  }
  return { a: { ndcX: va.ndcX + dx * t0, ndcY: va.ndcY + dy * t0 }, b: { ndcX: va.ndcX + dx * t1, ndcY: va.ndcY + dy * t1 } };
}

const sign = (v) => (Number(Math.abs(v).toFixed(3)) === 0 ? '' : v < 0 ? '-' : '+');
/** A length in metres to the millimetre. */
export const metres = (v) => `${Math.abs(v).toFixed(3)} m`;
/** A difference in metres, with its sign (none for zero). */
export const signed = (v) => `${sign(v)}${metres(v)}`;

/**
 * Fill the measure readout.
 * @param {HTMLElement} el the readout's container
 * @param {{ frame: object, keys: object, panels?: object, picker?: object | null, input?: object, onFrame?(fn: Function): () => void, canvas?: object, axisSettings?: object }} ctx
 *   the panel context (src/ui/panelcontext.js); `canvas` names the canvas (else the element with id "canvas"), `axisSettings` is another setting than the page's (tests)
 * @returns {{ dispose(): void, points(): number[][], approx(): boolean[], clear(): void, draw(): void, whenIdle(): Promise<void> }}
 */
export function mountMeasure(el, ctx) {
  const doc = el.ownerDocument;
  const frame = ctx.frame;
  const keys = ctx.keys;
  const settings = ctx.axisSettings || axisSettings();
  const on = () => !!(ctx.panels && ctx.panels.measure && ctx.panels.measure.on);
  const locked = () => !!(ctx.input && typeof ctx.input.locked === 'function' && ctx.input.locked());
  const canvas = () => ctx.canvas || doc.getElementById('canvas');

  let points = []; // the points, f64 world positions: none, A, or A and B
  let approx = []; // for each point: true when it is the GPU's own (f32) point, not the refined one
  let generation = 0; // a measurement that ends (Clear, Esc, Measure off, a new file) drops the answers of the clicks still on their way
  let asked = 0; // clicks whose answers have not been used yet
  let chain = Promise.resolve(); // the clicks, in the order they were made

  // ---- the readout
  const text = doc.createElement('div');
  text.className = 'm-text';
  const parts = doc.createElement('div');
  parts.className = 'm-parts';
  const clear = doc.createElement('button');
  clear.type = 'button';
  clear.className = 'btn m-clear';
  clear.textContent = 'Clear';
  clear.title = 'Clear the measurement (Esc)';
  // the screen reader reads the text when it changes, and not the Clear button with it (planted break: the whole box is the status region)
  const live = doc.createElement('div');
  live.className = 'm-live';
  live.append(text, parts);
  (isBroken('measure-status-on-box') ? el : live).setAttribute('role', 'status');
  el.append(live, clear);

  // ---- the overlay: a line, its two ends, and the label
  const svg = doc.createElementNS(SVG, 'svg');
  svg.setAttribute('class', 'measure-overlay');
  svg.setAttribute('aria-hidden', 'true');
  svg.setAttribute('style', 'position:fixed;left:0;top:0;width:100%;height:100%;pointer-events:none;z-index:4;overflow:hidden;display:none');
  const line = doc.createElementNS(SVG, 'line');
  const ends = [doc.createElementNS(SVG, 'circle'), doc.createElementNS(SVG, 'circle')];
  const label = doc.createElementNS(SVG, 'text');
  for (const [k, v] of [['stroke', INK], ['stroke-width', '2']]) line.setAttribute(k, v);
  for (const c of ends) for (const [k, v] of [['r', '4'], ['fill', INK], ['stroke', '#10131a'], ['stroke-width', '1.5']]) c.setAttribute(k, v);
  for (const [k, v] of [['text-anchor', 'middle'], ['font-size', '14'], ['font-weight', '700'], ['fill', INK], ['stroke', '#10131a'], ['stroke-width', '4'], ['paint-order', 'stroke'], ['font-family', 'system-ui, Segoe UI, sans-serif']]) label.setAttribute(k, v);
  svg.append(line, ...ends, label);
  doc.body.append(svg);

  const preset = () => settings.get();
  const distance = () => Math.hypot(points[1][0] - points[0][0], points[1][1] - points[0][1], points[1][2] - points[0][2]);
  /** The distance in metres, "(approx.)" after it when either point is the GPU's own (planted break: never said). */
  const distanceText = () => `${metres(distance())}${approx.some(Boolean) && !isBroken('measure-approx-silent') ? ' (approx.)' : ''}`;

  /** The readout's words for the state: what to click, or the distance and its parts. */
  function refresh() {
    clear.disabled = isBroken('measure-clear-disables') && points.length === 0; // Clear stays enabled, so that pressing it does not drop the keyboard focus (planted break: it disables itself)
    if (points.length < 2) {
      text.textContent = points.length === 0 ? 'Measure: click the first point.' : 'Measure: click the second point.';
      parts.textContent = '';
      return;
    }
    const delta = [0, 1, 2].map((k) => points[1][k] - points[0][k]);
    const shown = isBroken('measure-delta-ignores-preset') ? delta : toPreset(preset(), delta); // planted break: the differences are glTF's, whatever the preset names the axes
    const names = isBroken('measure-delta-ignores-preset') ? ['X', 'Y', 'Z'] : axisNames(preset());
    text.textContent = `Distance ${distanceText()}`;
    parts.textContent = names.map((n, i) => `Δ${n} ${signed(shown[i])}`).join('  ');
  }

  /**
   * Where the label of a line goes: on the part of the line that shows (the line is cut to the picture already), centred on its middle when it can
   * be, else on the nearest part of the line where the label is inside the picture and clear of the readout box. When there is no such part it sits
   * above the box's top edge. The label is drawn under the box (z-index), so it must never be where the box is.
   */
  function placeLabel(rect, box, x1, y1, x2, y2, words) {
    const w = words.length * 8.6 + 8; // the width of the text at 14 px bold, about, with its outline
    const above = 22; // the text stands this far above the point it is put at, and 4 px of its descenders below it
    const right = rect.left + rect.width;
    const bottom = rect.top + rect.height;
    const inPicture = (x, y) => x - w / 2 >= rect.left && x + w / 2 <= right && y - above >= rect.top && y + 4 <= bottom;
    const clearOfBox = (x, y) => !box || x + w / 2 < box.left || x - w / 2 > box.right || y + 4 < box.top || y - above > box.bottom;
    for (const t of [0.5, 0.4, 0.6, 0.3, 0.7, 0.2, 0.8, 0.1, 0.9, 0, 1]) {
      const x = x1 + (x2 - x1) * t;
      const y = y1 + (y2 - y1) * t;
      if (inPicture(x, y) && clearOfBox(x, y)) return [x, y];
    }
    let x = (x1 + x2) / 2;
    let y = (y1 + y2) / 2;
    x = Math.min(Math.max(x, rect.left + w / 2), Math.max(right - w / 2, rect.left + w / 2));
    if (box && x + w / 2 >= box.left && x - w / 2 <= box.right) y = Math.min(y, box.top - 4);
    return [x, Math.min(Math.max(y, rect.top + above), bottom - 4)];
  }

  /** Put the line, the ends and the label where the camera sees the points now. */
  function draw() {
    const canvasEl = canvas();
    const rect = canvasEl && canvasEl.getBoundingClientRect ? canvasEl.getBoundingClientRect() : null;
    const size = frame.size;
    if (!on() || !points.length || !rect || !(rect.width > 0) || !size) { svg.style.display = 'none'; return; }
    const aspect = size.width / size.height;
    const cam = frame.camera;
    const at = (v) => [rect.left + ((v.ndcX + 1) / 2) * rect.width, rect.top + ((1 - v.ndcY) / 2) * rect.height];
    svg.style.display = 'block';
    for (const [i, c] of ends.entries()) {
      const v = points[i] ? project(cam, aspect, points[i]) : null;
      if (v && v.along >= cam.near && Math.abs(v.ndcX) <= 1 && Math.abs(v.ndcY) <= 1) { const [x, y] = at(v); c.setAttribute('cx', x.toFixed(2)); c.setAttribute('cy', y.toFixed(2)); c.style.display = ''; } else c.style.display = 'none';
    }
    if (points.length < 2) { line.style.display = 'none'; label.style.display = 'none'; return; }
    const seg = projectSegment(cam, aspect, points[0], points[1]);
    if (!seg) { line.style.display = 'none'; label.style.display = 'none'; return; }
    const [x1, y1] = at(seg.a);
    const [x2, y2] = at(seg.b);
    line.setAttribute('x1', x1.toFixed(2));
    line.setAttribute('y1', y1.toFixed(2));
    line.setAttribute('x2', x2.toFixed(2));
    line.setAttribute('y2', y2.toFixed(2));
    line.style.display = '';
    const words = distanceText();
    const readout = el.getBoundingClientRect ? el.getBoundingClientRect() : null;
    const box = readout && readout.width > 0 && !isBroken('measure-label-under-box') ? readout : null; // planted break: the label is put in the middle of the line, wherever the box is
    const [lx, ly] = isBroken('measure-label-under-box') ? [(x1 + x2) / 2, (y1 + y2) / 2] : placeLabel(rect, box, x1, y1, x2, y2, words);
    label.setAttribute('x', lx.toFixed(2));
    label.setAttribute('y', (ly - 8).toFixed(2));
    label.textContent = words;
    label.style.display = '';
  }

  function end() {
    points = [];
    approx = [];
    generation++;
    refresh();
    draw();
  }

  /** The point of an answer that hit, made again in f64 from the triangle that was hit (see the top of this file), and whether it is the GPU's own instead. */
  async function exact(r) {
    if (isBroken('measure-skips-refine')) return { point: r.position, approx: false }; // planted break: the GPU's own point is taken
    const eye = isBroken('measure-uses-f32-eye') ? r.eye.map(Math.fround) : r.eye; // planted break: the eye is an f32 (up to 1 mm out on each axis at 20 km)
    const tri = ctx.picker && typeof ctx.picker.triangleOf === 'function' ? await ctx.picker.triangleOf(r) : null;
    const point = tri ? refineHit(tri, eye, r.direction, r.position) : null;
    return point ? { point, approx: false } : { point: r.position, approx: true };
  }

  const onClick = (g) => {
    if (!on()) return false; // Measure is off: the click is Select's
    if (locked() && !isBroken('measure-in-pointer-lock')) return false; // the mouse is captured: a click looks, it does not pick (planted break: it picks)
    const result = isBroken('measure-click-also-selects') ? undefined : true; // true takes the click (planted break: it is not taken, so Select selects too)
    const picker = ctx.picker;
    const canvasEl = canvas();
    const p = canvasEl ? canvasPoint(canvasEl, g.x, g.y) : null;
    if (!picker || !p) return result;
    const mine = generation;
    asked++;
    const answer = picker.request(p); // asked now: the pick is for the camera as it is at this click
    chain = chain.then(async () => {
      try {
        const r = await answer;
        if (mine !== generation || r.stale || !r.hit) return; // a measurement that ended meanwhile, a file that was replaced, or the sky
        const got = await exact(r);
        if (mine !== generation) return;
        const fresh = points.length >= 2; // a third click starts a new measurement
        points = fresh ? [got.point] : [...points, got.point];
        approx = fresh ? [got.approx] : [...approx, got.approx];
        refresh();
        draw();
      } catch { /* the pick failed: the click does nothing */ } finally { asked--; }
    });
    return result;
  };

  const offs = [
    keys.on('select', onClick),
    keys.on('select.extend', onClick),
    keys.on('cancel', () => {
      if (isBroken('measure-esc-ignored')) return false; // planted break: Esc does not end a measurement
      if (!points.length && !asked) return false; // nothing to cancel: Esc is for the mouse capture then
      end();
      return true;
    }),
  ];
  clear.addEventListener('click', end);
  if (typeof ctx.onFrame === 'function') {
    offs.push(ctx.onFrame(() => {
      if (isBroken('measure-label-stale')) return; // planted break: the label and the line stay where the click put them
      if (!on() && points.length) end();
      draw();
    }));
  }
  // the points belong to the file they were picked in: a new file ends the measurement; a new version of the same file (`reload`) keeps it, the points
  // are world positions (planted breaks: a reload ends it; the swap is not heard). A scene thrown away when no load is running (a load that failed) ends it too.
  if (typeof frame.on === 'function') {
    if (!isBroken('measure-keeps-on-new-file')) offs.push(frame.on('swap', (e) => { if (!(e && e.reload) || isBroken('measure-cleared-on-reload')) end(); }));
    offs.push(frame.on('reset', () => { if (!frame.loading) end(); }));
  }
  settings.onChange && offs.push(settings.onChange(refresh));
  // Measure turned off (the button, M): the container is hidden by the page, and nothing is left of the measurement
  const watcher = typeof MutationObserver === 'function' ? new MutationObserver(() => { if (!on() && (points.length || asked)) end(); draw(); }) : null;
  if (watcher) watcher.observe(el, { attributes: true, attributeFilter: ['style'] });
  refresh();

  return {
    points: () => points.map((p) => p.slice()),
    /** For each point: true when it is the GPU's own point (the readout says "(approx.)"), not the one refined in f64. */
    approx: () => approx.slice(),
    clear: end,
    draw,
    /** Resolves when every click made so far has been answered and used. */
    whenIdle: () => chain,
    dispose() {
      for (const off of offs) off();
      offs.length = 0;
      generation++;
      if (watcher) watcher.disconnect();
      clear.removeEventListener('click', end);
      svg.remove();
      text.remove();
      parts.remove();
      live.remove();
      clear.remove();
    },
  };
}
