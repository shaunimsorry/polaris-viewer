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

// The axis widget (top right, 96 px, not in a still): the three axes as the camera sees them, drawn from the camera's own right, up and
// forward axes after every frame, named in the axis preset chosen (Blender's by default; src/core/axes.js). A click on an axis end looks
// along that axis, from that end (the action `view.show`, which src/ui/navkeys.js handles through the frame-level mode switch, so from Walk,
// Drive or Free the page goes to Orbit and gives the mouse back); a drag anywhere on it orbits (the action `view.orbit`, as a drag of the
// middle button does). The widget is a page element: each end is a button that the keyboard reaches (Tab, then Enter or Space) and that a
// screen reader reads out with the view it leads to. Below the drawing a list chooses the preset; the choice is remembered.
// The container is `#axis` in index.html (hidden until this shows it).
//
// Two layers in the drawing: the picture (aria-hidden, takes no pointer, ends reordered far to near as the camera turns) and the buttons (a fixed
// order, so that Tab does not follow the camera, and a ring that shows the focus). A press goes to the nearest end under the pointer, by depth.

import { isBroken } from '../core/testhooks.js';
import { PRESETS, PRESET_IDS, createAxisSettings, projectAxes, viewAlongAxisEnd, viewName } from '../core/axes.js';
import { CLICK_DRAG_PIXELS } from '../platform/input.js';

const SIZE = 96;
const CENTRE = SIZE / 2;
const REACH = 31; // pixels from the centre to the middle of an end that is square on to the picture
/** The widget's size and how far an end that is square on to the picture is from the centre, in pixels. */
export const AXIS_WIDGET = Object.freeze({ size: SIZE, reach: REACH });
const SVG = 'http://www.w3.org/2000/svg';
const COLOUR = { X: '#ff5c5c', Y: '#7ed957', Z: '#5aa4ff' }; // by the preset's own axis names

let shared = null;
/**
 * The axis setting of the page, remembered in the browser's local storage: made on first use, and shared by the widget, the view keys and the Info panel.
 * @returns {ReturnType<typeof createAxisSettings>}
 */
export function axisSettings() {
  if (!shared) {
    let storage = null;
    try { storage = typeof localStorage !== 'undefined' ? localStorage : null; } catch { storage = null; } // (reading it can throw when the browser blocks storage)
    shared = createAxisSettings({ storage });
  }
  return shared;
}

/**
 * Fill the axis widget.
 * @param {HTMLElement} el the widget's container
 * @param {{ frame: object, keys: object, onFrame?(fn: Function): () => void, axisSettings?: object }} ctx the panel context (src/ui/panelcontext.js); `axisSettings` is another setting than the page's (tests)
 * @returns {{ dispose(): void, draw(): void, ends(): object[] }}
 */
export function mountAxis(el, ctx) {
  const doc = el.ownerDocument;
  const frame = ctx.frame;
  const keys = ctx.keys;
  const settings = ctx.axisSettings || axisSettings();

  const svg = doc.createElementNS(SVG, 'svg');
  svg.setAttribute('viewBox', `0 0 ${SIZE} ${SIZE}`);
  svg.setAttribute('width', String(SIZE));
  svg.setAttribute('height', String(SIZE));
  svg.setAttribute('role', 'group');
  svg.setAttribute('aria-label', 'Axis widget: click an axis to look along it, drag to turn round the view');
  const ground = doc.createElementNS(SVG, 'circle'); // the disc that a drag can start on
  for (const [k, v] of [['cx', CENTRE], ['cy', CENTRE], ['r', CENTRE - 2], ['fill', 'rgba(255,255,255,0.05)']]) ground.setAttribute(k, String(v));
  svg.append(ground);

  // six ends, made once: for each a picture (a line from the centre, a disc, and for the positive ends the name of the axis) and a button
  const looks = new Map(); // id of an end ("+X") -> { g, line, disc, text }
  const buttons = new Map(); // id -> { g, ring }
  const visual = doc.createElementNS(SVG, 'g');
  visual.setAttribute('aria-hidden', 'true');
  visual.setAttribute('pointer-events', 'none');
  const controls = doc.createElementNS(SVG, 'g');
  for (const positive of [true, false]) {
    for (const name of ['X', 'Y', 'Z']) {
      const id = `${positive ? '+' : '-'}${name}`;
      const g = doc.createElementNS(SVG, 'g');
      g.dataset.visual = id;
      const line = doc.createElementNS(SVG, 'line');
      const disc = doc.createElementNS(SVG, 'circle');
      const text = doc.createElementNS(SVG, 'text');
      text.setAttribute('text-anchor', 'middle');
      text.setAttribute('dominant-baseline', 'central');
      text.setAttribute('font-size', '11');
      text.setAttribute('font-weight', '700');
      text.setAttribute('fill', '#10131a');
      g.append(line, disc);
      if (positive) g.append(text);
      looks.set(id, { g, line, disc, text });
      visual.append(g);
      const button = doc.createElementNS(SVG, 'g');
      button.setAttribute('role', 'button');
      button.setAttribute('tabindex', '0');
      button.dataset.axis = id;
      const ring = doc.createElementNS(SVG, 'circle');
      ring.setAttribute('fill', 'none');
      ring.setAttribute('pointer-events', 'none');
      button.append(ring);
      buttons.set(id, { g: button, ring });
      controls.append(button);
    }
  }
  svg.append(visual, controls);

  const chooser = doc.createElement('select');
  chooser.className = 'btn';
  chooser.setAttribute('aria-label', 'Axis names');
  chooser.title = 'The names of the axes: they change the labels (this widget, the view names, the size of an object), never the picture';
  for (const id of PRESET_IDS) {
    const o = doc.createElement('option');
    o.value = id;
    o.textContent = PRESETS[id].label;
    o.title = PRESETS[id].text;
    chooser.append(o);
  }
  chooser.value = settings.get();
  el.append(svg, chooser);
  el.style.display = 'block';
  doc.body.classList.add('has-axis');

  const texts = new Map(); // "preset id end" -> what the end does, for the screen reader
  const viewText = (preset, e) => {
    const k = `${preset} ${e.id}`;
    if (!texts.has(k)) { const view = viewName(preset, viewAlongAxisEnd(e.dir)); texts.set(k, `show the ${view.name} view, looking along ${view.along}`); }
    return texts.get(k);
  };

  let last = []; // the ends as last drawn
  let order = '';

  /** The ends as the camera shows them now, drawn. */
  function draw() {
    const cam = frame.camera;
    const preset = settings.get();
    const ends = projectAxes(preset, { right: cam.right, up: cam.up, forward: cam.forward });
    last = ends.map((e) => {
      const x = isBroken('axis-widget-mirrored') ? -e.x : e.x; // planted break: the picture is a mirror image of the camera's axes
      const near = (1 - e.depth) / 2; // 1 pointing at the viewer, 0 pointing away
      return { ...e, cx: CENTRE + x * REACH, cy: CENTRE - e.y * REACH, r: (e.positive ? 7.5 : 5) + 1.5 * near, near };
    });
    for (const e of last) {
      const look = looks.get(e.id);
      const button = buttons.get(e.id);
      const label = `${e.positive ? 'Positive' : 'Negative'} ${e.axis} axis: ${viewText(preset, e)}`;
      if (button.g.getAttribute('aria-label') !== label) button.g.setAttribute('aria-label', label); // (only when it changed: the page's accessibility tree is not told every frame)
      look.g.setAttribute('opacity', String(0.45 + 0.55 * e.near));
      look.line.setAttribute('x1', String(CENTRE));
      look.line.setAttribute('y1', String(CENTRE));
      look.line.setAttribute('x2', e.cx.toFixed(3));
      look.line.setAttribute('y2', e.cy.toFixed(3));
      look.line.setAttribute('stroke', COLOUR[e.axis]);
      look.line.setAttribute('stroke-width', '2');
      look.disc.setAttribute('cx', e.cx.toFixed(3));
      look.disc.setAttribute('cy', e.cy.toFixed(3));
      look.disc.setAttribute('r', String(e.r));
      look.disc.setAttribute('fill', e.positive ? COLOUR[e.axis] : 'rgba(30,34,42,0.85)');
      look.disc.setAttribute('stroke', COLOUR[e.axis]);
      look.disc.setAttribute('stroke-width', '1.5');
      button.ring.setAttribute('cx', e.cx.toFixed(3));
      button.ring.setAttribute('cy', e.cy.toFixed(3));
      button.ring.setAttribute('r', String(e.r + 1.5));
      if (e.positive) {
        look.text.setAttribute('x', e.cx.toFixed(3));
        look.text.setAttribute('y', e.cy.toFixed(3));
        look.text.textContent = e.axis;
      }
    }
    // the ends of the picture are drawn far to near; only that layer is reordered, so the order of Tab stays and a focused button is never moved
    const sorted = [...last].sort((a, b) => b.depth - a.depth).map((e) => e.id);
    const key = sorted.join();
    if (key !== order) {
      order = key;
      for (const id of sorted) visual.append(looks.get(id).g);
    }
  }

  // The list gives the focus back after a choice made with the pointer, or when Enter or Esc closes it (a list that keeps the focus would eat the
  // view keys: the input leaves keys typed in a form control alone). A choice made with the arrow keys keeps the focus, so that the keyboard can step on
  // through the presets: Chrome changes a closed list at each arrow press.
  let byPointer = false;
  const chosen = () => {
    settings.set(chooser.value);
    if (byPointer || isBroken('chooser-blurs-always')) chooser.blur(); // planted break: the focus is dropped at every change, so the keyboard cannot step on
    byPointer = false;
  };
  const chooserDown = () => { byPointer = true; };
  const chooserKey = (ev) => { byPointer = false; if (ev.key === 'Enter' || ev.key === 'Escape') chooser.blur(); }; // (a key after a pointer opened the list makes the next change a keyboard one)
  const chooserLeft = () => { byPointer = false; };
  chooser.addEventListener('change', chosen);
  chooser.addEventListener('pointerdown', chooserDown);
  chooser.addEventListener('keydown', chooserKey);
  chooser.addEventListener('blur', chooserLeft);
  const offSetting = settings.onChange((id) => { chooser.value = id; draw(); });
  const offFrame = typeof ctx.onFrame === 'function' ? ctx.onFrame(draw) : () => {};

  // a click on an end looks along its axis; a drag turns the view
  let press = null; // { id, x0, y0, x, y, pointer, dragging }
  /** The end under the pointer: of those whose disc holds it, the one nearest the viewer. */
  const endAt = (clientX, clientY) => {
    const rect = svg.getBoundingClientRect();
    if (!(rect.width > 0) || !(rect.height > 0)) return null;
    const px = ((clientX - rect.left) * SIZE) / rect.width;
    const py = ((clientY - rect.top) * SIZE) / rect.height;
    let best = null;
    for (const e of last) {
      if (Math.hypot(px - e.cx, py - e.cy) > e.r + 2) continue;
      if (best === null || e.depth < best.depth) best = e;
    }
    return best ? best.id : null;
  };
  const show = (id) => {
    const end = last.find((e) => e.id === id);
    // planted break: the click looks at the end from the other side (the camera goes to the opposite end)
    const view = end ? viewAlongAxisEnd(isBroken('axis-click-wrong-side') ? end.dir.map((v) => -v) : end.dir) : null;
    if (view) keys.dispatch('view.show', { id: view, source: 'axis' });
  };
  const orbit = (phase, dx, dy) => keys.dispatch('view.orbit', { type: 'drag', phase, button: 1, dx, dy, shift: false, ctrl: false, alt: false, mode: frame.flycam.mode, source: 'axis' });
  const down = (ev) => {
    if (ev.button !== 0) return;
    press = { id: endAt(ev.clientX, ev.clientY), x0: ev.clientX, y0: ev.clientY, x: ev.clientX, y: ev.clientY, pointer: ev.pointerId, dragging: false };
    try { svg.setPointerCapture(ev.pointerId); } catch { /* not an active pointer (a synthetic event): the events still arrive */ }
    ev.preventDefault();
  };
  const move = (ev) => {
    if (!press || ev.pointerId !== press.pointer) return;
    let phase = 'move';
    let dx = ev.clientX - press.x;
    let dy = ev.clientY - press.y;
    if (!press.dragging) {
      if (Math.hypot(ev.clientX - press.x0, ev.clientY - press.y0) < CLICK_DRAG_PIXELS) return;
      press.dragging = true;
      phase = 'start';
      dx = ev.clientX - press.x0;
      dy = ev.clientY - press.y0;
    }
    press.x = ev.clientX;
    press.y = ev.clientY;
    orbit(phase, dx, dy);
  };
  const up = (ev) => {
    if (!press || ev.pointerId !== press.pointer) return;
    const p = press;
    press = null;
    try { svg.releasePointerCapture(ev.pointerId); } catch { /* it was not held */ }
    if (p.dragging) orbit('end', 0, 0);
    else if (p.id) show(p.id);
  };
  const cancel = (ev) => {
    if (!press || ev.pointerId !== press.pointer) return;
    if (press.dragging) orbit('end', 0, 0);
    press = null;
  };
  const key = (ev) => {
    if (ev.key !== 'Enter' && ev.key !== ' ') return;
    const g = ev.target && ev.target.closest ? ev.target.closest('[data-axis]') : null;
    if (!g) return;
    ev.preventDefault();
    show(g.dataset.axis);
  };
  svg.addEventListener('pointerdown', down);
  svg.addEventListener('pointermove', move);
  svg.addEventListener('pointerup', up);
  svg.addEventListener('pointercancel', cancel);
  svg.addEventListener('keydown', key);

  draw();
  return {
    draw,
    /** The ends as drawn: `{ id, axis, positive, dir, x, y, depth, cx, cy, r }`. */
    ends: () => last.map((e) => ({ ...e })),
    dispose() {
      offSetting();
      offFrame();
      chooser.removeEventListener('change', chosen);
      chooser.removeEventListener('pointerdown', chooserDown);
      chooser.removeEventListener('keydown', chooserKey);
      chooser.removeEventListener('blur', chooserLeft);
      svg.removeEventListener('pointerdown', down);
      svg.removeEventListener('pointermove', move);
      svg.removeEventListener('pointerup', up);
      svg.removeEventListener('pointercancel', cancel);
      svg.removeEventListener('keydown', key);
      svg.remove();
      chooser.remove();
      el.style.display = 'none';
      doc.body.classList.remove('has-axis');
    },
  };
}
