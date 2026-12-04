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

// The one registry of keys and mouse routes. `BINDINGS` is the table: a key (its `code` and which of Shift, Ctrl, Alt must be
// down) or a mouse gesture (a button and a click or a drag) names an action. Code that wants to react registers a handler with
// `keys.on(action, handler)`; it never listens for keys itself, and an answer to "which key does this" is a one-line edit of the
// table. The Help panel is made from the table (`keys.renderHelp`), and the tests read their keys from it.
//
// What the platform input (src/platform/input.js) keeps is raw input only: the movement keys while they are held (the table says
// which keys they are, `held` rows), the pointer lock, a click (under 4 px of movement) told from a drag for each button, and
// the wheel. It hands every other key press to `keys.key(event)` and every click and drag to `keys.pointer(gesture)`.
//
// An action nothing has registered a handler for yet is marked "(not yet)" on the Help panel, so a later job that registers it
// changes the Help without touching the table.

import { isBroken } from '../core/testhooks.js';

/** Which mouse button is which, as `PointerEvent.button` numbers them. */
export const BUTTONS = Object.freeze({ left: 0, middle: 1, right: 2 });

const CAMERA_MODES = ['orbit', 'walk', 'drive', 'free'];
const CAMERA_TEXT = {
  orbit: 'Orbit: drag to turn round the view, wheel to move in and out',
  walk: 'Walk at 1.4 m/s, eye 1.6 m above the ground',
  drive: 'Drive at 14 m/s, eye 1.2 m above the ground',
  free: 'Free: fly along the view direction, no ground',
};

/**
 * A key row: `{ input: 'key', code, shift?, ctrl?, alt?, action, group, text, ... }`. `shift` true or false means Shift must be down or
 * up; left out, it does not matter. Ctrl, Alt and Meta must be up unless the row says `ctrl` or `alt`. `held`: the key is a held one
 * (a movement key), read by the platform input and not fired as an event. `raw`: the platform input handles it by itself, the row is
 * for the Help. `repeats`: the key held down repeats the action (the numpad's steps and zoom); every other key acts once, however long it is held.
 * A mouse row: `{ input: 'pointer', gesture: 'click' | 'drag', button, shift?, ctrl?, action, group, text }`. The wheel row is `raw`.
 */
function keyRows() {
  const rows = [];
  const key = (code, action, group, text, more = {}) => rows.push({ input: 'key', code, action, group, text, ...more });
  const held = (codes, action, text) => { for (const c of codes) key(c, action, 'Move', text, { held: true }); };
  held(['KeyW', 'ArrowUp'], 'move.forward', 'Move forward');
  held(['KeyS', 'ArrowDown'], 'move.back', 'Move back');
  held(['KeyA', 'ArrowLeft'], 'move.left', 'Move left');
  held(['KeyD', 'ArrowRight'], 'move.right', 'Move right');
  held(['KeyE'], 'move.up', 'Up (Free)');
  held(['KeyQ'], 'move.down', 'Down (Free)');
  for (const c of ['ShiftLeft', 'ShiftRight']) key(c, 'move.fast', 'Move', 'Ten times faster', { raw: true });

  // the camera modes: the top row (the numpad has the views, below)
  CAMERA_MODES.forEach((m, i) => key(`Digit${i + 1}`, `camera.${m}`, 'Camera', CAMERA_TEXT[m]));
  key('Home', 'view.home', 'Camera', 'Back to the start view');
  key('KeyF', 'view.frame', 'Camera', 'Frame the selection, or everything when nothing is selected');

  // the views of the numpad (the owner's answer to D2: Blender's; Ctrl is the opposite side). The keys always go to Blender's views, whatever the
  // axis preset is: the preset (src/core/axes.js) changes labels only, and a key does not move with a label
  const view = (code, action, text, more = {}) => key(code, action, 'Views', text, more);
  for (const [n, front, back, name, opposite] of [[1, 'front', 'back', 'Front', 'Back'], [3, 'right', 'left', 'Right', 'Left'], [7, 'top', 'bottom', 'Top', 'Bottom']]) {
    view(`Numpad${n}`, `view.${front}`, `${name} view (Blender's)`, { ctrl: false });
    view(`Numpad${n}`, `view.${back}`, `${opposite} view (Blender's: the opposite side)`, { ctrl: true });
  }
  view('Numpad9', 'view.flip', 'Turn half way round the vertical (the opposite side of a view along an axis)');
  view('Numpad2', 'view.orbitDown', 'Orbit down by 15 degrees', { repeats: true });
  view('Numpad8', 'view.orbitUp', 'Orbit up by 15 degrees', { repeats: true });
  view('Numpad4', 'view.orbitLeft', 'Orbit left by 15 degrees', { repeats: true });
  view('Numpad6', 'view.orbitRight', 'Orbit right by 15 degrees', { repeats: true });
  view('NumpadAdd', 'view.zoomIn', 'Zoom in', { repeats: true });
  view('NumpadSubtract', 'view.zoomOut', 'Zoom out', { repeats: true });
  view('Numpad5', 'view.ortho', 'Orthographic view on and off');
  view('Numpad0', 'view.camera', 'The first camera of the file');
  view('NumpadDecimal', 'view.frameSelected', 'Frame the selected objects');

  // what is shown (the owner's answer to D1: H hides the selection, Alt+H shows all, Shift+H isolates it)
  key('KeyH', 'object.hide', 'Objects', 'Hide the selected objects (and deselect them)', { shift: false, alt: false });
  key('KeyH', 'object.showAll', 'Objects', 'Show all objects', { alt: true, shift: false });
  key('KeyH', 'object.isolate', 'Objects', 'Hide everything except the selected objects', { shift: true, alt: false });

  key('KeyZ', 'mode.next', 'View modes', 'Next view mode: Flat, Solid, Lit, Material (the ones that exist)', { shift: false });
  key('KeyZ', 'mode.wire', 'View modes', 'Wire on and off', { shift: true });

  key('KeyM', 'panel.measure', 'Panels', 'Measure');
  key('KeyN', 'panel.right', 'Panels', 'Right panel (Info and Look)');
  key('KeyT', 'panel.left', 'Panels', 'Left panel (Objects)');
  key('Escape', 'cancel', 'Mouse', 'Give the mouse back (Walk, Drive, Free); cancel a measurement');
  return rows;
}

function pointerRows() {
  const rows = [];
  const ptr = (gesture, button, action, text, more = {}) => rows.push({ input: 'pointer', gesture, button, action, group: 'Mouse', text, ...more });
  ptr('click', BUTTONS.left, 'select', 'Select the object under the pointer', { shift: false });
  ptr('click', BUTTONS.left, 'select.extend', 'Add or remove the object under the pointer', { shift: true });
  ptr('drag', BUTTONS.left, 'view.orbit', 'Orbit: turn round the view (Orbit mode)');
  ptr('drag', BUTTONS.middle, 'view.orbit', 'Orbit: turn round the view', { shift: false, ctrl: false });
  ptr('drag', BUTTONS.middle, 'view.pan', 'Pan', { shift: true });
  ptr('drag', BUTTONS.middle, 'view.zoom', 'Zoom', { ctrl: true, shift: false });
  ptr('drag', BUTTONS.right, 'view.pan', 'Pan');
  rows.push({ input: 'wheel', action: 'view.wheel', group: 'Mouse', text: 'Move in and out; in Free the speed', raw: true });
  return rows;
}

/** The table. Frozen: an owner's answer is an edit of this file, nowhere else. */
export const BINDINGS = Object.freeze([...keyRows(), ...pointerRows()].map((r) => Object.freeze(r)));

/** The table the registry starts from: the table, with the planted breaks' changes made (an owner's answer reached the table too early, or too late). */
function defaultBindings() {
  const early = isBroken('pending-key-changed');
  const late = isBroken('numpad-still-modes');
  const ctrlLost = isBroken('numpad-ctrl-ignored');
  if (!early && !late && !ctrlLost) return BINDINGS;
  const rows = ctrlLost ? BINDINGS.filter((r) => !(/^Numpad/.test(r.code || '') && r.ctrl)) : BINDINGS; // planted break: the rows of Ctrl+numpad are gone, so Ctrl+Numpad 1 does nothing
  return rows.map((r) => {
    // planted break: H has its old meaning back
    if (early && r.code === 'KeyH' && !r.alt && !r.shift) return { ...r, action: 'view.home' }; // (the old meaning of H)
    // planted break: Numpad 1 to 4 choose the camera modes again, as they did before the owner's answer
    if (late && /^Numpad[1-4]$/.test(r.code) && !r.ctrl) return { ...r, action: `camera.${CAMERA_MODES[Number(r.code.slice(6)) - 1]}` };
    return r;
  });
}

const NAMES = { Escape: 'Esc', ArrowUp: '↑', ArrowDown: '↓', ArrowLeft: '←', ArrowRight: '→', ShiftLeft: 'Shift', ShiftRight: 'Shift', Home: 'Home', NumpadDecimal: 'Numpad .', NumpadAdd: 'Numpad +', NumpadSubtract: 'Numpad -' };

/** What a key is called on the Help panel. */
export function keyName(code) {
  if (code in NAMES) return NAMES[code];
  if (/^Key[A-Z]$/.test(code)) return code.slice(3);
  if (/^Digit\d$/.test(code)) return code.slice(5);
  if (/^Numpad\d$/.test(code)) return `Numpad ${code.slice(6)}`;
  return code;
}

const BUTTON_NAME = ['left', 'middle', 'right'];

/** What a row's input is called on the Help panel: `W`, `Shift+Z`, `Left click`, `Shift+middle drag`. */
export function rowLabel(r) {
  const mods = [r.ctrl && 'Ctrl', r.alt && 'Alt', r.shift && 'Shift'].filter(Boolean);
  if (r.input === 'wheel') return 'Wheel';
  if (r.input === 'key') return [...mods, keyName(r.code)].join('+');
  const name = `${BUTTON_NAME[r.button]} ${r.gesture}`;
  return mods.length ? `${mods.join('+')}+${name}` : name.replace(/^./, (c) => c.toUpperCase());
}

const sameMod = (want, got) => want === undefined || want === got;

/** Does key row `r` take this key event (code and modifiers)? Ctrl, Alt and Meta must be up unless the row asks for them. */
function takesKey(r, ev) {
  if (r.input !== 'key' || r.code !== ev.code) return false;
  if (!!r.ctrl !== !!ev.ctrlKey || !!r.alt !== !!ev.altKey || ev.metaKey) return false;
  return sameMod(r.shift, !!ev.shiftKey);
}

/** Does pointer row `r` take this gesture? A row that names no modifier takes the gesture whatever the modifier. */
function takesGesture(r, g) {
  return r.input === 'pointer' && r.gesture === g.type && r.button === g.button && sameMod(r.shift, !!g.shift) && sameMod(r.ctrl, !!g.ctrl) && sameMod(r.alt, !!g.alt);
}

/** More specific rows first: a row that names its modifiers wins over one that does not. */
const specific = (r) => ['shift', 'ctrl', 'alt'].filter((m) => r[m] !== undefined).length;

/**
 * Pairs of rows that one input could reach equally well (a table error): `[[a, b], ...]`. Empty for a good table.
 * @param {readonly object[]} [bindings]
 */
export function findConflicts(bindings = BINDINGS) {
  const out = [];
  for (let i = 0; i < bindings.length; i++) {
    for (let j = i + 1; j < bindings.length; j++) {
      const a = bindings[i];
      const b = bindings[j];
      if (a.input !== b.input) continue;
      const sameInput = a.input === 'key' ? a.code === b.code : a.input === 'pointer' ? a.gesture === b.gesture && a.button === b.button : true;
      // clash: no modifier tells them apart, and neither names more modifiers than the other
      const apart = ['shift', 'ctrl', 'alt'].some((m) => a[m] !== undefined && b[m] !== undefined && a[m] !== b[m]);
      if (sameInput && !apart && specific(a) === specific(b)) out.push([a, b]);
    }
  }
  return out;
}

/**
 * @param {{ bindings?: readonly object[] }} [opts] a table other than the real one (tests)
 */
export function createKeys({ bindings = defaultBindings() } = {}) {
  const handlers = new Map(); // action -> [fn]
  const rows = [...bindings].sort((a, b) => specific(b) - specific(a));
  const handles = (action) => (handlers.get(action) || []).length > 0;
  /**
   * Run the handlers of `action`, the newest first, until one returns `true`: it took the event, and the older ones do not hear it
   * (a click is a measurement while Measure is on, and a selection when it is not). A handler that returns anything else passes.
   * @returns {boolean} whether there was a handler
   */
  const dispatch = (action, detail) => {
    const list = handlers.get(action);
    if (!list || !list.length) return false;
    // planted break: every handler hears it, oldest first, and none can take it
    const order = isBroken('dispatch-cannot-take') ? [...list] : [...list].reverse();
    for (const fn of order) {
      if (fn(detail) === true && !isBroken('dispatch-cannot-take')) break;
    }
    return true;
  };

  /** The Help rows, `{ label, text, group, action, soon }`, in the table's order: one per action, the keys that do the same joined. */
  function helpRows() {
    const source = bindings;
    const byAction = new Map();
    for (const r of source) {
      const key = `${r.action}|${r.group}`;
      const have = byAction.get(key) || { labels: [], text: r.text, group: r.group, action: r.action, soon: !r.raw && !r.held && !handles(r.action) };
      const label = rowLabel(r);
      if (!have.labels.includes(label)) have.labels.push(label);
      byAction.set(key, have);
    }
    return [...byAction.values()].map(({ labels, ...rest }) => ({ label: labels.join(' / '), ...rest }));
  }

  const keys = {
    bindings,
    /** Register `handler(detail)` for `action`. Several handlers may share one action: the newest runs first, and one that returns `true` takes the event. @returns {() => void} unregister */
    on(action, handler) {
      if (!handlers.has(action)) handlers.set(action, []);
      handlers.get(action).push(handler);
      return () => { const l = handlers.get(action); const i = l.indexOf(handler); if (i >= 0) l.splice(i, 1); };
    },
    /** Is anything registered for `action`? */
    handles,
    /** Call the handlers of `action` now (the page's buttons use this too). @returns {boolean} whether there was one */
    dispatch,
    /** The intent a held key stands for (`forward`, `back`, `left`, `right`, `up`, `down`) when `ev` is one of them, else null. */
    held(ev) {
      const r = rows.find((x) => x.held && takesKey(x, ev));
      return r ? r.action.slice(5) : null;
    },
    /** A key went down (not a held one): run the action of its row. The repeat of a key held down does nothing, except for the rows that say `repeats`. @returns {boolean} an action ran */
    key(ev) {
      const r = rows.find((x) => !x.held && !x.raw && takesKey(x, ev));
      if (!r) return false;
      if (ev.repeat && (!r.repeats || isBroken('numpad-repeat-dropped'))) return false; // planted break: a held numpad key acts once
      return dispatch(r.action, { event: ev, row: r });
    },
    /** A click or a drag from the platform input: `{ type: 'click' | 'drag', button, shift, ctrl, alt, ... }`. @returns {boolean} an action ran */
    pointer(g) {
      const r = rows.find((x) => takesGesture(x, g));
      return r ? dispatch(r.action, { ...g, row: r }) : false;
    },
    helpRows,
    /**
     * The Help panel's table in `el`, made again each time `open()` is called (the page calls it when the panel is opened), so a handler
     * registered after the page was built is on it by then. Planted break: made once, before the handlers, and never again.
     * @returns {{ open(): void }}
     */
    mountHelp(el) {
      let made = false;
      return { open() { if (made && isBroken('keys-help-stale')) return; made = true; keys.renderHelp(el); } };
    },
    /** Fill `el` with the Help table: a heading and a table per group. */
    renderHelp(el) {
      el.textContent = '';
      const groups = new Map();
      for (const r of helpRows()) {
        if (!groups.has(r.group)) groups.set(r.group, []);
        groups.get(r.group).push(r);
      }
      for (const [group, list] of groups) {
        const h = document.createElement('h3');
        h.textContent = group;
        const table = document.createElement('table');
        table.className = 'keytable';
        for (const r of list) {
          const tr = document.createElement('tr');
          tr.dataset.action = r.action;
          const k = document.createElement('td');
          k.className = 'keys';
          r.label.split(' / ').forEach((name, i) => {
            if (i) k.append(' / ');
            const cap = document.createElement('kbd');
            cap.textContent = name;
            k.append(cap);
          });
          const t = document.createElement('td');
          t.textContent = r.soon ? `${r.text} (not yet)` : r.text;
          tr.append(k, t);
          table.append(tr);
        }
        el.append(h, table);
      }
    },
  };
  return keys;
}

/**
 * The camera mode and Home actions of the page: a key or a button chooses a mode or goes home through the input (which gives
 * the mouse capture back when the view becomes an orbit). The mode buttons (`data-mode`) go through the registry like the keys, so
 * every way to a camera mode is the action `camera.<mode>` and passes whatever is hooked before a mode change.
 * @param {object} keys the registry
 * @param {{ chooseMode(mode: string): void, goHome(): void }} input
 * @param {Iterable<HTMLElement>} [buttons] the mode buttons
 * @returns {() => void} takes the buttons' click handlers off
 */
export function wireCameraKeys(keys, input, buttons = []) {
  for (const m of CAMERA_MODES) keys.on(`camera.${m}`, () => { input.chooseMode(m); });
  keys.on('view.home', () => { input.goHome(); });
  const offs = [];
  for (const b of buttons) {
    // planted break: the button asks the input itself, and what else is registered for the action never hears of it
    const click = () => { if (isBroken('mode-button-bypasses-keys')) input.chooseMode(b.dataset.mode); else keys.dispatch(`camera.${b.dataset.mode}`, { button: b }); };
    b.addEventListener('click', click);
    offs.push(() => b.removeEventListener('click', click));
  }
  return () => { for (const off of offs) off(); };
}
