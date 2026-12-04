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

// The top bar's view part: the mode bar (one button for each view mode the frame has a renderer for, the toggles, the
// Debug view list), the keys that change the mode (Z, Shift+Z), and the "N notes" badge that lists what the loader
// had to say about the file that was just opened.
//
// The bar is made from `frame.viewModes()`: a renderer that is registered gets its button, in the order of MODE_ORDER (the
// modes the design names first, others after, by name). "preparing" is shown on the button of the mode asked for, from the
// click until that mode's first picture is done (`frame.preparing`). The last choice is kept in the browser's storage and
// asked for again when the page starts. The toggles are the frame's (`frame.setToggles`); a toggle is greyed where the mode
// shown ignores it.

import { isBroken } from '../core/testhooks.js';

/** The view modes by name, in the order of the bar: the modes of the design first. Others follow, sorted by name. */
export const MODE_ORDER = Object.freeze(['flat', 'solid', 'lit', 'material', 'wire', 'debug']);
export const MODE_LABELS = Object.freeze({ flat: 'Flat', solid: 'Solid', lit: 'Lit', material: 'Material', wire: 'Wire', wireflat: 'Wire over Flat', debug: 'Debug' });
/** The modes Z steps through, in this order, skipping the ones that are not registered. */
export const CYCLE_ORDER = Object.freeze(['flat', 'solid', 'lit', 'material']);

/** The toggles of the bar and the modes that use each; the others grey it. */
export const TOGGLES = Object.freeze([
  { key: 'shadows', label: 'Shadows', modes: ['lit', 'material'] },
  { key: 'ao', label: 'AO', modes: ['lit', 'material'] },
  { key: 'sky', label: 'Sky & haze', modes: ['lit', 'material'] },
  { key: 'wire', label: 'Wire overlay', modes: ['solid', 'lit', 'material'] },
].map(Object.freeze));

export const VIEW_MODE_KEY = 'polaris.viewMode';
export const DEBUG_VIEW_KEY = 'polaris.debugView';

let barCount = 0; // gives each bar's hidden texts ids of their own

const labelOf = (name) => MODE_LABELS[name] || name.replace(/^./, (c) => c.toUpperCase());

/** Registered mode names in the order of the bar. */
export function orderedModes(names) {
  const rank = (n) => { const i = MODE_ORDER.indexOf(n); return i < 0 ? MODE_ORDER.length : i; };
  return [...names].sort((a, b) => rank(a) - rank(b) || (a < b ? -1 : a > b ? 1 : 0));
}

/**
 * The mode Z gives after `current`: Flat, then Solid, Lit and Material, whichever of them are registered, and round to Flat. From a
 * mode that is not in the cycle (Wire, Debug) it gives the first of the cycle.
 * @param {string[]} registered the registered mode names, in any order
 * @param {string} current
 */
export function nextMode(registered, current) {
  // planted break: Z walks the modes in the order they were registered, not the order of the cycle
  const cycle = isBroken('keys-mode-order') ? registered.filter((n) => CYCLE_ORDER.includes(n)) : CYCLE_ORDER.filter((n) => registered.includes(n));
  if (!cycle.length) return current;
  const i = cycle.indexOf(current);
  return i < 0 ? cycle[0] : cycle[(i + 1) % cycle.length];
}

/** Where Shift+Z goes: Wire when something else is shown, back to the mode before it when Wire is shown. Null when there is no Wire. */
export function wireTarget(registered, current, before) {
  if (!registered.includes('wire')) return null;
  if (current !== 'wire') return 'wire';
  return before && before !== 'wire' && registered.includes(before) ? before : (registered.includes('flat') ? 'flat' : null);
}

/** The browser's storage when it lets the page use it, else a stand-in that keeps nothing. */
export function pageStorage() {
  try {
    const s = window.localStorage;
    s.getItem(VIEW_MODE_KEY);
    return s;
  } catch { return { getItem: () => null, setItem: () => {} }; }
}

const read = (storage, key) => { try { return storage.getItem(key); } catch { return null; } };
const write = (storage, key, value) => { try { storage.setItem(key, value); } catch { /* storage may be blocked or full: the choice is just not kept */ } };

function el(tag, className, text) {
  const e = document.createElement(tag);
  if (className) e.className = className;
  if (text !== undefined) e.textContent = text;
  return e;
}

/**
 * The mode bar. `root` is the element it fills (a `<span>`).
 * @param {object} o
 * @param {HTMLElement} o.root
 * @param {object} o.frame the frame (`viewModes`, `viewMode`, `preparing`, `setViewMode`, `setToggles`, `toggles`, `on`, `invalidate`)
 * @param {object} [o.keys] the key registry: Z and Shift+Z are registered when it is given
 * @param {{ getItem(k: string): string | null, setItem(k: string, v: string): void }} [o.storage] where the last choice is kept
 * @param {{ name: string, label: string }[]} [o.debugViews] the views the Debug renderer has (a list beside its button)
 * @returns {{ choose(name: string): Promise<boolean>, restore(): void, debugView(): string, update(): void, dispose(): void }}
 */
export function createModeBar({ root, frame, keys = null, storage = pageStorage(), debugViews = [] }) {
  const modes = el('span', 'modes');
  modes.setAttribute('role', 'group');
  modes.setAttribute('aria-label', 'View mode');
  const toggles = el('span', 'toggles');
  toggles.setAttribute('role', 'group');
  toggles.setAttribute('aria-label', 'View toggles');
  const select = el('select', 'btn debugview');
  select.setAttribute('aria-label', 'Debug view');
  select.title = 'What the Debug view colours the surfaces by';
  select.hidden = true;
  const buttons = new Map(); // mode name -> button
  const toggleButtons = new Map();
  const reasons = new Map(); // toggle key -> the hidden text that says why it is greyed
  let shownNames = '';
  let before = 'flat'; // the mode before Wire, for Shift+Z

  let debugName = debugViews.some((v) => v.name === read(storage, DEBUG_VIEW_KEY)) ? read(storage, DEBUG_VIEW_KEY) : (debugViews[0] && debugViews[0].name) || '';
  for (const v of debugViews) { const o = el('option', '', v.label); o.value = v.name; select.append(o); }
  select.value = debugName;

  const barId = ++barCount;
  for (const t of TOGGLES) {
    const b = el('button', 'btn', t.label);
    b.type = 'button';
    b.dataset.toggle = t.key;
    // a toggle the mode shown does not use is greyed with aria-disabled, not `disabled`: it stays reachable by the keyboard, and its reason is read
    const why = el('span');
    why.id = `toggle-why-${barId}-${t.key}`;
    why.hidden = true;
    b.addEventListener('click', () => { if (b.getAttribute('aria-disabled') === 'true') return; frame.setToggles({ [t.key]: !frame.toggles[t.key] }); });
    toggleButtons.set(t.key, b);
    reasons.set(t.key, why);
    toggles.append(b, why);
  }
  root.append(modes, select, toggles);

  // the toggles can change from anywhere (the Look panel, a later job): every change of the frame's toggles brings the bar up to date
  const ownSetToggles = Object.prototype.hasOwnProperty.call(frame, 'setToggles');
  const plainSetToggles = frame.setToggles;
  if (!isBroken('modebar-toggles-stale')) { // planted break: a change made elsewhere leaves the buttons as they were
    frame.setToggles = function setToggles(...args) {
      const result = plainSetToggles.apply(frame, args);
      sync();
      return result;
    };
  }

  /** The mode asked for last: the one shown, or the one being prepared. */
  const asked = () => frame.preparing || frame.viewMode;

  /** The modes Z and Shift+Z step over: the registered ones that could be made (a failed mode is never chosen again). */
  const usable = () => frame.viewModes().filter((m) => isBroken('z-stuck-on-failed') || m.state !== 'failed').map((m) => m.name); // planted break: Z asks for a failed mode too

  function choose(name) {
    const now = asked();
    if (name === 'wire' && now !== 'wire') before = now; // what Shift+Z comes back to
    const done = frame.setViewMode(name);
    // kept once the mode has drawn: one that could not be made is never kept, so the next page does not ask for it again
    const keep = () => { if (!isBroken('modebar-forgets-choice')) write(storage, VIEW_MODE_KEY, name); }; // planted break: the choice is not kept
    if (isBroken('z-stuck-on-failed')) keep();
    else done.then((ok) => { if (ok) keep(); });
    sync();
    return done;
  }

  function makeButtons(names) {
    modes.textContent = '';
    buttons.clear();
    for (const name of names) {
      const b = el('button', 'btn', labelOf(name));
      b.type = 'button';
      b.dataset.view = name;
      b.addEventListener('click', () => { if (b.getAttribute('aria-disabled') !== 'true') choose(name); });
      buttons.set(name, b);
      modes.append(b);
    }
    // the Debug list sits right after its button
    if (buttons.has('debug') && debugViews.length) buttons.get('debug').after(select); else root.insertBefore(select, toggles);
    select.hidden = !(buttons.has('debug') && debugViews.length);
  }

  function sync() {
    const states = frame.viewModes();
    const names = orderedModes(states.map((m) => m.name));
    const key = names.join(',');
    if (key !== shownNames) { makeButtons(names); shownNames = key; }
    const shown = frame.viewMode;
    const preparing = isBroken('modebar-ignores-preparing') ? null : frame.preparing; // planted break: the bar says nothing while a mode is being prepared
    for (const m of states) {
      const b = buttons.get(m.name);
      const isShown = m.name === shown;
      const isPreparing = preparing === m.name;
      const failed = m.state === 'failed';
      b.setAttribute('aria-pressed', String(isShown));
      b.dataset.state = failed ? 'failed' : isPreparing ? 'preparing' : isShown ? 'shown' : 'idle';
      if (failed) b.setAttribute('aria-disabled', 'true'); else b.removeAttribute('aria-disabled');
      b.title = failed ? `The ${labelOf(m.name)} view could not be made` : '';
      b.setAttribute('aria-busy', String(isPreparing));
      b.textContent = isPreparing ? `${labelOf(m.name)} preparing…` : labelOf(m.name);
    }
    for (const t of TOGGLES) {
      const b = toggleButtons.get(t.key);
      const used = t.modes.includes(shown);
      const why = reasons.get(t.key);
      b.setAttribute('aria-pressed', String(Boolean(frame.toggles[t.key])));
      if (used) { b.removeAttribute('aria-disabled'); b.removeAttribute('aria-describedby'); why.textContent = ''; } else {
        b.setAttribute('aria-disabled', 'true');
        b.setAttribute('aria-describedby', why.id);
        why.textContent = `${labelOf(shown)} does not use this`;
      }
      b.disabled = !used && isBroken('toggle-hard-disabled'); // planted break: a greyed toggle is `disabled`, so the keyboard cannot reach it and its reason is never read
      b.title = used ? '' : why.textContent;
    }
  }

  select.addEventListener('change', () => {
    debugName = select.value;
    write(storage, DEBUG_VIEW_KEY, debugName);
    if (frame.viewMode !== 'debug') choose('debug'); else frame.invalidate();
    if (!isBroken('debugview-keeps-focus')) select.blur(); // planted break: focus stays in the list, and W A S D are typing until the view is clicked
  });

  const offs = [frame.on('mode', sync), frame.on('preparing', sync)];
  if (keys) {
    offs.push(keys.on('mode.next', () => { choose(nextMode(usable(), asked())); }));
    offs.push(keys.on('mode.wire', () => {
      const names = usable();
      const target = wireTarget(names, asked(), before);
      if (target) choose(target);
    }));
  }
  sync();

  return {
    choose,
    /** Ask for the mode kept from last time, when it is registered and not the one shown. */
    restore() {
      const name = read(storage, VIEW_MODE_KEY);
      if (name && name !== frame.viewMode && frame.viewModes().some((m) => m.name === name)) { frame.setViewMode(name); sync(); }
    },
    debugView: () => debugName,
    update: sync,
    dispose() {
      for (const off of offs) off();
      if (!isBroken('modebar-toggles-stale')) { if (ownSetToggles) frame.setToggles = plainSetToggles; else delete frame.setToggles; }
      root.textContent = '';
    },
  };
}

// ------------------------------------------------------------------------------------------------ load notes

/** The most rows the list of notes shows; the badge still counts them all. */
export const MAX_NOTE_ROWS = 200;

/** The reader's closing line when it kept only the first of many warnings: "... and 900 more warnings". */
const MORE_WARNINGS = /^\.\.\. and (\d+) more warnings?$/;

/**
 * The notes of a loaded file: what the reader warned about and the shapes the scene could not draw, each text once with how
 * many times it came. `total` counts every note, repeats included, and the ones the reader left out of its list (its closing
 * "... and N more warnings" line stands for N of them, it is not one more). `notes` has at most `maxRows` rows; `unlisted` is how many
 * different notes did not fit.
 * @param {{ warnings?: string[], skipped?: string[] }} [o]
 * @param {number} [maxRows]
 * @returns {{ total: number, notes: { text: string, kind: 'file' | 'not drawn', count: number }[], unlisted: number }}
 */
export function collectNotes({ warnings = [], skipped = [] } = {}, maxRows = MAX_NOTE_ROWS) {
  const seen = new Map();
  let total = 0;
  const add = (kind, list) => {
    for (const text of list) {
      const more = kind === 'file' && !isBroken('notes-list-uncapped') ? MORE_WARNINGS.exec(text) : null; // planted break: that line counts as one note
      total += more ? Number(more[1]) : 1;
      const key = `${kind}
${text}`;
      const have = seen.get(key);
      if (have) have.count++; else seen.set(key, { text, kind, count: 1 });
    }
  };
  add('file', warnings);
  add('not drawn', skipped);
  const all = [...seen.values()];
  const cap = isBroken('notes-list-uncapped') ? Infinity : maxRows; // planted break: every row is made, thousands for a file of line primitives
  return { total, notes: all.slice(0, cap), unlisted: Math.max(0, all.length - cap) };
}

/**
 * The "N notes" badge and its list. `button` is hidden when the file has no notes; pressing it opens `panel` (and again closes it).
 * @param {{ button: HTMLElement, panel: HTMLElement }} o
 * @returns {{ set(o: { warnings?: string[], skipped?: string[] }): void, clear(): void }}
 */
export function createNotesBadge({ button, panel }) {
  const show = (on) => { panel.style.display = on ? 'block' : 'none'; button.setAttribute('aria-pressed', String(on)); };
  button.addEventListener('click', () => show(panel.style.display !== 'block'));
  function set(lists) {
    const { total, notes, unlisted } = collectNotes(lists);
    button.hidden = total === 0 || isBroken('load-notes-hidden'); // planted break: the badge stays hidden
    button.textContent = `${total.toLocaleString('en-US')} ${total === 1 ? 'note' : 'notes'}`;
    panel.textContent = '';
    panel.append(el('h3', '', 'Notes from loading the file'));
    const list = el('ul');
    for (const n of notes) {
      const li = el('li');
      li.dataset.kind = n.kind;
      li.append(el('span', 'kind', n.kind === 'file' ? 'File' : 'Not drawn'), ` ${n.text}`);
      if (n.count > 1) li.append(el('span', 'count', ` ×${n.count}`));
      list.append(li);
    }
    if (unlisted > 0) {
      const li = el('li', 'more', `… and ${unlisted.toLocaleString('en-US')} more kinds of note are not listed`);
      li.dataset.kind = 'more';
      list.append(li);
    }
    panel.append(list);
    if (total === 0) show(false);
  }
  return { set, clear: () => set({}) };
}

/**
 * Keep the badge up to date: the notes of a scene are shown when it becomes the one shown (a file opened, or a new version of it),
 * dropped when a scene that was built is not used, and cleared when the scene is emptied.
 * @param {object} frame
 * @param {{ set(o: object): void, clear(): void }} badge
 * @returns {() => void} stops listening
 */
export function wireLoadNotes(frame, badge) {
  const built = new Map(); // scene -> its notes
  const offs = [
    frame.on('load', ({ scene, info, model }) => { built.set(scene, { warnings: (model && model.warnings) || [], skipped: (info && info.skipped) || [] }); }),
    frame.on('swap', ({ scene }) => { badge.set(built.get(scene) || {}); built.delete(scene); }),
    frame.on('discard', ({ scene }) => { built.delete(scene); }),
    frame.on('reset', () => { built.clear(); badge.clear(); }),
  ];
  return () => { for (const off of offs) off(); };
}
