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

// The registry of keys and mouse routes (src/ui/keys.js): every row of the table reaches its handler and is on the
// Help panel, H hides the selection (Alt+H shows all, Shift+H isolates) while Home goes to the start view, the rows that are still to be decided keep
// their old meaning, and Z and Shift+Z step through the view modes.

import { wireInput } from '../src/platform/input.js';
import { BINDINGS, createKeys, findConflicts, rowLabel, wireCameraKeys } from '../src/ui/keys.js';
import { createModeBar } from '../src/ui/viewmodes.js';
import { createHooks } from '../src/ui/panelcontext.js';

/** The input wired to the registry, as the page wires it, on stand-ins for the window, the canvas and the document. */
function rig(table) {
  const root = document.createElement('div'); // key events bubble to it: it is the window
  const el = document.createElement('div');
  const doc = new EventTarget();
  doc.pointerLockElement = null;
  doc.visibilityState = 'visible';
  const calls = { modes: [], homes: 0 };
  const keys = table ? createKeys({ bindings: table }) : createKeys();
  const input = wireInput(el, {
    mode: () => 'orbit', flycam: { wheel() {} }, keys, keyTarget: root, doc,
    onMode: (m) => calls.modes.push(m), onHome: () => { calls.homes++; }, onChange() {},
  });
  wireCameraKeys(keys, input);
  const press = (code, init = {}) => root.dispatchEvent(new KeyboardEvent('keydown', { code, bubbles: true, cancelable: true, ...init }));
  const release = (code, init = {}) => root.dispatchEvent(new KeyboardEvent('keyup', { code, bubbles: true, cancelable: true, ...init }));
  return { keys, input, calls, press, release, done: () => input.dispose() };
}

/** A frame that has modes and takes a request for one: enough for the mode bar and the keys that drive it. */
function fakeFrame(names, shown = 'flat', failed = []) {
  const f = {
    viewMode: shown, preparing: null, asked: [], toggles: { shadows: true, ao: true, sky: true, wire: false },
    viewModes: () => names.map((name) => ({ name, state: name === f.viewMode ? 'shown' : failed.includes(name) ? 'failed' : 'ready' })),
    // a mode that could not be made is not switched to, as the real frame does
    setViewMode(name) { f.asked.push(name); if (failed.includes(name)) return Promise.resolve(false); f.viewMode = name; return Promise.resolve(true); },
    setToggles() {}, invalidate() {}, on: () => () => {},
  };
  return f;
}

const memoryStorage = () => { const m = new Map(); return { getItem: (k) => (m.has(k) ? m.get(k) : null), setItem: (k, v) => m.set(k, String(v)) }; };

const keyEvent = (r) => ({ code: r.code, shiftKey: !!r.shift, ctrlKey: !!r.ctrl, altKey: !!r.alt, metaKey: false, repeat: false });
const gesture = (r) => ({ type: r.gesture, button: r.button, shift: !!r.shift, ctrl: !!r.ctrl, alt: !!r.alt });

export const tests = [
  {
    name: 'keys: Z steps through Flat, Solid, Lit, Material (the registered ones, in that order), Shift+Z goes to Wire and back',
    break: 'keys-mode-order',
    rule: async (ctx) => {
      const run = async (registered, presses, shown = 'flat') => {
        const frame = fakeFrame(registered, shown);
        const root = document.createElement('span');
        const keys = createKeys();
        const bar = createModeBar({ root, frame, keys, storage: memoryStorage() });
        try {
          for (const [code, shift] of presses) keys.key({ code, shiftKey: shift, ctrlKey: false, altKey: false, metaKey: false, repeat: false });
          return frame.asked.join(' ');
        } finally { bar.dispose(); }
      };
      // registered in the order of a page that adds its renderers one line at a time: not the order of the cycle
      const all = ['flat', 'wire', 'debug', 'lit', 'solid', 'material'];
      ctx.eq(await run(all, Array(5).fill(['KeyZ', false])), 'solid lit material flat solid', 'Z, five times, with every mode registered');
      ctx.eq(await run(['flat', 'debug', 'material', 'lit'], Array(3).fill(['KeyZ', false])), 'lit material flat', 'a mode that is not registered is skipped (Solid)');
      ctx.eq(await run(['flat', 'wire', 'debug'], [['KeyZ', false]]), 'flat', 'with only Flat in the cycle Z stays on Flat');
      ctx.eq(await run(all, [['KeyZ', false]], 'debug'), 'flat', 'from Debug (not in the cycle) Z goes to Flat');
      ctx.eq(await run(all, [['KeyZ', false]], 'wire'), 'flat', 'from Wire Z goes to Flat');
      // Shift+Z: Wire on, then back to the mode it came from
      ctx.eq(await run(all, [['KeyZ', true], ['KeyZ', true]]), 'wire flat', 'Shift+Z from Flat and again');
      ctx.eq(await run(all, [['KeyZ', true], ['KeyZ', true]], 'lit'), 'wire lit', 'Shift+Z from Lit goes back to Lit');
      ctx.eq(await run(['flat', 'debug'], [['KeyZ', true]]), '', 'with no Wire registered Shift+Z does nothing');
    },
  },
  {
    name: 'keys: every row of the table reaches its handler, and the Help lists every row of the table, made again each time it is opened',
    break: 'keys-help-stale',
    rule: async (ctx) => {
      // the real table and two rows more, as a later job's owner answer would add them
      const table = [
        ...BINDINGS,
        { input: 'key', code: 'KeyJ', action: 'test.jump', group: 'Test', text: 'Jump somewhere' },
        { input: 'pointer', gesture: 'click', button: 2, action: 'test.menu', group: 'Test', text: 'Open a menu' },
      ];
      ctx.eq(findConflicts(table).length, 0, `no two rows of the table take the same input: ${findConflicts(table).map(([a, b]) => `${rowLabel(a)} / ${rowLabel(b)}`).join('; ')}`);
      const r = rig(table);
      try {
        // event rows: the key (or the click, or the drag) runs the handler of its action, and no other
        const hits = [];
        for (const action of new Set(table.filter((x) => !x.raw && !x.held).map((x) => x.action))) r.keys.on(action, () => hits.push(action));
        for (const row of table) {
          if (row.raw || row.held) continue;
          hits.length = 0;
          if (row.input === 'key') r.keys.key(keyEvent(row)); else r.keys.pointer(gesture(row));
          ctx.eq(hits.join(), row.action, `${rowLabel(row)} runs ${row.action} and nothing else`);
        }
        // held rows: the input holds the key down as the intent it stands for
        for (const row of table) {
          if (!row.held) continue;
          r.press(row.code);
          ctx.eq(r.input.read()[row.action.slice(5)], true, `${rowLabel(row)} is held as ${row.action}`);
          r.release(row.code);
          ctx.eq(r.input.read()[row.action.slice(5)], false, `${rowLabel(row)} lets go`);
        }
        // the Help: a line for every row, in the table's own words
        const el = document.createElement('div');
        r.keys.mountHelp(el).open();
        for (const row of table) {
          const line = el.querySelector(`tr[data-action="${row.action}"]`);
          ctx.assert(line !== null, `the Help has a line for ${row.action}`);
          ctx.assert(line.textContent.includes(rowLabel(row)), `the line of ${row.action} names ${rowLabel(row)}: "${line && line.textContent}"`);
          ctx.assert(line.textContent.includes(row.text), `the line of ${row.action} says "${row.text}"`);
        }
        // an action nothing handles is marked on the Help, and the mark goes when a handler is registered
        const jump = el.querySelector('tr[data-action="test.jump"]');
        ctx.assert(!/not yet/.test(jump.textContent), 'a handled action carries no "not yet"');
        // the page builds the Help when the panel is opened, so a handler registered after the page was built (a later panel's) is on it by then
        const lone = createKeys({ bindings: [{ input: 'key', code: 'KeyJ', action: 'test.lone', group: 'Test', text: 'Nothing yet' }] });
        const lonely = document.createElement('div');
        const help = lone.mountHelp(lonely);
        help.open();
        ctx.assert(/not yet/.test(lonely.textContent), 'an action with no handler says "not yet"');
        help.open();
        ctx.assert(/not yet/.test(lonely.textContent), 'still, when opened again with no handler');
        lone.on('test.lone', () => {});
        help.open();
        ctx.assert(!/not yet/.test(lonely.textContent), 'and no longer once it has one, the next time the Help is opened');
      } finally { r.done(); }
    },
  },
  {
    name: 'keys: H hides the selection, Alt+H shows all, Shift+H isolates it, and Home goes to the start view (H does not); the rows still to be decided keep what they did before the table: Numpad 1 to 4 choose the camera modes',
    break: 'pending-key-changed',
    rule: async (ctx) => {
      const pending = BINDINGS.filter((x) => x.pending).map((x) => x.code).sort();
      ctx.eq(pending.join(), 'Numpad1,Numpad2,Numpad3,Numpad4', 'the table marks exactly these rows as pending');
      const r = rig();
      try {
        const objects = [];
        for (const action of ['object.hide', 'object.showAll', 'object.isolate']) r.keys.on(action, () => objects.push(action));
        r.press('KeyH');
        r.press('KeyH', { altKey: true });
        r.press('KeyH', { shiftKey: true });
        ctx.eq(objects.join(), 'object.hide,object.showAll,object.isolate', 'H, Alt+H and Shift+H are Hide, Show all and Isolate');
        r.press('KeyH', { ctrlKey: true });
        ctx.eq(objects.length, 3, 'Ctrl+H is none of them');
        ctx.eq(r.calls.homes, 0, 'and none of them goes to the start view');
        r.press('Home');
        ctx.eq(r.calls.homes, 1, 'Home goes to the start view');
        for (const [code, mode] of [['Numpad1', 'orbit'], ['Numpad2', 'walk'], ['Numpad3', 'drive'], ['Numpad4', 'free']]) {
          r.press(code);
          ctx.eq(r.calls.modes[r.calls.modes.length - 1], mode, `${code} chooses ${mode}`);
        }
        ctx.eq(r.calls.modes.length, 4, 'and nothing else chose a mode');
        for (const [code, mode] of [['Digit1', 'orbit'], ['Digit2', 'walk'], ['Digit3', 'drive'], ['Digit4', 'free']]) {
          r.press(code);
          ctx.eq(r.calls.modes[r.calls.modes.length - 1], mode, `${code} chooses ${mode}`);
        }
        // a held key does not choose again
        r.press('Digit2', { repeat: true });
        ctx.eq(r.calls.modes.length, 8, 'a key held down chooses once');
      } finally { r.done(); }
    },
  },
  {
    name: 'keys: the newest handler of an action runs first, and one that returns true takes the event from the older ones',
    break: 'dispatch-cannot-take',
    rule: async (ctx) => {
      const keys = createKeys({ bindings: [
        { input: 'pointer', gesture: 'click', button: 0, action: 'test.click', group: 'Test', text: 'Click' },
        { input: 'key', code: 'KeyJ', action: 'test.key', group: 'Test', text: 'Key' },
      ] });
      const heard = [];
      let measuring = false;
      keys.on('test.click', () => { heard.push('select'); }); // the older: selecting
      keys.on('test.click', () => { if (!measuring) return false; heard.push('measure'); return true; }); // the newer: measuring takes the click while it is on
      const click = () => keys.pointer({ type: 'click', button: 0 });
      measuring = true;
      ctx.eq(click(), true, 'a click with a handler is handled');
      ctx.eq(heard.join(), 'measure', 'measuring took the click: selecting did not hear it');
      measuring = false;
      heard.length = 0;
      click();
      ctx.eq(heard.join(), 'select', 'a newer handler that passes lets the older one have it');
      // returning anything but true passes: the ones before it still run
      const order = [];
      keys.on('test.key', () => { order.push('first'); });
      keys.on('test.key', () => { order.push('second'); return 1; });
      keys.on('test.key', () => { order.push('third'); return undefined; });
      keys.key({ code: 'KeyJ', shiftKey: false, ctrlKey: false, altKey: false, metaKey: false, repeat: false });
      ctx.eq(order.join(), 'third,second,first', 'newest first, and none of these took it');
      const off = keys.on('test.key', () => { order.push('taker'); return true; });
      order.length = 0;
      keys.key({ code: 'KeyJ', shiftKey: false, ctrlKey: false, altKey: false, metaKey: false, repeat: false });
      ctx.eq(order.join(), 'taker', 'one that takes it is the only one to hear it');
      off();
      order.length = 0;
      keys.dispatch('test.key');
      ctx.eq(order.join(), 'third,second,first', 'after it is removed the others hear it again');
      ctx.eq(keys.dispatch('test.nothing'), false, 'an action with no handler is not handled');
    },
  },
  {
    name: 'keys: the mode buttons go through the registry like the keys, so a key and a button reach the same handlers',
    break: 'mode-button-bypasses-keys',
    rule: async (ctx) => {
      // the page's wiring: the buttons call keys.dispatch('camera.<mode>'), the handler asks the input, the input asks the hooks, which run what was
      // hooked before the frame changes the mode. A key and a button must meet the same hook.
      const frame = { flycam: { mode: 'orbit' }, onFrame: null, log: [], setMode(m) { this.log.push(`mode ${m}`); this.flycam.mode = m; } };
      const hooks = createHooks(frame);
      const root = document.createElement('div');
      const el = document.createElement('div');
      const doc = new EventTarget();
      doc.pointerLockElement = null;
      doc.visibilityState = 'visible';
      const keys = createKeys();
      const input = wireInput(el, { mode: () => frame.flycam.mode, flycam: { wheel() {} }, keys, keyTarget: root, doc, onMode: (m) => hooks.setMode(m), onHome() {}, onChange() {} });
      const buttons = ['orbit', 'walk', 'drive', 'free'].map((m) => { const b = document.createElement('button'); b.dataset.mode = m; return b; });
      const off = wireCameraKeys(keys, input, buttons);
      hooks.beforeMode(async ({ from, to }) => { frame.log.push(`before ${from}>${to}`); await new Promise((r) => setTimeout(r, 0)); frame.log.push(`eye moved for ${to}`); });
      const heard = [];
      keys.on('camera.walk', () => { heard.push('walk'); return false; }); // another module's handler of the action, newer than the page's own
      try {
        buttons[1].click(); // the Walk button
        ctx.eq(heard.join(), 'walk', 'the button is the action camera.walk: a handler registered for it hears the button');
        await new Promise((r) => setTimeout(r, 20));
        ctx.eq(frame.log.join(' | '), 'before orbit>walk | eye moved for walk | mode walk', 'the button: the hook ran, finished, and only then the mode changed');
        frame.log.length = 0;
        root.dispatchEvent(new KeyboardEvent('keydown', { code: 'Digit3', bubbles: true, cancelable: true })); // the key 3: Drive
        await new Promise((r) => setTimeout(r, 20));
        ctx.eq(frame.log.join(' | '), 'before walk>drive | eye moved for drive | mode drive', 'the key goes the same way');
        frame.log.length = 0;
        keys.dispatch('camera.free');
        await new Promise((r) => setTimeout(r, 20));
        ctx.eq(frame.log.join(' | '), 'before drive>free | eye moved for free | mode free', 'and so does the action itself');
        buttons[3].click(); // Free again: no change, nothing hooked
        ctx.eq(frame.log.filter((l) => l.startsWith('before')).length, 1, 'choosing the mode that is shown runs no hook');
        ctx.eq(frame.flycam.mode, 'free', 'and the mode is still Free');
      } finally { off(); input.dispose(); hooks.dispose(); }
    },
  },
  {
    name: 'keys: Z steps over a mode that could not be made, and a mode that could not be made is never kept for the next page',
    break: 'z-stuck-on-failed',
    rule: async (ctx) => {
      const all = ['flat', 'solid', 'lit', 'material', 'wire', 'debug'];
      const press = (keys, shift = false) => keys.key({ code: 'KeyZ', shiftKey: shift, ctrlKey: false, altKey: false, metaKey: false, repeat: false });
      // Z from Solid with Lit failed goes to Material, and on to Flat: it is not stuck on Solid
      {
        const frame = fakeFrame(all, 'solid', ['lit']);
        const storage = memoryStorage();
        const keys = createKeys();
        const bar = createModeBar({ root: document.createElement('span'), frame, keys, storage });
        try {
          press(keys);
          await Promise.resolve();
          press(keys);
          await Promise.resolve();
          press(keys);
          await Promise.resolve();
          ctx.eq(frame.asked.join(), 'material,flat,solid', 'Z, three times, from Solid with Lit failed: Lit is never asked for');
          ctx.eq(storage.getItem('polaris.viewMode'), 'solid', 'the last mode kept is the last one shown');
        } finally { bar.dispose(); }
      }
      // from Flat, with Solid and Lit failed, Z goes straight to Material
      {
        const frame = fakeFrame(all, 'flat', ['solid', 'lit']);
        const keys = createKeys();
        const bar = createModeBar({ root: document.createElement('span'), frame, keys, storage: memoryStorage() });
        try {
          press(keys);
          ctx.eq(frame.asked.join(), 'material', 'two failed modes in a row are both stepped over');
        } finally { bar.dispose(); }
      }
      // Shift+Z does not go to a Wire that could not be made
      {
        const frame = fakeFrame(all, 'flat', ['wire']);
        const keys = createKeys();
        const bar = createModeBar({ root: document.createElement('span'), frame, keys, storage: memoryStorage() });
        try {
          press(keys, true);
          ctx.eq(frame.asked.length, 0, 'Shift+Z with Wire failed asks for nothing');
        } finally { bar.dispose(); }
      }
      // a choice that fails (a click that was asked for before the mode failed) is not kept; one that works is
      {
        const frame = fakeFrame(all, 'flat', ['lit']);
        const storage = memoryStorage();
        const bar = createModeBar({ root: document.createElement('span'), frame, keys: createKeys(), storage });
        try {
          ctx.eq(await bar.choose('lit'), false, 'the frame could not switch to Lit');
          ctx.eq(storage.getItem('polaris.viewMode'), null, 'Lit is not kept');
          ctx.eq(await bar.choose('solid'), true, 'Solid works');
          ctx.eq(storage.getItem('polaris.viewMode'), 'solid', 'and is kept');
          await bar.choose('lit');
          ctx.eq(storage.getItem('polaris.viewMode'), 'solid', 'a failed Lit after it leaves Solid kept');
        } finally { bar.dispose(); }
      }
    },
  },
];
