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

// Keyboard and mouse input (src/platform/input.js): synthetic events become intents, and nothing
// stays held when the window loses focus. The events go to stand-in elements, not to the page.

import { wireInput } from '../src/platform/input.js';

/** Stand-ins for the canvas, the window and the document, and a record of what the input called. */
function rig(mode = 'walk') {
  const root = document.createElement('div'); // key events bubble to it: it is the window
  const select = document.createElement('select'); // the camera list
  root.append(select);
  const el = document.createElement('div'); // the canvas
  const doc = new EventTarget();
  doc.pointerLockElement = null;
  doc.visibilityState = 'visible';
  const calls = { modes: [], homes: 0, changes: 0, orbit: [], wheel: [], exits: 0 };
  doc.exitPointerLock = () => { calls.exits++; doc.pointerLockElement = null; doc.dispatchEvent(new Event('pointerlockchange')); }; // the browser gives the capture back
  const flycam = { orbit: (a, e) => calls.orbit.push([a, e]), wheel: (d) => calls.wheel.push(d) };
  const input = wireInput(el, {
    mode: () => mode, flycam, keyTarget: root, doc,
    onMode: (m) => calls.modes.push(m), onHome: () => { calls.homes++; }, onChange: () => { calls.changes++; },
  });
  const key = (type, code, init = {}, target = root) => target.dispatchEvent(new KeyboardEvent(type, { code, bubbles: true, cancelable: true, ...init }));
  return { root, select, el, doc, calls, input, key, done: () => input.dispose() };
}

export const tests = [
  {
    name: 'input: W A S D and the arrows are forward, left, back, right, E and Q up and down, Shift is the modifier, and released keys are released',
    break: 'input-modifier-ignored',
    rule: async (ctx) => {
      const r = rig();
      try {
        const none = r.input.read();
        for (const k of ['forward', 'back', 'left', 'right', 'up', 'down', 'fast']) ctx.eq(none[k], false, `nothing pressed: ${k}`);
        ctx.eq(r.input.active(), false, 'nothing held');
        const pairs = [['KeyW', 'forward'], ['ArrowUp', 'forward'], ['KeyS', 'back'], ['ArrowDown', 'back'], ['KeyA', 'left'], ['ArrowLeft', 'left'], ['KeyD', 'right'], ['ArrowRight', 'right'], ['KeyE', 'up'], ['KeyQ', 'down']];
        for (const [code, intent] of pairs) {
          r.key('keydown', code);
          ctx.eq(r.input.read()[intent], true, `${code} down: ${intent}`);
          ctx.eq(r.input.active(), true, `${code} down: the frame loop must keep running`);
          r.key('keyup', code);
          ctx.eq(r.input.read()[intent], false, `${code} up: ${intent} released`);
        }
        // two keys for one intent: it stays until both are up
        r.key('keydown', 'KeyW');
        r.key('keydown', 'ArrowUp');
        r.key('keyup', 'KeyW');
        ctx.eq(r.input.read().forward, true, 'the arrow still holds forward');
        r.key('keyup', 'ArrowUp');
        ctx.eq(r.input.read().forward, false, 'both up');
        // Shift
        r.key('keydown', 'ShiftLeft', { shiftKey: true });
        r.key('keydown', 'KeyW', { shiftKey: true });
        const fast = r.input.read();
        ctx.eq(fast.fast, true, 'Shift is the modifier');
        ctx.eq(fast.forward, true, 'W with Shift');
        r.key('keyup', 'ShiftLeft', { shiftKey: false });
        ctx.eq(r.input.read().fast, false, 'Shift released');
        r.key('keyup', 'KeyW');
        // modes and home
        for (const [code, mode] of [['Digit1', 'orbit'], ['Digit2', 'walk'], ['Digit3', 'drive'], ['Digit4', 'free']]) {
          r.key('keydown', code);
          ctx.eq(r.calls.modes[r.calls.modes.length - 1], mode, `${code} chooses ${mode}`);
        }
        r.key('keydown', 'Digit3', { repeat: true });
        ctx.eq(r.calls.modes.length, 4, 'a held key does not repeat the choice');
        r.key('keydown', 'Home');
        r.key('keydown', 'KeyH');
        ctx.eq(r.calls.homes, 2, 'Home and H go to the start view');
        // the mouse, captured: movement is handed over once
        r.doc.pointerLockElement = r.el;
        r.el.dispatchEvent(new PointerEvent('pointermove', { movementX: 7, movementY: -3, pointerId: 1 }));
        r.el.dispatchEvent(new PointerEvent('pointermove', { movementX: 2, movementY: 1, pointerId: 1 }));
        ctx.eq(r.input.active(), true, 'mouse movement is pending');
        const look = r.input.read();
        ctx.eq([look.lookDx, look.lookDy].join(), '9,-2', 'the movement of both events');
        const again = r.input.read();
        ctx.eq([again.lookDx, again.lookDy].join(), '0,0', 'handed over once');
        // the wheel goes to the camera
        r.el.dispatchEvent(new WheelEvent('wheel', { deltaY: 120, cancelable: true }));
        ctx.eq(r.calls.wheel.join(), '120', 'the wheel');
      } finally { r.done(); }
    },
  },
  {
    name: 'input: when the window loses focus, the page is hidden or the mouse capture ends, every held key and the modifier are released',
    break: 'input-keys-stick-on-blur',
    rule: async (ctx) => {
      const r = rig();
      try {
        const press = () => { r.key('keydown', 'KeyW'); r.key('keydown', 'KeyD'); r.key('keydown', 'ShiftLeft', { shiftKey: true }); };
        const held = () => { const i = r.input.read(); return `${i.forward} ${i.right} ${i.fast}`; };
        press();
        ctx.eq(held(), 'true true true', 'keys held before the blur');
        r.root.dispatchEvent(new Event('blur'));
        ctx.eq(held(), 'false false false', 'after blur nothing is held');
        ctx.eq(r.input.active(), false, 'and the loop need not run for them');
        press();
        r.doc.visibilityState = 'hidden';
        r.doc.dispatchEvent(new Event('visibilitychange'));
        ctx.eq(held(), 'false false false', 'after the page is hidden nothing is held');
        r.doc.visibilityState = 'visible';
        press();
        r.doc.pointerLockElement = r.el;
        r.doc.dispatchEvent(new Event('pointerlockchange'));
        ctx.eq(held(), 'true true true', 'a lock that is still on keeps the keys');
        r.doc.pointerLockElement = null;
        r.doc.dispatchEvent(new Event('pointerlockchange'));
        ctx.eq(held(), 'false false false', 'after the lock ends nothing is held');
        // a key released in another window never arrives: pressing again after the blur starts clean
        r.key('keydown', 'KeyA');
        r.root.dispatchEvent(new Event('blur'));
        r.key('keyup', 'KeyA');
        ctx.eq(r.input.read().left, false, 'the late release changes nothing');
      } finally { r.done(); }
    },
  },
  {
    name: 'input: keys typed in the camera list, or with Ctrl, Alt or Meta held, do not move the camera',
    break: 'input-typing-captured',
    rule: async (ctx) => {
      const r = rig();
      try {
        r.key('keydown', 'KeyW', {}, r.select);
        r.key('keydown', 'Digit2', {}, r.select);
        r.key('keydown', 'Home', {}, r.select);
        ctx.eq(r.input.read().forward, false, 'W in the camera list is not a move');
        ctx.eq(r.calls.modes.length, 0, 'a digit in the camera list is not a mode');
        ctx.eq(r.calls.homes, 0, 'Home in the camera list is not the start view');
        for (const mod of ['ctrlKey', 'altKey', 'metaKey']) {
          r.key('keydown', 'KeyW', { [mod]: true });
          r.key('keydown', 'Digit3', { [mod]: true });
        }
        ctx.eq(r.input.read().forward, false, 'W with a modifier key is not a move');
        ctx.eq(r.calls.modes.length, 0, 'a digit with a modifier key is not a mode');
        r.key('keydown', 'KeyW');
        ctx.eq(r.input.read().forward, true, 'and a plain W still is');
      } finally { r.done(); }
    },
  },
  {
    name: 'input: every way to the orbit mode (the key 1, Home, H, the mode button and the Home button) gives the mouse capture back, and the other modes keep it',
    break: 'input-lock-kept-in-orbit',
    rule: async (ctx) => {
      const ways = [
        ['the key 1', (r) => r.key('keydown', 'Digit1')],
        ['the numpad 1', (r) => r.key('keydown', 'Numpad1')],
        ['Home', (r) => r.key('keydown', 'Home')],
        ['H', (r) => r.key('keydown', 'KeyH')],
        ['the Orbit button', (r) => r.input.chooseMode('orbit')],
        ['the Home button', (r) => r.input.goHome()],
        ['opening a file', (r) => r.input.leaveLock()],
      ];
      for (const [name, act] of ways) {
        const r = rig('walk');
        try {
          r.doc.pointerLockElement = r.el;
          r.key('keydown', 'KeyW');
          act(r);
          ctx.eq(r.doc.pointerLockElement, null, `${name}: the capture is given back`);
          ctx.eq(r.calls.exits, 1, `${name}: the browser was asked once`);
          ctx.eq(r.input.read().forward, false, `${name}: and the keys held under the capture are forgotten`);
        } finally { r.done(); }
      }
      for (const [name, act, expectMode] of [
        ['the key 2', (r) => r.key('keydown', 'Digit2'), 'walk'],
        ['the key 3', (r) => r.key('keydown', 'Digit3'), 'drive'],
        ['the key 4', (r) => r.key('keydown', 'Digit4'), 'free'],
        ['the Free button', (r) => r.input.chooseMode('free'), 'free'],
      ]) {
        const r = rig('walk');
        try {
          r.doc.pointerLockElement = r.el;
          act(r);
          ctx.eq(r.doc.pointerLockElement, r.el, `${name}: the capture stays`);
          ctx.eq(r.calls.exits, 0, `${name}: the browser was not asked`);
          ctx.eq(r.calls.modes[r.calls.modes.length - 1], expectMode, `${name}: the mode was chosen`);
        } finally { r.done(); }
      }
      // the buttons still reach the page: the mode and Home calls go through
      const r = rig('walk');
      try {
        r.input.chooseMode('orbit');
        r.input.goHome();
        ctx.eq(r.calls.modes.join(), 'orbit', 'the Orbit button chose orbit');
        ctx.eq(r.calls.homes, 1, 'the Home button went home');
        r.doc.pointerLockElement = null; // nothing to give back: no call
        r.input.goHome();
        ctx.eq(r.calls.exits, 0, 'without a capture the browser is not asked');
      } finally { r.done(); }
    },
  },
];
