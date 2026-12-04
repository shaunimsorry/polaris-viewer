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

// Keyboard and mouse input (src/platform/input.js): synthetic events become intents, clicks and drags, and nothing
// stays held when the window loses focus. The events go to stand-in elements, not to the page. What a key or a button
// means is the table of src/ui/keys.js: the rig wires the input to the real registry as the page does.

import { wireInput } from '../src/platform/input.js';
import { createKeys, wireCameraKeys } from '../src/ui/keys.js';

/** Stand-ins for the canvas, the window and the document, and a record of what the input called. */
function rig(mode = 'walk') {
  const root = document.createElement('div'); // key events bubble to it: it is the window
  const select = document.createElement('select'); // the camera list
  root.append(select);
  const el = document.createElement('div'); // the canvas
  const doc = new EventTarget();
  doc.pointerLockElement = null;
  doc.visibilityState = 'visible';
  const calls = { modes: [], homes: 0, changes: 0, wheel: [], exits: 0, gestures: [] };
  doc.exitPointerLock = () => { calls.exits++; doc.pointerLockElement = null; doc.dispatchEvent(new Event('pointerlockchange')); }; // the browser gives the capture back
  const flycam = { wheel: (d) => calls.wheel.push(d) };
  const registry = createKeys();
  // the registry as the page uses it, with a note of every click and drag the input reports (the table maps only some of them to an action)
  const keys = { held: (ev) => registry.held(ev), key: (ev) => registry.key(ev), pointer: (g) => { calls.gestures.push(g); return registry.pointer(g); } };
  const input = wireInput(el, {
    mode: () => mode, flycam, keys, keyTarget: root, doc,
    onMode: (m) => calls.modes.push(m), onHome: () => { calls.homes++; }, onChange: () => { calls.changes++; },
  });
  wireCameraKeys(registry, input);
  const key = (type, code, init = {}, target = root) => target.dispatchEvent(new KeyboardEvent(type, { code, bubbles: true, cancelable: true, ...init }));
  /** One pointer event on the canvas, as the browser sends it for a mouse. */
  const pointer = (type, init = {}) => el.dispatchEvent(new PointerEvent(type, { pointerId: 1, bubbles: true, cancelable: true, ...init }));
  return { root, select, el, doc, calls, input, key, pointer, registry, done: () => input.dispose() };
}

/** The bit of each button (left, middle, right) in `PointerEvent.buttons`: the middle button is 4 and the right one 2. */
const BIT = [1, 4, 2];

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
        ctx.eq(r.calls.homes, 1, 'Home goes to the start view');
        r.key('keydown', 'KeyH');
        ctx.eq(r.calls.homes, 1, 'H is Hide now: it does not');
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
    name: 'input: every way to the orbit mode (the key 1, Home, the mode button and the Home button) gives the mouse capture back, and the other modes keep it',
    break: 'input-lock-kept-in-orbit',
    rule: async (ctx) => {
      const ways = [
        ['the key 1', (r) => r.key('keydown', 'Digit1')],
        ['the numpad 1', (r) => r.key('keydown', 'Numpad1')],
        ['Home', (r) => r.key('keydown', 'Home')],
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
  {
    name: 'input: for each mouse button a press that moves less than 4 px is a click and one that moves 4 px or more is a drag, and two buttons are told apart',
    break: 'click-drag-threshold',
    rule: async (ctx) => {
      const r = rig('orbit');
      try {
        const x0 = 100;
        const y0 = 200;
        /** Press `button` at (x0, y0), move through `path` (offsets), release at the last point: the gestures it made. */
        const press = (button, path, init = {}) => {
          r.calls.gestures.length = 0;
          r.pointer('pointerdown', { button, clientX: x0, clientY: y0, ...init });
          for (const [dx, dy] of path) r.pointer('pointermove', { clientX: x0 + dx, clientY: y0 + dy, buttons: BIT[button] });
          const [lx, ly] = path.length ? path[path.length - 1] : [0, 0];
          r.pointer('pointerup', { button, clientX: x0 + lx, clientY: y0 + ly });
          return r.calls.gestures.map((g) => `${g.type}${g.phase ? ':' + g.phase : ''}`);
        };
        for (const button of [0, 1, 2]) {
          const name = ['left', 'middle', 'right'][button];
          ctx.eq(press(button, []).join(), 'click', `${name}: a press and release in place is a click`);
          ctx.eq(press(button, [[3.9, 0]]).join(), 'click', `${name}: 3.9 px is still a click`);
          ctx.eq(press(button, [[2, 2]]).join(), 'click', `${name}: a slanted 2.8 px is a click`);
          ctx.eq(press(button, [[4, 0]]).join(), 'drag:start,drag:end', `${name}: 4 px is a drag`);
          ctx.eq(press(button, [[0, -5]]).join(), 'drag:start,drag:end', `${name}: 5 px up is a drag`);
          ctx.eq(press(button, [[3, 3]]).join(), 'drag:start,drag:end', `${name}: a slanted 4.2 px is a drag`);
          // a press that wandered off and came back to its start is still a drag: it began one
          ctx.eq(press(button, [[10, 0], [0, 0]]).join(), 'drag:start,drag:move,drag:end', `${name}: back where it started, still a drag`);
          // wobbling inside the limit and releasing is a click, reported where it was released
          press(button, [[1, 1], [-2, 1], [2, -2]]);
          const click = r.calls.gestures[0];
          ctx.eq(`${click.type} ${click.button} ${click.x} ${click.y}`, `click ${button} ${x0 + 2} ${y0 - 2}`, `${name}: the click is where the button went up`);
        }
        // the first drag event carries the distance from the press (nothing is lost), the later ones the movement since the last
        press(0, [[5, 0], [8, 2], [8, 2]]);
        const moves = r.calls.gestures.filter((g) => g.type === 'drag').map((g) => `${g.phase} ${g.dx},${g.dy}`);
        ctx.eq(moves.join(' | '), 'start 5,0 | move 3,2 | move 0,0 | end 0,0', 'the drag events: the whole distance first, then the steps');
        // modifiers are those of the press
        press(1, [[9, 0]], { shiftKey: true });
        ctx.eq(r.calls.gestures.map((g) => `${g.shift}`).join(), 'true,true', 'Shift held at the press goes with every event of the drag');
        // two buttons together, as a mouse sends them: pointerdown for the first button only, the second arrives as a pointermove carrying
        // `buttons`, and pointerup comes for the last one. Left is pressed and released in place while middle is held and dragged.
        r.calls.gestures.length = 0;
        r.pointer('pointerdown', { button: 0, buttons: 1, clientX: x0, clientY: y0 });
        r.pointer('pointermove', { button: 1, buttons: 1 | 4, clientX: x0, clientY: y0 }); // the middle button goes down: no pointerdown for it
        r.pointer('pointermove', { button: 0, buttons: 4, clientX: x0, clientY: y0 }); // the left one goes up in place: a click
        ctx.eq(r.calls.gestures.map((g) => `${g.button}${g.type[0]}`).join(), '0c', 'the left button let go in a pointermove: a click');
        r.pointer('pointerup', { button: 1, buttons: 0, clientX: x0, clientY: y0 });
        ctx.eq(r.calls.gestures.length, 1, 'the middle button was never pressed as far as the input knows: nothing more');
        // the table maps the gestures: the left click selects, the left and the middle drag orbit
        const seen = [];
        r.registry.on('select', () => seen.push('select'));
        r.registry.on('view.orbit', (g) => seen.push(`orbit ${g.phase}`));
        press(0, []);
        press(0, [[6, 0]]);
        press(1, [[0, 7]]);
        ctx.eq(seen.join(), 'select,orbit start,orbit end,orbit start,orbit end', 'what the table makes of them');
      } finally { r.done(); }
    },
  },
  {
    name: 'input: in Walk a left click captures the mouse and is no click, the other buttons still click, and under the capture nothing clicks or drags',
    break: 'input-click-under-lock',
    rule: async (ctx) => {
      const r = rig('walk');
      let asked = 0;
      r.el.requestPointerLock = () => { asked++; };
      try {
        r.pointer('pointerdown', { button: 0, clientX: 5, clientY: 5 });
        r.pointer('pointerup', { button: 0, clientX: 5, clientY: 5 });
        ctx.eq(asked, 1, 'the left click asked the browser for the capture');
        ctx.eq(r.calls.gestures.length, 0, 'and was not a click');
        r.pointer('pointerdown', { button: 2, clientX: 5, clientY: 5 });
        r.pointer('pointerup', { button: 2, clientX: 5, clientY: 5 });
        ctx.eq(r.calls.gestures.map((g) => `${g.type} ${g.button} ${g.mode}`).join(), 'click 2 walk', 'a right click is one, and says the mode');
        r.calls.gestures.length = 0;
        r.doc.pointerLockElement = r.el; // captured
        for (const button of [0, 1, 2]) {
          r.pointer('pointerdown', { button, clientX: 5, clientY: 5 });
          r.pointer('pointerup', { button, clientX: 5, clientY: 5 });
        }
        ctx.eq(r.calls.gestures.length, 0, 'under the capture no button clicks');
        ctx.eq(asked, 1, 'and the capture is not asked for again');
      } finally { r.done(); }
    },
  },
  {
    name: 'input: a drag ends when its button is let go even when the release arrives as a pointermove (two buttons held together), and the mouse then moves nothing',
    break: 'release-keyed-by-button',
    rule: async (ctx) => {
      const r = rig('orbit');
      try {
        const x0 = 100;
        const y0 = 200;
        const turns = () => r.calls.gestures.filter((g) => g.type === 'drag').map((g) => `${g.button}:${g.phase}`).join(' ');
        // the real sequence of a chord: left down, drag, right pressed (a pointermove), left released (a pointermove), right released (pointerup)
        r.pointer('pointerdown', { button: 0, buttons: 1, clientX: x0, clientY: y0 });
        r.pointer('pointermove', { button: -1, buttons: 1, clientX: x0 + 10, clientY: y0 });
        ctx.eq(turns(), '0:start', 'the left drag started');
        r.pointer('pointermove', { button: 2, buttons: 1 | 2, clientX: x0 + 12, clientY: y0 }); // right goes down
        ctx.eq(turns(), '0:start 0:move', 'it goes on while the right button goes down');
        r.pointer('pointermove', { button: 0, buttons: 2, clientX: x0 + 14, clientY: y0 }); // left goes up, right is still down
        ctx.eq(turns(), '0:start 0:move 0:end', 'the left drag ended when the left button went up, though no pointerup came');
        r.pointer('pointerup', { button: 2, buttons: 0, clientX: x0 + 14, clientY: y0 });
        const after = r.calls.gestures.length;
        // moving with no button down turns nothing
        for (let i = 1; i <= 3; i++) r.pointer('pointermove', { button: -1, buttons: 0, clientX: x0 + 14 + 20 * i, clientY: y0 + 20 * i });
        ctx.eq(r.calls.gestures.length, after, 'no drag goes on after every button is up');
        // the other order: right is pressed first and released first, left is the last one up (pointerup says left)
        r.calls.gestures.length = 0;
        r.pointer('pointerdown', { button: 2, buttons: 2, clientX: x0, clientY: y0 });
        r.pointer('pointermove', { button: 0, buttons: 2 | 1, clientX: x0 + 9, clientY: y0 });
        r.pointer('pointermove', { button: 2, buttons: 1, clientX: x0 + 11, clientY: y0 }); // the right one goes up
        ctx.eq(turns(), '2:start 2:end', 'the first button, let go first, ended its drag');
        r.pointer('pointerup', { button: 0, buttons: 0, clientX: x0 + 11, clientY: y0 });
        ctx.eq(turns(), '2:start 2:end', 'and the last pointerup adds nothing');
        // a pointerup that names one button while another is still down ends only the named one
        r.calls.gestures.length = 0;
        r.pointer('pointerdown', { button: 0, buttons: 1, clientX: x0, clientY: y0 });
        r.pointer('pointermove', { button: 1, buttons: 1 | 4, clientX: x0, clientY: y0 });
        r.pointer('pointerup', { button: 0, buttons: 4, clientX: x0, clientY: y0 });
        ctx.eq(r.calls.gestures.map((g) => g.type).join(), 'click', 'one release, one gesture');
        // another pointer (a second finger) is not touched by this one's release
        r.pointer('pointerup', { button: 1, buttons: 0, clientX: x0, clientY: y0, pointerId: 2 });
        ctx.eq(r.calls.gestures.length, 1, 'and a pointer with no press does nothing');
      } finally { r.done(); }
    },
  },
];
