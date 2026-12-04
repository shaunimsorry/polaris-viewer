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

// The axis presets (src/core/axes.js) and the axis widget (src/ui/axis.js): what each preset calls the axes, that the Z-up, X-forward system is left-handed,
// that the setting is remembered, and that the widget draws the camera's own axes, named by the preset, with a click, a drag and the keyboard
// reaching what they should. The numbers in the expected values are worked out by hand from what each program says about its axes
// (Blender: Z up, an object's front faces -Y; Z-up X-forward: Z up, glTF's x, z, y as X, Y, Z; Maya and glTF: Y up, +Z toward the viewer), not read from the table.

import { makeFrame, openBytes } from './lib/engine.js';
import { GlbWriter } from './lib/glbwriter.js';
import { addMesh, boxData } from './lib/synth.js';
import { createSelection } from '../src/core/selection.js';
import { mountInfo } from '../src/ui/info.js';
import { Camera } from '../src/core/camera.js';
import { axisLabel, axisNames, createAxisSettings, isLeftHanded, PRESET_IDS, PRESET_STORAGE_KEY, sizeInPreset, toPreset, viewIdFor, viewName } from '../src/core/axes.js';
import { createKeys } from '../src/ui/keys.js';
import { AXIS_WIDGET, mountAxis } from '../src/ui/axis.js';

const memoryStorage = (initial = {}) => {
  const m = new Map(Object.entries(initial));
  return { getItem: (k) => (m.has(k) ? m.get(k) : null), setItem: (k, v) => m.set(k, String(v)), peek: (k) => m.get(k) };
};

export const tests = [
  {
    name: 'axes: each preset names the glTF axes as its program does (Blender, Maya, a Z-up X-forward engine, glTF), sizes and differences come out in its order, and only the Z-up, X-forward preset is left-handed',
    break: 'axis-preset-handedness',
    rule: async (ctx) => {
      ctx.eq(PRESET_IDS.join(), 'blender,maya,zup-xfwd-lh,gltf', 'the presets, in the order of the chooser');
      // glTF's x, y, z counted upwards, as each preset names them (the zup-xfwd-lh row follows that engine's glTF importer as read from its source, not tested live: see axes.js)
      const names = {
        blender: ['+X', '+Z', '-Y'], // up (glTF y) is Z, and the front of a file (glTF +z) is -Y
        maya: ['+X', '+Y', '+Z'],
        'zup-xfwd-lh': ['+X', '+Z', '+Y'], // up is Z, glTF's x is X, and the front of a file (glTF +z) is +Y
        gltf: ['+X', '+Y', '+Z'],
      };
      for (const [preset, want] of Object.entries(names)) {
        ctx.eq(['x', 'y', 'z'].map((a) => axisLabel(preset, a)).join(), want.join(), `${preset}: the names of glTF's x, y, z`);
        ctx.eq(axisLabel(preset, 1, -1), want[1][0] === '+' ? `-${want[1].slice(1)}` : `+${want[1].slice(1)}`, `${preset}: counted downwards, glTF's y has the other sign`);
        ctx.eq(axisNames(preset).join(), 'X,Y,Z', `${preset}: the axes are X, Y, Z`);
      }
      // a shown difference of (1, 2, 3) in glTF's axes, and the size of a box 1 x 2 x 3
      ctx.eq(toPreset('blender', [1, 2, 3]).join(), '1,-3,2', 'Blender: X = x, Y = -z, Z = y');
      ctx.eq(toPreset('maya', [1, 2, 3]).join(), '1,2,3', 'Maya: the axes of glTF');
      ctx.eq(toPreset('zup-xfwd-lh', [1, 2, 3]).join(), '1,3,2', 'Z-up X-forward: X = x, Y = z, Z = y');
      ctx.eq(toPreset('gltf', [1, 2, 3]).join(), '1,2,3', 'glTF: its own axes');
      ctx.eq(sizeInPreset('blender', [1, 2, 3]).join(), '1,3,2', 'the size of the box in Blender is width, depth, height');
      ctx.eq(sizeInPreset('zup-xfwd-lh', [1, 2, 3]).join(), '1,3,2', 'the size of the box in the Z-up X-forward is width, depth, height');
      ctx.eq(Object.is(toPreset('blender', [0, 0, 0])[1], -0), false, 'no minus zero in a shown difference');
      // a known vector: the direction the front of a file faces (glTF +z) is +Y in the Z-up X-forward and -Y in Blender; a Blender file exported "+Y up" arrives there as (x, -y, z)
      ctx.eq(toPreset('zup-xfwd-lh', [0, 0, 1]).join(), '0,1,0', 'Z-up X-forward: the front of a file faces +Y');
      ctx.eq(toPreset('zup-xfwd-lh', [0, 1, 0]).join(), '0,0,1', 'Z-up X-forward: glTF up is +Z');
      ctx.eq(toPreset('zup-xfwd-lh', [1, 0, 0]).join(), '1,0,0', 'Z-up X-forward: glTF x is X');
      // the handedness: the Z-up X-forward preset swaps y and z of glTF (a reflection), so X cross Y points against Z; the others do not
      ctx.eq(toPreset('blender', [-1, 0, 0])[0], -1, 'Blender: the same place is -X (the front of the file looks at you, so its right is on your left)');
      for (const preset of PRESET_IDS) ctx.eq(isLeftHanded(preset), preset === 'zup-xfwd-lh', `${preset}: left-handed only for the Z-up, X-forward preset`);
      // the views are named by what each preset calls them; the key "front" goes to the view the preset calls Front
      ctx.eq(['front', 'back', 'right', 'left', 'top', 'bottom'].map((r) => viewIdFor('blender', r)).join(), 'front,back,right,left,top,bottom', 'Blender: the physical views of the camera core');
      ctx.eq(['front', 'back', 'right', 'left', 'top', 'bottom'].map((r) => viewIdFor('zup-xfwd-lh', r)).join(), 'front,back,right,left,top,bottom', 'Z-up X-forward: Front looks along -Y (glTF -z), Right along -X (glTF -x)');
      ctx.eq(viewName('maya', 'right').name, 'Side', 'Maya calls the view from +X its Side');
      ctx.eq(viewName('blender', 'top').along, '-Z', 'Blender: Top looks along -Z');
      ctx.eq(viewName('zup-xfwd-lh', 'front').along, '-Y', 'Z-up X-forward: Front looks along -Y');
      await ctx.throws(() => axisLabel('blender', 'w'), 'a glTF axis that is not x, y or z throws');
      await ctx.throws(() => toPreset('nope', [1, 2, 3]), 'a preset that is not in the table throws');
    },
  },
  {
    name: 'axes: the chosen preset is remembered (a new page reads it back), a stored value that is not a preset is ignored, and listeners hear a change',
    break: 'axis-preset-not-saved',
    rule: async (ctx) => {
      const storage = memoryStorage();
      const a = createAxisSettings({ storage });
      ctx.eq(a.get(), 'blender', 'Blender is the default');
      const heard = [];
      const off = a.onChange((id) => heard.push(id));
      ctx.eq(a.set('zup-xfwd-lh'), true, 'a preset can be chosen');
      ctx.eq(a.set('nonsense'), false, 'a name that is not a preset is refused');
      ctx.eq(a.get(), 'zup-xfwd-lh', 'and the choice stays');
      a.set('zup-xfwd-lh');
      ctx.eq(heard.join(), 'zup-xfwd-lh', 'listeners heard the change once, and not a choice of what was chosen already');
      ctx.eq(storage.peek(PRESET_STORAGE_KEY), 'zup-xfwd-lh', 'it is in the storage');
      const b = createAxisSettings({ storage });
      ctx.eq(b.get(), 'zup-xfwd-lh', 'a new page reads it back');
      off();
      a.set('maya');
      ctx.eq(heard.length, 1, 'a listener that stopped hears no more');
      ctx.eq(createAxisSettings({ storage: memoryStorage({ [PRESET_STORAGE_KEY]: 'toString' }) }).get(), 'blender', 'a stored value that is not a preset is the default');
      ctx.eq(createAxisSettings({ storage: memoryStorage({ [PRESET_STORAGE_KEY]: 'maya' }) }).get(), 'maya', 'a stored preset is taken');
      const broken = { getItem() { throw new Error('blocked'); }, setItem() { throw new Error('blocked'); } };
      const c = createAxisSettings({ storage: broken });
      ctx.eq(c.get(), 'blender', 'storage that throws: the default');
      ctx.eq(c.set('maya'), true, 'and a choice still works for the page');
      ctx.eq(c.get(), 'maya', 'until it closes');
    },
  },
  {
    name: 'axis widget: every axis end is drawn where the camera sees it (right, up and depth from the camera\'s own basis, also looking straight down), named by the preset',
    break: 'axis-widget-mirrored',
    rule: async (ctx) => {
      const camera = new Camera();
      const frame = { camera, flycam: { mode: 'orbit' }, size: { width: 100, height: 100 } };
      const listeners = [];
      const settings = createAxisSettings({ storage: memoryStorage() });
      const host = document.createElement('div');
      document.body.append(host);
      const widget = mountAxis(host, { frame, keys: createKeys(), axisSettings: settings, onFrame: (fn) => { listeners.push(fn); return () => {}; } });
      try {
        const { size, reach } = AXIS_WIDGET;
        const centre = size / 2;
        // the ends in glTF's axes, worked out by hand for each preset (an axis end is the unit vector that the preset's name points along)
        const dirs = {
          blender: { '+X': [1, 0, 0], '+Y': [0, 0, -1], '+Z': [0, 1, 0] },
          'zup-xfwd-lh': { '+X': [1, 0, 0], '+Y': [0, 0, 1], '+Z': [0, 1, 0] },
        };
        const poses = [
          { yaw: 0, pitch: 0 }, { yaw: 0.7, pitch: -0.5 }, { yaw: -2.2, pitch: 0.9 },
          { yaw: Math.PI / 4, pitch: -Math.PI / 2 }, { yaw: 1, pitch: Math.PI / 2 }, // straight down and straight up
        ];
        for (const preset of ['blender', 'zup-xfwd-lh']) {
          settings.set(preset);
          for (const pose of poses) {
            camera.setPose(pose);
            camera.placeAround([0, 0, 0], 10, pose.yaw, pose.pitch); // the poles are set only this way
            for (const fn of listeners) fn({});
            const right = camera.right;
            const up = camera.up;
            for (const [name, d] of Object.entries(dirs[preset])) {
              for (const sign of [1, -1]) {
                const id = `${sign > 0 ? '+' : '-'}${name.slice(1)}`;
                const end = widget.ends().find((e) => e.id === id);
                const v = d.map((c) => c * sign);
                const dot = (b) => v[0] * b[0] + v[1] * b[1] + v[2] * b[2];
                const circle = host.querySelector(`[data-axis="${id}"] circle`);
                ctx.near(Number(circle.getAttribute('cx')), centre + dot(right) * reach, 0.01, `${preset} ${id} at yaw ${pose.yaw} pitch ${pose.pitch}: to the right of the picture as the camera's right axis says`);
                ctx.near(Number(circle.getAttribute('cy')), centre - dot(up) * reach, 0.01, `${preset} ${id} at yaw ${pose.yaw} pitch ${pose.pitch}: up the picture as the camera's up axis says`);
                ctx.near(end.depth, dot(camera.forward), 1e-9, `${preset} ${id}: the depth is along the view`);
              }
            }
          }
        }
        // the names on the widget, for each preset, and the view each end leads to (read out by a screen reader)
        camera.placeAround([0, 0, 0], 10, 0, 0);
        for (const fn of listeners) fn({});
        settings.set('blender');
        const labels = () => ['X', 'Y', 'Z'].map((n) => host.querySelector(`[data-visual="+${n}"] text`).textContent).join('');
        ctx.eq(labels(), 'XYZ', 'the positive ends carry the names of the axes');
        ctx.eq(host.querySelectorAll('text').length, 3, 'and the negative ends carry none');
        const aria = (id) => host.querySelector(`[data-axis="${id}"]`).getAttribute('aria-label');
        ctx.assert(/Positive Z axis: show the Top view, looking along -Z/.test(aria('+Z')), `Blender +Z: ${aria('+Z')}`);
        ctx.assert(/Negative Y axis: show the Front view, looking along \+Y/.test(aria('-Y')), `Blender -Y: ${aria('-Y')}`);
        settings.set('zup-xfwd-lh');
        ctx.assert(/Positive X axis: show the Right view, looking along -X/.test(aria('+X')), `Z-up X-forward +X (the camera goes to the +X end and looks along -X, which the preset calls Right): ${aria('+X')}`);
        ctx.eq(host.querySelector('select').value, 'zup-xfwd-lh', 'the chooser shows the setting');
        // every end can be reached with the keyboard and has a name
        const stops = [...host.querySelectorAll('[data-axis]')];
        ctx.eq(stops.length, 6, 'six ends');
        for (const g of stops) ctx.assert(g.getAttribute('tabindex') === '0' && g.getAttribute('role') === 'button' && g.getAttribute('aria-label').length > 10, `${g.dataset.axis} is a button that the keyboard reaches and a screen reader names`);
        ctx.assert(host.style.display === 'block' && document.body.classList.contains('has-axis'), 'the widget shows itself');
      } finally {
        widget.dispose();
        host.remove();
      }
      ctx.assert(!document.body.classList.contains('has-axis'), 'and takes the page back as it was');
    },
  },
  {
    name: 'axis widget: a click on an end asks for the view along that axis from that end, a drag orbits, a press that moves under 4 px is a click, Enter and Space do what a click does, the chooser changes the names',
    break: 'axis-click-wrong-side',
    rule: async (ctx) => {
      const camera = new Camera();
      const frame = { camera, flycam: { mode: 'walk' }, size: { width: 100, height: 100 } };
      const keys = createKeys();
      const heard = [];
      keys.on('view.show', (d) => { heard.push(`show ${d.id}`); return true; });
      keys.on('view.orbit', (g) => { heard.push(`orbit ${g.phase} ${g.dx},${g.dy} button ${g.button} from ${g.mode}`); return true; });
      const storage = memoryStorage();
      const settings = createAxisSettings({ storage });
      const host = document.createElement('div');
      document.body.append(host);
      const widget = mountAxis(host, { frame, keys, axisSettings: settings });
      try {
        const end = (id) => host.querySelector(`[data-axis="${id}"]`);
        const fire = (el, type, init = {}) => el.dispatchEvent(new PointerEvent(type, { pointerId: 7, button: 0, bubbles: true, cancelable: true, ...init }));
        const svg = host.querySelector('svg');
        /** Where the end is on the page. */
        const pos = (id) => { const e = widget.ends().find((x) => x.id === id); const r = svg.getBoundingClientRect(); return { x: r.left + (e.cx * r.width) / AXIS_WIDGET.size, y: r.top + (e.cy * r.height) / AXIS_WIDGET.size }; };
        const click = (id, dx = 0) => { const p = pos(id); fire(svg, 'pointerdown', { clientX: p.x, clientY: p.y }); fire(svg, 'pointermove', { clientX: p.x + dx, clientY: p.y }); fire(svg, 'pointerup', { clientX: p.x + dx, clientY: p.y }); };
        // the camera is at the front: the view along an axis end is from that end, whatever the preset calls it
        click('+Z'); // Blender's Z is up: the camera goes up and looks down
        click('-Y'); // Blender's -Y is where the front of a file faces: the camera goes there and looks the other way, along +Y
        click('+X');
        click('-X');
        click('+Y');
        click('-Z');
        ctx.eq(heard.join(' | '), 'show top | show front | show right | show left | show back | show bottom', 'a click on each end of Blender\'s axes asks for the view from that end');
        heard.length = 0;
        settings.set('zup-xfwd-lh');
        click('+X'); // the preset's X is glTF's x: the camera at +x looks along -x, glTF's right
        click('+Y'); // the preset's Y is glTF's +z: the camera there looks along -z, glTF's front
        ctx.eq(heard.join(' | '), 'show right | show front', 'in the Z-up X-forward the same ends are other axes of the file, and the views follow the axes');
        heard.length = 0;
        click('+Z', 3);
        ctx.eq(heard.join(' | '), 'show top', 'a press that moves 3 px is still a click');
        heard.length = 0;
        // a drag: the start carries the distance since the press, then moves, then the end
        const p0 = pos('+X');
        fire(svg, 'pointerdown', { clientX: p0.x, clientY: p0.y });
        fire(svg, 'pointermove', { clientX: p0.x + 2, clientY: p0.y });
        ctx.eq(heard.length, 0, 'under 4 px nothing has happened yet');
        fire(svg, 'pointermove', { clientX: p0.x + 10, clientY: p0.y + 4 });
        fire(svg, 'pointermove', { clientX: p0.x + 15, clientY: p0.y + 4 });
        fire(svg, 'pointerup', { clientX: p0.x + 15, clientY: p0.y + 4 });
        ctx.eq(heard.join(' | '), 'orbit start 10,4 button 1 from walk | orbit move 5,0 button 1 from walk | orbit end 0,0 button 1 from walk', 'a drag orbits, from any mode (the handler goes to Orbit first), and a drag that began on an end is not a click');
        heard.length = 0;
        // two ends on the same spot (looking along an axis): a press is for the one nearer the viewer
        camera.placeAround([0, 0, 0], 10, 0, 0);
        widget.draw();
        const c = svg.getBoundingClientRect();
        const middle = { clientX: c.left + c.width / 2, clientY: c.top + c.height / 2 };
        fire(svg, 'pointerdown', middle);
        fire(svg, 'pointerup', middle);
        ctx.eq(heard.join(' | '), 'show front', "looking along the file's z axis the near end (the camera is at it already) is the one that is clicked, not the far one behind it");
        heard.length = 0;
        // the keyboard
        end('+Y').dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true, cancelable: true }));
        end('-Z').dispatchEvent(new KeyboardEvent('keydown', { key: ' ', bubbles: true, cancelable: true }));
        end('-Z').dispatchEvent(new KeyboardEvent('keydown', { key: 'a', bubbles: true, cancelable: true }));
        ctx.eq(heard.join(' | '), 'show front | show bottom', 'Enter and Space on a focused end look along it; another key does not');
        // the chooser
        const chooser = host.querySelector('select');
        ctx.eq([...chooser.options].map((o) => o.value).join(), 'blender,maya,zup-xfwd-lh,gltf', 'the chooser lists the presets');
        chooser.value = 'maya';
        chooser.dispatchEvent(new Event('change', { bubbles: true }));
        ctx.eq(settings.get(), 'maya', 'the chooser sets the preset');
        ctx.eq(storage.peek(PRESET_STORAGE_KEY), 'maya', 'and it is remembered');
        ctx.assert(/Positive Y axis: show the Top view/.test(end('+Y').getAttribute('aria-label')), 'and the widget is redrawn in its names');
      } finally {
        widget.dispose();
        host.remove();
      }
    },
  },
  {
    name: 'axes: the Info panel shows the size of an object in the preset\'s axes (width, depth, height in Blender) and follows a change of the preset',
    break: 'info-size-ignores-preset',
    rule: async (ctx) => {
      const env = await makeFrame(ctx, { width: 128, height: 96 });
      const w = new GlbWriter();
      const mat = w.material({ name: 'm', pbrMetallicRoughness: { baseColorFactor: [0.6, 0.6, 0.6, 1], metallicFactor: 0 } });
      const a = w.node({ name: 'a', mesh: addMesh(w, boxData(), { material: mat }), scale: [1, 2, 3] }); // 1 wide (x), 2 high (y), 3 deep (z) in glTF
      w.scene([a]);
      const selection = createSelection(env.frame);
      const settings = createAxisSettings({ storage: null });
      const host = document.createElement('div');
      document.body.append(host);
      const info = mountInfo(host, { frame: env.frame, keys: createKeys(), selection, axisSettings: settings });
      try {
        await openBytes(env.frame, w.build());
        selection.set(['a']);
        const size = () => { const dts = [...host.querySelectorAll('dl dt')]; const i = dts.findIndex((d) => d.textContent === 'Size'); return host.querySelectorAll('dl dd')[i].textContent; };
        ctx.eq(size(), '1 x 3 x 2 m', 'Blender: X, then Y (the depth, glTF z), then Z (the height, glTF y)');
        settings.set('zup-xfwd-lh');
        ctx.eq(size(), '1 x 3 x 2 m', 'Z-up X-forward: X (glTF x), Y (glTF z), Z (up)');
        settings.set('maya');
        ctx.eq(size(), '1 x 2 x 3 m', 'Maya: the axes of glTF');
      } finally {
        info.dispose();
        host.remove();
        selection.dispose();
        env.done();
      }
    },
  },
  {
    name: 'axis widget: the preset list keeps the focus after a choice with the arrow keys (the keyboard can step on), and gives it back after a pointer choice, Enter or Esc',
    break: 'chooser-blurs-always',
    rule: async (ctx) => {
      const camera = new Camera();
      const frame = { camera, flycam: { mode: 'orbit' }, size: { width: 100, height: 100 } };
      const settings = createAxisSettings({ storage: null });
      const host = document.createElement('div');
      document.body.append(host);
      const widget = mountAxis(host, { frame, keys: createKeys(), axisSettings: settings });
      try {
        const chooser = host.querySelector('select');
        const change = (value) => { chooser.value = value; chooser.dispatchEvent(new Event('change', { bubbles: true })); };
        chooser.focus();
        ctx.assert(document.activeElement === chooser, 'the list can be focused');
        // the arrow keys: Chrome changes the closed list at each press and tells it with change
        change('maya');
        ctx.eq(settings.get(), 'maya', 'a choice with the arrow keys sets the preset');
        ctx.assert(document.activeElement === chooser, 'and the list keeps the focus');
        change('zup-xfwd-lh');
        ctx.eq(settings.get(), 'zup-xfwd-lh', 'the next arrow press chooses the next preset');
        ctx.assert(document.activeElement === chooser, 'still focused: the keyboard can step through all of them');
        // the pointer
        chooser.dispatchEvent(new PointerEvent('pointerdown', { pointerId: 2, bubbles: true }));
        change('gltf');
        ctx.eq(settings.get(), 'gltf', 'a pointer choice sets the preset');
        ctx.assert(document.activeElement !== chooser, 'and gives the focus back to the page (the view keys work again)');
        // the next arrow choice after that is a keyboard one again
        chooser.focus();
        change('blender');
        ctx.assert(document.activeElement === chooser, 'after a pointer choice the next arrow choice keeps the focus again');
        // Enter and Esc
        for (const key of ['Enter', 'Escape']) {
          chooser.focus();
          chooser.dispatchEvent(new KeyboardEvent('keydown', { key, bubbles: true, cancelable: true }));
          ctx.assert(document.activeElement !== chooser, `${key} gives the focus back to the page`);
        }
        chooser.focus();
        chooser.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowDown', bubbles: true, cancelable: true }));
        ctx.assert(document.activeElement === chooser, 'an arrow key alone does not');
        ctx.eq([...chooser.options].map((o) => o.textContent).join(', '), 'Blender (Z up, right-handed), Maya (Y up, right-handed), Z up, X forward (left-handed), glTF (Y up, right-handed)', 'the chooser lists the Z-up X-forward preset without "unverified"');
      } finally {
        widget.dispose();
        host.remove();
      }
    },
  },
];
