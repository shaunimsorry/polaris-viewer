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

// The Look tab of the right panel (N): the lighting presets (Sun, Overcast, Indoor, Night: each sets the sun's and the sky's
// illuminance, the sky colour and the EV100 together, core/look.js), the sun (azimuth, elevation, illuminance), the sky illuminance,
// the exposure (EV100 in third stops: its slider changes the exposure and nothing else), the toggles of the mode bar with the
// parameters of each, and Reset (view modes design, sections 4 and 5.1). A preset button shows pressed only while all of its
// values are in the look. The container is `#look` in index.html; this fills it.
//
// The sun is a vector (core/look.js); the sliders show its angles. The panel writes the sun only when a sun slider moves or Reset
// is pressed: opening, closing and following other changes never write it, so the default vector stays as it is, bit for bit.
// Every control writes through `frame.setLook` (or `frame.setToggles`), one write for each input event; the frame draws one frame
// on the next tick for any number of writes and then idles, so a drag costs a frame per tick and nothing when it stops.
// The start sun (a file's own light) is not the panel's: the page calls `wireStartSun(frame)` (core/look.js) next to the frame, so a
// page or a stills run without this panel has it too.
//
// A sun slider that is held sets `look.sunMoving` (not in the uniform) on its first input event and clears it on `change`, on
// pointer release and on blur, and the panel's own dispose clears it; Reset clears it too. The shadows read it: while it is true only the
// near cascades follow the sun, and the rest is drawn on release.
//
// Toggles: the buttons are the mode bar's (`TOGGLES` in viewmodes.js), shown here with their parameters. Where the mode shown
// ignores a toggle it is greyed by the rule of the mode bar (the mode shown, `frame.viewMode`; a mode still being prepared does not
// count yet): `aria-disabled` with its reason, still reachable by the keyboard; its parameters stay usable (a value can be set before
// the mode that uses it is chosen). Each button has a name of its own, "Shadows (Look panel)", since the mode bar has a "Shadows" too.
// Reset gives back the sun, the sky, the exposure and the parameters; it leaves the toggles as they are (they are the mode bar's).

import { isBroken } from '../core/testhooks.js';
import {
  LIGHTING_PRESETS, LOOK_RANGES, fullLook, presetMatches, presetPatch, resetPatch, sunAngles, sunVector, wireStartSun,
} from '../core/look.js';
import { MODE_LABELS, TOGGLES } from './viewmodes.js';

let panelCount = 0; // gives each panel's controls ids of their own

const STYLE = `
.lp { display: flex; flex-direction: column; gap: 6px; }
.lp-sec { border-top: 1px solid var(--line, #343a44); padding-top: 8px; margin-top: 4px; }
.lp-sec:first-child { border-top: 0; padding-top: 0; margin-top: 0; }
.lp-sec h3 { margin: 0 0 4px; font-size: 13px; }
.lp-head { display: flex; justify-content: space-between; gap: 12px; }
.lp-head output { color: var(--dim, #98a1ad); font-variant-numeric: tabular-nums; }
.lp input[type="range"] { width: 100%; margin: 2px 0 6px; accent-color: #6aa7ff; }
.lp select { width: 100%; background: var(--bg, #14161a); color: var(--text, #e3e6ea); border: 1px solid var(--line, #343a44); border-radius: 4px; padding: 3px 4px; font: inherit; }
.lp-presets { display: flex; gap: 4px; flex-wrap: wrap; margin-bottom: 4px; }
.lp-group { margin-top: 2px; }
.lp-group[data-greyed="true"] > .lp-body { opacity: 0.55; }
.lp-why { color: var(--dim, #98a1ad); font-size: 12px; margin-left: 6px; }
.lp-reset { align-self: flex-start; margin-top: 8px; }
`;

function el(tag, className, text) {
  const e = document.createElement(tag);
  if (className) e.className = className;
  if (text !== undefined) e.textContent = text;
  return e;
}

const lux = (v) => `${Math.round(v).toLocaleString('en-US')} lx`;
const metres = (v) => `${Math.round(v).toLocaleString('en-US')} m`;

const [AO_RADIUS, AO_STRENGTH, HAZE_VISIBILITY, HAZE_SCALE] = [LOOK_RANGES.aoRadius, LOOK_RANGES.aoStrength, LOOK_RANGES.hazeVisibility, LOOK_RANGES.hazeScaleHeight];

/** The parameters of each toggle: what the panel shows under its button. The ranges are `LOOK_RANGES`'; `fromSlider` / `toSlider` map the slider's number to the look's. */
const PARAMS = {
  shadows: [],
  ao: [
    { key: 'aoRadius', label: 'AO radius', min: AO_RADIUS[0], max: AO_RADIUS[1], step: 0.1, format: (v) => `${v.toFixed(1)} m` },
    { key: 'aoStrength', label: 'AO strength', min: AO_STRENGTH[0], max: AO_STRENGTH[1], step: 0.05, format: (v) => v.toFixed(2) },
    {
      key: 'aoPolicy', label: 'AO is drawn', options: [['auto', 'Automatic'], ['always', 'Always'], ['still', 'When the view is still']],
    },
  ],
  sky: [
    { // the look has metres, the slider kilometres
      key: 'hazeVisibility', label: 'Haze visibility', min: HAZE_VISIBILITY[0] / 1000, max: HAZE_VISIBILITY[1] / 1000, step: 1, format: (v) => `${Math.round(v / 1000)} km`, toSlider: (v) => v / 1000, fromSlider: (s) => s * 1000,
    },
    { key: 'hazeScaleHeight', label: 'Haze scale height', min: HAZE_SCALE[0], max: HAZE_SCALE[1], step: 100, format: metres },
  ],
  wire: [],
};

/**
 * Fill the Look tab.
 * @param {HTMLElement} host the tab's container
 * @param {{ frame: object, keys: object, modeBar?: object, onFrame?: Function }} ctx the panel context (panelcontext.js)
 * @returns {{ dispose(): void }}
 */
export function mountLookPanel(host, ctx) {
  const { frame } = ctx;
  const id = ++panelCount;
  const style = el('style', '', STYLE);
  const root = el('div', 'lp');
  root.setAttribute('role', 'group');
  root.setAttribute('aria-label', 'Sun, sky and exposure');
  let writing = false; // the panel is inside its own `setLook`: the 'look' event it causes needs no refresh
  const angles = { azimuth: 0, elevation: 0 }; // the sun's angles as last shown: an azimuth is kept where the elevation has none (straight up)

  const offs = [];
  let spinning = false;

  /** One write to the frame's look. */
  const write = (patch) => {
    writing = true;
    try { frame.setLook(patch); } finally { writing = false; }
    markPresets(frame.look); // any control can take a preset's value away (the sun slider, the sky slider, the exposure slider)
    if (isBroken('lookpanel-spins') && !spinning && typeof ctx.onFrame === 'function') { // planted break: after the first write every frame asks for the next
      spinning = true;
      offs.push(ctx.onFrame(() => frame.invalidate()));
    }
  };

  // ---- controls

  const controls = []; // { key, set(look) }: brings a control up to date with the look

  /** A labelled slider: a row with the name, the value as text, and the range input. `onValue(v)` is called with the look's number for each input event; `onRelease()` when the slider is let go (change, pointer up or cancel, blur). */
  function slider({ name, label, min, max, step, format, toSlider = (v) => v, fromSlider = (s) => s, onValue, onRelease }) {
    const row = el('div', 'lp-row');
    const head = el('div', 'lp-head');
    const sid = `look-${id}-${name}`;
    const lab = el('label', '', label);
    lab.htmlFor = sid;
    const out = el('output');
    out.setAttribute('for', sid);
    head.append(lab, out);
    const input = el('input');
    input.type = 'range';
    input.id = sid;
    input.min = String(min);
    input.max = String(max);
    input.step = String(step);
    input.dataset.look = name;
    row.append(head, input);
    const show = (value, text = format(value)) => {
      out.textContent = text;
      input.setAttribute('aria-valuetext', text);
    };
    input.addEventListener('input', () => {
      const v = fromSlider(Number(input.value));
      show(v);
      onValue(v);
    });
    if (onRelease) for (const type of ['change', 'pointerup', 'pointercancel', 'blur']) input.addEventListener(type, onRelease);
    return {
      row,
      input,
      show,
      set(value, text) { input.value = String(toSlider(value)); show(value, text); },
    };
  }

  /** A sun slider is let go: the sun is not moving any more (one write, which draws one frame, so whoever waited for the release sees it). */
  const release = () => {
    if (isBroken('sun-moving-never-cleared')) return; // planted break: a drag never ends for the shadows
    if (frame.look.sunMoving) write({ sunMoving: false });
  };
  const sun = el('section', 'lp-sec');
  sun.append(el('h3', '', 'Sun'));
  const azimuth = slider({
    name: 'azimuth', label: 'Sun azimuth', min: LOOK_RANGES.azimuth[0], max: LOOK_RANGES.azimuth[1], step: 1, format: (v) => `${Math.round(v)}°`,
    onValue: (v) => { angles.azimuth = v; write({ sunDirection: sunVector(angles.azimuth, angles.elevation), sunMoving: true }); },
    onRelease: release,
  });
  const elevation = slider({
    name: 'elevation', label: 'Sun elevation', min: LOOK_RANGES.elevation[0], max: LOOK_RANGES.elevation[1], step: 1, format: (v) => `${Math.round(v)}°`,
    onValue: (v) => { angles.elevation = v; write({ sunDirection: sunVector(angles.azimuth, angles.elevation), sunMoving: true }); },
    onRelease: release,
  });
  const sunLux = slider({
    name: 'sunLux', label: 'Sun illuminance', min: LOOK_RANGES.sunLux[0], max: LOOK_RANGES.sunLux[1], step: 1000, format: lux,
    onValue: (v) => write({ sunLux: v, sunMoving: true }),
    onRelease: release,
  });
  sun.append(azimuth.row, elevation.row, sunLux.row);

  const sky = el('section', 'lp-sec');
  sky.append(el('h3', '', 'Sky'));
  const skyLux = slider({
    name: 'skyLux', label: 'Sky illuminance', min: LOOK_RANGES.skyLux[0], max: LOOK_RANGES.skyLux[1], step: 500, format: lux,
    onValue: (v) => write({ skyLux: v }),
  });
  const bounce = slider({
    name: 'bounce', label: 'Ground bounce', min: LOOK_RANGES.bounce[0], max: LOOK_RANGES.bounce[1], step: 0.05, format: (v) => v.toFixed(2),
    onValue: (v) => write({ bounce: v }),
  });
  sky.append(skyLux.row, bounce.row);

  const lighting = el('section', 'lp-sec');
  lighting.append(el('h3', '', 'Lighting presets'));
  const presets = el('div', 'lp-presets');
  presets.setAttribute('role', 'group');
  presets.setAttribute('aria-label', 'Lighting presets');
  const presetButtons = LIGHTING_PRESETS.map((p) => {
    const b = el('button', 'btn', p.label);
    b.type = 'button';
    b.dataset.preset = p.id;
    b.title = `${p.label}: sun ${lux(p.sunLux)}, sky ${lux(p.skyLux)}, EV100 ${p.ev100}`;
    b.addEventListener('click', () => { write(presetPatch(p)); refresh(); });
    presets.append(b);
    return { p, b };
  });
  lighting.append(presets);

  const exposure = el('section', 'lp-sec');
  exposure.append(el('h3', '', 'Exposure'));
  const markPresets = (look) => { for (const { p, b } of presetButtons) b.setAttribute('aria-pressed', String(presetMatches(p, fullLook(look)))); };
  const ev = slider({
    name: 'ev100', label: 'EV100', min: LOOK_RANGES.ev100[0] * 3, max: LOOK_RANGES.ev100[1] * 3, step: 1, // third stops
    format: (v) => (Number.isInteger(v) ? String(v) : v.toFixed(1)), toSlider: (v) => Math.round(v * 3), fromSlider: (s) => s / 3,
    onValue: (v) => {
      // planted break: the exposure slider writes the Sun preset's sun and sky as well (it changes the exposure and nothing else)
      write(isBroken('ev-slider-writes-lighting') ? { ev100: v, sunLux: LIGHTING_PRESETS[0].sunLux, skyLux: LIGHTING_PRESETS[0].skyLux } : { ev100: v });
    },
  });
  exposure.append(ev.row);

  // ---- the toggles with their parameters

  const toggles = el('section', 'lp-sec');
  toggles.append(el('h3', '', 'Toggles'));
  const groups = new Map(); // toggle key -> { box, button, why }
  for (const t of TOGGLES) {
    const box = el('div', 'lp-group');
    box.dataset.toggle = t.key;
    const head = el('div');
    const button = el('button', 'btn', t.label);
    button.type = 'button';
    button.dataset.toggle = t.key;
    button.setAttribute('aria-label', `${t.label} (Look panel)`); // the mode bar has a button of the same name
    const why = el('span', 'lp-why');
    why.id = `look-${id}-why-${t.key}`;
    button.addEventListener('click', () => {
      if (button.getAttribute('aria-disabled') === 'true') return;
      frame.setToggles({ [t.key]: !frame.toggles[t.key] });
      if (ctx.modeBar && typeof ctx.modeBar.update === 'function') ctx.modeBar.update();
      refreshToggles();
    });
    head.append(button, why);
    const body = el('div', 'lp-body');
    for (const p of PARAMS[t.key] || []) {
      if (p.options) {
        const row = el('div', 'lp-row');
        const sid = `look-${id}-${p.key}`;
        const lab = el('label', '', p.label);
        lab.htmlFor = sid;
        const select = el('select');
        select.id = sid;
        select.dataset.look = p.key;
        for (const [value, text] of p.options) { const o = el('option', '', text); o.value = value; select.append(o); }
        select.addEventListener('change', () => write({ [p.key]: select.value }));
        row.append(lab, select);
        body.append(row);
        controls.push({ key: p.key, set: (look) => { select.value = String(look[p.key]); } });
      } else {
        const s = slider({
          name: p.key, label: p.label, min: p.min, max: p.max, step: p.step, format: p.format, toSlider: p.toSlider, fromSlider: p.fromSlider,
          onValue: (v) => write({ [p.key]: v }),
        });
        body.append(s.row);
        controls.push({ key: p.key, set: (look) => s.set(look[p.key]) });
      }
    }
    box.append(head, body);
    toggles.append(box);
    groups.set(t.key, { box, button, why });
  }

  const reset = el('button', 'btn lp-reset', 'Reset');
  reset.type = 'button';
  reset.title = 'Back to the default sun, sky, exposure and parameters (today\'s picture). The toggles stay as they are.';
  reset.addEventListener('click', () => {
    write(resetPatch());
    // planted break: Reset puts the toggles back to the start as well, which the mode bar's buttons did not ask for
    if (isBroken('lookpanel-reset-toggles')) frame.setToggles({ shadows: true, ao: true, sky: true, wire: false });
    refresh();
  });

  root.append(lighting, sun, sky, exposure, toggles, reset);
  host.append(style, root);

  // ---- keeping the controls up to date

  /** The toggles' buttons: pressed as the frame has them, greyed where the mode shown ignores them. */
  function refreshToggles() {
    // the rule of the mode bar: the mode shown. planted break: the mode asked for, so the panel's toggles are live while the bar's are greyed
    const mode = isBroken('lookpanel-greys-by-asked') ? frame.preparing || frame.viewMode : frame.viewMode;
    for (const t of TOGGLES) {
      const g = groups.get(t.key);
      const used = t.modes.includes(mode) || isBroken('lookpanel-toggles-not-greyed'); // planted break: every toggle looks usable in every mode
      g.button.setAttribute('aria-pressed', String(Boolean(frame.toggles[t.key])));
      g.box.dataset.greyed = String(!used);
      if (used) {
        g.button.removeAttribute('aria-disabled');
        g.button.removeAttribute('aria-describedby');
        g.why.textContent = '';
      } else {
        g.button.setAttribute('aria-disabled', 'true');
        g.button.setAttribute('aria-describedby', g.why.id);
        g.why.textContent = `${MODE_LABELS[mode] || mode} does not use this`;
      }
    }
  }

  /** Every control, from the frame's look. The sun's angles are derived; an azimuth is kept when the sun is straight up. */
  function refresh() {
    const look = fullLook(frame.look);
    const a = sunAngles(look.sunDirection);
    angles.elevation = a.elevation;
    if (Math.abs(a.elevation) < 89.999) angles.azimuth = a.azimuth;
    azimuth.set(angles.azimuth);
    elevation.set(Math.max(LOOK_RANGES.elevation[0], Math.min(LOOK_RANGES.elevation[1], angles.elevation)), `${Math.round(angles.elevation)}°`);
    sunLux.set(look.sunLux);
    skyLux.set(look.skyLux);
    bounce.set(look.bounce);
    ev.set(look.ev100);
    markPresets(look);
    for (const c of controls) c.set(look);
    refreshToggles();
  }

  refresh();
  // planted break: opening the panel writes the sun back from what the sliders show (whole degrees), so the default vector is rounded
  if (isBroken('look-default-drift')) write({ sunDirection: sunVector(Math.round(angles.azimuth), Math.round(angles.elevation)) });

  offs.push(
    frame.on('look', () => { if (!writing) refresh(); }),
    frame.on('mode', refreshToggles),
    frame.on('preparing', refreshToggles), // the bar hears it; the panel stays level with the bar if the rule becomes the mode asked for
  );
  // planted break: the panel gives the file its start sun, so a page that does not mount it has none, and one that does has it twice
  if (isBroken('lookpanel-wires-start-sun')) offs.push(wireStartSun(frame));
  // a change of the toggles made elsewhere (the mode bar's buttons) is seen here as well
  const ownSetToggles = Object.prototype.hasOwnProperty.call(frame, 'setToggles');
  const plainSetToggles = frame.setToggles;
  const wrapped = function setToggles(...args) {
    const result = plainSetToggles.apply(frame, args);
    refreshToggles();
    return result;
  };
  frame.setToggles = wrapped;

  return {
    dispose() {
      for (const off of offs) off();
      if (frame.look && frame.look.sunMoving) frame.setLook({ sunMoving: false }); // a slider that was held when the panel went away is let go
      if (frame.setToggles === wrapped) { if (ownSetToggles) frame.setToggles = plainSetToggles; else delete frame.setToggles; }
      root.remove();
      style.remove();
    },
  };
}
