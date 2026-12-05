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

// The look: sun, sky, exposure, and what the lit modes need besides (haze, ambient occlusion, shadows). Browser-free.
// View modes design, section 4; architecture note, section 6.
//
// State. The frame holds `frame.look`, which starts as `DEFAULT_LOOK` (camera.js: sun, sky, EV100). `LOOK_EXTRAS` are the
// fields that file does not have; `fullLook(look)` fills them in, so a look that lacks them (the frame's own at the start) reads
// as the defaults. Nothing here edits `DEFAULT_LOOK`.
//
// The sun. The unit vector toward the sun, in glTF axes, is the truth. Azimuth and elevation are derived from it for the panel
// (`sunAngles`), and a slider writes a new vector (`sunVector`); the default vector is never rounded through angles. The
// convention is Blender's, mapped to glTF axes the way `VIEWS` in camera.js does it (x_gltf = x_blender, y_gltf = z_blender,
// z_gltf = -y_blender): azimuth 0 looks toward Blender's +Y, which is -Z in glTF, and grows clockwise seen from above, so 90
// degrees is +X; elevation is the angle above the horizon (+Y). Azimuth 0 is the direction of the Front view, 90 the Left view.
//
// The Look uniform. `packLook(look, toggles)` fills the buffer of the `Look` struct in core/wgsl/look.wgsl; `LOOK_LAYOUT`
// lists its fields (name, byte offset), and a test reads the WGSL text and a GPU round trip against it.
//
// Start sun. A file with a `KHR_lights_punctual` directional light gives its sun when it is first opened (`startSun`,
// `wireStartSun`), never again for a new version of the same file; Reset goes back to `DEFAULT_LOOK`. The direction is always taken;
// the light's intensity is taken as lux only from `START_SUN_MIN_LUX` up (a file written in W/m2 has a sun of 1 to 10, which would
// leave the picture to the sky). The page calls `wireStartSun(frame)` once, next to the frame (src/ui/app.js), not a panel.
//
// Frozen base. This file, look.wgsl and the Look panel are what the lit modes (J4), the shadows (J5), the AO (J6) and the stills read.
// Fields are added in `LOOK_EXTRAS` and `LOOK_LAYOUT` together with look.wgsl; none changes meaning.

import { isBroken } from './testhooks.js';
import { DEFAULT_LOOK, exposureOf } from './camera.js';
import { nodeLocalMatrix, sceneRoots } from './gltf.js';

const DEG = Math.PI / 180;

/** The sun's angular diameter, 0.53 degrees, in radians. */
export const SUN_ANGULAR_DIAMETER = 0.53 * DEG;

/** The extension that gives a file's sun. */
export const LIGHTS_EXTENSION = 'KHR_lights_punctual';

/** The flags of the shading terms, one bit each (the same constants are in look.wgsl). A weak GPU can drop a term without a new pipeline. */
export const TERMS = Object.freeze({
  brdf: 1, skyAmbient: 2, haze: 4, shadows: 8, skyBackground: 16, ao: 32, wire: 64,
});
/** Every term on. */
export const ALL_TERMS = Object.values(TERMS).reduce((a, b) => a | b, 0);

/** What the lit modes read besides `DEFAULT_LOOK`'s fields (section 4). Lengths are in metres. */
export const LOOK_EXTRAS = Object.freeze({
  sunDiameter: SUN_ANGULAR_DIAMETER, // radians
  hazeVisibility: 25000, // Koschmieder visibility (sigma0 = 3.912 / visibility)
  hazeScaleHeight: 1000, // the height over which the density falls by e
  hazeBaseHeight: 0, // the height h0 where the density is sigma0
  aoRadius: 3, // metres; the falloff is linear from 0.6 R (ao.wgsl)
  bounce: 0.2, // the ground's albedo for the light it sends back up on to faces that look down (Lit's sky share); 0 turns it off; packed in horizon.w
  aoStrength: 1,
  aoPolicy: 'auto', // when AO is drawn: 'auto' (always on a strong GPU, once after the camera stops on a weak one; owner decision D3), 'always' or 'still' (only when the view stands still)
  shadowSize: 2048, // texels of the shadow map side of the nearest cascade (C0); the Look uniform's shadow.x
  shadowSizeOthers: 2048, // the side of the other maps (the farther cascades and the static map); shadow.y. J5 may raise C0 to 4096 and keep this
  terms: ALL_TERMS, // the shading terms that are allowed, a mask of TERMS (a weak GPU drops some, section 11 S4); the toggles can only switch off what this allows
  sunMoving: false, // a sun slider is held down (set on the first input event of a drag, cleared on release); not in the uniform. J5 draws the cascades C0-C1 while it is true and the rest on release
});

/**
 * The lighting presets (Sun, Overcast, Indoor, Night). A preset sets the whole lighting, not the exposure alone: the sun's
 * illuminance, the sky's illuminance and colour, and the EV100 that goes with them. The sun's direction is not a preset's: it
 * stays where it is (an overcast day keeps the direction, so that going back to Sun finds the sun where it was). A preset that
 * changed only the EV (the first version) put Night's exposure on a full-daylight scene: 4,096 times too bright, all white.
 *
 * The EV is chosen as a light meter would, so that a white card lit by the preset comes out about as bright on screen as under
 * Sun and never clips: EV100 = log2(E / 2.5) for the horizontal illuminance E on the card (incident-light metering, ISO 100;
 * Sun: log2(90,000 / 2.5) = 15.1). Sky colours are linear factors on the illuminance, as `DEFAULT_LOOK.skyColour` is.
 * Card = a white (albedo 1) card facing up; "to the sun" is the worst case for clipping. The sun direction is the default
 * one (elevation 49 degrees, sin = 0.752). Linear values at the screen, before the sRGB encoding (1 is white):
 *
 *   preset    sun lx   sky lx  sky colour            EV100  card up  vs Sun   card to sun, max  why
 *   Sun       100,000  15,000  .72 .84 1.0 (default)   15    0.71      0        0.92             today's defaults, exactly (taken from DEFAULT_LOOK)
 *   Overcast        0  20,000  .86 .88 .92              13    0.57    -0.3 st    0.52             bright overcast day (10,000 to 25,000 lx on the ground), a grey sky; EV 13 = log2(20,000 / 2.5)
 *   Indoor          0     500  .95 .90 .80               8    0.47    -0.6 st    0.43             an office, 500 lx on the desk (EN 12464), warm white; log2(500 / 2.5) = 7.6, taken as 8
 *   Night           0       3  .50 .60 1.0               0    0.48    -0.6 st    0.70             civil twilight or a dim street light, 3 lx, bluish; EV 0 is the lowest the slider reaches
 *
 * The sky colour also paints the background, and with no sun the sky is the one light, so a lit card and the sky behind it have the
 * same radiance: Overcast, Indoor and Night have a background as bright as their cards. Read "Night" as a picture lit by a dim
 * bluish light and exposed for it, not as a dark picture.
 * The sky slider moves in steps of 500 lx, so Night's 3 lx shows at the lowest notch; the value in the look is exact.
 */
export const LIGHTING_PRESETS = Object.freeze([
  {
    id: 'sun', label: 'Sun', sunLux: DEFAULT_LOOK.sunLux, skyColour: DEFAULT_LOOK.skyColour, skyLux: DEFAULT_LOOK.skyLux, ev100: DEFAULT_LOOK.ev100,
  },
  {
    id: 'overcast', label: 'Overcast', sunLux: 0, skyColour: [0.86, 0.88, 0.92], skyLux: 20000, ev100: 13,
  },
  {
    id: 'indoor', label: 'Indoor', sunLux: 0, skyColour: [0.95, 0.9, 0.8], skyLux: 500, ev100: 8,
  },
  {
    id: 'night', label: 'Night', sunLux: 0, skyColour: [0.5, 0.6, 1.0], skyLux: 3, ev100: 0,
  },
].map((p) => Object.freeze({ ...p, skyColour: Object.freeze([...p.skyColour]) })));

/** The patch a lighting preset writes: the sun's illuminance, the sky's illuminance and colour, and the EV100 (never the sun's direction). Fresh arrays. */
export function presetPatch(preset) {
  if (isBroken('preset-changes-only-ev')) return { ev100: preset.ev100 }; // planted break: a preset changes the exposure and leaves the sun and the sky as they were
  return {
    sunLux: preset.sunLux, skyColour: [...preset.skyColour], skyLux: isBroken('preset-sun-not-default') && preset.id === 'sun' ? preset.skyLux + 1 : preset.skyLux, ev100: preset.ev100, // planted break: Sun is a hair off today's sky
  };
}

/** Whether `look` has all of a preset's values (sun lux, sky lux, sky colour, EV100): the preset shows pressed only then. */
export function presetMatches(preset, look) {
  const same = (a, b) => Math.abs(a - b) < 1e-9;
  if (isBroken('preset-pressed-by-ev')) return same(look.ev100, preset.ev100); // planted break: a preset is pressed when its exposure is the look's
  return same(look.sunLux, preset.sunLux) && same(look.skyLux, preset.skyLux) && same(look.ev100, preset.ev100)
    && preset.skyColour.every((c, i) => same(look.skyColour[i], c));
}

/** What the panel's controls reach (the look itself accepts any number). */
export const LOOK_RANGES = Object.freeze({
  azimuth: [0, 360],
  elevation: [-90, 90], // what a start sun can give; the design's -5 to 90 is the part the sun is useful in
  sunLux: [0, 150000],
  skyLux: [0, 50000],
  ev100: [0, 18],
  hazeVisibility: [1000, 100000],
  hazeScaleHeight: [100, 5000],
  aoRadius: [0.1, 5],
  bounce: [0, 1],
  aoStrength: [0, 2],
});

/** The look with every field: `LOOK_EXTRAS` under the fields that `look` has. */
export function fullLook(look) {
  return { ...LOOK_EXTRAS, ...look };
}

/** The patch that gives `DEFAULT_LOOK` and the default extras back, with fresh copies of the arrays (the originals are never handed out). */
export function resetPatch() {
  const patch = {
    sunDirection: [...DEFAULT_LOOK.sunDirection],
    sunLux: DEFAULT_LOOK.sunLux,
    skyColour: [...DEFAULT_LOOK.skyColour],
    skyLux: DEFAULT_LOOK.skyLux,
    ev100: DEFAULT_LOOK.ev100,
    ...LOOK_EXTRAS,
  };
  if (isBroken('look-reset-incomplete')) delete patch.ev100; // planted break: Reset leaves the exposure where it was
  if (isBroken('bounce-reset-missing')) delete patch.bounce; // planted break: Reset leaves the ground bounce where the slider put it
  return patch;
}

// ---------------------------------------------------------------------------------------------- sun angles

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

/**
 * The unit vector toward the sun for an azimuth and elevation in degrees (glTF axes, Blender's convention; see the top of the file).
 * @returns {number[]} [x, y, z]
 */
export function sunVector(azimuth, elevation) {
  const az = azimuth * DEG;
  const el = elevation * DEG;
  const flat = Math.cos(el);
  const sign = isBroken('look-azimuth-sign') ? -1 : 1; // planted break: the azimuth runs counter-clockwise, so +X is at 270 degrees
  return [sign * flat * Math.sin(az) + 0, Math.sin(el) + 0, -flat * Math.cos(az) + 0]; // + 0: no minus zero
}

/**
 * The azimuth (0 to 360, degrees) and elevation (-90 to 90) of a direction toward the sun. Straight up or down has no azimuth: 0.
 * @param {ArrayLike<number>} v the direction (any length but zero)
 * @returns {{ azimuth: number, elevation: number }}
 */
export function sunAngles(v) {
  const len = Math.hypot(v[0], v[1], v[2]) || 1;
  const elevation = Math.asin(clamp(v[1] / len, -1, 1)) / DEG;
  const sign = isBroken('look-azimuth-sign') ? -1 : 1;
  let azimuth = Math.hypot(v[0], v[2]) < 1e-9 * len ? 0 : Math.atan2(sign * v[0], -v[2]) / DEG;
  if (azimuth < 0) azimuth += 360;
  if (azimuth >= 360) azimuth -= 360;
  return { azimuth: azimuth + 0, elevation: elevation + 0 };
}

/** The unit vector of `v`, or null when it has no direction (zero, or not a number). */
function unit(v) {
  const len = Math.hypot(v[0], v[1], v[2]);
  if (!(len > 1e-12) || !Number.isFinite(len)) return null;
  return [v[0] / len, v[1] / len, v[2] / len];
}

// ---------------------------------------------------------------------------------------------- the Look uniform

/** The fields of the `Look` struct in look.wgsl, in order: name, WGSL type, byte offset. Every field is a vec4 (16 bytes). */
export const LOOK_LAYOUT = Object.freeze([
  ['sun', 'vec4f', 0], // xyz: unit direction toward the sun, w: illuminance (lux)
  ['sunDisc', 'vec4f', 16], // x: angular diameter (rad), y: cos of the angular radius, z: solid angle (sr)
  ['sky', 'vec4f', 32], // xyz: sky colour (linear), w: sky illuminance (lux)
  ['horizon', 'vec4f', 48], // xyz: the colour at the horizon (linear), w: the ground bounce's albedo (`bounce`; look.wgsl's comment says 0: the field was added here)
  ['exposure', 'vec4f', 64], // x: exposure (1 / (1.2 * 2^EV100)), y: EV100
  ['haze', 'vec4f', 80], // x: sigma0 (1/m), y: scale height (m), z: base height (m), w: visibility (m)
  ['ao', 'vec4f', 96], // x: radius (m), y: strength, z: policy (0 always, 1 when still, 2 auto)
  ['shadow', 'vec4f', 112], // x: the nearest cascade's map side (texels), y: the other maps' side
  ['terms', 'vec4u', 128], // x: the flags of TERMS
].map(Object.freeze));
export const LOOK_UNIFORM_BYTES = 144;

/** The AO policies and the number of each in the uniform's `ao.z`. */
export const AO_POLICIES = Object.freeze({ always: 0, still: 1, auto: 2 });

/**
 * The colour at the horizon: the sky colour, lighter (halfway to white). It is the default colour only: the shape of the sky
 * gradient (horizon to zenith, the sun's glow) belongs to J4, who may read other fields of the look for it. Lit's gradient and the haze start here.
 */
export function horizonOf(skyColour) {
  return skyColour.map((c) => c + (1 - c) * 0.5);
}

/** Which term flags the toggles of the frame (`shadows`, `ao`, `sky`, `wire`) leave on; the brdf and the sky ambient are not toggles. */
export function termsOf(toggles = {}, terms = ALL_TERMS) {
  let t = TERMS.brdf | TERMS.skyAmbient;
  if (toggles.shadows) t |= TERMS.shadows;
  if (toggles.ao) t |= TERMS.ao;
  if (toggles.sky) t |= TERMS.haze | TERMS.skyBackground;
  if (toggles.wire) t |= TERMS.wire;
  return t & terms;
}

/**
 * Fill the Look uniform (layout of `Look` in look.wgsl).
 * @param {object} look the frame's look (the fields `DEFAULT_LOOK` has, and any of `LOOK_EXTRAS`; missing ones are the defaults)
 * @param {{ shadows?: boolean, ao?: boolean, sky?: boolean, wire?: boolean }} [toggles] the frame's toggles; a missing one is off
 * @param {ArrayBuffer} [out]
 * @returns {ArrayBuffer}
 */
export function packLook(look, toggles = {}, out = new ArrayBuffer(LOOK_UNIFORM_BYTES)) {
  const L = fullLook(look);
  const f32 = new Float32Array(out);
  const u32 = new Uint32Array(out);
  const at = (name) => LOOK_LAYOUT.find((f) => f[0] === name)[2] / 4;
  const len = Math.hypot(L.sunDirection[0], L.sunDirection[1], L.sunDirection[2]);
  const dir = Math.abs(len - 1) < 1e-6 ? L.sunDirection : unit(L.sunDirection) || DEFAULT_LOOK.sunDirection; // a unit vector goes as it is, like the frame uniform's
  const half = L.sunDiameter / 2;
  f32.set([dir[0], dir[1], dir[2], L.sunLux], at('sun'));
  f32.set([L.sunDiameter, Math.cos(half), 2 * Math.PI * (1 - Math.cos(half)), 0], at('sunDisc'));
  f32.set([L.skyColour[0], L.skyColour[1], L.skyColour[2], L.skyLux], at('sky'));
  const horizon = horizonOf(L.skyColour);
  const bounce = Math.max(0, Number.isFinite(L.bounce) ? L.bounce : LOOK_EXTRAS.bounce);
  f32.set([horizon[0], horizon[1], horizon[2], isBroken('bounce-not-packed') ? 0 : bounce], at('horizon')); // planted break: the ground bounce is not written, so the slider does nothing
  f32.set([exposureOf(L.ev100), L.ev100, 0, 0], at('exposure'));
  f32.set([3.912 / L.hazeVisibility, L.hazeScaleHeight, L.hazeBaseHeight, L.hazeVisibility], at('haze'));
  let policy = Object.prototype.hasOwnProperty.call(AO_POLICIES, L.aoPolicy) ? AO_POLICIES[L.aoPolicy] : AO_POLICIES[LOOK_EXTRAS.aoPolicy]; // a policy it does not know is the default
  if (policy === AO_POLICIES.auto && isBroken('ao-policy-auto-lost')) policy = AO_POLICIES.always; // planted break: 'auto' reads as 'always'
  f32.set([L.aoRadius, L.aoStrength, policy, 0], at('ao'));
  f32.set([L.shadowSize, L.shadowSizeOthers, 0, 0], at('shadow'));
  const flags = termsOf(toggles, L.terms === undefined ? ALL_TERMS : L.terms); // L.terms is undefined only when a look sets it so on purpose
  // planted break: the term flags are written where the shadow field is, and nothing where they belong
  u32.set([isBroken('look-layout-mismatch') ? 0 : flags, 0, 0, 0], at('terms'));
  if (isBroken('look-layout-mismatch')) u32.set([flags, 0, 0, 0], at('shadow'));
  return out;
}

// ---------------------------------------------------------------------------------------------- start sun

/** A node's extension object for `KHR_lights_punctual`, or null. */
const ext = (o) => (o && o.extensions && typeof o.extensions === 'object' ? o.extensions[LIGHTS_EXTENSION] || null : null);

/** The lowest intensity of a file's light that is taken as the sun's illuminance (lux). A light below it is a light written in other units (Blender writes a sun's strength in W/m2, 1 to 10): its direction is used, its number is not. */
export const START_SUN_MIN_LUX = 1000;

const IDENTITY = Object.freeze([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);

/**
 * The sun a file asks for: the brightest directional light of the nodes that are shown (the default scene's), as the unit vector
 * toward it (the light shines along its node's -Z, so the sun is toward +Z, turned by the node and its parents) and its intensity
 * as the file has it (a number in lux only from `START_SUN_MIN_LUX` up: see `wireStartSun`). The direction is the third column of
 * the world matrix, so a parent's scale (even a non-uniform one) and a node's `matrix` count the way the specification says.
 * Point and spot lights, lights of nodes that are not shown, and lights with no (or no positive) intensity are not suns.
 * The light's colour is not used (the sun is white). Null when the file has none.
 * @param {object} model a glTF model (gltf.js)
 * @returns {{ direction: number[], lux: number, node: number, name: string } | null}
 */
export function startSun(model) {
  if (isBroken('start-sun-ignored')) return null; // planted break: the file's light is never read
  const lights = ext(model) && Array.isArray(ext(model).lights) ? ext(model).lights : [];
  if (lights.length === 0) return null;
  let best = null;
  const seen = new Set();
  const visit = (index, dir) => {
    if (seen.has(index)) return;
    seen.add(index);
    const node = model.nodes[index];
    if (!node) return;
    // `dir` is the direction in the node's own space for the children: the node's matrix turns what the child sees into the parent's space
    const m = node.matrix !== null && isBroken('start-sun-ignores-matrix') ? IDENTITY : nodeLocalMatrix(node); // planted break: a node with a matrix is not turned by it
    const scaled = !isBroken('start-sun-ignores-scale'); // planted break: only the rotation of a node counts, its scale does not
    const sx = scaled ? 1 : Math.hypot(m[0], m[1], m[2]) || 1;
    const sy = scaled ? 1 : Math.hypot(m[4], m[5], m[6]) || 1;
    const sz = scaled ? 1 : Math.hypot(m[8], m[9], m[10]) || 1;
    const into = (v) => [
      m[0] / sx * v[0] + m[4] / sy * v[1] + m[8] / sz * v[2],
      m[1] / sx * v[0] + m[5] / sy * v[1] + m[9] / sz * v[2],
      m[2] / sx * v[0] + m[6] / sy * v[1] + m[10] / sz * v[2],
    ];
    const own = ext(node);
    const light = own && Number.isInteger(own.light) ? lights[own.light] : null;
    const any = isBroken('start-sun-takes-any-light'); // planted break: every light is a sun, whatever its type or intensity
    if (light && typeof light === 'object' && (light.type === 'directional' || any)) {
      const lux = light.intensity === undefined ? 1 : light.intensity; // the extension's default is 1
      const world = unit(dir(into([0, 0, 1])));
      if (typeof lux === 'number' && Number.isFinite(lux) && (lux > 0 || any) && world && (best === null || lux > best.lux)) {
        best = { direction: world, lux, node: index, name: typeof light.name === 'string' ? light.name : '' };
      }
    }
    for (const child of node.children) visit(child, (v) => dir(into(v)));
  };
  const roots = isBroken('start-sun-reads-all-scenes') ? model.scenes.flatMap((sc) => sc.nodes) : sceneRoots(model); // planted break: the lights of scenes that are not shown count
  for (const root of roots) visit(root, (v) => v);
  return best;
}

const luxText = (v) => (Number.isInteger(v) ? v.toLocaleString('en-US') : String(Number(v.toFixed(2))));

/**
 * Give a file its start sun the first time it is opened. Listens to the frame: a scene that is built has its light read ('load');
 * when it is shown ('swap') and is a new file (not a new version of the open one), the look takes its sun. The direction is always
 * the light's; its intensity is the sun's lux only when it is at least `START_SUN_MIN_LUX`: below that the sun keeps its lux, and the
 * file's load notes (`model.warnings`, which the notes badge lists) get a line, "The file's sun is N lux; kept M lux." A new file
 * without a light brings back the default sun, but only when the sun is still the one an earlier file gave (a sun the person set is theirs).
 * The page calls this once, when it makes the frame, before the first file is opened; the returned function stops it.
 * @param {{ on(ev: string, fn: Function): () => void, setLook(patch: object): object, look: object }} frame
 * @returns {() => void} stops listening
 */
export function wireStartSun(frame) {
  const built = new Map(); // scene -> its start sun (or null)
  let given = null; // the sun the last file gave: { direction, lux, tookLux }, while the look still has it
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  const takesLux = (sun) => sun.lux >= START_SUN_MIN_LUX || isBroken('start-sun-dim-lux'); // planted break: any intensity is lux, so a sun of 3 lux dims the sun to nothing
  const apply = (sun) => {
    const tookLux = takesLux(sun);
    frame.setLook(tookLux ? { sunDirection: sun.direction, sunLux: sun.lux } : { sunDirection: sun.direction });
    given = { direction: frame.look.sunDirection, lux: frame.look.sunLux, tookLux };
  };
  const offs = [
    frame.on('load', ({ scene, model }) => {
      let sun = null;
      try {
        sun = model ? startSun(model) : null;
        // the note goes to the file's own list of notes at once: the badge keeps that list, so it shows the line whichever listener heard 'load' first
        if (sun && !takesLux(sun) && Array.isArray(model.warnings)) model.warnings.push(`The file's sun is ${luxText(sun.lux)} lux; kept ${luxText(frame.look.sunLux)} lux.`);
      } catch (e) { // a light that cannot be read must never fail the load of the file
        if (isBroken('start-sun-unreadable-fails-load')) throw e; // planted break: the error goes on to the load
        sun = null;
      }
      built.set(scene, sun);
    }),
    frame.on('swap', ({ scene, reload }) => {
      const sun = built.get(scene) || null;
      built.delete(scene);
      if (reload && !isBroken('start-sun-reset-on-reload')) return; // planted break: a new version of the file takes its sun again
      if (sun) { apply(sun); return; }
      if (given && same(frame.look.sunDirection, given.direction) && frame.look.sunLux === given.lux) {
        frame.setLook(given.tookLux ? { sunDirection: [...DEFAULT_LOOK.sunDirection], sunLux: DEFAULT_LOOK.sunLux } : { sunDirection: [...DEFAULT_LOOK.sunDirection] });
      }
      given = null;
    }),
    frame.on('discard', ({ scene }) => { built.delete(scene); }),
    frame.on('reset', () => { built.clear(); }),
  ];
  return () => { for (const off of offs) off(); };
}
