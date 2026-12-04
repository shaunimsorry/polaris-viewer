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

// Walk and Drive start where you look. The start view looks in from outside the scene, so the ground under the eye is the edge of the
// scene, not a street. Entering Walk or Drive from Orbit or Free therefore moves the eye first, to the spot under the middle of the
// picture, keeps the direction you look in (yaw) and levels the view (pitch 0); the fly camera's ground following does the rest.
//
//   registerWalkEntry(panelContext)   one `beforeMode` step (src/ui/panelcontext.js): every way to a mode passes it
//
// The spot, in the order tried:
//   - a pick through the middle pixel of the picture (src/core/pick.js) that hits a surface facing up (a street, a floor, a roof): the eye
//     goes there, at the height of the mode above the hit. A roof is accepted: you looked at it, so you stand on it.
//   - a hit on a wall (a face steeper than WALL_NORMAL_Y allows, or an underside): so that the wall stands in front of you with its base
//     and the street in view, the eye goes back along the horizontal part of the view ray from the hit, WALL_STEP.walk metres for Walk and
//     WALL_STEP.drive for Drive, never further back than the eye was; the point is on the view ray, in the open, and the eye is put on the
//     ground under it (the frame's ground probe finds it first, so the first frame is not as high as the wall was). If the ground found
//     there is more than WALL_BLOCKED_ABOVE metres above the ground at the foot of the wall (the point is on a roof or inside something),
//     the step is halved until it is not, down to WALL_STEP_BACK metres along the ray, the old step. Without a probe the old step is used. The probe
//     does one request at a time and the frame uses it in Orbit while the eye moves: a request that finds it busy waits for it (and tries once more).
//     The face is judged by the normal of the triangle patch under three picks (the middle pixel and the pixels NORMAL_PIXELS to the
//     right and below it); where those picks do not lie on one face (an edge, a different object) the hit is taken as a surface.
//   - the middle is sky, the answer is stale or late, or the picker is not ready (null in the context): from Orbit the pivot's x and z
//     (the eye is put on the ground under that point as for a wall), from Free the eye's own x and z (its height stays, and the
//     ground following glides it down).
// Walk to Drive and Drive to Walk are not entries: the eye stays where it is, as before.

import { isBroken } from '../core/testhooks.js';
import { EYE_HEIGHT, PROBE_RANGE } from '../core/flycam.js';

export const WALL_STEP_BACK = 1; // metres back along the view ray from a hit on a wall: the least, and the step without a ground probe
export const WALL_STEP = Object.freeze({ walk: 12, drive: 25 }); // metres back along the horizontal part of the view ray from a hit on a wall
export const WALL_BLOCKED_ABOVE = 3; // metres: ground found this far above the ground at the foot of the wall means the step went too far
export const WALL_NORMAL_Y = 0.5; // a face whose normal (towards the eye) points up less than this is a wall (steeper than 60 degrees, or an underside)
export const NORMAL_PIXELS = 2; // the two extra picks for the normal are this many pixels right of, and below, the middle
export const PICK_TIMEOUT_MS = 1500; // the longest the mode change waits for the picks
const BUSY_POLL_MS = 4; // how often a busy ground probe is looked at while the mode change waits for it
const GRAZING = 12; // picks this many pixel footprints apart or less can lie on one face (a face seen at 85 degrees stretches a pixel 11 times)

const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];

/** `promise`, or `late` when it takes longer than `ms`. The timer is always cleared. */
function within(ms, promise, late) {
  let timer = null;
  const wait = new Promise((resolve) => { timer = setTimeout(() => resolve(late), ms); });
  return Promise.race([promise, wait]).finally(() => clearTimeout(timer));
}

/** Resolves, within `ms`, when the probe has no request in flight; true when it is free. */
async function notBusy(probe, ms) {
  const end = performance.now() + ms;
  while (probe.busy && performance.now() < end) await new Promise((resolve) => setTimeout(resolve, BUSY_POLL_MS));
  return !probe.busy;
}

/**
 * Pick the middle of the picture and the two pixels that give the normal. Once more when an answer was dropped or stale (the picker is
 * shared with hovering); null when that fails too, or takes too long.
 * @returns {Promise<object[] | null>} the three answers: middle, right, below
 */
async function pickMiddle(picker, frame, timeoutMs) {
  const { width, height } = frame.size;
  const cx = Math.floor(width / 2);
  const cy = Math.floor(height / 2);
  for (let attempt = 0; attempt < 2; attempt++) {
    const answers = await within(timeoutMs, Promise.all([
      picker.request({ x: cx, y: cy }),
      picker.request({ x: cx + NORMAL_PIXELS, y: cy }),
      picker.request({ x: cx, y: cy + NORMAL_PIXELS }),
    ]), null);
    if (!answers) return null;
    if (!answers.some((a) => a.stale)) return answers;
  }
  return null;
}

/**
 * Whether the face at the middle pick is a wall: the normal of the plane through the three picked points, turned towards the eye,
 * points up less than WALL_NORMAL_Y. False when the three picks do not lie on one face of one node.
 */
function isWall([c, r, d], camera, size) {
  if (!(r.hit && d.hit && r.key === c.key && d.key === c.key)) return false;
  const pixel = (2 * Math.tan(camera.fovY / 2) * c.distance) / size.height; // metres across one pixel at the hit
  const reach = GRAZING * NORMAL_PIXELS * pixel;
  const a = sub(r.position, c.position);
  const b = sub(d.position, c.position);
  if (Math.hypot(a[0], a[1], a[2]) > reach || Math.hypot(b[0], b[1], b[2]) > reach) return false;
  let n = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const length = Math.hypot(n[0], n[1], n[2]);
  if (!(length > 0)) return false;
  if (dot(n, c.direction) > 0) n = [-n[0], -n[1], -n[2]]; // the side that faces the eye
  return n[1] / length < WALL_NORMAL_Y;
}

/**
 * Where the eye goes for the answers, or null when the middle is sky.
 * @returns {{ x: number, y: number, z: number, open?: boolean } | null} `open`: the spot is in the air, its ground is still to be found
 */
function spotOf(answers, camera, size, mode) {
  const c = answers[0];
  if (!c.hit) return null;
  if (isWall(answers, camera, size) && !isBroken('walk-entry-on-wall')) { // planted break: a wall is stood in front of at its own face, not a step back from it
    // the points on the view ray to try, the farthest first: `back` metres horizontally from the hit (not past the eye), halved down to the old step
    const along = (t) => ({ x: c.eye[0] + c.direction[0] * t, y: c.eye[1] + c.direction[1] * t, z: c.eye[2] + c.direction[2] * t });
    const flat = Math.hypot(c.direction[0], c.direction[2]);
    const steps = [];
    for (let s = Math.min(WALL_STEP[mode], flat * c.distance); s > WALL_STEP_BACK && flat > 1e-6; s /= 2) steps.push(along(c.distance - s / flat));
    steps.push(along(Math.max(0, c.distance - WALL_STEP_BACK))); // the old step, 1 m along the ray
    return { ...steps[steps.length - 1], open: true, steps };
  }
  return { x: c.position[0], y: c.position[1] + EYE_HEIGHT[mode], z: c.position[2] };
}

/**
 * The height of the ground under `spot` (the first surface below it), asked of the frame's ground probe, or null: the frame has no
 * probe, it could not be made, it found nothing, or it took longer than `ms`. Without it the eye would start in the air, as high as the
 * wall that was hit (or as the start view), and take a second or more to glide down.
 */
async function groundUnder(frame, spot, ms) {
  if (typeof frame.ensureProbe !== 'function' || isBroken('walk-entry-no-ground-lookup')) return null; // planted break: the eye starts in the air
  try {
    const probe = await within(ms, frame.ensureProbe(), null);
    if (!probe || !probe.ready || !frame.scene) return null;
    const end = performance.now() + ms;
    // The probe takes one request at a time, and an orbit drag keeps it busy for the frame (the last move's probe is still on its way when Walk is pressed):
    // wait until it is free, and once more after a request that lost the slot to the frame's own.
    for (let attempt = 0; attempt < 2; attempt++) {
      if (!isBroken('walk-entry-probe-busy')) await notBusy(probe, end - performance.now()); // planted break: a busy probe is asked anyway, which throws
      if (!frame.scene) return null;
      try {
        const r = await within(Math.max(0, end - performance.now()), probe.request(frame.scene, { x: spot.x, z: spot.z, top: spot.y, range: PROBE_RANGE }), null);
        return r && typeof r.y === 'number' ? r.y : null;
      } catch {
        if (!probe.busy || isBroken('walk-entry-probe-busy')) return null; // not a lost slot: the probe failed
      }
    }
    return null;
  } catch {
    return null;
  }
}

/**
 * Put the eye under the middle of the picture before Walk or Drive is entered from Orbit or Free.
 *
 * Two steps are hooked, in this order: the first picks and works out where the eye goes, the second moves it. The hooks drop a choice
 * that a newer one overtook after each step, so a choice that was overtaken while the picks ran moves nothing, and the move and the
 * mode change follow each other with nothing in between.
 * @param {object} panelContext what the page gives the panels (`frame`, `picker`, `beforeMode`)
 * @param {{ timeoutMs?: number }} [o] how long the mode change waits for the picks
 * @returns {() => void} takes the steps away again
 */
export function registerWalkEntry(panelContext, { timeoutMs = PICK_TIMEOUT_MS } = {}) {
  if (isBroken('walk-entry-not-registered')) return () => {}; // planted break: the steps are never hooked, so no way to a mode reaches them
  let plan = null; // what the first step worked out for the choice in progress: { from, to, spot, was }

  /** Whether the choice (from, to) is an entry: to Walk or Drive from Orbit or Free. */
  const isEntry = (from, to) => {
    if (to !== 'walk' && to !== 'drive') return false;
    // planted break: Walk to Drive (and back) is a new entry too, and the eye jumps to the middle of the picture
    return !((from === 'walk' || from === 'drive') && !isBroken('walk-drive-jumps'));
  };

  const place = (frame, p) => {
    const camera = frame.camera;
    const same = camera.eye.every((v, i) => v === p.was.eye[i]) && camera.yaw === p.was.yaw && camera.pitch === p.was.pitch;
    if (frame.flycam.mode !== p.from || !same) return; // the view was dragged meanwhile: the picks say nothing about it any more
    camera.setPose({ eye: [p.spot.x, p.spot.y, p.spot.z], pitch: 0 }); // the yaw stays
  };

  const work = async ({ from, to }) => {
    plan = null;
    if (!isEntry(from, to)) return;
    const frame = panelContext.frame;
    const camera = frame.camera;
    const was = { eye: camera.eye.slice(), yaw: camera.yaw, pitch: camera.pitch };
    const picker = panelContext.picker;
    let spot = null;
    let sky = false;
    if (picker) {
      const answers = await pickMiddle(picker, frame, timeoutMs);
      if (answers) { spot = spotOf(answers, camera, { width: frame.size.width, height: frame.size.height }, to); sky = spot === null; }
    }
    if (isBroken('walk-entry-keeps-xz')) spot = null; // planted break: the pick is thrown away, the eye keeps its x and z
    if (!spot) {
      const pivot = frame.flycam.pivot;
      const e = camera.eye;
      // from Free there is no pivot worth using: the eye's own x and z. The planted breaks make Orbit do the same
      const keep = from !== 'orbit' || isBroken('walk-entry-keeps-xz')
        || (sky && isBroken('walk-entry-sky-no-fallback')) // planted break: nothing hit means the eye's own x and z
        || (!picker && isBroken('walk-entry-no-picker-no-fallback')); // planted break: no picker yet means the same
      // from Free the eye keeps its height and glides down, as it always did; from Orbit it is the height of the start view, far above anything
      spot = { x: keep ? e[0] : pivot[0], y: e[1], z: keep ? e[2] : pivot[2], open: from === 'orbit' };
    }
    if (spot.open) { // a wall step-back or the pivot: stand on the ground under the spot from the first frame, not at the height of the hit or of the start view
      const standOn = (p, ground) => ({ x: p.x, y: ground + EYE_HEIGHT[to], z: p.z });
      if (spot.steps) {
        const foot = await groundUnder(frame, spot, timeoutMs); // the ground at the foot of the wall: under the old step, the last one
        if (foot !== null) {
          let found = standOn(spot, foot);
          for (const p of spot.steps.slice(0, -1)) {
            const ground = await groundUnder(frame, p, timeoutMs);
            if (ground !== null && ground - foot <= WALL_BLOCKED_ABOVE) { found = standOn(p, ground); break; }
          }
          spot = found;
        }
      } else {
        const ground = await groundUnder(frame, spot, timeoutMs);
        if (ground !== null) spot = standOn(spot, ground);
      }
    }
    plan = { from, to, spot, was };
    if (isBroken('walk-entry-overtaken-moves')) place(frame, plan); // planted break: the eye moves in the same step, before the hooks can drop an overtaken choice
  };

  const move = ({ from, to }) => {
    const p = plan;
    plan = null;
    if (p && p.from === from && p.to === to) place(panelContext.frame, p);
  };

  const offs = [panelContext.beforeMode(work), panelContext.beforeMode(move)];
  return () => { for (const off of offs) off(); plan = null; };
}
