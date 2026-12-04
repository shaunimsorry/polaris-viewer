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

// The ground probe on the GPU (src/core/probe.js), with scenes written by our own GLB writer: the eye
// height over flat ground and a step, a deck above the eye and one under it, mirrored, double-sided and
// hidden ground, no ground at all, the id target, and that probing leaves the view's pictures and its
// occlusion history alone (an eye 1.6 m above the ground in a closed street).

import { makeFrame, openBytes, readPixels, diffPictures, coverage } from './lib/engine.js';
import { GlbWriter } from './lib/glbwriter.js';
import { addMesh, boxData, gridData } from './lib/synth.js';
import { noIntents, HEIGHT_TIME_CONSTANT, PROBE_INTERVAL_MS, EYE_HEIGHT } from '../src/core/flycam.js';

const material = (w, rgb, extra = {}) => w.material({ pbrMetallicRoughness: { baseColorFactor: [...rgb, 1], metallicFactor: 0 }, ...extra });

/** A horizontal rectangle at height y: counter-clockwise seen from above ('up') or from below ('down'). */
function quadData(x0, x1, z0, z1, y, facing = 'up') {
  return {
    positions: new Float32Array([x0, y, z0, x1, y, z0, x1, y, z1, x0, y, z1]),
    indices: new Uint16Array(facing === 'up' ? [0, 3, 2, 0, 2, 1] : [0, 2, 3, 0, 1, 2]),
    min: [x0, y, z0],
    max: [x1, y, z1],
  };
}

/**
 * A file of named parts: `{ name, quad: [x0, x1, z0, z1, y], facing?, doubleSided?, scale? }` or
 * `{ name, box: { translation, scale } }`. Returns the bytes and the glTF node index of each name.
 */
function build(parts) {
  const w = new GlbWriter();
  const nodes = {};
  const list = [];
  const boxMesh = addMesh(w, boxData(), { material: material(w, [0.5, 0.5, 0.55]) });
  parts.forEach((p, i) => {
    let node;
    if (p.box) {
      node = w.node({ name: p.name, mesh: boxMesh, translation: p.box.translation, scale: p.box.scale });
    } else if (p.empty) {
      node = w.node({ name: p.name }); // takes a node slot and no item
    } else if (p.grid) {
      node = w.node({ name: p.name, mesh: addMesh(w, gridData(...p.grid), { material: material(w, [0.5, 0.4, 0.3]) }), translation: p.translation });
    } else if (p.ramp) {
      node = w.node({ name: p.name, mesh: addMesh(w, rampData(...p.ramp), { material: material(w, [0.3, 0.3, 0.35]) }) });
    } else {
      const m = material(w, [0.2 + 0.1 * (i % 5), 0.6, 0.3], p.doubleSided ? { doubleSided: true } : {});
      const mesh = addMesh(w, quadData(...p.quad, p.facing || 'up'), { material: m });
      node = w.node({ name: p.name, mesh, ...(p.scale ? { scale: p.scale } : {}) });
    }
    nodes[p.name] = node;
    list.push(node);
  });
  w.scene(list);
  return { bytes: w.build(), nodes };
}

/** A rectangle that rises along +x from height y0 at x0 to y1 at x1 (counter-clockwise seen from above). */
function rampData(x0, x1, z0, z1, y0, y1) {
  return {
    positions: new Float32Array([x0, y0, z0, x1, y1, z0, x1, y1, z1, x0, y0, z1]),
    indices: new Uint16Array([0, 3, 2, 0, 2, 1]),
    min: [x0, Math.min(y0, y1), z0],
    max: [x1, Math.max(y0, y1), z1],
  };
}

const GROUND = { name: 'ground', quad: [-20, 20, -20, 20, 0] };

/** A frame with a file open and its probe ready; walking starts from the orbit mode every file opens in. */
async function open(ctx, parts, size = {}) {
  const env = await makeFrame(ctx, { width: 64, height: 48, ...size });
  const file = build(parts);
  await openBytes(env.frame, file.bytes);
  await env.frame.ensureProbe();
  env.nodes = file.nodes;
  env.clock = 10000;
  return env;
}

/** Run the fly camera for `seconds` at 30 steps a second, asking for probes by the camera's own rules and waiting for each answer. */
async function run(env, seconds, keys = {}, record = null) {
  const f = env.frame;
  const intents = { ...noIntents(), ...keys };
  const steps = Math.round(seconds * 30);
  for (let i = 0; i < steps; i++) {
    f.flycam.update(1 / 30, intents);
    env.clock += 1000 / 30;
    const p = f.askProbe(env.clock);
    if (p) await p;
    if (record) record.push(f.camera.eye[1]);
  }
}

/** Put the eye at `eye`, choose `mode` (from orbit: the ground is not known yet) and let the eye settle. */
async function stand(env, eye, mode = 'walk', yaw = 0, seconds = 3) {
  const f = env.frame;
  f.camera.setPose({ eye, yaw, pitch: 0 });
  f.flycam.setMode(mode);
  await run(env, seconds);
  return f.camera.eye[1];
}

/**
 * Climb a ramp that rises along +x (from x = 0 at `slope` metres per metre, over a valley floor at height 0)
 * for `seconds`, with the key held, stepping the fly camera at 60 steps a second and delivering each probe
 * answer `rttMs` of the simulated clock after it was asked (the probe itself runs on the GPU at once).
 * Returns the height of the eye above the ramp at every step.
 */
async function climb(env, { slope, mode, fast, seconds, rttMs }) {
  const f = env.frame;
  const fc = f.flycam;
  const surface = (x) => slope * Math.max(0, x);
  const x0 = 5;
  await stand(env, [x0, surface(x0) + 1.6, 0], mode, -Math.PI / 2, 2); // looking along +x, settled on the ramp
  const intents = { ...noIntents(), forward: true, fast };
  const heights = [];
  const dt = 1 / 60;
  let answer = null; // { at, y }
  for (let i = 0; i < Math.round(seconds * 60); i++) {
    env.clock += dt * 1000;
    if (answer && env.clock >= answer.at) { fc.probeResult(answer.y); answer = null; }
    fc.update(dt, intents);
    const q = fc.probeQuery(env.clock);
    if (q) {
      fc.probeSent(env.clock, q);
      const r = await f.probe.request(f.scene, q);
      answer = { at: env.clock + rttMs, y: r ? r.y : null };
    }
    heights.push({ x: f.camera.eye[0], above: f.camera.eye[1] - surface(f.camera.eye[0]) });
  }
  return heights;
}

export const tests = [
  {
    name: 'probe: in orbit over real ground a drag down stops with the eye 0.5 m above it, then the loop owes nothing; high above the ground no probe is sent',
    break: 'orbit-ignores-ground',
    rule: async (ctx) => {
      const env = await open(ctx, [GROUND]);
      try {
        const f = env.frame;
        const fc = f.flycam;
        ctx.eq(fc.mode, 'orbit', 'a file opens in orbit');
        const aim = (distance, elevation) => { f.camera.setView({ target: [0, 1, 0], distance, azimuth: 0.5, elevation }); fc.pivot = [0, 1, 0]; fc.orbitDistance = distance; };
        aim(8, 0.6);
        const step = async () => { env.clock += 1000 / 30; const p = f.askProbe(env.clock); if (p) await p; };
        await step(); // standing still
        ctx.eq(fc.probeAt, null, 'standing still: no probe was sent');
        let low = Infinity;
        for (let i = 0; i < 150; i++) { fc.orbit(0.003, -0.03); low = Math.min(low, f.camera.eye[1]); await step(); }
        for (let i = 0; i < 6; i++) { env.clock += 100; await step(); } // the answers of the last moves
        ctx.assert(fc.ground !== null && Math.abs(fc.ground) < 2e-3, `the probe found the ground (${fc.ground})`);
        ctx.assert(low >= 0.5 - 5e-3, `the eye never went below 0.5 m above the ground (lowest ${low})`);
        ctx.near(f.camera.eye[1], 0.5, 5e-3, 'it stopped at 0.5 m');
        ctx.eq(fc.pivot.join(), [0, 1, 0].join(), 'the pivot did not move');
        ctx.eq(fc.busy(), false, 'after the drag the loop owes nothing');
        ctx.eq(fc.inFlight, false, 'and no probe is in flight');
        // high above the ground (the lowest point of the file is 0): turning asks nothing, and coming down asks again
        f.setMode('free'); f.setMode('orbit'); // a new orbit: nothing is known about the ground
        aim(100, 1.4); // the eye is 100 m up, 17 m from the middle of the ground
        await step();
        const sent = f.probe.stats().requests;
        for (let i = 0; i < 30; i++) { fc.orbit(0.01, 0); env.clock += 40; await step(); }
        ctx.eq(f.probe.stats().requests, sent, `thirty moves high above the ground sent no probe (eye ${f.camera.eye.join()})`);
        ctx.eq(fc.busy(), false, 'and nothing is owed');
        aim(8, 0.6);
        for (let i = 0; i < 10; i++) { fc.orbit(0.01, 0); env.clock += 40; await step(); }
        ctx.assert(f.probe.stats().requests > sent, 'a view near the ground asks again');
        ctx.assert(fc.ground !== null && Math.abs(fc.ground) < 2e-3, `and finds the ground (${fc.ground})`);
      } finally { env.done(); }
    },
  },
  {
    name: 'probe: over flat ground the eye settles 1.6 m up walking and 1.2 m driving; a raised edge under half the footprint counts, and crossing a 0.15 m step is a glide to +0.15',
    break: 'probe-depth-compare-flipped',
    rule: async (ctx) => {
      const env = await open(ctx, [GROUND]);
      try {
        ctx.near(await stand(env, [0, 3, 0], 'walk'), 1.6, 2e-3, 'walking over flat ground at height 0');
        env.frame.flycam.setMode('drive');
        await run(env, 2);
        ctx.near(env.frame.camera.eye[1], 1.2, 2e-3, 'driving over the same ground');
        ctx.near(env.frame.flycam.eyeAboveGround(), 1.2, 2e-3, 'the height above ground the timer shows');
        ctx.eq(env.frame.flycam.groundFound, true, 'the probe found ground');
        const s = env.frame.probe.stats();
        ctx.assert(s.requests >= 2 && s.roundTripMs > 0 && s.clusters.inFrustum >= 1 && s.clusters.drawn >= 1, `probe numbers: ${JSON.stringify(s)}`);
      } finally { env.done(); }
      // ground at 0 for x < 0 and a step at 0.15 for x > 0
      const stepped = await open(ctx, [{ name: 'road', quad: [-20, 0, -20, 20, 0] }, { name: 'pavement', quad: [0, 20, -20, 20, 0.15] }]);
      try {
        // the footprint (0.2 m) straddles the edge: the nearest surface under it wins, so the higher side
        ctx.near(await stand(stepped, [-0.05, 3, 0], 'walk'), 0.15 + 1.6, 2e-3, 'standing with half the footprint on the raised edge');
        // walking across it from the road, looking along +x
        stepped.frame.flycam.setMode('free');
        const f = stepped.frame;
        await stand(stepped, [-2, 1.6, 0], 'walk', -Math.PI / 2, 2);
        ctx.near(f.camera.eye[1], 1.6, 2e-3, 'on the road');
        const heights = [f.camera.eye[1]];
        await run(stepped, 3.2, { forward: true }, heights);
        await run(stepped, 2, {}, heights);
        ctx.assert(f.camera.eye[0] > 2, `it walked across the step to x = ${f.camera.eye[0]}`);
        ctx.near(f.camera.eye[1], 1.75, 2e-3, 'on the step the eye is 0.15 m higher');
        let biggest = 0;
        for (let i = 1; i < heights.length; i++) biggest = Math.max(biggest, Math.abs(heights[i] - heights[i - 1]));
        ctx.assert(biggest < 0.04, `the eye moved ${biggest} m in one step: a jolt`);
        ctx.assert(Math.min(...heights) > 1.6 - 2e-3 && Math.max(...heights) < 1.75 + 2e-3, `the height stays between the two: ${Math.min(...heights)} to ${Math.max(...heights)}`);
      } finally { stepped.done(); }
    },
  },
  {
    name: 'probe: a deck 5 m above the eye is not taken for the ground, standing on that deck the eye is 1.6 m above the deck, and the nearest surface wins',
    break: 'probe-start-too-high',
    rule: async (ctx) => {
      // a deck 0.2 m thick whose top is at 7 m, over ground at 0
      const env = await open(ctx, [GROUND, { name: 'deck', box: { translation: [0, 6.9, 0], scale: [40, 0.2, 40] } }]);
      try {
        ctx.near(await stand(env, [0, 1.6, 0], 'walk'), 1.6, 2e-3, 'on the ground under the deck: the deck is above the probe');
        ctx.near(env.frame.flycam.ground, 0, 2e-3, 'the ground found is the ground');
        // after a moment of walking the probe still starts only 0.5 m above the ground it knows
        await run(env, 1, { forward: true });
        ctx.near(env.frame.camera.eye[1], 1.6, 2e-3, 'still on the ground after walking under the deck');
        env.frame.flycam.setMode('free');
        ctx.near(await stand(env, [0, 8.6, 0], 'walk'), 8.6, 2e-3, 'standing on the deck: its top plus 1.6 m');
        ctx.near(env.frame.flycam.ground, 7, 2e-3, 'the ground found is the top of the deck, not the ground below it');
      } finally { env.done(); }
    },
  },
  {
    name: 'probe: mirrored ground and double-sided ground are found, and one-sided ground that faces down is not (as in the picture)',
    break: 'probe-culls-backfaces',
    rule: async (ctx) => {
      const cases = [
        ['mirrored ground', [{ name: 'mirrored', quad: [-20, 20, -20, 20, 0], scale: [-1, 1, 1] }], 1.6],
        ['double-sided ground facing down', [{ name: 'two-sided', quad: [-20, 20, -20, 20, 0], facing: 'down', doubleSided: true }], 1.6],
        ['one-sided ground facing down', [{ name: 'down', quad: [-20, 20, -20, 20, 0], facing: 'down' }], 3],
      ];
      for (const [name, parts, expected] of cases) {
        const env = await open(ctx, parts);
        try {
          ctx.near(await stand(env, [0, 3, 0], 'walk'), expected, 2e-3, name);
        } finally { env.done(); }
      }
    },
  },
  {
    name: 'probe: hidden ground is ignored (the surface below counts), and shown again it counts',
    break: 'probe-ignores-hidden',
    rule: async (ctx) => {
      const env = await open(ctx, [GROUND, { name: 'plate', quad: [-20, 20, -20, 20, 0.3] }]);
      try {
        env.frame.scene.setVisible(env.nodes.plate, false);
        ctx.near(await stand(env, [0, 3, 0], 'walk'), 1.6, 2e-3, 'the hidden plate at 0.3 m is not ground');
        env.frame.scene.setVisible(env.nodes.plate, true);
        env.frame.flycam.setMode('free');
        ctx.near(await stand(env, [0, 3, 0], 'walk'), 1.9, 2e-3, 'shown again, the plate is the ground');
      } finally { env.done(); }
    },
  },
  {
    name: 'probe: with no ground within 1000 m below, the eye height is kept; ground 900 m below is found',
    break: 'probe-none-taken-as-zero',
    rule: async (ctx) => {
      for (const [name, parts, expected, found] of [
        ['ground only far to the side', [{ name: 'far', quad: [100, 140, -20, 20, 0] }], 3, false],
        ['ground 1100 m below', [{ name: 'deep', quad: [-20, 20, -20, 20, -1100] }], 3, false],
        ['ground 900 m below', [{ name: 'deep', quad: [-20, 20, -20, 20, -900] }], -900 + 1.6, true],
      ]) {
        const env = await open(ctx, parts);
        try {
          const y = await stand(env, [0, 3, 0], 'walk');
          ctx.near(y, expected, 5e-3, name);
          ctx.eq(env.frame.flycam.groundFound, found, `${name}: whether ground was found`);
          if (!found) ctx.eq(env.frame.flycam.eyeAboveGround(), null, `${name}: no height above ground to show`);
        } finally { env.done(); }
      }
    },
  },
  {
    name: 'probe: the id target holds work item + 1 and triangle + 1 under each texel, 0 where nothing is drawn, from the same pass as the depth',
    break: 'probe-id-not-written',
    rule: async (ctx) => {
      // a ground and a plate over the +x half of the footprint at x = 0, after three nodes that take 3 + 1 + 1
      // work items, and an empty node first, so that the work item, the item and the node slot of a part are
      // all different numbers
      const env = await open(ctx, [
        { name: 'empty', empty: true },
        { name: 'big', grid: [13, 50], translation: [500, 0, 500] }, // 338 triangles: 3 clusters
        { name: 'box1', box: { translation: [500, 0, 600], scale: [1, 1, 1] } },
        { name: 'box2', box: { translation: [500, 0, 700], scale: [1, 1, 1] } },
        GROUND,
        { name: 'plate', quad: [0, 20, -20, 20, 0.2] },
      ]);
      try {
        const probe = env.frame.probe;
        const r = await probe.request(env.frame.scene, { x: 0, z: 0, top: 3, range: 1000 });
        ctx.near(r.y, 0.2, 2e-3, 'the highest surface under the footprint');
        const dev = env.device;
        const stage = dev.createBuffer({ size: 256 * 8, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
        const enc = dev.createCommandEncoder();
        enc.copyTextureToBuffer({ texture: probe.idTexture }, { buffer: stage, bytesPerRow: 256 }, [8, 8]);
        dev.queue.submit([enc.finish()]);
        await stage.mapAsync(GPUMapMode.READ);
        const ids = new Uint32Array(stage.getMappedRange().slice(0));
        stage.unmap();
        stage.destroy();
        const at = (x, y) => [ids[y * 64 + x * 2], ids[y * 64 + x * 2 + 1]];
        // work item -> item -> node slot is a table lookup at read time
        const T = env.frame.scene.tables;
        const itemOfWork = (w) => T.work.u32[w * 2 + 1];
        const slotOfItem = (i) => T.items.u32[i * 4];
        const slotOf = (name) => env.frame.scene.nodeSlot[env.nodes[name]];
        const info = env.frame.scene.info;
        const itemOf = (name) => { for (let i = info.firstItem; i < info.firstItem + info.items; i++) if (slotOfItem(i) === slotOf(name)) return i; return -1; };
        const workOf = (name) => { for (let w = info.firstWork; w < info.firstWork + info.work; w++) if (itemOfWork(w) === itemOf(name)) return w; return -1; };
        for (const name of ['ground', 'plate']) {
          const [w, i, s] = [workOf(name), itemOf(name), slotOf(name)];
          ctx.assert(w >= 0 && i >= 0 && s >= 0 && new Set([w, i, s]).size === 3, `${name}: the work item, the item and the node slot are three different numbers (${w}, ${i}, ${s})`);
        }
        const size = 0.2 / 8; // a texel, in metres; column c is at x = -0.1 + (c + 0.5) * size and row r at z = -0.1 + (r + 0.5) * size
        for (let y = 0; y < 8; y++) {
          const x = -0.1 + 1.5 * size;
          const z = -0.1 + (y + 0.5) * size;
          const [workPlus, trianglePlus] = at(1, y);
          ctx.eq(workPlus, workOf('ground') + 1, `row ${y}, left half: the work item of the ground, plus one`);
          ctx.eq(slotOfItem(itemOfWork(workPlus - 1)), slotOf('ground'), `row ${y}, left half: the table lookup gives the node slot of the ground`);
          // the ground quad is cut along the diagonal x = z: the triangle past it (z > x) is the first of the two
          ctx.eq(trianglePlus, z > x ? 1 : 2, `row ${y}, left half: the triangle of the ground under the texel, plus one`);
          const right = at(6, y);
          ctx.eq(right[0], workOf('plate') + 1, `row ${y}, right half: the work item of the plate, plus one`);
          ctx.eq(slotOfItem(itemOfWork(right[0] - 1)), slotOf('plate'), `row ${y}, right half: the table lookup gives the node slot of the plate`);
          ctx.eq(right[1], 1, `row ${y}, right half: the plate's first triangle covers the footprint`);
        }
        const sky = await probe.request(env.frame.scene, { x: 500, z: 0, top: 3, range: 1000 });
        ctx.eq(sky.y, null, 'nothing under a point beside the scene');
      } finally { env.done(); }
    },
  },
  {
    name: 'probe: pictures with occlusion on are pixel-identical with and without probes on every frame of a walk at 1.6 m through a closed street, and the occlusion history is the same',
    break: 'probe-shares-main-culler',
    rule: async (ctx) => {
      const street = streetScene();
      const a = await makeFrame(ctx, { width: 160, height: 90, occlusion: true });
      const b = await makeFrame(ctx, { width: 160, height: 90, occlusion: true });
      try {
        await openBytes(a.frame, street);
        await openBytes(b.frame, street);
        await a.frame.ensureProbe();
        let hidden = 0;
        let phase2 = 0;
        for (let k = 0; k < 36; k++) {
          const eye = [0.4 * Math.sin(k * 0.3), 1.6, 80 - k * 4.4];
          for (const e of [a, b]) e.frame.camera.setPose({ eye, yaw: 0.12 * Math.sin(k * 0.45), pitch: -0.04 });
          a.frame.renderFrame();
          b.frame.renderFrame();
          const pa = await readPixels(a.device, a.target.texture, 160, 90);
          const pb = await readPixels(b.device, b.target.texture, 160, 90);
          ctx.assert(coverage(pb, 160, 90) > 500, `step ${k}: the picture is empty`);
          const d = diffPictures(pa, pb, 0);
          ctx.eq(d.pixels, 0, `step ${k}: ${d.pixels} pixels differ with probes running (largest difference ${d.max})`);
          const ra = await a.frame.culler.readBack();
          const rb = await b.frame.culler.readBack();
          ctx.eq(`${ra.phases[0].drawn} ${ra.phases[1].drawn} ${ra.visible} ${ra.inFrustum}`, `${rb.phases[0].drawn} ${rb.phases[1].drawn} ${rb.visible} ${rb.inFrustum}`,
            `step ${k}: work items drawn in phase 1 and 2, visible, in frustum (the history the probes must not touch)`);
          hidden += rb.inFrustum - rb.visible;
          phase2 += rb.phases[1].drawn;
          // a probe under the eye, at the height of the ground plus the largest step
          const r = await a.frame.probe.request(a.frame.scene, { x: eye[0], z: eye[2], top: 0.5, range: 1000 });
          ctx.near(r.y, 0, 2e-3, `step ${k}: the probe finds the street`);
          ctx.assert(r.drawn >= 1 && r.drawn < 40, `step ${k}: the probe drew ${r.drawn} clusters`);
        }
        ctx.assert(hidden > 200, `the walls hid only ${hidden} work items over the walk: the test would prove little`);
        ctx.assert(phase2 > 20, `phase 2 drew only ${phase2} work items over the walk (things came into view)`);
        ctx.eq(a.frame.probe.requests, 36, 'every step ran a probe');
      } finally { a.done(); b.done(); }
    },
  },
  {
    name: 'probe: a ramp climbed fast is not lost: a 10 % ramp driven at 140 m/s, and a 20 % ramp at 14 m/s with a probe round trip of 200 ms, keep the eye on the ramp, over a valley floor',
    break: 'probe-start-ignores-distance',
    rule: async (ctx) => {
      // The eye follows the ground with a time constant and from a probe that is the interval and the round trip
      // old, so on a rising ground it trails: the dip below the surface allowed is the rise in that time, plus 0.1 m.
      // A ramp that is lost shows as an eye at the valley floor, tens of metres under the surface.
      const cases = [
        { slope: 0.1, mode: 'drive', fast: true, seconds: 4, rttMs: 0, speed: 140 },
        { slope: 0.1, mode: 'drive', fast: true, seconds: 4, rttMs: 100, speed: 140 },
        { slope: 0.2, mode: 'drive', fast: false, seconds: 12, rttMs: 200, speed: 14 },
      ];
      for (const c of cases) {
        const env = await open(ctx, [{ name: 'valley', quad: [-100, 1500, -20, 20, 0] }, { name: 'ramp', ramp: [0, 1000, -10, 10, 0, 1000 * c.slope] }]);
        try {
          const h = await climb(env, c);
          const above = h.map((p) => p.above);
          const lag = c.speed * c.slope * (HEIGHT_TIME_CONSTANT + PROBE_INTERVAL_MS / 1000 + c.rttMs / 1000) + 0.1;
          const label = `${c.slope * 100} % at ${c.speed} m/s, round trip ${c.rttMs} ms`;
          ctx.assert(Math.min(...above) > -lag, `${label}: the eye dipped ${Math.min(...above).toFixed(2)} m below the ramp (allowed ${(-lag).toFixed(2)})`);
          ctx.assert(Math.max(...above) < EYE_HEIGHT.drive + 0.05, `${label}: the eye rose ${Math.max(...above).toFixed(2)} m above the ramp`);
          ctx.assert(h[h.length - 1].x > 5 + 0.9 * c.speed * c.seconds, `${label}: it drove to x = ${h[h.length - 1].x.toFixed(0)}`);
        } finally { env.done(); }
      }
    },
  },
];

/**
 * A street 200 m long and 11 m between its walls, closed at both ends, with a gate wall every 40 m that
 * leaves a gap on one side, parked boxes, and plenty of buildings behind the walls that nothing in the
 * street can see (some taller than the walls). The ground is a single quad under everything.
 */
export function streetScene() {
  const w = new GlbWriter();
  const mat = (rgb) => material(w, rgb);
  const box = (rgb) => addMesh(w, boxData(), { material: mat(rgb) });
  const wallMesh = box([0.7, 0.7, 0.75]);
  const carMesh = box([0.8, 0.25, 0.2]);
  const behindMesh = box([0.25, 0.5, 0.85]);
  const slab = (mesh, translation, scale) => w.node({ mesh, translation, scale });
  const ground = addMesh(w, quadData(-60, 60, -110, 110, 0), { material: mat([0.4, 0.4, 0.42]) });
  const nodes = [w.node({ name: 'ground', mesh: ground })];
  for (const side of [-1, 1]) nodes.push(slab(wallMesh, [side * 5.8, 6, 0], [0.6, 12, 200]));
  for (const end of [-1, 1]) nodes.push(slab(wallMesh, [0, 6, end * 100.3], [12.2, 12, 0.6]));
  for (let k = -2; k <= 2; k++) { // gate walls with a gap on alternating sides
    const gapSide = k % 2 === 0 ? 1 : -1;
    nodes.push(slab(wallMesh, [-gapSide * 2.5, 2.5, k * 40 + 20], [6, 5, 0.4]));
  }
  let seed = 11;
  const rnd = () => { seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; return seed / 4294967296; };
  for (let k = 0; k < 24; k++) nodes.push(slab(carMesh, [(k % 2 ? 1 : -1) * 4.2, 0.75, -95 + k * 8 + rnd() * 3], [1.8, 1.5, 4.2]));
  for (let k = 0; k < 90; k++) {
    const side = k % 2 ? 1 : -1;
    const h = 4 + rnd() * 18;
    nodes.push(slab(behindMesh, [side * (9 + rnd() * 18), h / 2, -95 + (k >> 1) * 4.2 + rnd() * 2], [5 + rnd() * 6, h, 4 + rnd() * 4]));
  }
  w.scene(nodes);
  return w.build();
}
