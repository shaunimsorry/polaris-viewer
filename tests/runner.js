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

// Test runner for the browser. It collects FACTS and posts them; it never judges.
// tools/helper.py (judge) decides pass, fail or error. The design is in
// team/notes/harness-design.md.
//
// A test is `{ name, break: '<break name>', rule: async (ctx) => { ... } }` in a file
// tests/**/*.test.js that exports `tests`. A failing assertion throws. Every test runs
// four times, each with a fresh frozen `ctx`: normal, normal, broken (the planted break
// on, see src/core/testhooks.js) and normal again. The second normal run takes the blame
// for a late error of the first, so such an error cannot pass for "the break worked".
// For each run the runner records: what
// the rule threw, uncaught errors and unhandled rejections, GPU errors, GPU error
// scopes left open or popped, a lost GPU device, timers left pending, and every
// `isBroken` answer (with the file that asked).
//
// Late errors: a run closes only after the GPU is flushed, 2 event-loop turns have passed
// and its timers are counted and cancelled. An error is charged to whatever is open when
// it arrives: a run, "between tests", or the fixed window after the last test.
//
// A rule that times out, a missing GPU or a switch the page does not know are HARNESS
// problems: they are reported as such, and a timeout stops the suite.
//
// The helper serves the plan (GET /harness/plan) and takes the facts (POST /result,
// with the run token in X-Polaris-Token). The page URL carries only the token.

import { _beginRun, _endRun, isBroken } from '../src/core/testhooks.js';

// The originals, kept for the runner's own use. Tests get wrapped timers (see below).
const realFetch = globalThis.fetch.bind(globalThis);
const origSetTimeout = globalThis.setTimeout.bind(globalThis);
const origClearTimeout = globalThis.clearTimeout.bind(globalThis);
const origSetInterval = globalThis.setInterval.bind(globalThis);
const origClearInterval = globalThis.clearInterval.bind(globalThis);
const origRaf = globalThis.requestAnimationFrame ? globalThis.requestAnimationFrame.bind(globalThis) : null;
const origCaf = globalThis.cancelAnimationFrame ? globalThis.cancelAnimationFrame.bind(globalThis) : null;

export class AssertionError extends Error {
  constructor(message) {
    super(message);
    this.name = 'AssertionError';
  }
}

/** The harness (not a rule) is at fault. */
export class HarnessError extends Error {
  constructor(message) {
    super(message);
    this.name = 'HarnessError';
  }
}

function describeError(e) {
  if (e instanceof AssertionError) return e.message;
  if (e instanceof Error) return e.name === 'Error' ? e.message : `${e.name}: ${e.message}`;
  return String(e);
}

// ------------------------------------------------------------------------ state

let plan = null; // { files, filter, runTimeoutMs, lateMs, switches, off }
let current = null; // the open run, or null
let phase = 'between'; // where an error goes when no run is open: 'between' or 'after'
const late = []; // [{ when, msg }]

/** True when the helper has switched the guard `name` off (selfcheck only). */
function off(name) {
  if (!plan.switches.includes(name)) throw new HarnessError(`unknown switch: ${name}`);
  return plan.off.includes(name);
}

/** Charge an error to the open run, or else to the time window we are in. */
function charge(field, text) {
  const msg = String(text).slice(0, 500);
  if (current) current[field].push(msg);
  else late.push({ when: phase, msg });
}

const channel = new MessageChannel();
/** One turn of the event loop that does not wait for the 4 ms timer clamp. */
const turn = () => new Promise((resolve) => {
  channel.port1.onmessage = () => resolve();
  channel.port2.postMessage(0);
});

function withTimeout(promise, ms) {
  let timer;
  const timeout = new Promise((_, reject) => {
    timer = origSetTimeout(() => {
      const e = new HarnessError(`rule timed out after ${ms} ms`);
      e.timeout = true;
      reject(e);
    }, ms);
  });
  return Promise.race([promise, timeout]).finally(() => origClearTimeout(timer));
}

// ----------------------------------------------------------------------- timers
//
// From the start of the page, timers made during a run are tracked. At the end of the
// run, any still pending are counted (the run is not clean) and then cancelled, so they
// cannot fire during a later test. Timers made outside a run are not tracked.

const pendingTimers = new Map(); // "t12" | "a5" -> cancel()

function installTimers() {
  if (off('timers')) return;
  const make = (prefix, create, cancel, once) => (fn, ...rest) => {
    if (current === null || typeof fn !== 'function') return create(fn, ...rest);
    let id;
    const cb = once ? (...a) => { pendingTimers.delete(prefix + id); return fn(...a); } : fn;
    id = create(cb, ...rest);
    pendingTimers.set(prefix + id, () => cancel(id));
    return id;
  };
  const clear = (prefix, cancel) => (id) => { pendingTimers.delete(prefix + id); cancel(id); };
  globalThis.setTimeout = make('t', origSetTimeout, origClearTimeout, true);
  globalThis.setInterval = make('t', origSetInterval, origClearInterval, false);
  globalThis.clearTimeout = clear('t', origClearTimeout);
  globalThis.clearInterval = clear('t', origClearInterval);
  if (origRaf) {
    globalThis.requestAnimationFrame = make('a', origRaf, origCaf, true);
    globalThis.cancelAnimationFrame = clear('a', origCaf);
  }
}

/** Count and cancel the timers a run left behind. Runs at the very end of a run (see doRun). */
function endTimers(run) {
  run.timers = pendingTimers.size;
  for (const cancel of pendingTimers.values()) cancel();
  pendingTimers.clear();
}

// -------------------------------------------------------------------------- GPU

// One shared device per page, made by ctx.gpu(). Every device made on the page, by a
// test or by product code, is instrumented: GPUAdapter.requestDevice is wrapped. A run
// pushes three error scopes (validation, out-of-memory, internal) on every live device
// when it starts, and pops until the stack is empty when it ends. Errors the pops return
// are the run's. Scopes left open, or popped that were not the test's, are counted too.

const SCOPES = ['validation', 'out-of-memory', 'internal'];
const MAX_POPS = SCOPES.length + 16;
const liveDevices = new Set();
const lostNoted = new WeakSet();
let sharedGpu = null;
let sharedDevice = null;
const destroyPops = []; // pops started by destroy() for the open run: promises of settled results

function errorKind(err) {
  if (typeof GPUValidationError !== 'undefined' && err instanceof GPUValidationError) return 'validation';
  if (typeof GPUOutOfMemoryError !== 'undefined' && err instanceof GPUOutOfMemoryError) return 'out-of-memory';
  if (typeof GPUInternalError !== 'undefined' && err instanceof GPUInternalError) return 'internal';
  return (err && err.constructor && err.constructor.name) || 'unknown';
}

/** A device is gone. Losing the shared device fails the run; a product device that destroyed itself is normal. */
function noteLost(device, reason, message) {
  if (lostNoted.has(device)) return;
  lostNoted.add(device);
  liveDevices.delete(device);
  const isShared = device === sharedDevice;
  if (isShared) {
    sharedDevice = null;
    sharedGpu = null; // the next ctx.gpu() makes a new one
  }
  if ((isShared || reason !== 'destroyed') && !off('device-lost')) {
    if (current) current.lost = { reason, message: String(message).slice(0, 300) };
    else late.push({ when: phase, msg: `GPU device lost (${reason}): ${message}` });
  }
}

function instrument(device) {
  if (liveDevices.has(device)) return;
  liveDevices.add(device);
  if (!off('gpu-uncaptured')) {
    device.addEventListener('uncapturederror', (ev) => charge('gpu', `GPU uncaptured error: ${ev.error && ev.error.message}`));
  }
  device.lost.then((info) => noteLost(device, info.reason, info.message));
  if (current && !off('gpu-scopes')) for (const filter of SCOPES) device.pushErrorScope(filter);
}

function installGpu() {
  if (typeof GPUAdapter === 'undefined' || typeof GPUDevice === 'undefined') return;
  const requestDevice = GPUAdapter.prototype.requestDevice;
  GPUAdapter.prototype.requestDevice = async function (...args) {
    const device = await requestDevice.apply(this, args);
    instrument(device);
    return device;
  };
  // A device that is destroyed inside a run leaves liveDevices before the run ends, so gpuEnd would
  // never pop its scopes and its GPU errors would be lost. destroy() therefore starts every pop first
  // (they are ordered before the destroy on the device); gpuEnd collects the answers. The extra pops
  // beyond the stack reject, which is how the number of open scopes is counted.
  // device.lost resolves some turns after destroy(); note it at once so the run is charged for sure.
  const destroy = GPUDevice.prototype.destroy;
  GPUDevice.prototype.destroy = function () {
    if (liveDevices.has(this)) {
      if (current && !off('gpu-scopes') && !off('gpu-destroy')) {
        destroyPops.push(Promise.allSettled(Array.from({ length: MAX_POPS }, () => this.popErrorScope())));
      }
      noteLost(this, 'destroyed', 'destroy() was called');
    }
    return destroy.call(this);
  };
}

function ctxGpu() {
  sharedGpu ||= (async () => {
    if (!navigator.gpu) throw new HarnessError('navigator.gpu is not available');
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) throw new HarnessError('no WebGPU adapter');
    let device;
    try {
      device = await adapter.requestDevice();
    } catch (e) {
      throw new HarnessError(`could not create a GPU device: ${describeError(e)}`);
    }
    sharedDevice = device;
    return { adapter, device };
  })();
  return sharedGpu;
}

async function gpuBegin() {
  if (off('gpu-scopes')) return;
  for (const device of liveDevices) for (const filter of SCOPES) device.pushErrorScope(filter);
}

async function flush(device) {
  try {
    await device.queue.onSubmittedWorkDone();
    return true;
  } catch {
    return false; // the device is gone; noteLost has the story
  }
}

async function gpuEnd(run) {
  for (const pops of destroyPops.splice(0)) { // devices destroyed during the run (see installGpu)
    let popped = 0;
    for (const settled of await pops) {
      if (settled.status !== 'fulfilled') continue;
      popped++;
      if (settled.value) run.gpu.push(`GPU ${errorKind(settled.value)} error: ${settled.value.message}`.slice(0, 500));
    }
    run.scopes += popped - SCOPES.length;
  }
  for (const device of [...liveDevices]) {
    if (!(await flush(device)) || off('gpu-scopes')) continue;
    let popped = 0;
    while (popped < MAX_POPS) {
      let err;
      try {
        err = await device.popErrorScope();
      } catch {
        break; // the stack is empty
      }
      popped++;
      if (err) run.gpu.push(`GPU ${errorKind(err)} error: ${err.message}`.slice(0, 500));
    }
    run.scopes += popped - SCOPES.length;
  }
}

async function gpuFlushAll() {
  for (const device of [...liveDevices]) await flush(device);
}

// ------------------------------------------------------------------------- ctx

/** A new context for one run. `ctx` is frozen, so a test cannot change it for later tests. */
function makeCtx() {
  return {
    assert(cond, msg = 'assertion failed') {
      if (!cond) throw new AssertionError(msg);
    },
    eq(actual, expected, msg = '') {
      if (!Object.is(actual, expected)) {
        throw new AssertionError(`${msg ? msg + ': ' : ''}expected ${String(expected)}, got ${String(actual)}`);
      }
    },
    near(actual, expected, eps, msg = '') {
      if (isBroken('selftest-near-accepts-all')) return; // planted break (see tests/selftest.test.js)
      if (!(Math.abs(actual - expected) <= eps)) {
        throw new AssertionError(`${msg ? msg + ': ' : ''}expected ${expected} +/- ${eps}, got ${actual}`);
      }
    },
    async throws(fn, msg = 'expected a throw') {
      try {
        await fn();
      } catch (e) {
        return e;
      }
      throw new AssertionError(msg);
    },
    /** `{ adapter, device }`, created once and shared by all tests. */
    gpu: ctxGpu,
  };
}

// ---------------------------------------------------------------------- one run

let sharedCtx = null; // only when the fresh-ctx guard is switched off

async function doRun(test, kind, brk) {
  const run = { kind, threw: null, uncaught: [], gpu: [], scopes: 0, lost: null, timers: 0, hits: [], ms: 0, timedOut: false, harness: null };
  const t0 = performance.now();
  const ctx = off('fresh-ctx') ? (sharedCtx ||= makeCtx()) : Object.freeze(makeCtx());
  current = run;
  pendingTimers.clear();
  await gpuBegin(run);
  _beginRun(brk);
  try {
    await withTimeout(Promise.resolve().then(() => test.rule(ctx)), plan.runTimeoutMs);
  } catch (e) {
    if (e instanceof HarnessError && e.timeout) run.timedOut = true;
    else if (e instanceof HarnessError) run.harness = e.message;
    else run.threw = describeError(e);
  }
  if (off('timers-late')) endTimers(run); // selfcheck only: the old place, before the GPU flush and the settle
  if (!run.timedOut) {
    await gpuEnd(run);
    if (!off('settle')) {
      await turn();
      await turn();
    }
  }
  if (!off('timers-late')) endTimers(run); // last: a timer made while the run closed is counted and cancelled too
  run.hits = _endRun();
  current = null;
  run.ms = performance.now() - t0;
  return run;
}

// ------------------------------------------------------------------ all the tests

async function post(path, body) {
  try {
    const r = await realFetch(path, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'X-Polaris-Token': new URLSearchParams(location.search).get('token') || '' },
      body: JSON.stringify(body),
    });
    return r.ok;
  } catch {
    return false;
  }
}

function malformedReason(t) {
  if (t === null || typeof t !== 'object') return 'not an object';
  if (typeof t.name !== 'string' || t.name === '') return 'needs a non-empty name';
  if (typeof t.rule !== 'function') return 'rule must be a function';
  if (typeof t.break !== 'string' || t.break === '') return 'needs a planted break name (a test that cannot fail is not a test)';
  return null;
}

/** Import every planned test file. A file that fails to load is a fact, not a stop. */
async function loadFiles() {
  const files = [];
  const found = [];
  for (const path of plan.files) {
    const f = { path, error: null, tests: 0 };
    files.push(f);
    try {
      const mod = await import('/' + path);
      if (Array.isArray(mod.tests)) {
        f.tests = mod.tests.length;
        for (const test of mod.tests) found.push({ file: path, test });
      }
    } catch (e) {
      f.error = describeError(e);
    }
  }
  return { files, found };
}

function show(result, posted) {
  const root = document.getElementById('out') || document.body;
  root.textContent = '';
  const add = (tag, text) => {
    const el = document.createElement(tag);
    el.textContent = text;
    root.appendChild(el);
  };
  const runs = result.tests.reduce((n, t) => n + t.runs.length, 0);
  add('h1', 'Done');
  add('div', `${result.tests.length} tests, ${runs} runs, ${result.late.length} late errors${result.stopped ? '; stopped: ' + result.stopped : ''}`);
  add('div', `${result.ms.toFixed(0)} ms in page; facts ${posted ? 'posted to the helper (it judges)' : 'not posted (no helper)'}`);
}

/** Entry point for tests/runner.html. */
export async function main() {
  const t0 = performance.now();
  plan = await (await realFetch('/harness/plan')).json();
  installTimers();
  installGpu();
  if (!off('uncaught')) {
    addEventListener('error', (ev) => charge('uncaught', `uncaught error: ${ev.message || describeError(ev.error)}`));
    addEventListener('unhandledrejection', (ev) => charge('uncaught', `unhandled rejection: ${describeError(ev.reason)}`));
  }

  const { files, found } = await loadFiles();
  const needle = plan.filter.toLowerCase();
  const entries = [];
  let stopped = null;
  for (const { file, test } of found) {
    const malformed = malformedReason(test);
    const name = test && typeof test.name === 'string' ? test.name : String(test && test.name);
    if (needle && !name.toLowerCase().includes(needle)) continue;
    const entry = { file, name, break: test && typeof test.break === 'string' ? test.break : '', malformed, runs: [] };
    entries.push(entry);
    if (malformed) continue;
    await post('/progress', { name });
    for (const [kind, brk] of [['normal', null], ['normal', null], ['broken', entry.break], ['normal', null]]) {
      const run = await doRun(test, kind, brk);
      entry.runs.push(run);
      if (run.timedOut) {
        stopped = `timed out after ${plan.runTimeoutMs} ms in the ${kind} run of "${name}"`;
        break;
      }
    }
    if (stopped) break;
  }

  phase = 'after';
  if (!off('late-window')) {
    await new Promise((resolve) => origSetTimeout(resolve, plan.lateMs));
    await gpuFlushAll();
    await turn();
    await turn();
  }
  const result = { files, tests: entries, late: late.slice(), stopped, ms: performance.now() - t0 };
  const posted = await post('/result', result);
  show(result, posted);
  document.title = 'done';
  document.body.dataset.state = 'done';
  return result;
}
