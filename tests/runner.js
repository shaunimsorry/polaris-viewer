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

// Test runner for the browser.
//
// A test is `{ name, break: '<break name>', rule: async (ctx) => { ... } }`.
// A failing assertion throws. The runner runs every rule twice:
//   1. normally: it must pass;
//   2. with its planted break switched on (see src/core/testhooks.js): it must fail,
//      and the rule must have asked `isBroken(<its break>)` before failing.
// A rule that still passes with its break on, or that fails without ever looking
// at its break, cannot be shown to test anything. That is a FAILURE.
//
// Errors that nobody awaited (uncaught errors, unhandled rejections, uncaptured
// WebGPU errors, a lost device) are charged to the run that was going on and
// fail that test; any that arrive later fail the whole run.
//
// A rule that times out, a missing GPU, or a break that cannot be switched on are
// HARNESS errors: the run stops, and the helper exits 2.
//
// Test modules are listed in tests/index.js. Each exports `tests` (a non-empty
// array). The page tests/runner.html calls `main()`: run, show the result, POST
// it to the helper (tools/helper.py, `test`).
//
// Query parameters (all set by the helper): token, filter, suite (index module,
// relative to tests/), rto (run timeout in ms), hbreak (harness self-check only).

import { enableTestMode, isBroken, runWithBreak, _legacyUrlCheck } from '../src/core/testhooks.js';

/** Longest a single run of a rule may take. */
export const RUN_TIMEOUT_MS = 10000;

export class AssertionError extends Error {
  constructor(message) {
    super(message);
    this.name = 'AssertionError';
  }
}

/** The harness (not a rule) is at fault: stop the run, helper exits 2. */
export class HarnessError extends Error {
  constructor(message) {
    super(message);
    this.name = 'HarnessError';
  }
}

// Harness self-check switches: each turns one fix off so that `helper.py selfcheck`
// can show its fixture then passes falsely. Only the helper's selfcheck sets them.
const hbreaks = new Set(
  (typeof location === 'object' ? new URLSearchParams(location.search).get('hbreak') || '' : '')
    .split(',').filter(Boolean));
const hbroken = (name) => hbreaks.has(name);
if (hbroken('legacy-testpage')) _legacyUrlCheck(true);

function describeError(e) {
  if (e instanceof Error) return e.name === 'Error' ? e.message : `${e.name}: ${e.message}`;
  return String(e);
}

// ----------------------------------------------------------------- late errors

const errorLog = []; // { msg, charged }

function recordError(msg) {
  errorLog.push({ msg: String(msg).slice(0, 500), charged: false });
}

/** Errors recorded since `mark` that no earlier run has taken. */
function takeUncaught(mark) {
  const out = [];
  for (let i = mark; i < errorLog.length; i++) {
    if (!errorLog[i].charged) {
      errorLog[i].charged = true;
      out.push(errorLog[i].msg);
    }
  }
  return out;
}

/** Let late errors arrive: wait for queued GPU work, then a few event-loop turns. */
async function settle(ctx) {
  if (hbroken('late-errors')) return;
  if (ctx.flushGpu) await ctx.flushGpu();
  for (let i = 0; i < 5; i++) await new Promise((r) => setTimeout(r, 0));
}

function withTimeout(promise, ms) {
  let timer;
  const timeout = new Promise((_, reject) => {
    timer = setTimeout(() => {
      const e = new HarnessError(`rule timed out after ${ms} ms`);
      e.timeout = true;
      reject(e);
    }, ms);
  });
  return Promise.race([promise, timeout]).finally(() => clearTimeout(timer));
}

// ------------------------------------------------------------------------- ctx

/**
 * The context passed to every rule.
 * @param {{ gpu?: () => Promise<{adapter: GPUAdapter, device: GPUDevice}>, flushGpu?: () => Promise<void> }} [opts]
 */
export function makeCtx(opts = {}) {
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
      if (isBroken('selftest-near-accepts-all')) return; // planted break (see tests/selftest.js)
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
    /** Adapter and device, created once and shared by all tests. */
    gpu: opts.gpu || (async () => { throw new HarnessError('no GPU in this context'); }),
    flushGpu: opts.flushGpu,
  };
}

// ------------------------------------------------------------------- one test

async function runOnce(test, ctx, brk, timeoutMs) {
  const t0 = performance.now();
  const mark = errorLog.length;
  const go = () => withTimeout(Promise.resolve().then(() => test.rule(ctx)), timeoutMs);
  let r;
  try {
    r = await runWithBreak(brk, go);
  } catch (e) { // the break could not even be switched on
    if (!hbroken('legacy-testpage')) {
      throw new HarnessError(`could not run with break "${brk}": ${describeError(e)}`);
    }
    r = { ok: false, error: e, hits: new Set(brk ? [brk] : []) }; // old behaviour: any failure proves the break
  }
  if (!r.ok && r.error instanceof HarnessError) {
    if (r.error.timeout && hbroken('stop-on-timeout')) {
      // old behaviour: a timeout is just another failure and the run goes on
    } else if (r.error.timeout && brk && hbroken('timeout-proof')) {
      r.hits.add(brk); // old behaviour: a timeout in the broken run proves the break
    } else {
      throw r.error;
    }
  }
  await settle(ctx);
  const uncaught = takeUncaught(mark);
  return { ok: r.ok, ms: performance.now() - t0, error: r.ok ? null : describeError(r.error), uncaught, hits: [...r.hits] };
}

/**
 * Run one test through its two runs and judge it. Returns
 * { name, break, ok, failure, normal, broken, ms }. `ok` is true only when the
 * normal run passed, the broken run failed, and the rule had asked for its break.
 * Throws HarnessError when the harness itself is at fault (timeout, no GPU, ...).
 */
export async function runTest(test, ctx, { timeoutMs = RUN_TIMEOUT_MS } = {}) {
  const name = String(test && test.name);
  const brk = test && test.break;
  const out = { name, break: typeof brk === 'string' ? brk : null, ok: false, failure: null, normal: null, broken: null, ms: 0 };
  const t0 = performance.now();
  if (!test || typeof test.name !== 'string' || test.name === '') {
    out.failure = 'malformed test: needs a name';
  } else if (typeof test.rule !== 'function') {
    out.failure = 'malformed test: rule must be a function';
  } else if (typeof brk !== 'string' || brk === '') {
    out.failure = 'malformed test: needs a planted break name (test cannot fail)';
  } else {
    try {
      out.normal = await runOnce(test, ctx, null, timeoutMs);
      out.broken = await runOnce(test, ctx, brk, timeoutMs);
    } catch (e) {
      if (e instanceof HarnessError && !e.testName) {
        e.testName = name;
        e.message = `test "${name}": ${e.message}`;
      }
      throw e;
    }
    const checked = out.broken.hits.includes(brk);
    out.broken.breakChecked = checked || hbroken('break-proof'); // old behaviour: assume it was
    const uncaught = [...out.normal.uncaught, ...out.broken.uncaught];
    if (!out.normal.ok) out.failure = `normal run failed: ${out.normal.error}`;
    else if (uncaught.length) out.failure = `uncaught error during the test: ${uncaught[0]}`;
    else if (out.broken.ok) {
      out.failure = checked
        ? `test cannot fail: planted break "${brk}" did not make the rule fail`
        : `test cannot fail: the rule never asked for its break "${brk}" and did not fail`;
    } else if (!out.broken.breakChecked) {
      out.failure = `break "${brk}" was never checked: the rule failed for another reason (${out.broken.error})`;
    } else out.ok = true;
  }
  out.ms = performance.now() - t0;
  return out;
}

// ------------------------------------------------------------------- all tests

function failureEntry(name, failure) {
  return { name, break: null, ok: false, failure, normal: null, broken: null, ms: 0 };
}

/** Load the modules listed in the suite index; collect their tests. */
async function loadTests(suite) {
  const tests = [];
  const loadFailures = [];
  const indexUrl = new URL(`./${suite}`, import.meta.url).href;
  const specs = (await import(indexUrl)).default;
  if (!Array.isArray(specs)) throw new Error(`${suite} must export default an array of module paths`);
  for (const spec of specs) {
    try {
      const mod = await import(new URL(spec, indexUrl).href);
      if (!Array.isArray(mod.tests)) throw new Error('module does not export a `tests` array');
      if (mod.tests.length === 0 && !hbroken('empty-module')) throw new Error('module exports no tests (empty `tests` array)');
      for (const t of mod.tests) tests.push(t);
    } catch (e) {
      loadFailures.push(failureEntry(`load ${spec}`, `module failed to load: ${describeError(e)}`));
    }
  }
  return { tests, loadFailures };
}

/**
 * Run everything whose name contains `filter` (case-insensitive). Results are
 * pushed to `results` as they come, so a harness error keeps the earlier ones.
 */
export async function runAll(filter, ctx, { suite = 'index.js', results = [], onStart = null, timeoutMs = RUN_TIMEOUT_MS } = {}) {
  const { tests, loadFailures } = await loadTests(suite);
  const needle = filter.toLowerCase();
  results.push(...loadFailures);
  const seen = new Set();
  let skipped = 0;
  let index = 0;
  for (const test of tests) {
    const name = test && test.name;
    if (needle && !(typeof name === 'string' && name.toLowerCase().includes(needle))) { skipped++; continue; }
    if (typeof name === 'string' && seen.has(name)) {
      results.push(failureEntry(name, 'duplicate test name'));
      continue;
    }
    seen.add(name);
    if (onStart) await onStart(index, String(name));
    index++;
    results.push(await runTest(test, ctx, { timeoutMs }));
  }
  return { results, skipped };
}

// ---------------------------------------------------------------- page output

function show(result, posted) {
  const root = document.getElementById('out') || document.body;
  root.textContent = '';
  const add = (tag, text, cls) => {
    const el = document.createElement(tag);
    el.textContent = text;
    if (cls) el.className = cls;
    root.appendChild(el);
    return el;
  };
  const t = result.totals;
  const good = t.failed === 0 && !result.pageErrors.length && !result.harnessError;
  add('h1', result.harnessError ? 'Harness error' : `${good ? 'PASS' : 'FAIL'}: ${t.passed}/${t.tests} tests`);
  if (result.harnessError) add('pre', result.harnessError, 'bad');
  for (const r of result.tests) {
    const n = r.normal ? `${r.normal.ok ? 'pass' : 'FAIL'} ${r.normal.ms.toFixed(0)} ms` : '-';
    const b = r.broken ? `${r.broken.ok ? 'passed (bad)' : 'failed (good)'} ${r.broken.ms.toFixed(0)} ms` : '-';
    add('div', `${r.ok ? 'ok  ' : 'FAIL'} ${r.name}   normal: ${n}   break: ${b}${r.failure ? '   -- ' + r.failure : ''}`, r.ok ? 'ok' : 'bad');
  }
  for (const e of result.pageErrors) add('div', `page error: ${e}`, 'bad');
  add('div', `${result.ms.toFixed(0)} ms in page; result ${posted ? 'posted to helper' : 'not posted (no helper)'}`);
  add('h2', 'JSON');
  add('pre', JSON.stringify(result, null, 2));
}

/** Entry point for tests/runner.html. */
export async function main() {
  enableTestMode();
  const t0 = performance.now();
  const params = new URLSearchParams(location.search);
  const filter = params.get('filter') || '';
  const token = params.get('token') || '';
  const suite = params.get('suite') || 'index.js';
  const rto = Number(params.get('rto')) || RUN_TIMEOUT_MS;

  const post = async (path, obj) => {
    try {
      const r = await fetch(path, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'X-Polaris-Token': token },
        body: JSON.stringify(obj),
      });
      return r.ok;
    } catch {
      return false;
    }
  };

  addEventListener('error', (ev) => recordError(`uncaught error: ${ev.message || describeError(ev.error)}`));
  addEventListener('unhandledrejection', (ev) => recordError(`unhandled rejection: ${describeError(ev.reason)}`));

  let gpuState = null;
  let gpuDevice = null;
  let destroying = false;
  const ctx = makeCtx({
    gpu() {
      gpuState ||= (async () => {
        if (!navigator.gpu) throw new HarnessError('navigator.gpu is not available');
        const adapter = await navigator.gpu.requestAdapter();
        if (!adapter) throw new HarnessError('no WebGPU adapter');
        const device = await adapter.requestDevice();
        gpuDevice = device;
        if (!hbroken('gpu-errors')) {
          device.addEventListener('uncapturederror', (ev) => recordError(`GPU uncaptured error: ${ev.error && ev.error.message}`));
          device.lost.then((info) => {
            if (!destroying) recordError(`GPU device lost (${info.reason}): ${info.message}`);
          });
        }
        return { adapter, device };
      })();
      return gpuState;
    },
    async flushGpu() {
      if (gpuDevice) {
        try { await gpuDevice.queue.onSubmittedWorkDone(); } catch { /* device gone: already recorded */ }
      }
    },
  });

  const result = {
    schema: 2,
    filter,
    suite,
    userAgent: navigator.userAgent,
    harnessError: null,
    pageErrors: [],
    skipped: 0,
    totals: { tests: 0, passed: 0, failed: 0 }, // for display only; the helper recomputes
    tests: [],
    ms: 0,
  };

  try {
    const { skipped } = await runAll(filter, ctx, {
      suite,
      results: result.tests,
      timeoutMs: rto,
      onStart: hbroken('progress') ? null : (index, name) => post('/progress', { index, name, phase: 'start' }),
    });
    result.skipped = skipped;
  } catch (e) {
    result.harnessError = describeError(e);
  }
  await settle(ctx);
  if (gpuDevice) {
    destroying = true;
    try { gpuDevice.destroy(); } catch { /* already gone */ }
  }
  result.pageErrors = errorLog.filter((e) => !e.charged).map((e) => e.msg);
  result.totals.tests = result.tests.length;
  result.totals.passed = result.tests.filter((r) => r.ok).length;
  result.totals.failed = result.totals.tests - result.totals.passed;
  result.ms = performance.now() - t0;

  const posted = await post('/result', result);
  show(result, posted);
  const good = !result.harnessError && result.totals.failed === 0 && result.pageErrors.length === 0;
  document.title = result.harnessError ? 'harness error' : (good ? 'PASS' : 'FAIL');
  document.body.dataset.state = 'done';
  return result;
}
