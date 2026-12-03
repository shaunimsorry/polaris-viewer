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

// Planted-break switches.
//
// A test names one "break": a deliberate defect that production code can
// introduce at a marked place by asking `isBroken('<name>')`. The test runner
// runs every rule once normally (must pass) and once with its break switched
// on (must fail), so a rule that cannot fail is caught.
//
// This module is inert in the viewer. The viewer never calls `enableTestMode`,
// so `isBroken` is a cheap `false` there. Only tests/runner.js enables test
// mode; the decision does not depend on the page URL (and so not on its case).
//
// Every `isBroken(name)` call that returns true is recorded for the runs in
// progress. The runner uses that record to prove that a rule really looked at
// its own break before failing.

let enabled = false;
let legacyUrlCheck = false; // used only by the harness self-check to switch a fix off
const active = new Set();
const collectors = [];

/** Called once by tests/runner.js. Nothing else may call it. */
export function enableTestMode() {
  enabled = true;
}

/** Harness self-check only: go back to deciding "test page" by URL (the old, broken way). */
export function _legacyUrlCheck(on) {
  legacyUrlCheck = !!on;
}

function testMode() {
  if (!enabled) return false;
  if (!legacyUrlCheck) return true;
  try {
    return /\/tests\/[^/]*$/.test(location.pathname);
  } catch {
    return false;
  }
}

/**
 * Production code calls this at a planted-break site, for example
 * `const sign = isBroken('flat-normal-sign') ? -1 : 1;`.
 * @param {string} name
 * @returns {boolean}
 */
export function isBroken(name) {
  if (active.size === 0 || !active.has(name) || !testMode()) return false;
  for (const hits of collectors) hits.add(name);
  return true;
}

/**
 * Run `fn` (sync or async) with break `name` switched on (or none when `name`
 * is null), then switch it off again. Breaks nest: breaks already on stay on.
 * Resolves to `{ ok, error, hits }`: whether `fn` completed, what it threw, and
 * the set of break names that `isBroken` answered true to meanwhile.
 * Throws (it does not return) if the break cannot be switched on, so a runner
 * problem is never mistaken for a rule failure.
 * @param {string | null} name
 * @param {() => unknown} fn
 * @returns {Promise<{ ok: boolean, error: unknown, hits: Set<string> }>}
 */
export async function runWithBreak(name, fn) {
  if (name !== null && !testMode()) throw new Error('test mode is not enabled on this page');
  const hits = new Set();
  collectors.push(hits);
  const added = name !== null && !active.has(name);
  if (name !== null) active.add(name);
  let ok = true;
  let error = null;
  try {
    await fn();
  } catch (e) {
    ok = false;
    error = e;
  } finally {
    if (added) active.delete(name);
    collectors.splice(collectors.indexOf(hits), 1);
  }
  return { ok, error, hits };
}
