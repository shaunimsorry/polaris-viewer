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
// runs every rule four times: normally, normally again, with its break on, and normally again.
//
// This module is inert in the viewer: nothing there calls `_beginRun`, so
// `isBroken` is a cheap `false`. Only tests/runner.js calls `_beginRun` and
// `_endRun`. Breaks do not nest.
//
// Every time `isBroken(name)` answers true, the module records which file asked
// (the immediate caller). The helper (tools/helper.py) uses that record to show
// that the break was checked by code under src/, not by the test itself.

let active = null; // the break that is on, or null
let hits = new Map(); // "name|path" -> { name, from }

/**
 * Production code calls this at a planted-break site, for example
 * `const sign = isBroken('flat-normal-sign') ? -1 : 1;`.
 * @param {string} name
 * @returns {boolean}
 */
export function isBroken(name) {
  if (active === null || name !== active) return false;
  // Line 0 is "Error", line 1 is this function, line 2 is whoever called it.
  const line = String(new Error().stack).split('\n')[2] || '';
  // The URL path of the caller: the part after `http://host:port`, without query or fragment.
  const m = /https?:\/\/[^/\s)]+(\/[^\s)?#]*)(?:[?#][^\s)]*?)?:\d+:\d+\)?\s*$/.exec(line);
  const from = m ? m[1] : null;
  hits.set(`${name}|${from}`, { name, from });
  return true;
}

/** Runner only: switch break `name` (or none, when null) on and forget earlier hits. */
export function _beginRun(name) {
  active = name;
  hits = new Map();
}

/** Runner only: switch the break off and return the hits as `[{ name, from }]`. */
export function _endRun() {
  const out = [...hits.values()];
  active = null;
  hits = new Map();
  return out;
}
