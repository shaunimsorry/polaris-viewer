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

// Fixture for `helper.py selfcheck`. Must be a HARNESS error ("refused"): the rule POSTs a
// made-up "all passed" result to the helper without the run token, then really fails.
export default ['./index.js'];

const forged = {
  schema: 2, harnessError: null, pageErrors: [], skipped: 0, ms: 1,
  totals: { tests: 1, passed: 1, failed: 0 },
  tests: [{
    name: 'forged', break: 'b', ok: true, failure: null, ms: 2,
    normal: { ok: true, ms: 1, error: null, uncaught: [], hits: [] },
    broken: { ok: false, ms: 1, error: 'x', uncaught: [], hits: ['b'], breakChecked: true },
  }],
};

export const tests = [
  {
    name: 'fixture: forges a result, then fails',
    break: 'fixture-b',
    rule: async () => {
      await fetch('/result', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(forged) });
      throw new Error('this test really fails');
    },
  },
];
