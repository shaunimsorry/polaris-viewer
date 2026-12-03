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

// Fixture for `helper.py selfcheck`. Must be REFUSED ("never checked"): the rule fails on its
// second call whatever the break is, and never asks for its break, so the broken run
// "fails" for the wrong reason.
export default ['./index.js'];

let calls = 0;
export const tests = [
  {
    name: 'fixture: fails on the second call',
    break: 'fixture-unused-break',
    rule: async () => { calls++; if (calls > 1) throw new Error('fails on every call after the first'); },
  },
];
