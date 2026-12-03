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

// Fixture for `helper.py selfcheck`. The rule blocks the page in a tight loop, so the page can
// never report. The helper's own timeout must name this test; also used to kill the helper hard.
export default ['./index.js'];

export const tests = [
  {
    name: 'fixture: busy page',
    break: 'fixture-b',
    rule: () => {
      const end = Date.now() + 3600000;
      while (Date.now() < end) { /* spin */ }
    },
  },
];
