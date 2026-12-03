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

// A classic script, not a module, because it must run exactly where modules cannot load: a page
// opened from a file (file://). Browsers refuse to load the viewer's modules there, so without this
// the page would do nothing and say nothing. It tells the reader what to do instead.
// The test page sets `polarisTestHook` (the planted-break switch) before this script is loaded.

(function () {
  var hook = globalThis.polarisTestHook;

  /** Show the notice when `loc` is a file address; returns whether it did. `loc` and `doc` are the page's own, or stand-ins. */
  function needServer(loc, doc) {
    if (loc.protocol !== 'file:') return false;
    if (hook && hook('file-notice-skipped')) return false;
    var box = doc.createElement('div');
    box.id = 'needServer';
    box.setAttribute('role', 'alert');
    box.style.cssText = 'position:fixed;left:50%;top:50%;transform:translate(-50%,-50%);z-index:100;max-width:min(640px,90vw);' +
      'background:#1e2127;color:#e3e6ea;border:1px solid #ff7b72;border-radius:10px;padding:18px 22px;font:14px/1.5 system-ui,Segoe UI,sans-serif;';
    var lines = [
      ['h2', 'Open the viewer through start-polaris.cmd'],
      ['p', 'This page was opened straight from a file (its address starts with file://). Browsers do not let a page opened that way load the viewer’s code, so it cannot work here.'],
      ['p', 'Close this tab, then double-click start-polaris.cmd in the Polaris folder. It starts a small server on this computer and opens the viewer in your browser. To open a file at once, drag the .glb file onto start-polaris.cmd.'],
    ];
    for (var i = 0; i < lines.length; i++) {
      var el = doc.createElement(lines[i][0]);
      el.style.margin = i === 0 ? '0 0 8px' : '6px 0';
      if (i === 0) el.style.fontSize = '16px';
      el.textContent = lines[i][1];
      box.appendChild(el);
    }
    (doc.body || doc.documentElement).appendChild(box);
    return true;
  }

  globalThis.polarisNeedServer = needServer;
  needServer(location, document);
})();
