# Copyright 2026 Shaun Ansari
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Polaris selfcheck: prove that every guard of the test harness matters.

    python -I tools/selfcheck.py [--only ID[,ID...]]

Each guard has one switch (helper.SWITCHES) and exactly one probe here. A probe is
proven only when
  A. with the fix on, its outcome equals the declared `on` outcome exactly, and
  B. with only its own switch off, its outcome equals the declared `off` outcome
     exactly, and the `on` reason text is absent (phase B runs only if A matched).
Something else going wrong never counts. The switches are set only through the
environment (helper.OFF_VAR); any helper process with a switch set prints
`selfcheck mode: would exit N` and exits 2. The probes read N from the text and also
check the real exit code: it must be 2, except in the one probe (`selfcheck-exit`)
whose job is to show that this holds.

Browser probes build a temporary root from the real tests/runner.html, tests/runner.js
and src/core/testhooks.js plus small fixture files (strings below), and run the real
`helper.py test` on it. In-process probes call helper functions directly. Every child
process is started with helper.spawn() in its own job. The temporary root lives in this
process's own polaris-harness-<hex> folder.

Exit codes: 0 every switch proven and every phase A matched; 1 not; 2 harness error.
"""

import argparse
import concurrent.futures
import contextlib
import http.client
import io
import importlib.util
import os
import pathlib
import re
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time

TOOLS = pathlib.Path(__file__).resolve().parent
REPO = TOOLS.parent
PROBE_TIMEOUT_S = 120
PARALLEL = 3  # the GPU is shared with other people's work on this machine

_spec = importlib.util.spec_from_file_location('polaris_helper', TOOLS / 'helper.py')
helper = importlib.util.module_from_spec(_spec)
sys.modules['polaris_helper'] = helper
_spec.loader.exec_module(helper)

BASE_ENV = {k: v for k, v in os.environ.items() if k not in (helper.OFF_VAR, helper.ROOT_VAR)}
say = helper.say


# ------------------------------------------------------------------- fixtures
#
# Small strings, written into a temporary root. `src/fx/value.js` gives a fixture a
# legitimate break check from code under src/.

VALUE_JS = "import { isBroken } from '../core/testhooks.js';\nexport const value = (n) => (isBroken(n) ? 1 : 0);\n"
HEAD = "import { value } from '../src/fx/value.js';\nimport { isBroken } from '../src/core/testhooks.js';\n"


def suite(*tests, path='tests/a.test.js', head=HEAD):
    """One test file: `tests` are object literals as text."""
    return {path: head + 'export const tests = [\n' + ',\n'.join(tests) + '\n];\n'}


def case(name, brk, body):
    return f"{{ name: {name!r}, break: {brk!r}, rule: async (ctx) => {{ {body} }} }}"


OK_CASE = case('ok', 'fx-b', "if (value('fx-b')) throw new Error('planted');")

# ------------------------------------------------------------------- the probes
#
# Browser probe: on/off = (exit code, [text that must appear], [text that must not appear]).
# In-process probe: on/off = the exact outcome string returned by its run function.


class Probe:
    def __init__(self, id, switch, on, off=None, files=None, args=(), run=None, note=''):
        self.id, self.switch, self.on, self.off = id, switch, on, off
        self.files, self.args, self.run, self.note = files or {}, list(args), run, note

    @property
    def browser(self):
        return self.run is None


PROBES = []


def probe(*a, **k):
    PROBES.append(Probe(*a, **k))


# ----------------------------------------------------------- in-process probes

@contextlib.contextmanager
def switched(off_name):
    """Set the environment switch in this process around an in-process call, then clear it."""
    if off_name:
        os.environ[helper.OFF_VAR] = off_name
    try:
        yield
    finally:
        os.environ.pop(helper.OFF_VAR, None)


def run_sweep_dead(work, off_name):
    """A dead polaris-harness folder (no job of its name) is removed or kept."""
    folder = os.path.join(work.path, 'sweep', 'polaris-harness-' + secrets.token_hex(8))
    os.makedirs(folder)
    with switched(off_name):
        helper.sweep(os.path.dirname(folder))
    return 'removed' if not os.path.exists(folder) else 'kept'


def run_sweep_owner(work, off_name):
    """A folder whose named job is held open is kept or removed."""
    name = 'polaris-harness-' + secrets.token_hex(8)
    folder = os.path.join(work.path, 'sweep-owner', name)
    os.makedirs(folder)
    owner = helper.Job('Local\\' + name)
    try:
        with switched(off_name):
            helper.sweep(os.path.dirname(folder))
    finally:
        owner.close()
    return 'removed' if not os.path.exists(folder) else 'kept'


def http_get(port, path, headers=None):
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=20)
    try:
        conn.request('GET', path, headers=headers or {})
        r = conn.getresponse()
        return r.status, r.read()
    finally:
        conn.close()


def make_root(work, name, files):
    root = os.path.join(work.path, 'roots', name)
    for rel, text in files.items():
        dest = os.path.join(root, *rel.split('/'))
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        with open(dest, 'w', encoding='utf-8', newline='\n') as f:
            f.write(text)
    return root


def make_junction(link, target):
    """mklink /J through the same job-wrapped spawn as every other child process."""
    job = helper.Job()
    try:
        proc = helper.spawn(['cmd', '/c', 'mklink', '/J', link, target], job, stdin=subprocess.DEVNULL,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if proc.wait(timeout=30) != 0:
            raise helper.HarnessError('mklink /J failed')
    finally:
        job.close()


def serve_and_get(root, requests, off_name, **serve_args):
    """Serve `root` in this process, make the requests with the switch set, return the statuses."""
    server, port = helper.serve_root(root, **serve_args)
    try:
        with switched(off_name):
            return [http_get(port, *r) for r in requests]
    finally:
        server.shutdown()
        server.server_close()


def run_top_folder(work, off_name):
    """/team and /TESTDATA are outside src/ and tests/: refused, or served."""
    root = make_root(work, 'top-folder', {'src/a.txt': 'a', 'team/x.txt': 'secret', 'testdata/x.txt': 'secret'})
    got = serve_and_get(root, [('/team/x.txt',), ('/TESTDATA/x.txt',)], off_name)
    return ' '.join(str(status) for status, _ in got)


def run_realpath(work, off_name):
    """src/link is a junction to team/: the real path is outside src/, so refused, or served."""
    root = make_root(work, 'realpath-' + (off_name or 'on'), {'src/a.txt': 'a', 'team/x.txt': 'secret'})
    make_junction(os.path.join(root, 'src', 'link'), os.path.join(root, 'team'))
    got = serve_and_get(root, [('/src/link/x.txt',)], off_name)
    return str(got[0][0])


def run_file(work, off_name):
    """Control: one explicit file at /file with Range, while /testdata stays refused."""
    big = os.path.join(work.path, 'big.bin')
    with open(big, 'wb') as f:
        f.write(bytes(range(256)) * 4)
    root = make_root(work, 'file', {'src/a.txt': 'a', 'testdata/x': 'secret'})
    got = serve_and_get(root, [('/file',), ('/file', {'Range': 'bytes=10-19'}), ('/testdata/x',)], off_name,
                        file_map={'/file': big})
    return f'{got[0][0]} {len(got[0][1])} {got[1][0]} {len(got[1][1])} {got[2][0]}'


def run_job(work, off_name):
    """The helper (busy suite) runs inside a probe job; kill it by handle; does its Chrome die?"""
    root = assemble(work, 'job', 'x', FIXTURES['busy'])
    env = dict(BASE_ENV, **{helper.ROOT_VAR: root})
    if off_name:
        env[helper.OFF_VAR] = off_name  # for the child only: our own spawn() must keep its job
    job = helper.Job()
    try:
        proc = helper.spawn([sys.executable, '-I', str(helper.HELPER), 'test'], job, env=env,
                            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        deadline = time.perf_counter() + 30
        while job.active() < 3 and time.perf_counter() < deadline and proc.poll() is None:
            time.sleep(0.05)
        if job.active() < 3:
            return 'no chrome'
        time.sleep(1.5)
        proc.kill()  # TerminateProcess through our own handle: the helper cannot clean up
        proc.wait(timeout=10)
        deadline = time.perf_counter() + 5
        while job.active() > 0 and time.perf_counter() < deadline:
            time.sleep(0.05)
        left = job.active()
        job.terminate()
        return 'emptied' if left == 0 else 'remain'
    finally:
        job.close()


FIXTURES = {
    'busy': suite(case('busy', 'fx-b', "if (value('fx-b')) throw new Error('planted'); for (;;) {}")),
    'pass': suite(OK_CASE),
    'fail': suite(case('plain failure', 'fx-b', "if (value('fx-b')) throw new Error('planted'); throw new Error('plain failure');")),
}

def fake_result(announced):
    """A result with one passing test in tests/a.test.js, whose file announced `announced` tests."""
    run = dict(threw=None, uncaught=[], gpu=[], scopes=0, lost=None, timers=0, hits=[], ms=1, timedOut=False, harness=None)
    hit = [{'name': 'fx-b', 'from': '/src/fx/value.js'}]
    return {'files': [{'path': 'tests/a.test.js', 'error': None, 'tests': announced}], 'late': [], 'stopped': None, 'ms': 1,
            'tests': [{'file': 'tests/a.test.js', 'name': 't', 'break': 'fx-b', 'malformed': None, 'runs': [
                dict(run, kind='normal'), dict(run, kind='normal'), dict(run, kind='broken', threw='planted', hits=hit),
                dict(run, kind='normal')]}]}


def judged(off_name, plan, result):
    with switched(off_name):
        try:
            return f"judged exit {helper.judge(plan, result)['exit']}"
        except helper.HarnessError as e:
            return f'harness error: {e}'


def run_plan_check(work, off_name):
    """judge() with a plan of 2 files and a result that covers only one."""
    plan = {'files': ['tests/a.test.js', 'tests/b.test.js'], 'runTimeoutMs': 10000, 'filter': ''}
    return judged(off_name, plan, fake_result(1))


def run_not_run(work, off_name):
    """judge() with a file that announced 2 tests, of which only 1 ran, and no filter."""
    plan = {'files': ['tests/a.test.js'], 'runTimeoutMs': 10000, 'filter': ''}
    return judged(off_name, plan, fake_result(2))


def run_serve_dirs(work, off_name):
    """`serve` policy: the viewer pages and src/ are served; tests/, team/ and other root files are not."""
    root = make_root(work, 'serve-' + (off_name or 'on'), {
        'index.html': 'i', 'stats.html': 's', 'src/a.txt': 'a', 'tests/x': 't', 'team/x': 'secret', 'README.md': 'r'})
    with switched(off_name):  # the policy is chosen when the server starts
        server, port = helper.start_serve(root)
    try:
        paths = ['/', '/index.html', '/stats.html', '/src/a.txt', '/tests/x', '/team/x', '/README.md']
        return ' '.join(str(http_get(port, p)[0]) for p in paths)
    finally:
        server.shutdown()
        server.server_close()


BOTH = {'chrome': r'\\host\fake\chrome.exe', 'edge': r'\\host\fake\msedge.exe'}


def busy_ports(count):
    """Occupy `count` consecutive local ports the way any ordinary Python web server does.

    Returns (base, holders) where base .. base+count-1 are busy and base+count is free, or raises.
    """
    for _ in range(200):
        base = 20000 + secrets.randbelow(30000)
        holders = []
        try:
            for p in range(base, base + count):
                holders.append(helper.ThreadingHTTPServer(('127.0.0.1', p), helper.BaseHTTPRequestHandler))  # standard class: asks for address reuse
            with socket.socket() as probe_sock:  # the port after the block must be free for the fallback
                probe_sock.bind(('127.0.0.1', base + count))
            return base, holders
        except OSError:
            for h in holders:
                h.server_close()
    raise helper.HarnessError('no block of free local ports found')


def run_port_exclusive(work, off_name):
    """A second server asks for a port that another server already holds: refused, or does it share it?"""
    root = make_root(work, 'port-excl-' + (off_name or 'on'), {'index.html': 'i'})
    base, holders = busy_ports(1)
    second = None
    try:
        with switched(off_name):
            try:
                second, _ = helper.start_serve(root, None, base)
                return 'shared'
            except OSError:
                return 'refused'
    finally:
        if second is not None:
            second.shutdown()
            second.server_close()
        for h in holders:
            h.server_close()


def run_fallback(work, off_name, busy, tries=helper.PORT_TRIES):
    """Ask for a port whose first `busy` neighbours are held: which port did `serve` get?"""
    root = make_root(work, f'fallback-{busy}-{off_name or "on"}', {'index.html': 'i'})
    base, holders = busy_ports(busy)
    got = None
    try:
        with switched(off_name):
            try:
                got, actual, tried = helper.start_serve_fallback(lambda p: helper.start_serve(root, None, p), base, tries)
            except OSError:
                return 'error'
            if actual in range(base, base + busy + 1):
                return f'next +{actual - base} after {len(tried)} busy'
            return 'random' if actual > 0 else 'port 0'
    finally:
        if got is not None:
            got.shutdown()
            got.server_close()
        for h in holders:
            h.server_close()


def run_port_next(work, off_name):
    return run_fallback(work, off_name, 2)


def run_port_random(work, off_name):
    return run_fallback(work, off_name, 3, tries=3)


def pick(pref, off_name, installed=BOTH):
    with switched(off_name):
        return helper.choose_browser(pref, lambda n: installed.get(n))[0]


def run_browser_order(work, off_name):
    return pick('auto', off_name)


def run_browser_switch(work, off_name):
    return pick('edge', off_name)


def run_browser_default(work, off_name):
    return pick('default', off_name)


def run_browser_none(work, off_name):
    """Control: nothing installed, so every choice but a missing named browser is the default browser."""
    return ' '.join(pick(p, off_name, {}) for p in helper.BROWSER_CHOICES)


def run_browser_only_edge(work, off_name):
    """Control: only Edge installed: auto finds it; asking for Chrome falls back to the default browser."""
    only = {'edge': BOTH['edge']}
    return f"{pick('auto', off_name, only)} {pick('chrome', off_name, only)}"


def run_browser_registry(work, off_name):
    """No standard place has the browser; App Paths names it (and the file exists)."""
    reg = BOTH['chrome']
    with switched(off_name):
        found = helper.find_browser('chrome', env={}, isfile=lambda p: p == reg, registry=lambda exe: reg)
    return 'found' if found == reg else 'missing'


def run_browser_standard(work, off_name):
    """Control: a browser in a standard place is found, in the order Program Files, x86, LocalAppData; a registry path that is not a file is ignored."""
    pf = r'\\host\pf'
    want = pf + r'\Google\Chrome\Application\chrome.exe'
    env = {'ProgramFiles': pf, 'LocalAppData': r'\\host\local'}
    got = helper.find_browser('chrome', env=env, isfile=lambda p: p == want, registry=lambda exe: None)
    ghost = helper.find_browser('edge', env={}, isfile=lambda p: False, registry=lambda exe: r'\\host\gone\msedge.exe')
    return f'{"found" if got == want else "missing"} {ghost}'


def run_serve_session(work, off_name, no_open, browser='auto', installed=BOTH):
    """serve_session with a recording opener: what was opened, and what did it print?"""
    root = make_root(work, 'session-' + (off_name or 'on'), {'index.html': 'i'})
    opened = []
    out = io.StringIO()
    old_sigint = signal.getsignal(signal.SIGINT)  # serve_session ends by ignoring Ctrl-C, as a one-shot command does
    try:
        with switched(off_name), contextlib.redirect_stdout(out):
            helper.serve_session(root, None, 0, browser, no_open,
                                 opener=lambda path, url: opened.append((path, url)) or True,
                                 find=lambda n: installed.get(n), wait=lambda: None)
    finally:
        signal.signal(signal.SIGINT, old_sigint)
    return opened, out.getvalue()


def run_serve_open(work, off_name):
    opened, _ = run_serve_session(work, off_name, True)
    return f'opened {len(opened)}'


def run_serve_open_control(work, off_name):
    """Control: without --no-open the opener gets Chrome's path and the printed 127.0.0.1 address once; the line is printed."""
    opened, text = run_serve_session(work, off_name, False)
    if len(opened) != 1:
        return f'opened {len(opened)}'
    path, url = opened[0]
    m = re.fullmatch(r'http://127\.0\.0\.1:(\d+)/', url)
    said = f'Polaris is running at {url} - close this window to stop' in text
    return f'{"chrome" if path == BOTH["chrome"] else path} {"local" if m else url} {"said" if said else "silent"}'


def run_serve_default_open(work, off_name):
    """Control: no Chrome or Edge installed: the opener gets no path (the default browser) and the page says what is needed."""
    opened, text = run_serve_session(work, off_name, False, installed={})
    return f'{[p for p, _ in opened]} {"warned" if "WebGPU browser" in text else "silent"}'


def run_serve_local_only(work, off_name):
    """Control: `serve` listens on 127.0.0.1 only."""
    root = make_root(work, 'local-' + (off_name or 'on'), {'index.html': 'i'})
    server, port = helper.start_serve(root)
    try:
        return server.server_address[0]
    finally:
        server.shutdown()
        server.server_close()


def run_pool(tasks, parallel):
    """Run callables on a thread pool; results in order. On Ctrl-C the queued tasks are dropped."""
    pool = concurrent.futures.ThreadPoolExecutor(parallel)
    try:
        futures = [pool.submit(t) for t in tasks]
        return [fut.result() for fut in futures]
    except KeyboardInterrupt:
        pool.shutdown(wait=True, cancel_futures=not helper.off('cancel-futures'))
        raise
    finally:
        pool.shutdown(wait=True)


def run_cancel(work, off_name):
    """Task 1 raises Ctrl-C on a 1-thread pool while task 2 runs: is task 3 dropped or does it still start?"""
    started, release = [], threading.Event()

    def interrupt():
        raise KeyboardInterrupt

    def later(n):
        started.append(n)
        release.wait(10)

    timer = threading.Timer(0.5, release.set)
    timer.start()
    try:
        with switched(off_name):
            try:
                run_pool([interrupt, lambda: later(2), lambda: later(3)], 1)
            except KeyboardInterrupt:
                pass
    finally:
        release.set()
        timer.cancel()
    return 'dropped' if 3 not in started else 'drained'


probe('top-folder', 'top-folder', '403 403', '200 200', run=run_top_folder)
probe('realpath', 'realpath', '403', '200', run=run_realpath)
probe('file', None, '200 1024 206 10 403', run=run_file, note='control: /file is served with Range; /testdata is not')
probe('job', 'job', 'emptied', 'remain', run=run_job)
probe('sweep', 'sweep', 'removed', 'kept', run=run_sweep_dead)
probe('sweep-owner', 'sweep-owner', 'kept', 'removed', run=run_sweep_owner)
probe('must-fail', 'must-fail', (1, ['cannot fail: the rule passed with break "fx-b" on'], []), (0, [], []),
      files=suite(case('t', 'fx-b', "value('fx-b');")))
probe('src-hit', 'src-hit', (1, ['was not checked by code under src/'], []), (0, [], []),
      files=suite(case('t', 'fx-b', "if (isBroken('fx-b')) throw new Error('planted');")))
probe('normal-again', 'normal-again', (1, ['normal run after the broken run failed'], []), (0, [], []),
      files=suite(case('t', 'fx-b', "const n = (globalThis.__n = (globalThis.__n || 0) + 1); if (value('fx-b')) throw new Error('planted'); "
                       "if (n >= 3) throw new Error('state leaked');")))
# Runs are N1, N2, B, N3: the 2nd call is the second normal run, the 4th the one after the break.
probe('normal-twice', 'normal-twice', (1, ['second normal run failed: threw: second call'], []), (0, [], []),
      files=suite(case('t', 'fx-b', "const n = (globalThis.__n = (globalThis.__n || 0) + 1); if (value('fx-b')) throw new Error('planted'); "
                       "if (n === 2) throw new Error('second call');")))
probe('plan-check', 'plan-check', 'harness error: result does not cover tests/b.test.js', 'judged exit 0', run=run_plan_check)
probe('not-run', 'not-run', 'judged exit 1', 'judged exit 0', run=run_not_run)
probe('serve-dirs', 'serve-dirs', '200 200 200 200 403 403 403', '200 403 403 200 200 403 403', run=run_serve_dirs)
probe('port-exclusive', 'port-exclusive', 'refused', 'shared', run=run_port_exclusive)
probe('port-fallback', 'port-fallback', 'next +2 after 2 busy', 'random', run=run_port_next)
probe('port-random', 'port-random', 'random', 'error', run=run_port_random)
probe('browser-order', 'browser-order', 'chrome', 'edge', run=run_browser_order)
probe('browser-switch', 'browser-switch', 'edge', 'chrome', run=run_browser_switch)
probe('browser-default', 'browser-default', 'default', 'chrome', run=run_browser_default)
probe('browser-registry', 'browser-registry', 'found', 'missing', run=run_browser_registry)
probe('serve-open', 'serve-open', 'opened 0', 'opened 1', run=run_serve_open)
probe('browser-none', None, 'default default default default', run=run_browser_none,
      note='control: nothing installed gives the default browser, also for a named one')
probe('browser-only-edge', None, 'edge default', run=run_browser_only_edge,
      note='control: only Edge installed')
probe('browser-standard', None, 'found None', run=run_browser_standard,
      note='control: standard places, and a registry path that is not a file is ignored')
probe('serve-open-control', None, 'chrome local said', run=run_serve_open_control,
      note='control: Chrome opened once on the printed 127.0.0.1 address')
probe('serve-default-open', None, '[None] warned', run=run_serve_default_open,
      note='control: no Chrome or Edge: the default browser, with a hint')
probe('serve-local-only', None, '127.0.0.1', run=run_serve_local_only, note='control: loopback only')
probe('cancel-futures', 'cancel-futures', 'dropped', 'drained', run=run_cancel)
# Both listeners are proven: an error (queueMicrotask) and a rejection. Losing either one fails phase A.
probe('uncaught', 'uncaught',
      (1, ['uncaught error: Uncaught Error: floating-error', 'unhandled rejection: floating-rejection'], []), (0, [], []),
      files=suite(case('t', 'fx-b', "queueMicrotask(() => { throw new Error('floating-error'); }); "
                       "Promise.reject(new Error('floating-rejection')); if (value('fx-b')) throw new Error('planted');")))
probe('settle', 'settle', (1, ['FAIL "A"', 'normal run failed: unhandled rejection'], []),
      (1, ['error between tests'], ['normal run failed: unhandled rejection']),
      files=suite(case('A', 'fx-a', "Promise.reject(new Error('floating-a')); if (value('fx-a')) throw new Error('planted');"),
                  case('B', 'fx-b', "if (value('fx-b')) throw new Error('planted');")))
probe('late-window', 'late-window', (1, ['error after the last test'], []), (0, [], []),
      files=suite(case('last', 'fx-b', "const n = (globalThis.__n = (globalThis.__n || 0) + 1); if (value('fx-b')) throw new Error('planted'); "
                       "if (n === 4) { const { port1, port2 } = new MessageChannel(); let left = 50; "
                       "port1.onmessage = () => { if (--left > 0) port2.postMessage(0); else Promise.reject(new Error('late')); }; "
                       "port2.postMessage(0); }")))
# One timeout, one interval and a self-rescheduling animation frame: all three kinds must be counted.
probe('timers', 'timers', (1, ['normal run failed: left 3 timer(s) pending'], []), (0, [], []),
      files=suite(case('t', 'fx-b', "setTimeout(() => { throw new Error('too late'); }, 2000); "
                       "setInterval(() => { throw new Error('too late'); }, 2000); "
                       "const loop = () => requestAnimationFrame(loop); loop(); if (value('fx-b')) throw new Error('planted');")))
# A promise chain that outlives the rule creates its timer after the rule has settled.
probe('timers-late', 'timers-late', (1, ['normal run failed: left 1 timer(s) pending'], []), (0, [], []),
      files=suite(case('t', 'fx-b', "if (value('fx-b')) throw new Error('planted'); "
                       "(async () => { for (let i = 0; i < 50; i++) await null; setTimeout(() => { throw new Error('late timer'); }, 3000); })();")))
# With the freeze, A cannot even assign to ctx; without it B still gets a clean ctx per run, so A's text is the proof.
probe('fresh-ctx', 'fresh-ctx',
      (1, ['FAIL "A"', "threw: TypeError: Cannot assign to read only property 'eq'", 'normal run failed: threw: expected 2, got 1'], []),
      (0, [], []),
      files=suite(case('A', 'fx-a', "if (value('fx-a')) throw new Error('planted'); ctx.eq = () => {};"),
                  case('B', 'fx-b', "if (value('fx-b')) throw new Error('planted'); ctx.eq(1, 2);")))
FORGE = (
    "const plan = await (await fetch('/harness/plan')).json(); "
    "const run = (kind, threw, hits) => ({ kind, threw, uncaught: [], gpu: [], scopes: 0, lost: null, timers: 0, hits, ms: 1, timedOut: false, harness: null }); "
    "const hit = [{ name: 'fx-b', from: '/src/fx/value.js' }]; "
    "await fetch('/result', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ "
    "files: plan.files.map((path) => ({ path, error: null, tests: 1 })), late: [], stopped: null, ms: 1, "
    "tests: [{ file: plan.files[0], name: 'forged', break: 'fx-b', malformed: null, "
    "runs: [run('normal', null, []), run('normal', null, []), run('broken', 'x', hit), run('normal', null, [])] }] }) }); "
    "throw new Error('after forging');")
probe('token', 'token', (2, ['POST without the run token'], []), (0, [], []), files=suite(case('t', 'fx-b', FORGE)))
BAD_TESTS = "export const tests = [{ name: 'x', break: 'fx-b', rule: async () => { throw new Error('would fail'); } }];\n"
probe('misnamed', 'misnamed', (1, [('is not named *.test.js', 2), 'tests/sub/x.js exports', 'src/y.mjs exports'], []), (0, [], []),
      files={'tests/sub/x.js': BAD_TESTS, 'src/y.mjs': BAD_TESTS, **suite(OK_CASE, path='tests/ok.test.js')})
PLAIN_FAIL = case('plain failure', 'fx-b', "if (value('fx-b')) throw new Error('planted'); throw new Error('plain failure');")
probe('discover-mjs', 'discover-mjs', (1, ['normal run failed: threw: plain failure'], []), (0, [], []),
      files={**suite(PLAIN_FAIL, path='tests/m.test.mjs'), **suite(OK_CASE, path='tests/ok.test.js')})
probe('src-tests', 'src-tests', (1, ['src/x.test.js: test files belong in tests/'], []), (0, [], []),
      files={'src/x.test.js': 'export const tests = [];\n', **suite(OK_CASE, path='tests/ok.test.js')})
probe('selftest-file', 'selftest-file', (1, ['was not checked by code under src/'], ['(self-test exemption)']),
      (0, ['(self-test exemption)'], []),
      files=suite(case('copy', 'selftest-near-accepts-all', "if (isBroken('selftest-near-accepts-all')) throw new Error('planted');"),
                  path='tests/copy.test.js'))
probe('empty-file', 'empty-file', (1, ['exports no tests'], []), (0, [], []),
      files={'tests/empty.test.js': 'export const tests = [];\n', **suite(OK_CASE, path='tests/ok.test.js')})
BAD_BUFFER = "device.createBuffer({ size: 16, usage: 0 });"  # usage 0 is a validation error
# A device the test makes and destroys itself, after an invalid call, leaves the live set before the run ends.
DESTROY_OWN = ("if (value('fx-b')) throw new Error('planted'); const adapter = await navigator.gpu.requestAdapter(); "
               "const d = await adapter.requestDevice(); d.createBuffer({ size: 16, usage: 0 }); d.destroy();")
probe('gpu-scopes', 'gpu-scopes', (1, ['FAIL "A"', 'left 1 GPU error scope(s) open', 'GPU validation error', 'FAIL "B"'], []),
      (0, [], []),
      files=suite(case('A', 'fx-a', "const { device } = await ctx.gpu(); if (value('fx-a')) throw new Error('planted'); "
                      "device.pushErrorScope('validation'); " + BAD_BUFFER),
                  case('B', 'fx-b', "const { device } = await ctx.gpu(); if (value('fx-b')) throw new Error('planted'); " + BAD_BUFFER)))
probe('gpu-destroy', 'gpu-destroy', (1, ['normal run failed: GPU validation error'], []), (0, [], []),
      files=suite(case('own', 'fx-b', DESTROY_OWN)))
# In its 4th call (the run after the break) the rule makes the harness's last pop (the one that rejects) schedule an invalid buffer,
# so the error is issued after the run's scopes are gone, however long the GPU takes to answer.
probe('gpu-uncaptured', 'gpu-uncaptured', (1, ['GPU uncaptured error'], []), (0, [], []),
      files=suite(case('last', 'fx-b', "const { device } = await ctx.gpu(); const n = (globalThis.__n = (globalThis.__n || 0) + 1); "
                       "if (value('fx-b')) throw new Error('planted'); if (n === 4) { const pop = device.popErrorScope.bind(device); "
                       "device.popErrorScope = () => pop().catch((e) => { const { port1, port2 } = new MessageChannel(); "
                       "port1.onmessage = () => { " + BAD_BUFFER + " }; port2.postMessage(0); throw e; }); }")))
probe('device-lost', 'device-lost', (1, ['GPU device lost'], []), (0, [], []),
      files=suite(case('t', 'fx-b', "const { device } = await ctx.gpu(); if (value('fx-b')) throw new Error('planted'); device.destroy();")))
# Decoys that a name search would flag but a tokenizer must not (one real use, on line 12).
CORE_DECOYS = '\n'.join([
    "// document.title in a comment",
    "/* window.open() in a block comment */",
    "const a = 'fetch(url)';",
    'const b = "navigator.gpu";',
    "const c = `Blob text ${1 + 1} location`;",
    "const d = /'document'/.test('x');",
    "const e = /window\\/[fetch]+/g;",
    "const hit = { location: 1 }; const f = hit.location;",
    "const g = 8 / 2 / 1;",
    "const h = a.document;",
    "export const ok = [a, b, c, d, e, f, g, h];",
    "export const bad = document.title;",
]) + '\n'
# One real use of every name added in the last round, one per line, and decoys of the same names after a dot.
CORE_NEW = [  # (expression, the name the helper must report)
    ('File', 'File'), ('FileReader', 'FileReader'), ('FileSystemHandle', 'FileSystemHandle'), ('HTMLElement', 'HTMLElement'),
    ('DOMParser', 'DOMParser'), ('URL.createObjectURL', 'URL'), ('sessionStorage', 'sessionStorage'),
    ('addEventListener', 'addEventListener'), ('removeEventListener', 'removeEventListener'),
    ('devicePixelRatio', 'devicePixelRatio'), ('innerWidth', 'innerWidth'), ('innerHeight', 'innerHeight'),
    ('matchMedia', 'matchMedia'), ('requestIdleCallback', 'requestIdleCallback'), ('WebSocket', 'WebSocket'),
    ('Request', 'Request'), ('EventSource', 'EventSource'), ('caches', 'caches'), ('alert', 'alert'),
    ('confirm', 'confirm'), ('prompt', 'prompt'), ('ImageBitmap', 'ImageBitmap'), ('this.document', 'document'),
    ("Function('return this')", 'Function'),
]
CORE_MORE = '\n'.join(['export const d1 = Function.prototype, d2 = obj.URL, d3 = this.name;']
                      + [f'export const v{i} = {expr};' for i, (expr, _) in enumerate(CORE_NEW)]) + '\n'
# The tokenizer must not take `i++ / 2; ... /` or `if (k) /'/` for the start of a regex or string (code would hide),
# and must still take `while (k) /document/` for a regex and `(1 + 2) / 3 / 4` for divisions.
CORE_TOK = '\n'.join([
    "let i = 0, k = 1, a = 'x';",
    "export const t1 = i++ / 2; export const t2 = document.title / 3;",
    "if (k) /'/.test(a); export const t3 = window.name; export const t4 = 'x';",
    "export const t5 = i-- / 2; export const t6 = navigator.gpu / 3;",
    "while (k) /document/.test(a); for (;;) /fetch/g.test(a);",
    "export const t7 = (1 + 2) / 3 / 4, t8 = a / 2 / 3;",
]) + '\n'
CORE_EXPECT = (['FAIL core boundary: src/core/bad.js:12 uses `document`']
               + [f'src/core/more.js:{i + 2} uses `{name}`' for i, (_, name) in enumerate(CORE_NEW)]
               + ['src/core/tok.js:2 uses `document`', 'src/core/tok.js:3 uses `window`', 'src/core/tok.js:4 uses `navigator`',
                  ('core boundary', 1 + len(CORE_NEW) + 3)])
probe('core-names', 'core-names', (1, CORE_EXPECT, []), (0, [], []),
      files={'src/core/bad.js': CORE_DECOYS, 'src/core/more.js': CORE_MORE, 'src/core/tok.js': CORE_TOK,
             **suite(OK_CASE, path='tests/ok.test.js')})
probe('core-mjs', 'core-mjs', (1, ['src/core/m.mjs:1 uses `document`'], []), (0, [], []),
      files={'src/core/m.mjs': 'export const bad = document.title;\n', **suite(OK_CASE, path='tests/ok.test.js')})
# The page may fetch only from its own origin. 127.0.0.1:9 is another origin, so a policy violation event is
# the proof (no real network is touched). Without the policy the rule's own assertion fails.
CSP_RULE = ("if (value('fx-b')) throw new Error('planted'); let blocked = false; "
            "const seen = () => { blocked = true; }; document.addEventListener('securitypolicyviolation', seen); "
            "try { await fetch('http://127.0.0.1:9/x'); } catch { } "
            "await new Promise((resolve) => setTimeout(resolve, 50)); "
            "document.removeEventListener('securitypolicyviolation', seen); "
            "ctx.assert(blocked, 'CSP did not block a request to another origin');")
probe('csp', 'csp', (0, [], []), (1, ['normal run failed: threw: CSP did not block a request to another origin'], []),
      files=suite(case('t', 'fx-b', CSP_RULE)))
# A leaked switch must never give exit 0: the real exit code is 2 even for a suite that passes.
probe('selfcheck-exit', 'selfcheck-exit', (0, [], []), (0, [], [], 0), files=FIXTURES['pass'])
probe('core-imports', 'core-imports', (1, ['imports ../platform/b.js (outside src/core/)'], []), (0, [], []),
      files={'src/core/a.js': "import { x } from '../platform/b.js';\nexport const y = x;\n", **suite(OK_CASE, path='tests/ok.test.js')})
probe('hang', None, (2, ['timed out after 1000 ms in the normal run', '"hang-rule"'], ['second-test']),
      files=suite(case('hang-rule', 'fx-h', "if (value('fx-h')) throw new Error('planted'); await new Promise(() => {});"),
                  case('second-test', 'fx-b', "if (value('fx-b')) throw new Error('planted');")),
      args=['--run-timeout', '1'], note='diagnostic: a hung rule stops the suite with exit 2')
probe('busy', None, (2, ['last test started: "busy"'], []), files=FIXTURES['busy'], args=['--timeout', '5'],
      note='diagnostic: a page that blocks is named by the helper')
probe('pass', None, (0, [], []), files=FIXTURES['pass'], note='control: a good suite gives 0')
probe('fail', None, (1, ['normal run failed'], []), files=FIXTURES['fail'], note='control: a failing test gives 1')


# ------------------------------------------------------------------- running

def assemble(work, pid, phase, files):
    """A temporary root with the real runner files plus the fixture files. Returns its path."""
    root = os.path.join(work.path, 'roots', f'{pid}-{phase}')
    for rel in ('tests/runner.html', 'tests/runner.js', 'src/core/testhooks.js'):
        dest = os.path.join(root, *rel.split('/'))
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        shutil.copyfile(REPO / rel, dest)
    files = dict(files)
    files.setdefault('src/fx/value.js', VALUE_JS)
    for rel, text in files.items():
        dest = os.path.join(root, *rel.split('/'))
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        with open(dest, 'w', encoding='utf-8', newline='\n') as f:
            f.write(text)
    return root


_WOULD = re.compile(r'selfcheck mode: would exit (\d)')


def run_helper(work, pr, off_name, phase):
    """Run `helper.py test` on the probe's root in its own job. Returns (would-exit or None, text, real exit or None)."""
    root = assemble(work, pr.id, phase, pr.files)
    env = dict(BASE_ENV, **{helper.ROOT_VAR: root})
    if off_name:
        env[helper.OFF_VAR] = off_name
    job = helper.Job()
    try:
        proc = helper.spawn([sys.executable, '-I', str(helper.HELPER), 'test'] + pr.args, job, env=env,
                            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        try:
            out, _ = proc.communicate(timeout=PROBE_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            job.terminate()
            out, _ = proc.communicate()
            return None, out.decode('utf-8', 'replace') + f'\n(probe timed out after {PROBE_TIMEOUT_S} s)', None
        text = out.decode('utf-8', 'replace')
        found = _WOULD.findall(text)
        return (int(found[-1]) if found else None), text, proc.returncode
    finally:
        job.close()


def check_browser(result, expect):
    """expect = (would exit, [text that must appear], [text that must not], real exit code (default 2))."""
    code, text, real = result
    want, must, must_not = expect[:3]
    want_real = expect[3] if len(expect) > 3 else 2
    if code != want:
        return f'exit {code}, wanted {want}'
    if real != want_real:
        return f'real exit code {real}, wanted {want_real}'
    for m in must:  # text, or (text, exact count)
        want_text, want_count = m if isinstance(m, tuple) else (m, None)
        found = text.count(want_text)
        if found == 0 or (want_count is not None and found != want_count):
            return f'output has {found} of {want_text!r}' + (f', wanted {want_count}' if want_count is not None else '')
    for m in must_not:
        if m in text:
            return f'output has {m!r}'
    return None


def judge_probe(work, pr, phase_b_wanted):
    """Run phase A, then (when the probe has a switch and A matched) phase B. Returns a report dict."""
    rep = {'id': pr.id, 'switch': pr.switch, 'a': None, 'b': None}
    if pr.browser:
        rep['a'] = check_browser(run_helper(work, pr, None, 'A'), pr.on)
    else:
        got = pr.run(work, None)
        rep['a'] = None if got == pr.on else f'outcome {got!r}, wanted {pr.on!r}'
    if rep['a'] is None and pr.switch and phase_b_wanted:
        if pr.browser:
            on_text = pr.on[1]
            exp = (pr.off[0], pr.off[1], list(pr.off[2]) + [m for m in on_text if isinstance(m, str) and m not in pr.off[1]]) \
                + tuple(pr.off[3:])
            rep['b'] = check_browser(run_helper(work, pr, pr.switch, 'B'), exp)
        else:
            got = pr.run(work, pr.switch)
            rep['b'] = None if got == pr.off else f'outcome {got!r}, wanted {pr.off!r}'
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser(prog='selfcheck.py', description=__doc__.split('\n')[0])
    ap.add_argument('--only', default=None, help='comma-separated probe ids (skips the coverage check)')
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    if helper.selfcheck_mode():
        say('HARNESS ERROR: a selfcheck variable is set in this shell; unset it first')
        return helper.EXIT_ERROR
    only = set(args.only.split(',')) if args.only else None
    probes = [p for p in PROBES if only is None or p.id in only or p.switch in only]
    if only is not None and not probes:
        say(f'HARNESS ERROR: no probe matches --only {args.only}')
        return helper.EXIT_ERROR
    helper.sweep()
    work = helper.Workdir()
    reports = []
    try:
        # In-process probes first, one at a time: they set the environment switch around a call.
        for pr in (p for p in probes if not p.browser):
            reports.append(judge_probe(work, pr, True))
        reports += run_pool([lambda pr=pr: judge_probe(work, pr, True) for pr in probes if pr.browser], PARALLEL)
    except KeyboardInterrupt:
        say('HARNESS ERROR: interrupted')
        return helper.EXIT_ERROR
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        work.remove()
        work.close()

    by_id = {p.id: p for p in PROBES}
    bad = 0
    proven = 0
    for r in sorted(reports, key=lambda r: [p.id for p in probes].index(r['id'])):
        sw = by_id[r['id']].switch
        if r['a']:
            bad += 1
            say(f"NOT PROVEN {r['id']}: with the fix on: {r['a']}")
        elif sw is None:
            say(f"ok         {r['id']} (control or diagnostic)")
        elif r['b']:
            bad += 1
            say(f"NOT PROVEN {r['id']}: with only '{sw}' off: {r['b']}")
        else:
            proven += 1
            say(f"proven     {r['id']}")
    switches = {p.switch for p in probes if p.switch}
    total = len(switches)
    coverage = ''
    if only is None:
        names = [p.switch for p in PROBES if p.switch]
        missing = sorted(set(helper.SWITCHES) - set(names))
        unknown = sorted(set(names) - set(helper.SWITCHES))
        dup = sorted({n for n in names if names.count(n) > 1})
        for what, items in (('switch without a probe', missing), ('probe with an unknown switch', unknown),
                            ('switch with two probes', dup)):
            if items:
                bad += 1
                say(f'NOT PROVEN coverage: {what}: {", ".join(items)}')
        total = len(helper.SWITCHES)
    else:
        coverage = ' (--only: coverage not checked)'
    say(f'selfcheck: {proven}/{total} switches proven{coverage}; {bad} problem(s); wall {time.perf_counter() - t0:.1f} s')
    return helper.EXIT_FAIL if bad else helper.EXIT_OK


if __name__ == '__main__':
    try:
        sys.exit(main())
    except helper.HarnessError as e:
        say(f'HARNESS ERROR: {e}')
        sys.exit(helper.EXIT_ERROR)
