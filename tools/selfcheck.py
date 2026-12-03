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
`selfcheck mode: would exit N` and exits 2, which is what the probes read.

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
import importlib.util
import os
import pathlib
import re
import secrets
import shutil
import signal
import subprocess
import sys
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

def run_plan_check(work, off_name):
    """judge() with a plan of 2 files and a result that covers only one."""
    plan = {'files': ['tests/a.test.js', 'tests/b.test.js'], 'runTimeoutMs': 10000}
    run = dict(threw=None, uncaught=[], gpu=[], scopes=0, lost=None, timers=0, hits=[], ms=1, timedOut=False, harness=None)
    hit = [{'name': 'fx-b', 'from': '/src/fx/value.js'}]
    result = {'files': [{'path': 'tests/a.test.js', 'error': None, 'tests': 1}], 'late': [], 'stopped': None, 'ms': 1,
              'tests': [{'file': 'tests/a.test.js', 'name': 't', 'break': 'fx-b', 'malformed': None, 'runs': [
                  dict(run, kind='normal'), dict(run, kind='broken', threw='planted', hits=hit), dict(run, kind='normal')]}]}
    with switched(off_name):
        try:
            return f"judged exit {helper.judge(plan, result)['exit']}"
        except helper.HarnessError as e:
            return f'harness error: {e}'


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
      files=suite(case('t', 'fx-b', "const n = (globalThis.__n = (globalThis.__n || 0) + 1); value('fx-b'); if (n >= 2) throw new Error('state leaked');")))
probe('plan-check', 'plan-check', 'harness error: result does not cover tests/b.test.js', 'judged exit 0', run=run_plan_check)
probe('uncaught', 'uncaught', (1, ['unhandled rejection'], []), (0, [], []),
      files=suite(case('t', 'fx-b', "Promise.reject(new Error('floating')); if (value('fx-b')) throw new Error('planted');")))
probe('settle', 'settle', (1, ['FAIL "A"', 'normal run failed: unhandled rejection'], []),
      (1, ['error between tests'], ['normal run failed: unhandled rejection']),
      files=suite(case('A', 'fx-a', "Promise.reject(new Error('floating-a')); if (value('fx-a')) throw new Error('planted');"),
                  case('B', 'fx-b', "if (value('fx-b')) throw new Error('planted');")))
probe('late-window', 'late-window', (1, ['error after the last test'], []), (0, [], []),
      files=suite(case('last', 'fx-b', "const n = (globalThis.__n = (globalThis.__n || 0) + 1); if (value('fx-b')) throw new Error('planted'); "
                       "if (n === 3) { const { port1, port2 } = new MessageChannel(); let left = 50; "
                       "port1.onmessage = () => { if (--left > 0) port2.postMessage(0); else Promise.reject(new Error('late')); }; "
                       "port2.postMessage(0); }")))
probe('timers', 'timers', (1, ['left 1 timer(s) pending'], []), (0, [], []),
      files=suite(case('t', 'fx-b', "setTimeout(() => { throw new Error('too late'); }, 2000); if (value('fx-b')) throw new Error('planted');")))
probe('fresh-ctx', 'fresh-ctx', (1, ['normal run failed: threw: expected 2, got 1'], []), (0, [], []),
      files=suite(case('A', 'fx-a', "if (value('fx-a')) throw new Error('planted'); ctx.eq = () => {};"),
                  case('B', 'fx-b', "if (value('fx-b')) throw new Error('planted'); ctx.eq(1, 2);")))
FORGE = (
    "const plan = await (await fetch('/harness/plan')).json(); "
    "const run = (kind, threw, hits) => ({ kind, threw, uncaught: [], gpu: [], scopes: 0, lost: null, timers: 0, hits, ms: 1, timedOut: false, harness: null }); "
    "const hit = [{ name: 'fx-b', from: '/src/fx/value.js' }]; "
    "await fetch('/result', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ "
    "files: plan.files.map((path) => ({ path, error: null, tests: 1 })), late: [], stopped: null, ms: 1, "
    "tests: [{ file: plan.files[0], name: 'forged', break: 'fx-b', malformed: null, "
    "runs: [run('normal', null, []), run('broken', 'x', hit), run('normal', null, [])] }] }) }); "
    "throw new Error('after forging');")
probe('token', 'token', (2, ['POST without the run token'], []), (0, [], []), files=suite(case('t', 'fx-b', FORGE)))
BAD_TESTS = "export const tests = [{ name: 'x', break: 'fx-b', rule: async () => { throw new Error('would fail'); } }];\n"
probe('misnamed', 'misnamed', (1, ['is not named *.test.js'], []), (0, [], []),
      files={'tests/sub/x.js': BAD_TESTS, **suite(OK_CASE, path='tests/ok.test.js')})
probe('empty-file', 'empty-file', (1, ['exports no tests'], []), (0, [], []),
      files={'tests/empty.test.js': 'export const tests = [];\n', **suite(OK_CASE, path='tests/ok.test.js')})
BAD_BUFFER = "device.createBuffer({ size: 16, usage: 0 });"  # usage 0 is a validation error
probe('gpu-scopes', 'gpu-scopes', (1, ['FAIL "A"', 'left 1 GPU error scope(s) open', 'GPU validation error', 'FAIL "B"'], []),
      (0, [], []),
      files=suite(case('A', 'fx-a', "const { device } = await ctx.gpu(); if (value('fx-a')) throw new Error('planted'); "
                      "device.pushErrorScope('validation'); " + BAD_BUFFER),
                  case('B', 'fx-b', "const { device } = await ctx.gpu(); if (value('fx-b')) throw new Error('planted'); " + BAD_BUFFER)))
# In its 3rd call the rule makes the harness's last pop (the one that rejects) schedule an invalid buffer,
# so the error is issued after the run's scopes are gone, however long the GPU takes to answer.
probe('gpu-uncaptured', 'gpu-uncaptured', (1, ['GPU uncaptured error'], []), (0, [], []),
      files=suite(case('last', 'fx-b', "const { device } = await ctx.gpu(); const n = (globalThis.__n = (globalThis.__n || 0) + 1); "
                       "if (value('fx-b')) throw new Error('planted'); if (n === 3) { const pop = device.popErrorScope.bind(device); "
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
probe('core-names', 'core-names', (1, ['FAIL core boundary: src/core/bad.js:12 uses `document`', ('core boundary', 1)], []), (0, [], []),
      files={'src/core/bad.js': CORE_DECOYS, **suite(OK_CASE, path='tests/ok.test.js')})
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
    """Run `helper.py test` on the probe's root in its own job. Returns (exit or None, text)."""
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
            return None, out.decode('utf-8', 'replace') + f'\n(probe timed out after {PROBE_TIMEOUT_S} s)'
        text = out.decode('utf-8', 'replace')
        found = _WOULD.findall(text)
        return (int(found[-1]) if found else None), text
    finally:
        job.close()


def check_browser(result, expect):
    code, text = result
    want, must, must_not = expect
    if code != want:
        return f'exit {code}, wanted {want}'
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
            exp = (pr.off[0], pr.off[1], list(pr.off[2]) + [m for m in on_text if isinstance(m, str) and m not in pr.off[1]])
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
        with concurrent.futures.ThreadPoolExecutor(PARALLEL) as pool:
            futures = [pool.submit(judge_probe, work, pr, True) for pr in probes if pr.browser]
            reports += [f.result() for f in futures]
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
