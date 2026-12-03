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

"""Polaris helper: static server, headless Chrome launcher, result collector.

Python standard library only. Always run it isolated:

    python -I tools/helper.py test [--filter TEXT] [--timeout S] [--run-timeout S]
                                   [--chrome PATH] [--json PATH] [--keep-open]
    python -I tools/helper.py selfcheck [--only CASE]

`test` serves the allow-listed folders of the repository (src/, tests/) on
127.0.0.1 (random port), starts Chrome with its own temporary profile at
tests/runner.html, and waits for the page to POST its JSON result to /result
(one POST, carrying a random per-run token). It judges the per-test entries
itself, prints a summary, and ends Chrome.

Exit codes: 0 every test passed; 1 a test failed; 2 timeout or harness error.

`selfcheck` proves the harness: it runs deliberately bad fixture suites
(tests/fixtures/) and other probes, checks that each is refused, and then
switches each fix off in turn to show the probe is accepted again.

How Chrome is ended: on Windows Chrome is started suspended, put into a job
object with kill-on-close, then resumed. It is stopped with TerminateJobObject.
There is no walk over parent/child PIDs, and nothing is ever killed by name.
If the job object cannot be made, only the Chrome process this helper started
is killed (by handle), and a warning says its children may linger.

Layout, so more subcommands (`still`, `serve`) can be added without a rewrite:
  - serve_root(): the allow-listed static server; a subcommand passes POST routes.
  - Browser: one Chrome process with its own profile; start, kill, clean up.
  - one `cmd_<name>(args)` function per subcommand, registered in main().
"""

import argparse
import concurrent.futures
import contextlib
import hmac
import io
import json
import os
import pathlib
import re
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = pathlib.Path(__file__).resolve().parent.parent
HELPER = pathlib.Path(__file__).resolve()

EXIT_OK, EXIT_FAIL, EXIT_ERROR = 0, 1, 2

DEFAULT_TIMEOUT_S = 300.0
DEFAULT_RUN_TIMEOUT_S = 10.0

ALLOW_DIRS = ('src', 'tests')  # folders served; later: named asset folders
ALLOW_FILES = ()               # root files served, lower-case relative paths

MIME = {
    '.html': 'text/html; charset=utf-8',
    '.js': 'text/javascript; charset=utf-8',
    '.mjs': 'text/javascript; charset=utf-8',
    '.wgsl': 'text/plain; charset=utf-8',
    '.json': 'application/json',
    '.glb': 'model/gltf-binary',
    '.gltf': 'model/gltf+json',
    '.png': 'image/png',
    '.css': 'text/css; charset=utf-8',
    '.svg': 'image/svg+xml',
    '.ico': 'image/x-icon',
    '.txt': 'text/plain; charset=utf-8',
    '.wasm': 'application/wasm',
}

# Harness self-check switches. Each turns one fix off, so `selfcheck` can show that
# the fix is what closes a false-pass path. Set only by `selfcheck` (through the
# hidden --selfcheck-break option of the helper processes it starts).
_HBREAKS = set()


def hbroken(name):
    return name in _HBREAKS


class HarnessError(Exception):
    """Something went wrong in the harness itself (not in a test)."""


def say(text=''):
    """Print ASCII only, so a Windows console code page can never raise."""
    print(str(text).encode('ascii', 'replace').decode('ascii'), flush=True)


def warn(text):
    print('WARNING: ' + str(text).encode('ascii', 'replace').decode('ascii'), file=sys.stderr, flush=True)


# ------------------------------------------------------------ allow-list policy

_BAD_CHARS = re.compile(r'[\x00-\x1f<>:"|?*\\]')
_SHORT_NAME = re.compile(r'~\d')


def _segment_ok(seg):
    """A path segment we are willing to look at: no tricks Windows would normalise."""
    if seg in ('', '.', '..') or seg.startswith('.'):
        return False
    if seg.endswith('.') or seg.endswith(' '):   # Windows drops these: 'a.txt.' is 'a.txt'
        return False
    if _SHORT_NAME.search(seg):                  # 8.3 short names: 'PROGRA~1'
        return False
    return not _BAD_CHARS.search(seg)            # includes ':' (streams, drives), '\\'


def _nc(path):
    return os.path.normcase(path)


def _resolve_legacy(root, url_path):
    """The old, weaker rule (self-check only): anything under root except dot-files."""
    parts = [p for p in urllib.parse.unquote(url_path).split('/') if p]
    for p in parts:
        if p.startswith('.') or '\\' in p or ':' in p:
            return 403, None
    target = pathlib.Path(root).joinpath(*parts)
    if target.is_dir():
        target = target / 'index.html'
    try:
        target = target.resolve()
        target.relative_to(pathlib.Path(root).resolve())
    except (OSError, ValueError):
        return 403, None
    return (200, str(target)) if target.is_file() else (404, None)


def resolve_static(root, allow_dirs, allow_files, url_path):
    """Map a URL path to a real file. Returns (status, path): 200, 403 (refused), 404."""
    if hbroken('allowlist'):
        return _resolve_legacy(root, url_path)
    path = urllib.parse.unquote(url_path)
    if not path.startswith('/') or '::' in path:
        return 403, None
    parts = path.split('/')[1:]
    if not parts or not all(_segment_ok(p) for p in parts):
        return 403, None
    rel = '/'.join(parts).lower()
    first = parts[0].lower()
    root = os.path.realpath(root)
    try:
        target = os.path.realpath(os.path.join(root, *parts))  # follows junctions and symlinks
        if rel in allow_files:
            inside = _nc(target) == _nc(os.path.realpath(os.path.join(root, rel)))
        elif first in allow_dirs and len(parts) > 1:
            base = os.path.realpath(os.path.join(root, first))
            inside = _nc(target).startswith(_nc(base) + os.sep)
        else:
            return 403, None
    except (OSError, ValueError):
        return 403, None
    if not inside:
        return 403, None
    return (200, target) if os.path.isfile(target) else (404, None)


# ---------------------------------------------------------------- static server

def _make_handler(root, posts, allow_dirs, allow_files, idle_timeout, stream_timeout, require_origin):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'
        timeout = idle_timeout  # drops idle keep-alive connections; raised while a file streams

        def log_message(self, *args):
            pass

        def _send(self, status, body=b'', ctype='text/plain; charset=utf-8', extra=(), send_body=True):
            self.send_response(status)
            self.send_header('Content-Type', ctype)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            for k, v in extra:
                self.send_header(k, v)
            self.end_headers()
            if send_body and body:
                self.wfile.write(body)

        def _host_ok(self):
            if hbroken('host-check'):
                return True
            return self.headers.get('Host') == f'127.0.0.1:{self.server.server_address[1]}'

        def _serve_file(self, send_body):
            if not self._host_ok():
                return self._send(403, b'bad host', send_body=send_body)
            url_path = urllib.parse.urlsplit(self.path).path
            status, target = resolve_static(root, allow_dirs, allow_files, url_path)
            if status != 200:
                if status == 404:
                    self.server.misses.append(url_path)
                return self._send(status, b'refused' if status == 403 else b'not found', send_body=send_body)
            ctype = MIME.get(os.path.splitext(target)[1].lower(), 'application/octet-stream')
            size = os.path.getsize(target)
            start, end, code = 0, size - 1, 200
            rng = self.headers.get('Range')
            extra = [('Accept-Ranges', 'bytes')]
            if rng and rng.startswith('bytes=') and ',' not in rng:
                lo, _, hi = rng[6:].partition('-')
                try:
                    if lo == '':  # suffix range: the last N bytes
                        start = max(0, size - int(hi))
                    else:
                        start = int(lo)
                        end = min(size - 1, int(hi)) if hi else size - 1
                except ValueError:
                    start, end = 1, 0
                if start > end or start >= size:
                    return self._send(416, b'', extra=[('Content-Range', f'bytes */{size}')], send_body=send_body)
                code = 206
                extra.append(('Content-Range', f'bytes {start}-{end}/{size}'))
            length = end - start + 1
            self.send_response(code)
            self.send_header('Content-Type', ctype)
            self.send_header('Content-Length', str(length))
            self.send_header('Cache-Control', 'no-store')
            for k, v in extra:
                self.send_header(k, v)
            self.end_headers()
            if not send_body:
                return
            if not hbroken('socket-timeout'):
                self.connection.settimeout(stream_timeout)  # a slow reader must not cut a big file short
            with open(target, 'rb') as f:
                f.seek(start)
                left = length
                while left > 0:
                    chunk = f.read(min(left, 1 << 20))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)
            self.connection.settimeout(idle_timeout)

        def do_GET(self):
            self._serve_file(True)

        def do_HEAD(self):
            self._serve_file(False)

        def do_POST(self):
            if not self._host_ok():
                return self._send(403, b'bad host')
            if require_origin and not hbroken('trust-result'):
                if self.headers.get('Origin') != f'http://127.0.0.1:{self.server.server_address[1]}':
                    return self._send(403, b'bad origin')
            parsed = urllib.parse.urlsplit(self.path)
            try:
                length = int(self.headers.get('Content-Length', 0))
            except ValueError:
                length = 0
            if length > 64 << 20:
                return self._send(413, b'too large')
            body = self.rfile.read(length) if length > 0 else b''
            route = posts.get(parsed.path)
            if route is None:
                return self._send(404, b'no such route')
            try:
                status, reply = route(body, urllib.parse.parse_qs(parsed.query), self.headers)
            except Exception as e:  # a bad body must not kill the server
                return self._send(400, str(e).encode('utf-8', 'replace'))
            self._send(status, reply, 'application/json')

    return Handler


class _Server(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        # Chrome closing a connection (or being killed) is normal, not an error.
        if isinstance(sys.exc_info()[1], (ConnectionError, TimeoutError)):
            return
        super().handle_error(request, client_address)


def serve_root(root=ROOT, posts=None, allow_dirs=ALLOW_DIRS, allow_files=ALLOW_FILES,
               idle_timeout=30.0, stream_timeout=600.0, require_origin=True):
    """Start the allow-listed static server on 127.0.0.1, random free port, in a thread.

    posts: {'/path': fn(body: bytes, query: dict, headers) -> (status, reply_bytes)}
    Returns (server, port). Stop with server.shutdown(); server.server_close().
    """
    handler = _make_handler(root, posts or {}, tuple(allow_dirs), tuple(allow_files),
                            idle_timeout, stream_timeout, require_origin)
    server = _Server(('127.0.0.1', 0), handler)
    server.misses = []  # paths that returned 404, for diagnostics
    threading.Thread(target=server.serve_forever, kwargs={'poll_interval': 0.05}, daemon=True).start()
    return server, server.server_address[1]


# ---------------------------------------------------------------------- Chrome

def find_chrome(explicit=None):
    """The --chrome path, else Chrome, else Edge, from standard install places."""
    if explicit:
        if not os.path.isfile(explicit):
            raise HarnessError(f'--chrome path does not exist: {explicit}')
        return explicit
    candidates = []
    if os.name == 'nt':
        for var in ('ProgramFiles', 'ProgramFiles(x86)', 'LocalAppData'):
            base = os.environ.get(var)
            if base:
                candidates.append(os.path.join(base, 'Google', 'Chrome', 'Application', 'chrome.exe'))
        for var in ('ProgramFiles(x86)', 'ProgramFiles'):
            base = os.environ.get(var)
            if base:
                candidates.append(os.path.join(base, 'Microsoft', 'Edge', 'Application', 'msedge.exe'))
    else:
        for name in ('google-chrome', 'google-chrome-stable', 'chromium', 'chromium-browser', 'microsoft-edge'):
            found = shutil.which(name)
            if found:
                candidates.append(found)
    for c in candidates:
        if os.path.isfile(c):
            return c
    raise HarnessError('no Chrome or Edge found in the standard places; pass --chrome PATH')


class _Job:
    """A Windows job object with kill-on-close (standard library ctypes only)."""

    PROCESS_TERMINATE = 0x0001
    PROCESS_SET_QUOTA = 0x0100
    PROCESS_SUSPEND_RESUME = 0x0800
    KILL_ON_JOB_CLOSE = 0x2000
    EXTENDED_LIMIT_INFORMATION = 9

    def __init__(self):
        import ctypes
        from ctypes import wintypes
        self.ct = ctypes
        k = ctypes.WinDLL('kernel32', use_last_error=True)
        self.k = k
        self.ntdll = ctypes.WinDLL('ntdll')
        H = wintypes.HANDLE
        k.CreateJobObjectW.restype = H
        k.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        k.SetInformationJobObject.argtypes = [H, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        k.AssignProcessToJobObject.argtypes = [H, H]
        k.TerminateJobObject.argtypes = [H, wintypes.UINT]
        k.OpenProcess.restype = H
        k.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        k.CloseHandle.argtypes = [H]
        self.ntdll.NtResumeProcess.argtypes = [H]

        class IO_COUNTERS(ctypes.Structure):
            _fields_ = [(n, ctypes.c_uint64) for n in (
                'ReadOperationCount', 'WriteOperationCount', 'OtherOperationCount',
                'ReadTransferCount', 'WriteTransferCount', 'OtherTransferCount')]

        class BASIC(ctypes.Structure):
            _fields_ = [('PerProcessUserTimeLimit', ctypes.c_int64), ('PerJobUserTimeLimit', ctypes.c_int64),
                        ('LimitFlags', wintypes.DWORD), ('MinimumWorkingSetSize', ctypes.c_size_t),
                        ('MaximumWorkingSetSize', ctypes.c_size_t), ('ActiveProcessLimit', wintypes.DWORD),
                        ('Affinity', ctypes.c_size_t), ('PriorityClass', wintypes.DWORD),
                        ('SchedulingClass', wintypes.DWORD)]

        class EXTENDED(ctypes.Structure):
            _fields_ = [('BasicLimitInformation', BASIC), ('IoInfo', IO_COUNTERS),
                        ('ProcessMemoryLimit', ctypes.c_size_t), ('JobMemoryLimit', ctypes.c_size_t),
                        ('PeakProcessMemoryUsed', ctypes.c_size_t), ('PeakJobMemoryUsed', ctypes.c_size_t)]

        self.handle = k.CreateJobObjectW(None, None)
        if not self.handle:
            raise OSError(ctypes.get_last_error(), 'CreateJobObject failed')
        info = EXTENDED()
        info.BasicLimitInformation.LimitFlags = self.KILL_ON_JOB_CLOSE
        if not k.SetInformationJobObject(self.handle, self.EXTENDED_LIMIT_INFORMATION,
                                         ctypes.byref(info), ctypes.sizeof(info)):
            err = ctypes.get_last_error()
            self.close()
            raise OSError(err, 'SetInformationJobObject failed')

    def assign_and_resume(self, pid):
        """Put the (suspended) process into the job, then let it run. Always resumes it."""
        k = self.k
        proc = k.OpenProcess(self.PROCESS_TERMINATE | self.PROCESS_SET_QUOTA | self.PROCESS_SUSPEND_RESUME, False, pid)
        if not proc:
            raise OSError(self.ct.get_last_error(), 'OpenProcess failed')
        try:
            assigned = k.AssignProcessToJobObject(self.handle, proc)
            err = self.ct.get_last_error()
        finally:
            self.ntdll.NtResumeProcess(proc)
            k.CloseHandle(proc)
        if not assigned:
            raise OSError(err, 'AssignProcessToJobObject failed')

    def terminate(self):
        if self.handle:
            self.k.TerminateJobObject(self.handle, 1)

    def close(self):
        if self.handle:
            self.k.CloseHandle(self.handle)
            self.handle = None


def _resume_only(pid):
    """Resume a process that was started suspended, without any job."""
    import ctypes
    from ctypes import wintypes
    k = ctypes.WinDLL('kernel32', use_last_error=True)
    k.OpenProcess.restype = wintypes.HANDLE
    k.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k.CloseHandle.argtypes = [wintypes.HANDLE]
    nt = ctypes.WinDLL('ntdll')
    nt.NtResumeProcess.argtypes = [wintypes.HANDLE]
    h = k.OpenProcess(0x0800, False, pid)
    if h:
        nt.NtResumeProcess(h)
        k.CloseHandle(h)


class Browser:
    """One Chrome process (tree) with its own temporary profile folder."""

    def __init__(self, exe, headless=True):
        self.exe = exe
        self.headless = headless
        self.profile = None
        self.proc = None
        self.job = None

    def start(self, url):
        self.profile = tempfile.mkdtemp(prefix='polaris-chrome-')
        args = [
            self.exe,
            f'--user-data-dir={self.profile}',
            '--no-first-run', '--no-default-browser-check',
            '--disable-extensions', '--disable-component-update', '--disable-background-networking',
            '--disable-sync', '--mute-audio',
            '--disable-background-timer-throttling', '--disable-renderer-backgrounding',
            '--disable-backgrounding-occluded-windows',
            '--enable-precise-memory-info',
            '--window-size=1280,800',
        ]
        if self.headless:
            args.append('--headless=new')
        args.append(url)
        kwargs = dict(stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        use_job = os.name == 'nt' and not hbroken('job-object')
        if os.name != 'nt':
            kwargs['start_new_session'] = True  # own process group, so it can be killed as one
        elif use_job:
            kwargs['creationflags'] = 0x00000004  # CREATE_SUSPENDED: no child can exist before the job does
        try:
            self.proc = subprocess.Popen(args, **kwargs)
        except OSError as e:
            raise HarnessError(f'could not start the browser: {e}')
        if use_job:
            try:
                self.job = _Job()
                self.job.assign_and_resume(self.proc.pid)
            except OSError as e:
                if self.job is not None:
                    self.job.close()
                    self.job = None
                _resume_only(self.proc.pid)
                warn(f'could not put Chrome in a job object ({e}); if this helper is killed hard, Chrome may linger')

    def alive(self):
        return self.proc is not None and self.proc.poll() is None

    def kill(self):
        """End Chrome and its children: TerminateJobObject (Windows), process group (POSIX)."""
        if self.proc is None:
            return
        try:
            if self.job is not None:
                self.job.terminate()
            elif os.name == 'nt':
                self.proc.kill()  # only the process we started, by handle; children may linger
            else:
                import signal
                os.killpg(self.proc.pid, signal.SIGKILL)
        except (OSError, ProcessLookupError):
            pass
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass
        if self.job is not None:
            self.job.close()
            self.job = None

    def cleanup(self, tries=40, delay=0.1):
        """Delete the temporary profile (Chrome may hold files for a moment)."""
        if self.profile is None:
            return
        for _ in range(tries):
            shutil.rmtree(self.profile, ignore_errors=True)
            if not os.path.exists(self.profile):
                self.profile = None
                return
            time.sleep(delay)
        if not hbroken('cleanup-warning'):
            warn(f'could not delete the temporary Chrome profile: {self.profile}')
        self.profile = None

    def shutdown(self):
        """kill() then cleanup(), and Ctrl-C cannot stop either half; re-raised afterwards."""
        if hbroken('ctrl-c-guard'):
            self.kill()
            self.cleanup()
            return
        interrupted = False
        for step in (self.kill, self.cleanup):
            for _ in range(100):
                try:
                    step()
                    break
                except KeyboardInterrupt:
                    interrupted = True
        if interrupted:
            raise KeyboardInterrupt


# ------------------------------------------------------------------- judging

def _num(x):
    return x if isinstance(x, (int, float)) and not isinstance(x, bool) else 0


def judge_test(t):
    """(ok, reason) for one per-test entry, decided here and never from the page's `ok`."""
    n, b = t.get('normal'), t.get('broken')
    if not isinstance(n, dict) or not isinstance(b, dict):
        return False, str(t.get('failure') or 'the test did not run both ways')
    if n.get('ok') is not True:
        return False, 'normal run failed: ' + str(n.get('error'))
    if n.get('uncaught') or b.get('uncaught'):
        return False, 'uncaught error during the test: ' + str((n.get('uncaught') or b.get('uncaught'))[0])
    if b.get('ok') is not False:
        return False, 'test cannot fail: its planted break did not make it fail'
    if b.get('breakChecked') is not True:
        return False, 'break was never checked: the rule failed without asking for its break'
    if t.get('failure'):
        return False, str(t['failure'])
    return True, None


def evaluate(result):
    """Judge a result from its per-test entries. Totals sent by the page are ignored."""
    tests = result.get('tests')
    if not isinstance(tests, list):
        raise HarnessError('result has no list of tests')
    rows = []
    for t in tests:
        if not isinstance(t, dict):
            raise HarnessError('result has a malformed test entry')
        if hbroken('trust-result'):
            ok, reason = t.get('ok') is True, t.get('failure')
        else:
            ok, reason = judge_test(t)
        rows.append({'name': str(t.get('name'))[:200], 'ok': ok, 'reason': reason,
                     'normal_ms': _num((t.get('normal') or {}).get('ms')),
                     'broken_ms': _num((t.get('broken') or {}).get('ms'))})
    passed = sum(1 for r in rows if r['ok'])
    out = {'rows': rows, 'tests': len(rows), 'passed': passed, 'failed': len(rows) - passed}
    if hbroken('trust-result') and isinstance(result.get('totals'), dict):
        tot = result['totals']
        out.update(tests=tot.get('tests', 0), passed=tot.get('passed', 0), failed=tot.get('failed', 0))
    page_errors = result.get('pageErrors')
    out['page_errors'] = [str(e) for e in page_errors] if isinstance(page_errors, list) else ['malformed pageErrors']
    he = result.get('harnessError')
    out['harness_error'] = str(he) if he else None
    return out


def print_summary(v, wall_s, page_ms):
    for r in v['rows']:
        say(f"{'ok  ' if r['ok'] else 'FAIL'} {r['name']}  (normal {r['normal_ms']:.0f} ms, break {r['broken_ms']:.0f} ms)")
        if not r['ok'] and r['reason']:
            say(f"       {r['reason']}")
    for e in v['page_errors']:
        say(f'FAIL page error after or between tests: {e}')
    say(f"{v['tests']} tests, {v['passed']} passed, {v['failed']} failed; wall {wall_s:.2f} s (in page {page_ms / 1000:.2f} s)")


# ------------------------------------------------------------------- `test`

def _suite_index(suite):
    if not re.fullmatch(r'[\w./-]+\.js', suite) or '..' in suite or suite.startswith('/'):
        raise HarnessError(f'bad --suite: {suite}')
    tests_dir = (ROOT / 'tests').resolve()
    index = (tests_dir / suite).resolve()
    try:
        index.relative_to(tests_dir)
    except ValueError:
        raise HarnessError(f'--suite must be inside tests/: {suite}')
    if not index.is_file():
        raise HarnessError(f'suite index not found: tests/{suite}')
    return index, tests_dir


def unlisted_test_files(suite):
    """Test files next to the suite index that the index does not list."""
    index, tests_dir = _suite_index(suite)
    folder = index.parent
    skip = {index.name.lower()}
    if folder == tests_dir:
        skip.add('runner.js')
    text = index.read_text(encoding='utf-8')
    text = re.sub(r'/\*.*?\*/', '', text, flags=re.S)
    text = re.sub(r'//[^\n]*', '', text)
    listed = {m.lower() for m in re.findall(r"""['"]\./([\w.\-]+\.js)['"]""", text)}
    return sorted(f.name for f in folder.glob('*.js') if f.name.lower() not in skip | listed)


def _write_json(path, payload):
    try:
        pathlib.Path(path).write_text(json.dumps(payload, indent=2), encoding='utf-8')
    except OSError as e:
        warn(f'could not write --json file: {e}')


def _wait_for_result(received, browser, timeout_s, state):
    """Block until the result arrives. Returns an error text, or None on success."""
    deadline = time.perf_counter() + timeout_s
    while not received.wait(0.05):
        if time.perf_counter() > deadline:
            last = state.get('progress')
            where = f'; last test started: "{last}"' if last else '; no test had started'
            return f'timed out after {timeout_s:g} s waiting for the runner{where}'
        if not browser.alive():
            if received.wait(0.2):
                return None
            last = state.get('progress')
            where = f'; last test started: "{last}"' if last else ''
            return f'Chrome exited (code {browser.proc.returncode}) before the runner reported{where}'
    return None


def cmd_test(args):
    t_start = time.perf_counter()
    _HBREAKS.update(args.selfcheck_break or [])
    index_path, _ = _suite_index(args.suite)
    exe = find_chrome(args.chrome)
    token = secrets.token_hex(16)
    received = threading.Event()
    lock = threading.Lock()
    state = {'result': None, 'progress': None, 'refused': []}

    def authorised(headers, what):
        if hbroken('trust-result'):
            return True
        if hmac.compare_digest(headers.get('X-Polaris-Token', ''), token):
            return True
        state['refused'].append(f'{what} POST without the run token')
        return False

    def on_result(body, query, headers):
        with lock:
            if not authorised(headers, 'result'):
                return 403, b'{}'
            if state['result'] is not None:
                if not hbroken('trust-result'):
                    state['refused'].append('second result POST')
                return 409, b'{}'
            state['result'] = json.loads(body.decode('utf-8'))
        received.set()
        return 200, b'{}'

    def on_progress(body, query, headers):
        with lock:
            if not authorised(headers, 'progress'):
                return 403, b'{}'
            info = json.loads(body.decode('utf-8'))
            if isinstance(info, dict) and isinstance(info.get('name'), str):
                state['progress'] = info['name'][:200]
        return 200, b'{}'

    server, port = serve_root(ROOT, {'/result': on_result, '/progress': on_progress})
    query = {'token': token}
    if args.suite != 'index.js':
        query['suite'] = args.suite
    if args.filter:
        query['filter'] = args.filter
    query['rto'] = str(int(args.run_timeout * 1000))
    if _HBREAKS:
        query['hbreak'] = ','.join(sorted(_HBREAKS))
    url = f'http://127.0.0.1:{port}{args.runner_path}?' + urllib.parse.urlencode(query)
    browser = Browser(exe, headless=not args.keep_open)
    error = None
    printed = False
    interrupted = False
    try:
        browser.start(url)
        if args.announce:
            say(f'chrome pid {browser.proc.pid} profile {browser.profile}')
        error = _wait_for_result(received, browser, args.timeout, state)
        if error is None and args.keep_open:
            v = evaluate(state['result'])
            print_summary(v, time.perf_counter() - t_start, _num(state['result'].get('ms')))
            printed = True
            say('--keep-open: Chrome and the server stay up. Close the Chrome window or press Ctrl-C to stop.')
            while browser.alive():
                time.sleep(0.2)
    except KeyboardInterrupt:
        interrupted = True
        if state['result'] is None:
            error = 'interrupted'
    finally:
        try:
            browser.shutdown()
        except KeyboardInterrupt:
            interrupted = True
        server.shutdown()
        server.server_close()
    wall = time.perf_counter() - t_start

    problems = []
    result = state['result']
    v = None
    if error is None:
        try:
            v = evaluate(result)
        except HarnessError as e:
            error = str(e)
    if error is None and state['refused']:
        error = f"refused {len(state['refused'])} forged or repeated POST(s): " + '; '.join(sorted(set(state['refused'])))
    if error is not None:
        if v is None and result is not None and isinstance(result.get('tests'), list):
            with contextlib.suppress(HarnessError):
                v = evaluate(result)
        if v is not None and v['rows'] and not printed:
            print_summary(v, wall, _num(result.get('ms')))
        say(f'HARNESS ERROR: {error}')
        if server.misses:
            say('404s: ' + ', '.join(sorted(set(server.misses))[:10]))
        if args.json and not hbroken('json-error'):
            _write_json(args.json, {'schema': 3, 'harnessError': error, 'tests': [], 'pageErrors': [], 'wallS': round(wall, 3)})
        return EXIT_ERROR

    if not printed:
        print_summary(v, wall, _num(result.get('ms')))
    if not hbroken('unlisted-file'):
        for name in unlisted_test_files(args.suite):
            problems.append(f'test file {name} is not listed in {index_path.relative_to(ROOT).as_posix()}')
            say(f'FAIL {problems[-1]}')
    if args.json and not (hbroken('json-error') and v['harness_error']):
        _write_json(args.json, dict(result, helper={'tests': v['tests'], 'passed': v['passed'], 'failed': v['failed'],
                                                    'problems': problems}, wallS=round(wall, 3)))
    if v['harness_error']:
        say(f"HARNESS ERROR: {v['harness_error']}")
        return EXIT_ERROR
    if v['tests'] == 0:
        say('HARNESS ERROR: no tests ran' + (f' (filter: {args.filter!r})' if args.filter else ''))
        return EXIT_ERROR
    if interrupted:
        raise KeyboardInterrupt
    return EXIT_FAIL if (v['failed'] or v['page_errors'] or problems) else EXIT_OK


# ------------------------------------------------------------------ `selfcheck`
#
# Each case is a probe of one fix. `run(breaks, tmp)` returns (problems, false_pass):
# `problems` is empty when the harness did the right thing; `false_pass` is true when
# the bad input was accepted. Phase A runs every case normally (no problems wanted).
# Phase B switches the case's fix off: the case must then report problems, and for
# `proof == 'false-pass'` the bad input must have been accepted (exit 0 / served).

def _run_helper(args, timeout=180):
    p = subprocess.run([sys.executable, '-I', str(HELPER)] + args, capture_output=True,
                       stdin=subprocess.DEVNULL, timeout=timeout)
    return p.returncode, (p.stdout + p.stderr).decode('utf-8', 'replace')


def _browser_case(cid, fix, brk, fixture, exit_code, must=(), must_not=(), extra=(), proof='false-pass',
                  stale_json=False):
    def run(breaks, tmp):
        jp = os.path.join(tmp, cid + '.json')
        if stale_json:
            pathlib.Path(jp).write_text('STALE', encoding='utf-8')
        args = ['test', '--suite', f'fixtures/{fixture}/index.js', '--json', jp, '--run-timeout', '1', *extra]
        for b in sorted(breaks):
            args += ['--selfcheck-break', b]
        code, out = _run_helper(args)
        problems = []
        if code != exit_code:
            problems.append(f'exit {code}, expected {exit_code}')
        problems += [f'output lacks {m!r}' for m in must if m not in out]
        problems += [f'output has {m!r}' for m in must_not if m in out]
        if stale_json:
            try:
                data = json.loads(pathlib.Path(jp).read_text(encoding='utf-8'))
                if not data.get('harnessError'):
                    problems.append('--json file has no harnessError')
            except (OSError, ValueError):
                problems.append('--json file was left stale after a harness error')
        return problems, code == 0
    return {'id': cid, 'fix': fix, 'brk': brk, 'run': run, 'inproc': False, 'proof': proof}


def _pid_alive(pid):
    out = subprocess.run(['tasklist', '/FI', f'PID eq {pid}', '/FO', 'CSV', '/NH'],
                         capture_output=True, text=True).stdout
    return f'"{pid}"' in out


def _run_hard_kill(breaks, tmp):
    """Start a helper whose page is stuck, kill the helper hard, and see if Chrome dies."""
    args = [sys.executable, '-I', str(HELPER), 'test', '--suite', 'fixtures/busy-page/index.js',
            '--timeout', '120', '--announce']
    for b in sorted(breaks):
        args += ['--selfcheck-break', b]
    p = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    pid, profile, problems = None, None, []
    try:
        deadline = time.time() + 30
        while time.time() < deadline:
            line = p.stdout.readline()
            if not line:
                break
            m = re.search(rb'chrome pid (\d+) profile (.+)', line)
            if m:
                pid, profile = int(m.group(1)), m.group(2).decode('utf-8', 'replace').strip()
                break
        if pid is None:
            return ['the helper never announced Chrome'], False
        time.sleep(2.0)
        p.kill()  # TerminateProcess: no cleanup code in the helper runs
        p.wait()
        for _ in range(60):
            if not _pid_alive(pid):
                break
            time.sleep(0.15)
        else:
            problems.append('Chrome was still running after the helper was killed hard')
        return problems, False
    finally:
        if p.poll() is None:
            p.kill()
        p.stdout.close()
        if pid is not None and _pid_alive(pid):  # clean up our own leftover (the root process only)
            subprocess.run(['taskkill', '/F', '/PID', str(pid)], capture_output=True)
            time.sleep(0.5)
        if profile:
            for _ in range(30):
                shutil.rmtree(profile, ignore_errors=True)
                if not os.path.exists(profile):
                    break
                time.sleep(0.1)


def _make_root(tmp):
    """A small served tree with things the allow-list must keep apart."""
    root = os.path.join(tmp, 'root')
    for rel, data in (('src/ok.txt', b'ok'), ('src/a.txt', b'a'), ('src/docs~1/x.txt', b'x'),
                      ('team/x.txt', b'secret'), ('testdata/x.txt', b'secret'), ('tests/ok.txt', b'ok')):
        p = os.path.join(root, *rel.split('/'))
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, 'wb') as f:
            f.write(data)
    link, target = os.path.join(root, 'src', 'link'), os.path.join(root, 'team')
    if os.name == 'nt':
        subprocess.run(['cmd', '/c', 'mklink', '/J', link, target], capture_output=True)
    else:
        os.symlink(target, link)
    return root


def _drop_root(root):
    link = os.path.join(root, 'src', 'link')
    try:
        os.rmdir(link)  # a junction: removes the link, not its target
    except OSError:
        with contextlib.suppress(OSError):
            os.unlink(link)
    shutil.rmtree(root, ignore_errors=True)


def _status(port, path, host=None):
    c = HTTPConnection('127.0.0.1', port, timeout=20)
    try:
        c.putrequest('GET', path, skip_host=True, skip_accept_encoding=True)
        c.putheader('Host', host or f'127.0.0.1:{port}')
        c.endheaders()
        return c.getresponse().status
    finally:
        c.close()


def _http_case(cid, fix, brk, path, host=None, prove=True):
    def run(breaks, tmp):
        root = _make_root(tmp)
        server, port = serve_root(pathlib.Path(root))
        try:
            problems = []
            control = _status(port, '/src/ok.txt')
            if control != 200:
                problems.append(f'control request got {control}, expected 200')
            if os.path.isdir(os.path.join(root, 'src', 'link')) is False and cid == 'allow-junction':
                problems.append('could not create the junction')
            served = _status(port, path, host) == 200
            if served:
                problems.append(f'{path} was served')
            return problems, served
        finally:
            server.shutdown()
            server.server_close()
            _drop_root(root)
    return {'id': cid, 'fix': fix, 'brk': brk, 'run': run, 'inproc': True, 'proof': 'false-pass', 'prove': prove}


def _run_big_file(breaks, tmp):
    """A slow reader must still get the whole file (server idle timeout is 1 s here)."""
    root = os.path.join(tmp, 'root')
    os.makedirs(os.path.join(root, 'src'))
    size = 48 << 20
    with open(os.path.join(root, 'src', 'big.bin'), 'wb') as f:
        f.truncate(size)
    server, port = serve_root(pathlib.Path(root), idle_timeout=1.0)
    s = socket.socket()
    try:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
        s.settimeout(60)
        s.connect(('127.0.0.1', port))
        s.sendall(f'GET /src/big.bin HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n'.encode())
        buf = b''
        while b'\r\n\r\n' not in buf:
            chunk = s.recv(4096)
            if not chunk:
                break
            buf += chunk
        head_len = buf.index(b'\r\n\r\n') + 4 if b'\r\n\r\n' in buf else len(buf)
        got = len(buf) - head_len
        while got < 65536:
            chunk = s.recv(65536)
            if not chunk:
                break
            got += len(chunk)
        time.sleep(2.5)  # the reader stalls for longer than the idle timeout
        while True:
            try:
                chunk = s.recv(1 << 20)
            except OSError:
                break
            if not chunk:
                break
            got += len(chunk)
        problems = [] if got == size else [f'file cut short: got {got} of {size} bytes']
        return problems, False
    finally:
        s.close()
        server.shutdown()
        server.server_close()


def _run_evaluate(breaks, tmp):
    """The helper must count failures itself, not believe the page's totals."""
    entry = {'name': 'x', 'ok': True, 'failure': None,
             'normal': {'ok': False, 'ms': 1, 'error': 'boom', 'uncaught': []},
             'broken': {'ok': False, 'ms': 1, 'breakChecked': True, 'uncaught': []}}
    v = evaluate({'tests': [entry], 'totals': {'tests': 1, 'passed': 1, 'failed': 0}, 'pageErrors': []})
    return ([] if v['failed'] == 1 else [f"helper counted {v['failed']} failed; the page claimed 0"]), v['failed'] == 0


def _run_ctrl_c(breaks, tmp):
    """Ctrl-C during cleanup must not leave Chrome or the profile behind."""
    class Flaky(Browser):
        calls = {'kill': 0, 'cleanup': 0}

        def kill(self):
            self.calls['kill'] += 1
            if self.calls['kill'] == 1:
                raise KeyboardInterrupt
            super().kill()

        def cleanup(self, *a, **k):
            self.calls['cleanup'] += 1
            if self.calls['cleanup'] == 1:
                raise KeyboardInterrupt
            super().cleanup(*a, **k)

    b = Flaky(find_chrome())
    b.calls = {'kill': 0, 'cleanup': 0}
    b.start('about:blank')
    pid, profile = b.proc.pid, b.profile
    problems = []
    try:
        try:
            b.shutdown()
        except KeyboardInterrupt:
            pass
        time.sleep(0.3)
        if b.proc.poll() is None:
            problems.append('Chrome still running after an interrupted shutdown')
        if os.path.exists(profile):
            problems.append('profile folder left behind after an interrupted shutdown')
    finally:
        Browser.kill(b)
        Browser.cleanup(b)
    return problems, False


def _run_cleanup_warning(breaks, tmp):
    d = tempfile.mkdtemp(prefix='polaris-selfcheck-')
    held = open(os.path.join(d, 'locked'), 'wb')  # an open file cannot be deleted on Windows
    b = Browser('unused')
    b.profile = d
    err = io.StringIO()
    try:
        with contextlib.redirect_stderr(err):
            b.cleanup(tries=3, delay=0.02)
    finally:
        held.close()
        shutil.rmtree(d, ignore_errors=True)
    return ([] if 'WARNING' in err.getvalue() else ['cleanup gave up without a warning']), False


def _run_default_timeout(breaks, tmp):
    got = _build_parser().parse_args(['test']).timeout
    return ([] if got == 300 else [f'default --timeout is {got}, expected 300']), False


def _inproc(cid, fix, brk, fn, proof='differs', win=False, prove=True):
    return {'id': cid, 'fix': fix, 'brk': brk, 'run': fn, 'inproc': True, 'proof': proof, 'win': win, 'prove': prove}


def selfcheck_cases():
    c = [
        _browser_case('break-never-checked', '1 break must be proven', 'break-proof', 'break-never-checked',
                      1, must=['never checked']),
        _browser_case('upper-case-url', '1 test mode is not decided by the URL', 'legacy-testpage', 'cannot-fail',
                      1, must=['cannot fail'], extra=['--runner-path', '/TESTS/runner.html']),
        _browser_case('timeout-in-break', '1 a timeout in the broken run is a harness error', 'timeout-proof',
                      'timeout-in-break', 2, must=['rule timed out', 'hangs only when broken']),
        _browser_case('floating-rejection', '2 late errors count', 'late-errors', 'floating-rejection',
                      1, must=['uncaught']),
        _browser_case('forged-post', '3 the result must be trusted', 'trust-result', 'forged-post',
                      2, must=['refused']),
        _browser_case('gpu-uncaptured', '4 GPU errors fail the test', 'gpu-errors', 'gpu-uncaptured',
                      1, must=['GPU uncaptured']),
        _browser_case('empty-module', '5 an empty test module fails', 'empty-module', 'empty-module',
                      1, must=['no tests']),
        _browser_case('unlisted-file', '5 a test file missing from the index fails', 'unlisted-file', 'unlisted-file',
                      1, must=['not listed']),
        _browser_case('hang-rule', '7 a hung rule stops the run, named', 'stop-on-timeout', 'hang-rule',
                      2, must=['fixture: hangs forever', 'rule timed out'], must_not=['after the hang'],
                      proof='differs'),
        _browser_case('hang-page', '7 progress names the hung test', 'progress', 'busy-page',
                      2, must=['last test started: "fixture: busy page"'], extra=['--timeout', '5'], proof='differs'),
        _browser_case('json-on-error', '8 --json is written on a harness error', 'json-error', 'hang-rule',
                      2, must=['HARNESS ERROR'], proof='differs', stale_json=True),
        {'id': 'hard-kill', 'fix': '8 Chrome dies if the helper is killed hard', 'brk': 'job-object',
         'run': _run_hard_kill, 'inproc': False, 'proof': 'differs', 'win': True},
    ]
    c += [
        _http_case('allow-team', '6 only allow-listed folders', 'allowlist', '/team/x.txt'),
        _http_case('allow-testdata-case', '6 allow-list ignores letter case tricks', 'allowlist', '/TESTDATA/x.txt'),
        _http_case('allow-junction', '6 real path must stay in an allowed folder', 'allowlist', '/src/link/x.txt'),
        _http_case('allow-short-name', '6 8.3 names refused', 'allowlist', '/src/docs~1/x.txt'),
        _http_case('allow-trailing-dot', '6 trailing dot refused', 'allowlist', '/src/a.txt.'),
        _http_case('allow-trailing-space', '6 trailing space refused', 'allowlist', '/src/a.txt%20'),
        _http_case('allow-stream-name', '6 :: and stream names refused', 'allowlist', '/src/a.txt::$DATA', prove=False),
        _http_case('host-check', '6 Host must be 127.0.0.1:port', 'host-check', '/src/ok.txt', host='evil.example'),
        _inproc('big-file', '7 socket timeout must not cut a big file', 'socket-timeout', _run_big_file),
        _inproc('evaluate-recompute', '3 helper judges from per-test entries', 'trust-result', _run_evaluate,
                proof='false-pass'),
        _inproc('ctrl-c-cleanup', '8 Ctrl-C during cleanup', 'ctrl-c-guard', _run_ctrl_c),
        _inproc('cleanup-warning', '8 cleanup that gives up says so', 'cleanup-warning', _run_cleanup_warning, win=True),
        _inproc('default-timeout', '7 default timeout is 300 s', 'none', _run_default_timeout, prove=False),
    ]
    for case in c:
        case.setdefault('prove', True)
        case.setdefault('win', False)
    return c


def _exec_case(case, breaks):
    tmp = tempfile.mkdtemp(prefix='polaris-selfcheck-')
    try:
        return case['run'](set(breaks), tmp)
    except Exception as e:  # a crashing probe is a failed probe
        return [f'probe crashed: {type(e).__name__}: {e}'], False
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def cmd_selfcheck(args):
    t0 = time.perf_counter()
    cases = [c for c in selfcheck_cases() if (not args.only or c['id'] == args.only) and not (c['win'] and os.name != 'nt')]
    if not cases:
        raise HarnessError(f'no such case: {args.only}')
    env = {b for b in os.environ.get('POLARIS_HARNESS_BREAK', '').split(',') if b}
    fails = 0

    def report(ok, text):
        nonlocal fails
        fails += 0 if ok else 1
        say(('ok   ' if ok else 'FAIL ') + text)

    jobs = {}  # (case id, phase) -> future
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=4)
    try:
        for c in cases:
            if not c['inproc']:
                if env:
                    jobs[(c['id'], 'A')] = pool.submit(_exec_case, c, env)
                else:
                    jobs[(c['id'], 'A')] = pool.submit(_exec_case, c, set())
                    if c['prove']:
                        jobs[(c['id'], 'B')] = pool.submit(_exec_case, c, {c['brk']})
        results = {}
        for c in cases:  # in-process probes share the module-level switches: one at a time
            if c['inproc']:
                for phase, breaks in (('A', env or set()), ('B', {c['brk']})):
                    if phase == 'B' and (env or not c['prove']):
                        continue
                    _HBREAKS.clear()
                    _HBREAKS.update(breaks)
                    try:
                        results[(c['id'], phase)] = _exec_case(c, breaks)
                    finally:
                        _HBREAKS.clear()
        for key, fut in jobs.items():
            results[key] = fut.result()
    finally:
        pool.shutdown(wait=True)

    if env:
        say(f"selfcheck with fixes switched off: {', '.join(sorted(env))} (a failure here is the expected result)")
    proven = 0
    for c in cases:
        problems, _ = results[(c['id'], 'A')]
        report(not problems, f"{c['id']} [{c['fix']}]" + ('' if not problems else ': ' + '; '.join(problems)))
    if not env:
        say('-- with each fix switched off, its probe must fail the check (and the bad input must be accepted):')
        for c in cases:
            if not c['prove']:
                say(f"skip {c['id']}: no fix switch for it (the old rules refused it too)")
                continue
            problems, false_pass = results[(c['id'], 'B')]
            needs = c['proof'] == 'false-pass'
            ok = bool(problems) and (false_pass or not needs)
            proven += 1 if ok else 0
            what = ('accepted (exit 0 / served)' if false_pass else 'check fails') + ': ' + '; '.join(problems[:2])
            report(ok, f"{c['id']} with {c['brk']} off -> " + (what if ok else 'NOT PROVEN: ' + (what if problems else 'probe still passes')))
    wall = time.perf_counter() - t0
    total_prove = sum(1 for c in cases if c['prove'])
    say(f"selfcheck: {len(cases)} probes, {fails} failed"
        + ('' if env else f'; {proven}/{total_prove} fix switches proven') + f'; wall {wall:.1f} s')
    return EXIT_FAIL if fails else EXIT_OK


# ---------------------------------------------------------------------- main

def _build_parser():
    parser = argparse.ArgumentParser(prog='helper.py', description='Polaris helper.')
    sub = parser.add_subparsers(dest='command', required=True)

    p = sub.add_parser('test', help='run tests/runner.html in headless Chrome')
    p.add_argument('--filter', default='', help='run only tests whose name contains this text')
    p.add_argument('--timeout', type=float, default=DEFAULT_TIMEOUT_S,
                   help=f'seconds to wait for the whole run (default {DEFAULT_TIMEOUT_S:g})')
    p.add_argument('--run-timeout', type=float, default=DEFAULT_RUN_TIMEOUT_S,
                   help=f'seconds one run of one rule may take (default {DEFAULT_RUN_TIMEOUT_S:g})')
    p.add_argument('--chrome', default=None, help='path to chrome.exe (default: standard install places)')
    p.add_argument('--json', default=None, help='write the full JSON result (or the harness error) to this path')
    p.add_argument('--keep-open', action='store_true',
                   help='open a visible Chrome window and leave it up after the run, until it is closed')
    # used by `selfcheck` and for diagnostics
    p.add_argument('--suite', default='index.js', help=argparse.SUPPRESS)
    p.add_argument('--runner-path', default='/tests/runner.html', help=argparse.SUPPRESS)
    p.add_argument('--selfcheck-break', action='append', default=[], help=argparse.SUPPRESS)
    p.add_argument('--announce', action='store_true', help=argparse.SUPPRESS)
    p.set_defaults(func=cmd_test)

    p = sub.add_parser('selfcheck', help='prove the harness fails every known false-pass path')
    p.add_argument('--only', default=None, help='run one probe by id')
    p.set_defaults(func=cmd_selfcheck)
    return parser


def main(argv=None):
    args = _build_parser().parse_args(argv)
    try:
        return args.func(args)
    except HarnessError as e:
        say(f'HARNESS ERROR: {e}')
        if getattr(args, 'json', None) and not hbroken('json-error'):
            _write_json(args.json, {'schema': 3, 'harnessError': str(e), 'tests': [], 'pageErrors': []})
        return EXIT_ERROR
    except KeyboardInterrupt:
        say('HARNESS ERROR: interrupted')
        return EXIT_ERROR
    except Exception as e:  # never let a traceback look like a test failure (exit 1)
        say(f'HARNESS ERROR: {type(e).__name__}: {e}')
        return EXIT_ERROR


if __name__ == '__main__':
    sys.exit(main())
