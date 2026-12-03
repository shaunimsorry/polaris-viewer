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

Windows only. Python standard library only. Always run it isolated:

    python -I tools/helper.py test [--filter TEXT] [--timeout S] [--run-timeout S]
                                   [--chrome PATH] [--keep-open]
    python -I tools/selfcheck.py [--only ID[,ID...]]

`test` checks the code under src/core/ for browser services, serves the allow-listed
folders of the repository (src/, tests/) on 127.0.0.1 (random port), starts Chrome
with its own temporary profile at tests/runner.html, and waits for the page to POST
the facts of every run to /result (carrying a random per-run token). The page never
judges; judge() here does. See team/notes/harness-design.md.

Exit codes: 0 every test passed; 1 something failed; 2 "we don't know" (timeout,
harness error, interrupted, nothing ran, or selfcheck mode).

Processes and files: every child process is started suspended, put into a job object
with kill-on-close, then resumed, and is stopped only through its job. Nothing is
ended by name or through a PID we do not hold a handle for. Temporary folders are
named polaris-harness-<16 hex> and owned by a named job of the same name; the next
run removes a folder when no live job owns it.

Selfcheck mode: tools/selfcheck.py proves each guard by switching it off through the
environment (POLARIS_SELFCHECK_OFF, POLARIS_SELFCHECK_ROOT). In that mode this helper
computes the verdict, prints `selfcheck mode: would exit N`, and always exits 2.

Layout, so more subcommands can be added without a rewrite:
  - serve_root(): the allow-listed static server; a subcommand passes routes.
  - Job, spawn(), stop(), Workdir, sweep(): the process and temp-folder layer.
  - one `cmd_<name>(args)` function per subcommand, registered in main().
"""

import argparse
import contextlib
import hmac
import json
import os
import pathlib
import posixpath
import re
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = pathlib.Path(__file__).resolve().parent.parent
HELPER = pathlib.Path(__file__).resolve()

EXIT_OK, EXIT_FAIL, EXIT_ERROR = 0, 1, 2

DEFAULT_TIMEOUT_S = 300.0
DEFAULT_RUN_TIMEOUT_S = 10.0

ALLOW_DIRS = ('src', 'tests')  # the only folders served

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


class HarnessError(Exception):
    """Something went wrong in the harness itself (not in a test)."""


def say(text=''):
    """Print ASCII only, so a Windows console code page can never raise."""
    print(str(text).encode('ascii', 'replace').decode('ascii'), flush=True)


def warn(text):
    print('WARNING: ' + str(text).encode('ascii', 'replace').decode('ascii'), file=sys.stderr, flush=True)


# -------------------------------------------------------------------- switches
#
# One switch per guard. tools/selfcheck.py turns one off through the environment to
# show that the guard is what closes a false-pass path. A switch is never a command-line
# option, so nothing a user types can switch a guard off by accident.

OFF_VAR = 'POLARIS_SELFCHECK_OFF'
ROOT_VAR = 'POLARIS_SELFCHECK_ROOT'

SWITCHES = {
    'must-fail': 'a rule that passes with its break on cannot fail',
    'src-hit': 'the break must be checked by code under src/',
    'normal-again': 'the run after the broken run must be clean',
    'plan-check': 'the result must cover every planned test file',
    'uncaught': 'uncaught errors and unhandled rejections are charged to the run (page)',
    'settle': 'a run closes with a 2-turn settle (page)',
    'late-window': 'the fixed window after the last test (page)',
    'timers': 'timers left pending are counted and cancelled (page)',
    'fresh-ctx': 'every run gets a new frozen ctx (page)',
    'token': 'a POST without the run token is refused',
    'misnamed': 'a file exporting `tests` must be named *.test.js',
    'empty-file': 'a test file must export at least one test',
    'gpu-scopes': 'harness GPU error scopes around every run (page)',
    'gpu-uncaptured': 'uncaptured GPU errors are charged (page)',
    'device-lost': 'a lost GPU device fails the run (page)',
    'top-folder': 'only src/ and tests/ are served',
    'realpath': 'a served file must really lie inside its folder',
    'job': 'every child process runs in a kill-on-close job',
    'sweep': 'dead polaris-harness folders are removed',
    'sweep-owner': 'a folder owned by a live job is kept',
    'core-names': 'src/core/ uses no browser service',
    'core-imports': 'src/core/ imports only from src/core/',
}


def off(name):
    """True when the guard `name` is switched off (selfcheck only). Unknown names raise."""
    if name not in SWITCHES:
        raise HarnessError(f'unknown switch: {name}')
    return os.environ.get(OFF_VAR, '') == name


def selfcheck_mode():
    return bool(os.environ.get(OFF_VAR) or os.environ.get(ROOT_VAR))


def repo_root():
    """The folder that is served and scanned: the repository, or selfcheck's temporary root."""
    return pathlib.Path(os.environ[ROOT_VAR]).resolve() if os.environ.get(ROOT_VAR) else ROOT


# ------------------------------------------------------------ processes and files
#
# The only way to start, track and stop a process. spawn() starts it suspended, puts it
# into a kill-on-close job, then resumes it. stop() ends it through the job. A PID is used
# once, to open the handle while Popen still holds its own (Windows does not reuse a PID
# while any handle to the process is open). Nothing else in this file ends a process.

CREATE_SUSPENDED = 0x00000004
PROCESS_TERMINATE, PROCESS_SET_QUOTA, PROCESS_SUSPEND_RESUME = 0x0001, 0x0100, 0x0800
JOB_OBJECT_QUERY = 0x0004
KILL_ON_JOB_CLOSE = 0x2000
JOB_EXTENDED_LIMIT_INFORMATION, JOB_BASIC_ACCOUNTING_INFORMATION = 9, 1
ERROR_FILE_NOT_FOUND = 2
_W = None


def _win():
    """kernel32 and ntdll with checked signatures (loaded once)."""
    global _W
    if _W is not None:
        return _W
    if os.name != 'nt':
        raise HarnessError('Windows only')
    import ctypes
    from ctypes import wintypes
    k = ctypes.WinDLL('kernel32', use_last_error=True)
    nt = ctypes.WinDLL('ntdll')
    H, V, U = wintypes.HANDLE, ctypes.c_void_p, wintypes.UINT

    def sig(fn, res, args):
        fn.restype, fn.argtypes = res, args

    sig(k.CreateJobObjectW, H, [V, wintypes.LPCWSTR])
    sig(k.OpenJobObjectW, H, [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR])
    sig(k.SetInformationJobObject, wintypes.BOOL, [H, ctypes.c_int, V, wintypes.DWORD])
    sig(k.QueryInformationJobObject, wintypes.BOOL, [H, ctypes.c_int, V, wintypes.DWORD, V])
    sig(k.AssignProcessToJobObject, wintypes.BOOL, [H, H])
    sig(k.TerminateJobObject, wintypes.BOOL, [H, U])
    sig(k.OpenProcess, H, [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD])
    sig(k.CloseHandle, wintypes.BOOL, [H])
    sig(nt.NtResumeProcess, ctypes.c_long, [H])

    class IO(ctypes.Structure):
        _fields_ = [(n, ctypes.c_uint64) for n in (
            'ReadOperationCount', 'WriteOperationCount', 'OtherOperationCount',
            'ReadTransferCount', 'WriteTransferCount', 'OtherTransferCount')]

    class Basic(ctypes.Structure):
        _fields_ = [('PerProcessUserTimeLimit', ctypes.c_int64), ('PerJobUserTimeLimit', ctypes.c_int64),
                    ('LimitFlags', wintypes.DWORD), ('MinimumWorkingSetSize', ctypes.c_size_t),
                    ('MaximumWorkingSetSize', ctypes.c_size_t), ('ActiveProcessLimit', wintypes.DWORD),
                    ('Affinity', ctypes.c_size_t), ('PriorityClass', wintypes.DWORD),
                    ('SchedulingClass', wintypes.DWORD)]

    class Extended(ctypes.Structure):
        _fields_ = [('Basic', Basic), ('Io', IO), ('ProcessMemoryLimit', ctypes.c_size_t),
                    ('JobMemoryLimit', ctypes.c_size_t), ('PeakProcessMemoryUsed', ctypes.c_size_t),
                    ('PeakJobMemoryUsed', ctypes.c_size_t)]

    class Accounting(ctypes.Structure):
        _fields_ = [('TotalUserTime', ctypes.c_int64), ('TotalKernelTime', ctypes.c_int64),
                    ('ThisPeriodTotalUserTime', ctypes.c_int64), ('ThisPeriodTotalKernelTime', ctypes.c_int64),
                    ('TotalPageFaultCount', wintypes.DWORD), ('TotalProcesses', wintypes.DWORD),
                    ('ActiveProcesses', wintypes.DWORD), ('TotalTerminatedProcesses', wintypes.DWORD)]

    class Win:
        pass

    _W = Win()
    _W.ct, _W.k, _W.nt = ctypes, k, nt
    _W.Extended, _W.Accounting = Extended, Accounting
    return _W


class Job:
    """A job object with kill-on-close. Named (`Local\\...`) when `name` is given."""

    def __init__(self, name=None):
        w = _win()
        self.handle = w.k.CreateJobObjectW(None, name)
        if not self.handle:
            raise OSError(w.ct.get_last_error(), 'CreateJobObject failed')
        info = w.Extended()
        info.Basic.LimitFlags = KILL_ON_JOB_CLOSE
        if not w.k.SetInformationJobObject(self.handle, JOB_EXTENDED_LIMIT_INFORMATION,
                                           w.ct.byref(info), w.ct.sizeof(info)):
            err = w.ct.get_last_error()
            self.close()
            raise OSError(err, 'SetInformationJobObject failed')

    def active(self):
        """How many processes are in the job right now."""
        w = _win()
        info = w.Accounting()
        if not w.k.QueryInformationJobObject(self.handle, JOB_BASIC_ACCOUNTING_INFORMATION,
                                             w.ct.byref(info), w.ct.sizeof(info), None):
            raise OSError(w.ct.get_last_error(), 'QueryInformationJobObject failed')
        return info.ActiveProcesses

    def terminate(self):
        w = _win()
        if self.handle and not w.k.TerminateJobObject(self.handle, 1):
            raise OSError(w.ct.get_last_error(), 'TerminateJobObject failed')

    def close(self):
        if self.handle:
            _win().k.CloseHandle(self.handle)
            self.handle = None


def spawn(args, job, **popen_kwargs):
    """Start a child suspended, put it in `job`, resume it. Returns the Popen (we hold its handle).

    Any failure before the resume kills the child through our own Popen handle; it is suspended
    and has no children yet. There is no fallback that runs a child without a job.
    """
    w = _win()
    popen_kwargs['creationflags'] = popen_kwargs.get('creationflags', 0) | CREATE_SUSPENDED
    proc = subprocess.Popen(args, **popen_kwargs)
    handle = None
    try:
        handle = w.k.OpenProcess(PROCESS_SET_QUOTA | PROCESS_TERMINATE | PROCESS_SUSPEND_RESUME, False, proc.pid)
        if not handle:
            raise OSError(w.ct.get_last_error(), 'OpenProcess failed')
        if not off('job') and not w.k.AssignProcessToJobObject(job.handle, handle):
            raise OSError(w.ct.get_last_error(), 'AssignProcessToJobObject failed')
        status = w.nt.NtResumeProcess(handle)
        if status != 0:
            with contextlib.suppress(OSError):
                job.terminate()
            raise HarnessError(f'NtResumeProcess failed: 0x{status & 0xFFFFFFFF:08x}')
    except BaseException:
        if proc.poll() is None:
            proc.kill()
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=10)
        raise
    finally:
        if handle:
            w.k.CloseHandle(handle)
    return proc


def stop(job, proc):
    """End a spawned process tree: TerminateJobObject, then wait on our own handle."""
    try:
        job.terminate()
    except OSError as e:
        warn(f'TerminateJobObject failed ({e}); killing the process we started by handle')
        with contextlib.suppress(OSError):
            proc.kill()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        warn('the process is still alive after 10 s; kill-on-close ends it when this helper exits')


_HARNESS_DIR = re.compile(r'^polaris-harness-[0-9a-f]{16}$')


class Workdir:
    """polaris-harness-<16 hex> in the temp folder, owned by a named job of the same name."""

    def __init__(self):
        self.name = 'polaris-harness-' + secrets.token_hex(8)
        self.job = Job('Local\\' + self.name)  # first: the folder never exists without its owner
        self.path = os.path.join(tempfile.gettempdir(), self.name)
        os.mkdir(self.path)

    def remove(self, tries=40, delay=0.1):
        """Delete the folder (Chrome may hold files for a moment). A leftover is swept next run."""
        for _ in range(tries):
            shutil.rmtree(self.path, ignore_errors=True)
            if not os.path.exists(self.path):
                return
            time.sleep(delay)

    def close(self):
        self.job.close()


def _job_state(name):
    """'live' when a job of that name exists, 'dead' when it does not, else 'unknown'."""
    w = _win()
    h = w.k.OpenJobObjectW(JOB_OBJECT_QUERY, False, name)
    if h:
        w.k.CloseHandle(h)
        return 'live'
    return 'dead' if w.ct.get_last_error() == ERROR_FILE_NOT_FOUND else 'unknown'


def sweep(directory=None):
    """Remove polaris-harness-<hex> folders whose owner job is gone. Returns the names removed.

    Only real directories with exactly that name are looked at (never a junction or symlink),
    and a folder is removed only when its named job does not exist (error 2).
    """
    if off('sweep'):
        return []
    directory = directory or tempfile.gettempdir()
    removed = []
    for name in os.listdir(directory):
        path = os.path.join(directory, name)
        if not _HARNESS_DIR.match(name) or os.path.islink(path) or os.path.isjunction(path) or not os.path.isdir(path):
            continue
        if not off('sweep-owner') and _job_state('Local\\' + name) != 'dead':
            continue
        shutil.rmtree(path, ignore_errors=True)
        removed.append(name)
    return removed


# ------------------------------------------------------------ allow-list policy
#
# A URL path is served only if all of these hold: its segments are not empty, `.` or `..`
# and hold no `:`, `\` or control character; the first segment is exactly src or tests
# (compared case-insensitively); the real path of the target (junctions and symlinks
# followed) lies inside the real path of that folder; and the target is a regular file.
# Together these refuse other folders, 8.3 names, trailing dots, `::$DATA`, junctions and
# device names (whose real path is outside).

_BAD_CHARS = re.compile(r'[\x00-\x1f\\:]')


def _nc(path):
    return os.path.normcase(path)


def resolve_static(root, allow_dirs, url_path):
    """Map a URL path to a real file. Returns (status, path): 200, 403 (refused), 404."""
    path = urllib.parse.unquote(url_path)
    if not path.startswith('/'):
        return 403, None
    parts = path.split('/')[1:]
    if not parts or any(p in ('', '.', '..') or _BAD_CHARS.search(p) for p in parts):
        return 403, None
    if parts[0].lower() not in allow_dirs and not off('top-folder'):
        return 403, None
    root = os.path.realpath(root)
    try:
        base = os.path.realpath(os.path.join(root, parts[0]))
        joined = os.path.join(root, *parts)
        target = os.path.abspath(joined) if off('realpath') else os.path.realpath(joined)
    except (OSError, ValueError):
        return 403, None
    if not _nc(target).startswith(_nc(base) + os.sep):
        return 403, None
    return (200, target) if os.path.isfile(target) else (404, None)


# ---------------------------------------------------------------- static server

def _make_handler(root, posts, gets, file_map, allow_dirs):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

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

        def _serve_file(self, send_body):
            url_path = urllib.parse.urlsplit(self.path).path
            if url_path in gets:  # generated routes first, by exact path
                return self._send(200, gets[url_path](), 'application/json', send_body=send_body)
            target = file_map.get(url_path)
            if target is None:
                status, target = resolve_static(root, allow_dirs, url_path)
                if status != 200:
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
            with open(target, 'rb') as f:  # no socket timeout: a slow reader must not cut a big file short
                f.seek(start)
                left = length
                while left > 0:
                    chunk = f.read(min(left, 1 << 20))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)

        def do_GET(self):
            self._serve_file(True)

        def do_HEAD(self):
            self._serve_file(False)

        def do_POST(self):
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
        # Chrome closing a connection (or being ended) is normal, not an error.
        if isinstance(sys.exc_info()[1], (ConnectionError, TimeoutError)):
            return
        super().handle_error(request, client_address)


def serve_root(root=ROOT, posts=None, gets=None, file_map=None, allow_dirs=ALLOW_DIRS):
    """Start the allow-listed static server on 127.0.0.1, random free port, in a thread.

    posts: {'/path': fn(body: bytes, query: dict, headers) -> (status, reply_bytes)}
    gets: {'/path': fn() -> bytes}, answered as JSON before anything else
    file_map: {'/path': local file}, one explicit file at one exact URL (GET, HEAD, Range)
    Returns (server, port). Stop with server.shutdown(); server.server_close().
    """
    handler = _make_handler(root, posts or {}, gets or {}, dict(file_map or {}), tuple(allow_dirs))
    server = _Server(('127.0.0.1', 0), handler)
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
    for var in ('ProgramFiles', 'ProgramFiles(x86)', 'LocalAppData'):
        if os.environ.get(var):
            candidates.append(os.path.join(os.environ[var], 'Google', 'Chrome', 'Application', 'chrome.exe'))
    for var in ('ProgramFiles(x86)', 'ProgramFiles'):
        if os.environ.get(var):
            candidates.append(os.path.join(os.environ[var], 'Microsoft', 'Edge', 'Application', 'msedge.exe'))
    for c in candidates:
        if os.path.isfile(c):
            return c
    raise HarnessError('no Chrome or Edge found in the standard places; pass --chrome PATH')


class Browser:
    """One Chrome process tree, in the work folder's job, with its profile inside the folder."""

    def __init__(self, exe, work, headless=True):
        self.exe, self.work, self.headless, self.proc = exe, work, headless, None

    def start(self, url):
        args = [
            self.exe, f'--user-data-dir={os.path.join(self.work.path, "profile")}',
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
        try:
            self.proc = spawn(args, self.work.job, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL)
        except OSError as e:
            raise HarnessError(f'could not start the browser: {e}')

    def alive(self):
        return self.proc is not None and self.proc.poll() is None

    def stop(self):
        if self.proc is not None:
            stop(self.work.job, self.proc)

# ------------------------------------------------- tokenizer, boundary, discovery
#
# A small JavaScript tokenizer: enough to find identifiers, strings and import
# specifiers without being fooled by comments, strings, template text or regular
# expression literals. It serves the core boundary check and the misnamed-test check.

_TOKEN = re.compile(r"""
    (?P<ws>\s+) | (?P<lc>//[^\n]*) | (?P<bc>/\*.*?\*/)
  | (?P<str>'(?:[^'\\\n]|\\.)*'|"(?:[^"\\\n]|\\.)*")
  | (?P<tick>`) | (?P<id>[A-Za-z_$][\w$]*) | (?P<num>\d[\w.]*) | (?P<slash>/)
  | (?P<open>\{) | (?P<close>\}) | (?P<p>\?\.|\.\.\.|\S)
""", re.X | re.S)
_REGEX = re.compile(r'/(?:[^/\\\[\n]|\\.|\[(?:[^\]\\\n]|\\.)*\])+/[A-Za-z]*')
_TEMPLATE = re.compile(r'[`\\]|\$\{')
_REGEX_AFTER = frozenset('(,=:[!&|?{};+-*%<>~^}')
_REGEX_KEYWORDS = frozenset('return typeof instanceof in of new delete void throw case do else yield await'.split())


def tokens(text):
    """[(kind, text, line)] with comments dropped. Kinds: id, str (its contents), num, regex, tpl, p."""
    out = []
    stack = []           # 'b' for a `{`, 't' for the `${` of a template literal
    pos, line, in_template = 0, 1, False
    while pos < len(text):
        if in_template:
            m = _TEMPLATE.search(text, pos)
            if not m:
                break
            line += text.count('\n', pos, m.end())
            pos = m.end()
            if m.group() == '\\':
                line += text.count('\n', pos, pos + 1)
                pos += 1
            elif m.group() == '`':
                in_template = False
                out.append(('tpl', '', line))
            else:
                in_template = False
                stack.append('t')
                out.append(('p', '${', line))
            continue
        m = _TOKEN.match(text, pos)
        kind, tok, start, pos = m.lastgroup, m.group(), pos, m.end()
        if kind in ('ws', 'lc', 'bc'):
            line += tok.count('\n')
        elif kind == 'slash':
            prev = out[-1] if out else None
            regex_ok = prev is None or (prev[0] == 'p' and prev[1] in _REGEX_AFTER) \
                or (prev[0] == 'id' and prev[1] in _REGEX_KEYWORDS)
            rm = _REGEX.match(text, start) if regex_ok else None
            if rm:
                pos = rm.end()
                out.append(('regex', rm.group(), line))
            else:
                out.append(('p', '/', line))
        elif kind == 'tick':
            in_template = True
        elif kind == 'open':
            stack.append('b')
            out.append(('p', '{', line))
        elif kind == 'close':
            if (stack.pop() if stack else 'b') == 't':
                in_template = True
            else:
                out.append(('p', '}', line))
        elif kind == 'str':
            out.append(('str', tok[1:-1], line))
            line += tok.count('\n')
        else:
            out.append((kind, tok, line))
    return out


# Browser services that code under src/core/ must not use. WebGPU flag constants
# (GPUBufferUsage, GPUTextureUsage, GPUMapMode, GPUShaderStage, GPUColorWrite) are allowed.
_FORBIDDEN = frozenset(
    'document window navigator File Blob fetch Response localStorage indexedDB OffscreenCanvas '
    'createImageBitmap Worker location globalThis self XMLHttpRequest Image ImageData ImageDecoder '
    'requestAnimationFrame'.split())
_FORBIDDEN_PREFIXES = ('FileSystem', 'HTML', 'DOM')


def _source_files(folder):
    """Every .js file under `folder` (real directories only), sorted, as (posix path, absolute path)."""
    found = []
    for base, dirs, names in os.walk(folder):
        dirs[:] = sorted(d for d in dirs if not os.path.islink(os.path.join(base, d)) and not os.path.isjunction(os.path.join(base, d)))
        for n in names:
            if n.lower().endswith('.js'):
                found.append(os.path.join(base, n))
    return sorted(found)


def _read(path):
    with open(path, encoding='utf-8', errors='replace') as f:
        return f.read()


def core_problems(root):
    """Lines like `src/core/x.js:12 uses `document`` for every boundary problem under src/core/."""
    problems = []
    for path in _source_files(os.path.join(root, 'src', 'core')):
        rel = os.path.relpath(path, root).replace(os.sep, '/')
        toks = tokens(_read(path))
        for i, (kind, text, line) in enumerate(toks):
            if kind != 'id':
                continue
            prev = toks[i - 1][1] if i else ''
            nxt = toks[i + 1][1] if i + 1 < len(toks) else ''
            if prev in ('.', '?.'):
                continue
            if (text in _FORBIDDEN or text.startswith(_FORBIDDEN_PREFIXES)) and not (prev in ('{', ',') and nxt == ':') \
                    and not off('core-names'):
                problems.append(f'{rel}:{line} uses `{text}`')
            spec = None
            if text == 'from' and toks[i + 1:i + 2] and toks[i + 1][0] == 'str':
                spec = toks[i + 1][1]
            elif text == 'import' and nxt == '(':
                if toks[i + 2:i + 3] and toks[i + 2][0] == 'str':
                    spec = toks[i + 2][1]
                elif not off('core-imports'):
                    problems.append(f'{rel}:{line} imports with import() and no plain string specifier')
            elif text == 'import' and toks[i + 1:i + 2] and toks[i + 1][0] == 'str':
                spec = toks[i + 1][1]
            if spec is not None and not off('core-imports'):
                target = posixpath.normpath(posixpath.join(posixpath.dirname(rel), spec))
                if not (spec.startswith(('./', '../')) and target.startswith('src/core/')):
                    problems.append(f'{rel}:{line} imports {spec} (outside src/core/)')
    return problems


def _exports_tests(toks):
    for i, (kind, text, _) in enumerate(toks):
        if kind != 'id' or text != 'export' or i + 1 >= len(toks):
            continue
        a = toks[i + 1]
        if a[0] == 'id' and a[1] in ('const', 'let', 'var', 'function') and toks[i + 2:i + 3] and toks[i + 2][1] == 'tests':
            return True
        if a[1] == '{':
            j = i + 2
            while j < len(toks) and toks[j][1] != '}':
                if toks[j][0] == 'id' and toks[j][1] == 'tests' and not (toks[j + 1:j + 2] and toks[j + 1][1] == 'as'):
                    return True
                j += 1
    return False


def discover(root):
    """(test files, problems): tests/**/*.test.js as posix paths, and misnamed test files."""
    files, problems = [], []
    for path in _source_files(os.path.join(root, 'tests')):
        rel = os.path.relpath(path, root).replace(os.sep, '/')
        if rel.lower().endswith('.test.js'):
            files.append(rel)
        elif not off('misnamed') and _exports_tests(tokens(_read(path))):
            problems.append(f'FAIL {rel} exports `tests` but is not named *.test.js')
    return sorted(files), problems


# ------------------------------------------------------------------- judging
#
# The page sends facts, never verdicts. Everything below decides, in Python only.

LATE_MS = 250

# Tests whose break is hit from outside src/, because the code under test is not product code
# (the runner's own ctx.near; the browser's WebGPU). Adding an entry is a reviewed change here.
SELFTEST_BREAKS = {
    'selftest-near-accepts-all': 'ctx.near lives in tests/runner.js',
    'selftest-wrong-clear-colour': 'the code under test is the browser WebGPU',
}


def check_shape(result):
    """Raise HarnessError('malformed result: ...') unless the result has exactly the documented types."""
    def need(ok, why):
        if not ok:
            raise HarnessError('malformed result: ' + why)

    def kind(x, *types):
        return isinstance(x, types) and not isinstance(x, bool)

    def str_or_none(x):
        return x is None or isinstance(x, str)

    need(isinstance(result, dict), 'not an object')
    for key in ('files', 'tests', 'late'):
        need(isinstance(result.get(key), list), f'{key} is not a list')
    need(str_or_none(result.get('stopped')), 'stopped is not text or null')
    need(kind(result.get('ms'), int, float), 'ms is not a number')
    for f in result['files']:
        need(isinstance(f, dict) and isinstance(f.get('path'), str) and kind(f.get('tests'), int)
             and str_or_none(f.get('error')), 'a files entry is wrong')
    for e in result['late']:
        need(isinstance(e, dict) and e.get('when') in ('between', 'after') and isinstance(e.get('msg'), str),
             'a late entry is wrong')
    for t in result['tests']:
        need(isinstance(t, dict) and isinstance(t.get('file'), str) and isinstance(t.get('name'), str)
             and isinstance(t.get('break'), str) and str_or_none(t.get('malformed'))
             and isinstance(t.get('runs'), list), 'a test entry is wrong')
        for r in t['runs']:
            need(isinstance(r, dict) and r.get('kind') in ('normal', 'broken') and str_or_none(r.get('threw'))
                 and isinstance(r.get('uncaught'), list) and all(isinstance(x, str) for x in r['uncaught'])
                 and isinstance(r.get('gpu'), list) and all(isinstance(x, str) for x in r['gpu'])
                 and kind(r.get('scopes'), int) and kind(r.get('timers'), int) and kind(r.get('ms'), int, float)
                 and isinstance(r.get('timedOut'), bool) and str_or_none(r.get('harness')),
                 f'a run of "{t["name"][:60]}" is wrong')
            lost = r.get('lost')
            need(lost is None or (isinstance(lost, dict) and isinstance(lost.get('reason'), str)
                                  and isinstance(lost.get('message'), str)), 'a lost entry is wrong')
            need(isinstance(r.get('hits'), list) and all(
                isinstance(h, dict) and isinstance(h.get('name'), str) and str_or_none(h.get('from'))
                for h in r['hits']), 'a hits entry is wrong')


def first_problem(run):
    """Why a run is not clean: all its problems in the order of the design note, or None when clean."""
    found = []
    if run['threw']:
        found.append('threw: ' + run['threw'])
    found += run['uncaught'] + run['gpu']
    if run['scopes'] > 0:
        found.append(f"left {run['scopes']} GPU error scope(s) open")
    if run['scopes'] < 0:
        found.append(f"popped {-run['scopes']} of the harness's GPU error scopes")
    if run['lost']:
        found.append(f"GPU device lost ({run['lost']['reason']}): {run['lost']['message']}")
    if run['timers']:
        found.append(f"left {run['timers']} timer(s) pending")
    return '; '.join(found) or None


def _checked_from_src(run, brk):
    return any(h['name'] == brk and h['from'] and h['from'].startswith('/src/') and not h['from'].endswith('/testhooks.js')
               for h in run['hits'])


def judge_test(t, run_timeout_ms):
    """(status, reason) for one test. Statuses: PASS, FAIL, ERROR. First matching rule wins."""
    runs = t['runs']
    for r in runs:
        if r['harness']:
            return 'ERROR', 'harness: ' + r['harness']
    for r in runs:
        if r['timedOut']:
            return 'ERROR', f"timed out after {run_timeout_ms} ms in the {r['kind']} run"
    if len(runs) != 3 or [r['kind'] for r in runs] != ['normal', 'broken', 'normal']:
        raise HarnessError(f'malformed result: "{t["name"][:60]}" did not run normal, broken, normal')
    n1, b, n2 = runs
    brk = t['break']
    why = first_problem(n1)
    if why:
        return 'FAIL', 'normal run failed: ' + why
    if first_problem(b) is None and not off('must-fail'):
        return 'FAIL', f'cannot fail: the rule passed with break "{brk}" on'
    if not _checked_from_src(b, brk) and brk not in SELFTEST_BREAKS and not off('src-hit'):
        paths = sorted({h['from'] or '?' for h in b['hits'] if h['name'] == brk})
        return 'FAIL', f'break "{brk}" was not checked by code under src/ (' + (
            'checked from: ' + ', '.join(paths) if paths else 'never checked') + ')'
    why = first_problem(n2)
    if why and not off('normal-again'):
        return 'FAIL', 'normal run after the broken run failed: ' + why
    return 'PASS', None


def judge(plan, result):
    """The verdict of one run: rows, suite-level failures and the exit code. Raises HarnessError."""
    check_shape(result)
    if result['stopped'] and not result['files']:
        raise HarnessError(result['stopped'])
    paths = [f['path'] for f in result['files']]
    if not off('plan-check'):
        for p in plan['files']:
            if p not in paths:
                raise HarnessError(f'result does not cover {p}')
        if paths != plan['files']:
            raise HarnessError('malformed result: files differ from the plan')
    failures = []
    for f in result['files']:
        if f['error']:
            failures.append(f"load {f['path']}: {f['error']}")
        elif f['tests'] == 0 and not off('empty-file'):
            failures.append(f"{f['path']} exports no tests")
    rows, seen = [], set()
    for t in result['tests']:
        ms = sum(r['ms'] for r in t['runs'])
        if t['malformed']:
            status, reason = 'FAIL', 'malformed test: ' + t['malformed']
        elif t['name'] in seen:
            status, reason = 'FAIL', 'duplicate test name'
        else:
            seen.add(t['name'])
            status, reason = judge_test(t, plan['runTimeoutMs'])
        rows.append({'name': t['name'], 'status': status, 'reason': reason, 'ms': ms,
                     'exempt': t['break'] in SELFTEST_BREAKS})
    for e in result['late']:
        failures.append('error ' + ('between tests' if e['when'] == 'between' else 'after the last test') + ': ' + e['msg'])
    counts = {s: sum(1 for r in rows if r['status'] == s) for s in ('PASS', 'FAIL', 'ERROR')}
    not_run = max(0, sum(f['tests'] for f in result['files']) - len(rows))
    if counts['ERROR'] or result['stopped'] or not rows:
        code = EXIT_ERROR
    else:
        code = EXIT_FAIL if counts['FAIL'] or failures else EXIT_OK
    return {'rows': rows, 'failures': failures, 'counts': counts, 'not_run': not_run,
            'stopped': result['stopped'], 'exit': code, 'ms': result['ms']}


def print_summary(v, wall_s, filtered):
    for r in v['rows']:
        mark = {'PASS': 'ok  ', 'FAIL': 'FAIL', 'ERROR': 'ERR '}[r['status']]
        say(f"{mark} \"{r['name']}\"  ({r['ms']:.0f} ms){'  (self-test exemption)' if r['exempt'] and r['status'] == 'PASS' else ''}")
        if r['reason']:
            say('       ' + ' '.join(r['reason'].split()))
    for f in v['failures']:
        say('FAIL ' + ' '.join(f.split()))
    c = v['counts']
    line = f"{len(v['rows'])} tests, {c['PASS']} passed, {c['FAIL']} failed" + (f", {c['ERROR']} errors" if c['ERROR'] else '')
    if v['not_run']:
        line += f"; {v['not_run']} not run" + (' (--filter)' if filtered else '')
    say(line + f"; wall {wall_s:.2f} s (in page {v['ms'] / 1000:.2f} s)")
    if filtered:
        say('a filtered run does not show that the suite passes')


# ------------------------------------------------------------------- `test`

def _wait_for_result(received, browser, timeout_s, state):
    """Block until the result arrives. Returns an error text, or None on success."""
    deadline = time.perf_counter() + timeout_s
    while not received.wait(0.05):
        last = state.get('progress')
        where = f'; last test started: "{last}"' if last else '; no test had started'
        if time.perf_counter() > deadline:
            return f'timed out after {timeout_s:g} s waiting for the runner{where}'
        if not browser.alive():
            if received.wait(0.2):
                return None
            return f'Chrome exited (code {browser.proc.returncode}) before the runner reported{where}'
    return None


def cmd_test(args):
    t_start = time.perf_counter()
    root = str(repo_root())
    exe = find_chrome(args.chrome)
    files, problems = discover(root)
    problems += ['FAIL core boundary: ' + p for p in core_problems(root)]
    if not files:
        raise HarnessError('no test files (tests/**/*.test.js) found')
    token = secrets.token_hex(16)
    plan = {'files': files, 'filter': args.filter, 'runTimeoutMs': int(args.run_timeout * 1000), 'lateMs': LATE_MS,
            'switches': sorted(SWITCHES), 'off': [os.environ[OFF_VAR]] if os.environ.get(OFF_VAR) else []}
    received, lock = threading.Event(), threading.Lock()
    state = {'result': None, 'progress': None, 'refused': []}

    def authorised(headers, what):
        if off('token') or hmac.compare_digest(headers.get('X-Polaris-Token', ''), token):
            return True
        state['refused'].append(f'{what} POST without the run token')
        return False

    def on_result(body, query, headers):
        with lock:
            if not authorised(headers, 'result'):
                return 403, b'{}'
            if state['result'] is None:  # the first valid result is the result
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

    sweep()
    work = Workdir()
    error, interrupted = None, False
    server = None
    try:
        server, port = serve_root(root, {'/result': on_result, '/progress': on_progress},
                                  gets={'/harness/plan': lambda: json.dumps(plan).encode('utf-8')})
        url = f'http://127.0.0.1:{port}/tests/runner.html?token={token}'
        browser = Browser(exe, work, headless=not args.keep_open)
        try:
            browser.start(url)
            error = _wait_for_result(received, browser, args.timeout, state)
            if error is None and args.keep_open:
                say('--keep-open: Chrome and the server stay up. Close the Chrome window or press Ctrl-C to stop.')
                while browser.alive():
                    time.sleep(0.2)
        except KeyboardInterrupt:
            interrupted = True
            error = 'interrupted'
        finally:
            signal.signal(signal.SIGINT, signal.SIG_IGN)  # a second Ctrl-C must not cut the clean-up short
            browser.stop()
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        if server is not None:
            server.shutdown()
            server.server_close()
        work.remove()
        work.close()
    wall = time.perf_counter() - t_start

    if error is None and state['refused']:
        error = '; '.join(sorted(set(state['refused'])))
    if error is not None:
        say(f'HARNESS ERROR: {error}')
        return EXIT_ERROR
    v = judge(plan, state['result'])
    print_summary(v, wall, bool(args.filter))
    for p in problems:
        say(p)
    if v['stopped']:
        say(f"HARNESS ERROR: {v['stopped']}")
    if not v['rows']:
        say('HARNESS ERROR: no tests ran' + (f' (filter: {args.filter!r})' if args.filter else ''))
    if interrupted:
        return EXIT_ERROR
    return EXIT_ERROR if v['exit'] == EXIT_ERROR else (EXIT_FAIL if problems or v['exit'] == EXIT_FAIL else EXIT_OK)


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
    p.add_argument('--keep-open', action='store_true',
                   help='open a visible Chrome window and leave it up after the run, until it is closed')
    p.set_defaults(func=cmd_test)

    return parser


def main(argv=None):
    args = _build_parser().parse_args(argv)
    code = EXIT_ERROR
    try:
        if os.environ.get(OFF_VAR) and os.environ[OFF_VAR] not in SWITCHES:
            raise HarnessError(f'unknown switch in {OFF_VAR}: {os.environ[OFF_VAR]}')
        if selfcheck_mode():
            say(f'SELFCHECK MODE: not a real test run (off: {os.environ.get(OFF_VAR) or "nothing"})')
        code = args.func(args)
    except HarnessError as e:
        say(f'HARNESS ERROR: {e}')
    except KeyboardInterrupt:
        say('HARNESS ERROR: interrupted')
    except Exception as e:  # never let a traceback look like a test failure (exit 1)
        say(f'HARNESS ERROR: {type(e).__name__}: {e}')
    if selfcheck_mode():
        say(f'selfcheck mode: would exit {code}')
        return EXIT_ERROR
    return code


if __name__ == '__main__':
    sys.exit(main())
