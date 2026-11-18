"""simrun: shared run-folder runtime for the simulation kits.

Runs are local. The optional extension simrun_remote.py (attached as kit.remote) sends
them to other computers over ssh; this file never imports it.

Standard library only, Python 3.9 or newer. The template is simrun.py in the simrun repository.
Each kit carries a byte-identical copy at <kit>/simrun.py; the simrun repository's
test_simrun_copies.py compares the checksums. This file names no kit and no package:
everything kit-specific comes in through a Kit object.

Contract in short
-----------------
- A run is a folder <runs_root>/<stem>-N. runs_root is env <PREFIX>_RUNS, else
  ~/<kit name>/runs. It must not lie in a synced folder: a folder with a Syncthing marker
  (.stfolder) in it or a parent, or inside a folder named in SIMRUN_REFUSE_ROOTS
  (os.pathsep-separated). <stem> is the calculation name or --name (A-Za-z0-9._-, first
  character a letter, digit or '_'). N is the next free integer; the folder is created with mkdir, so two prepares at the same moment
  get different N.
- The folder holds job.json, run.sh, STATUS, pid, run.out, one log per step, inputs/,
  tmp/ (TMPDIR for the steps, emptied when the run is done), a copy of simrun.py, the
  worker files the kit copies in, versions.json (written by the worker), result.json
  (written by collect) and .lock (held while a run is started or cancelled).
- STATUS is one of: prepared (no file yet, or set just before a start), running, done,
  "failed <rc>", cancelled.
- An inline calculation (Calculation(inline=True)) does its work in prepare, inside the
  kit process; its folder has no run.sh and STATUS is done at once.
- run.sh is POSIX sh. It appends all output to run.out, writes pid and STATUS, runs the
  steps as "run_step LOG CMD ..." and stops at the first failing step.
- resume re-runs run.sh in the same folder with SIMRUN_RESUME=1; reset_files stay and
  workers skip the parts they finished before.
- collect writes result.json with outputs, checks, checks_summary and provenance.
- Files are written to "<name>.<pid>.tmp" in the same folder, flushed, fsynced and
  renamed, so a crash never leaves a half-written file under the final name. run.sh
  deletes every "*.<digits>.tmp" file in the run folder when it starts, so do not give
  real outputs such names.

Loading (in the kit's main.py, never "import simrun")
-----------------------------------------------------
    import importlib.util, sys
    from pathlib import Path
    SCRIPT_DIR = Path(__file__).resolve().parent

    def _load_simrun():
        name = "toy_kit.simrun"
        if name in sys.modules:
            return sys.modules[name]
        spec = importlib.util.spec_from_file_location(name, SCRIPT_DIR / "simrun.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module

Complete minimal kit
--------------------
main.py:

    import argparse, shutil, sys
    simrun = _load_simrun()
    KIT = simrun.Kit("toy-kit", "toy_kit", "0.1.0", SCRIPT_DIR,
                     engines=[simrun.Engine("toy-python", sys.executable)],
                     setup_hint="install python3")
    simrun.load_package(KIT)

    def prepare_square(run_dir, params, host, np):
        shutil.copy2(SCRIPT_DIR / "worker.py", run_dir / "worker.py")
        return [simrun.Step("toy-python", ["worker.py", "job.json"])]

    def collect_square(run_dir, job):
        data = simrun.read_json(run_dir / "square.json")
        return {"value": data["value"],
                "outputs": {"square": "square.json"},
                "checks": [simrun.check("value", data["value"], lo=0)]}

    KIT.register(simrun.Calculation("square", prepare_square, collect_square))

    def main(argv=None):
        parser = argparse.ArgumentParser(prog="toy-kit")
        sub = parser.add_subparsers(dest="command", required=True)
        p = sub.add_parser("square")
        p.add_argument("x", type=float)
        simrun.add_run_options(p, KIT)
        p.set_defaults(func=lambda a: simrun.result_exit_code(
            simrun.run_calculation(KIT, "square", {"x": a.x}, a)))
        simrun.add_run_commands(KIT, sub)
        return simrun.dispatch(parser.parse_args(argv))

    if __name__ == "__main__":
        sys.exit(main())

worker.py (copied into the run folder; it runs there, so "import simrun" finds the copy):

    import json, sys
    import simrun
    simrun.write_versions("toy-python")          # first action
    job = simrun.read_json(sys.argv[1])
    x = job["params"]["x"]
    simrun.write_json("square.json", {"value": x * x})
"""

from __future__ import annotations

import contextlib
import datetime as _dt
import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import types
from pathlib import Path

try:
    import fcntl
except ImportError:  # pragma: no cover - not on POSIX
    fcntl = None

SIMRUN_VERSION = "1"

# File names inside a run folder.
JOB_FILE = "job.json"
RESULT_FILE = "result.json"
STATUS_FILE = "STATUS"
PID_FILE = "pid"
RUN_SCRIPT = "run.sh"
RUN_OUT = "run.out"
VERSIONS_FILE = "versions.json"
INPUTS_DIR = "inputs"
TMP_DIR = "tmp"
SIMRUN_FILE = "simrun.py"
LOCK_FILE = ".lock"
REMOTE_FILE = "remote.json"   # present when the run went to a remote host (simrun_remote.py)

PROVENANCE_SCHEMA = 1
DEFAULT_MIN_FREE_GB = 15.0
WARN_FREE_GB = 30.0
CHECK_ORDER = ("pass", "skip", "warn", "fail")   # worst last

_SAFE_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._-]*\Z")
_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")


class SimrunError(Exception):
    """A failure with a message for the user. main prints it and exits 1."""


# ── names and small helpers ─────────────────────────────────────────────────

def check_name(name, what="name") -> str:
    """Return name if it is a safe folder name, else raise SimrunError."""
    name = str(name)
    if not _SAFE_NAME.match(name) or name in (".", ".."):
        raise SimrunError(f"{what} {name!r} is not allowed: use only letters, digits, '.', '_' "
                          f"and '-', and start with a letter, a digit or '_'")
    return name


def now_iso() -> str:
    """Local time with offset, in milliseconds so that runs started in the same second sort."""
    return _dt.datetime.now().astimezone().isoformat(timespec="milliseconds")


def env_prefix_for(kit_name: str) -> str:
    """'em-kit' -> 'EM_KIT'."""
    return re.sub(r"[^A-Za-z0-9]", "_", kit_name).upper()


def _is_inside(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def sync_reason(path) -> str:
    """Why path lies in a synced folder, or "" when it does not.

    A folder is synced when it or one of its parents holds a Syncthing marker (.stfolder),
    or when it lies inside a folder listed in SIMRUN_REFUSE_ROOTS (folders separated by
    os.pathsep; for sync tools that leave no marker). Symbolic links are resolved first."""
    real = Path(path).expanduser().resolve()
    for folder in (real, *real.parents):
        try:
            if (folder / ".stfolder").exists():
                return f"{folder} holds a Syncthing marker (.stfolder)"
        except OSError:
            continue
    for item in os.environ.get("SIMRUN_REFUSE_ROOTS", "").split(os.pathsep):
        if item.strip() and _is_inside(real, Path(item.strip()).expanduser()):
            return f"{item.strip()} is listed in SIMRUN_REFUSE_ROOTS"
    return ""


def _refuse_synced(path, what="run folder") -> None:
    """Raise when path lies in a synced folder (a sync tool would copy half-written files)."""
    reason = sync_reason(path)
    if reason:
        raise SimrunError(f"the {what} {path} is in a synced folder ({reason}); run output "
                          f"must stay outside it. Copy the run folder to another place first.")


def say(args, text: str) -> None:
    """Progress text: stdout normally, stderr with --json so stdout stays pure JSON."""
    print(text, file=sys.stderr if getattr(args, "json", False) else sys.stdout, flush=True)


# ── safe writing ────────────────────────────────────────────────────────────

def _fsync_dir(folder: Path) -> None:
    try:
        fd = os.open(str(folder), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


@contextlib.contextmanager
def atomic_open(path, mode="wb", encoding=None):
    """Open "<name>.<pid>.tmp" next to path for writing; rename it to path on success.

    Use it for large files, for example: with atomic_open(p) as f: numpy.save(f, a).
    On an exception the tmp file is removed and an old file at path stays untouched.
    """
    if "w" not in mode:
        raise ValueError("atomic_open writes only; use mode 'w' or 'wb'")
    path = Path(path)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    if "b" not in mode and encoding is None:
        encoding = "utf-8"
    handle = open(tmp, mode, encoding=encoding)
    try:
        yield handle
        handle.flush()
        os.fsync(handle.fileno())
        handle.close()
        os.replace(tmp, path)
    except BaseException:
        handle.close()
        with contextlib.suppress(FileNotFoundError):
            tmp.unlink()
        raise
    _fsync_dir(path.parent)


def write_bytes(path, data: bytes) -> None:
    with atomic_open(path, "wb") as handle:
        handle.write(data)


def write_text(path, text: str) -> None:
    with atomic_open(path, "w") as handle:
        handle.write(text)


def _plain(value):
    """A numpy scalar or 0-d array (anything with .item()) as a plain Python value."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    item = getattr(value, "item", None)
    if callable(item):
        try:
            return item()
        except (TypeError, ValueError):
            return value
    return value


def _json_default(obj):
    """json.dumps fallback: numpy scalars and arrays (.tolist()), objects with .item(), paths."""
    for attr in ("tolist", "item"):
        method = getattr(obj, attr, None)
        if callable(method):
            try:
                return method()
            except (TypeError, ValueError):
                continue
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (set, frozenset, tuple)):
        return list(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def write_json(path, data) -> None:
    """Write data as indented JSON, atomically. numpy scalars and arrays become plain
    numbers and lists. A value that cannot be serialised raises before any file is touched."""
    text = json.dumps(data, indent=1, ensure_ascii=False, default=_json_default) + "\n"
    write_text(path, text)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def tail(path, n: int = 15) -> str:
    """The last n lines of a text file, or "" when it cannot be read.

    Reads backwards from the end in blocks, so a large run.out costs little memory.
    Control characters other than tab are removed (a run.out pulled from another host
    may carry terminal escape sequences), so the text is safe to print.
    """
    n = max(int(n), 0)
    try:
        with open(path, "rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            block = 65536
            while True:
                start = max(0, size - block)
                handle.seek(start)
                data = handle.read(size - start)
                if start == 0 or data.count(b"\n") > n:
                    break
                block *= 2
    except OSError:
        return ""
    lines = data.decode("utf-8", errors="replace").splitlines()
    if start > 0:
        lines = lines[1:]   # the first line may be cut
    lines = [re.sub(r"[\x00-\x08\x0a-\x1f\x7f-\x9f]", "", line) for line in lines[-n:]]
    return "\n".join(lines) if n else ""


def write_versions(engine: str, packages=(), path=VERSIONS_FILE) -> dict:
    """For workers: record the Python and package versions in versions.json.

    Format: {engine: {"version": "3.12.1", "python": "3.12.1", "executable": ...,
    "packages": {name: version}}}. "version" is the Python version (the spec's key);
    "python" is the same value. A package that is not installed gets the version null.
    collect merges the file into provenance.engines.
    """
    try:
        from importlib import metadata as _md
    except ImportError:  # pragma: no cover - Python < 3.8
        _md = None
    found = {}
    for name in packages:
        version = None
        if _md is not None:
            try:
                version = _md.version(name)
            except Exception:  # noqa: BLE001 - not installed or broken metadata
                version = None
        found[name] = version
    python = sys.version.split()[0]
    data = {engine: {"version": python, "python": python, "executable": sys.executable,
                     "packages": found}}
    write_json(path, data)
    return data


# ── kit, engines, steps, calculations ───────────────────────────────────────

class Engine:
    """A program that runs steps, for example "em-python" (the abTEM venv's python).

    local_cmd: a string (split like a shell line), a list, or a callable returning a
    string, a list or None. It gives the argv prefix of each step. "{np}" is replaced.
    check_argv: arguments appended to the command for a health check (doctor).
    threads_env: variables run.sh sets to np. Empty: run.sh keeps OMP_NUM_THREADS at
    its inherited value, default 1.
    mpi: steps get the launcher prefix when np > 1.
    preamble: shell lines written into run.sh before the steps (raw shell, not quoted).
    hint: what to tell the user when the command is missing (default: Kit.setup_hint).
    """

    def __init__(self, name, local_cmd, check_argv=None, threads_env=("OMP_NUM_THREADS",),
                 mpi=False, *, preamble=(), launcher="mpirun -np {np}", hint=None):
        self.name = check_name(name, "engine name")
        self.local_cmd = local_cmd
        self.check_argv = list(check_argv) if check_argv else None
        self.threads_env = tuple(threads_env or ())
        for var in self.threads_env:
            if not _ENV_NAME.match(var):
                raise SimrunError(f"engine {name}: {var!r} is not a valid variable name")
        self.mpi = bool(mpi)
        self.preamble = [preamble] if isinstance(preamble, str) else list(preamble)
        self.launcher = launcher
        self.hint = hint

    def __repr__(self) -> str:
        return f"Engine({self.name!r})"


class Step:
    """One line of run.sh: run engine with args, output to log (default <args[0] stem>.log)."""

    def __init__(self, engine, args, log=None):
        self.engine = str(engine)
        self.args = [str(a) for a in args]
        self.log = log

    def __repr__(self) -> str:
        return f"Step({self.engine!r}, {self.args!r})"


class Calculation:
    """One kind of calculation of a kit.

    prepare(run_dir, params, host, np) -> list[Step]
        Writes the inputs and worker files into run_dir and returns the steps. It may
        add keys to params; params is saved to job.json afterwards. With inline=True it
        does the whole work itself and returns []; STATUS is then set to done.
    collect(run_dir, job) -> dict
        Reads the finished folder. May return "outputs" ({role: relative path}),
        "checks" (list of check() dicts) and any other keys.
    format(result) -> str   optional text for the terminal summary.
    """

    def __init__(self, name, prepare, collect, format=None, description="", inline=False):
        self.name = check_name(name, "calculation name")
        self.prepare = prepare
        self.collect = collect
        self.format = format
        self.description = description
        self.inline = bool(inline)

    def __repr__(self) -> str:
        return f"Calculation({self.name!r})"


class Kit:
    """Everything kit-specific that simrun needs.

    name: alias such as "em-kit"; package: Python package name such as "em_kit";
    version: the kit version; tool_dir: the kit folder.
    env_prefix: default derived from the name ("EM_KIT"). Keep the default for a kit
        whose runs serve as --from parents: other kits find its runs root through
        runs_root_of(name), which only knows the derived prefix (or pass the parent's
        Kit object to stage_parent as parent_kit).
    reset_files: files run.sh deletes at a fresh start (kept on resume).
    bulky_globs: large outputs (used by the later remote part; stored only).
    engines: list of Engine. hooks: dict, all optional:
        engine_versions(run_dir, job) -> {engine: {...}}  merged into provenance.engines
        post_collect(run_dir, job, result) -> dict|None   may change the result
    min_free_gb: prepare refuses a new run below this much free space
        (env <PREFIX>_MIN_FREE_GB overrides).
    setup_hint: what to run when an engine is missing, e.g. 'em-kit setup-venv'.
    cmd: how the user calls the kit in messages (default: the name, which is the alias).
    modules: module names load_modules() imports when a calculation is not known yet.
    remote: None, or the simrun_remote.Remote that simrun_remote.enable() attached.
        simrun routes remote hosts and remote runs through it and never imports
        simrun_remote itself.
    """

    def __init__(self, name, package, version, tool_dir, *, env_prefix=None, reset_files=(),
                 bulky_globs=(), engines=(), hooks=None, min_free_gb=DEFAULT_MIN_FREE_GB,
                 setup_hint="", cmd=None, modules=()):
        self.name = check_name(name, "kit name")
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", str(package)):
            raise SimrunError(f"package {package!r} is not a valid Python package name")
        self.package = package
        self.version = str(version)
        self.tool_dir = Path(tool_dir)
        self.env_prefix = env_prefix or env_prefix_for(name)
        self.reset_files = tuple(reset_files)
        for fname in self.reset_files:
            check_name(fname, "reset file")
        self.bulky_globs = tuple(bulky_globs)
        self.engines = {}
        for engine in engines:
            self.engines[engine.name] = engine
        self.hooks = dict(hooks or {})
        self.min_free_gb = float(min_free_gb)
        self.setup_hint = setup_hint
        self.cmd = cmd or name
        self.modules = tuple(modules)
        self.calculations = {}
        self.remote = None

    def __repr__(self) -> str:
        return f"Kit({self.name!r})"

    def env(self, suffix: str):
        return os.environ.get(f"{self.env_prefix}_{suffix}")

    def runs_root(self) -> Path:
        """env <PREFIX>_RUNS, else ~/<name>/runs. Not checked; see checked_runs_root()."""
        value = self.env("RUNS")
        return Path(value).expanduser() if value else Path.home() / self.name / "runs"

    def min_free(self) -> float:
        value = self.env("MIN_FREE_GB")
        if value:
            try:
                return float(value)
            except ValueError:
                raise SimrunError(f"{self.env_prefix}_MIN_FREE_GB={value!r} is not a number") from None
        return self.min_free_gb

    def register(self, calc: Calculation) -> Calculation:
        self.calculations[calc.name] = calc
        return calc

    def calculation(self, name) -> Calculation:
        if isinstance(name, Calculation):
            return name
        if name not in self.calculations and self.modules:
            load_modules(self, self.modules, warn=False)
        if name not in self.calculations:
            known = ", ".join(sorted(self.calculations)) or "none"
            raise SimrunError(f"{self.name} has no calculation {name!r} (known: {known})")
        return self.calculations[name]

    def engine(self, name) -> Engine:
        if name not in self.engines:
            known = ", ".join(sorted(self.engines)) or "none"
            raise SimrunError(f"{self.name} has no engine {name!r} (known: {known})")
        return self.engines[name]


def checked_runs_root(kit: Kit, root=None) -> Path:
    """The runs root to write into; refuses one in a synced folder."""
    root = Path(root).expanduser() if root else kit.runs_root()
    reason = sync_reason(root)
    if reason:
        raise SimrunError(
            f"the runs folder {root} is in a synced folder ({reason}); run output must stay "
            f"outside it. Set {kit.env_prefix}_RUNS to a folder outside, for example: "
            f"export {kit.env_prefix}_RUNS=~/{kit.name}/runs")
    return root


# ── package loading ─────────────────────────────────────────────────────────

def load_package(kit: Kit) -> types.ModuleType:
    """Make kit.tool_dir importable as the package kit.package, without __init__.py
    and without touching sys.path. Load simrun.py itself first under
    "<package>.simrun" (see the module docstring)."""
    tool_dir = str(kit.tool_dir.resolve())
    pkg = sys.modules.get(kit.package)
    if pkg is None or list(getattr(pkg, "__path__", [])) != [tool_dir]:
        pkg = types.ModuleType(kit.package)
        pkg.__path__ = [tool_dir]
        pkg.__file__ = None
        sys.modules[kit.package] = pkg
    own = sys.modules.get(f"{kit.package}.simrun")
    if own is not None:
        pkg.simrun = own
    return pkg


def load_modules(kit: Kit, names, warn=True) -> list:
    """Import each "<package>.<name>" whose file exists in tool_dir. A module that
    fails to import is skipped with a warning on stderr."""
    import importlib

    load_package(kit)
    loaded = []
    for name in names:
        if not (kit.tool_dir / f"{name}.py").is_file():
            continue
        try:
            loaded.append(importlib.import_module(f"{kit.package}.{name}"))
        except Exception as exc:  # noqa: BLE001 - report and carry on
            if warn:
                print(f"warning: {kit.name}: {name}.py failed to load: {exc!r}", file=sys.stderr)
    return loaded


# ── hosts and engines ───────────────────────────────────────────────────────

def host_settings(kit: Kit, name=None) -> dict:
    """Settings of the host a run goes to.

    None, "" and "local" give this computer. Another name needs the remote extension
    (kit.remote, see simrun_remote.py); its host dict carries "remote": True.
    """
    if name not in (None, "", "local"):
        if getattr(kit, "remote", None) is not None:
            return kit.remote.host_settings(name)
        raise SimrunError(f"host {name!r}: remote hosts are not built yet in {kit.name}; "
                          f"leave out --host or use --host local (a kit gets remote runs "
                          f"with simrun_remote.enable, see SIMRUN-REMOTE-GUIDE.md)")
    return {
        "name": "local",
        "hostname": socket.gethostname(),
        "default_np": 1,
        "max_np": os.cpu_count() or 1,
        "nice": None,
    }


def resolve_np(requested, host: dict) -> int:
    try:
        np = int(requested) if requested is not None else int(host.get("default_np") or 1)
    except (TypeError, ValueError):
        raise SimrunError(f"--np {requested!r} is not a whole number") from None
    if np < 1:
        raise SimrunError("--np must be at least 1")
    limit = host.get("max_np")
    if limit and np > int(limit):
        raise SimrunError(f"--np {np} is above the limit {limit} of host {host.get('name')}")
    return np


def _remote_engine_argv(kit: Kit, name: str, np: int, host: dict) -> list:
    """The argv prefix of an engine on a remote host, from host["engines"] (the register).

    A leading "~/" in the cmd becomes host["home"] + "/". The launcher goes in front
    when the kit's Engine has mpi=True. "{np}" is replaced. No local file check.
    """
    engine = kit.engine(name)
    label = host.get("name") or "?"
    entry = (host.get("engines") or {}).get(name)
    if not isinstance(entry, dict) or not str(entry.get("cmd") or "").strip():
        if host.get("setup"):
            fix = f"Run: {kit.cmd} remote-setup {label}"
        else:
            register = getattr(getattr(kit, "remote", None), "hosts_path", None) or "the host register"
            fix = f"add hosts.{label}.engines.{name}.cmd to {register}"
        raise SimrunError(f"engine {name} of {kit.name} is not set up on host {label}. {fix}")
    cmd = str(entry["cmd"])
    if cmd.startswith("~/"):
        home = str(host.get("home") or "")
        if not home.startswith("/"):
            raise SimrunError(f"host {label} has no checked home folder for {cmd}. "
                              f"Run: {kit.cmd} hosts check {label}")
        cmd = home.rstrip("/") + "/" + cmd[2:]
    argv = shlex.split(cmd)
    if engine.mpi and entry.get("launcher"):
        argv = shlex.split(str(entry["launcher"])) + argv
    return [a.replace("{np}", str(int(np))) for a in argv]


def engine_argv(kit: Kit, name: str, np: int = 1, host=None) -> list:
    """The argv prefix of an engine. Raises SimrunError when it is missing.

    host: None or a local host dict checks the command on this computer. A remote host
    dict (host["remote"] true) takes the command from host["engines"] without a check.
    """
    if isinstance(host, dict) and host.get("remote"):
        return _remote_engine_argv(kit, name, np, host)
    engine = kit.engine(name)
    cmd = engine.local_cmd
    if callable(cmd):
        cmd = cmd()
    if isinstance(cmd, (str, Path)):
        argv = shlex.split(str(cmd))
    elif cmd:
        argv = [str(a) for a in cmd]
    else:
        argv = []
    hint = engine.hint or kit.setup_hint
    fix = f" Run: {hint}" if hint else ""
    if not argv:
        raise SimrunError(f"engine {name} of {kit.name} is not set up on this host.{fix}")
    argv = [a.replace("{np}", str(int(np))) for a in argv]
    exe = argv[0]
    if "/" in exe:
        path = Path(exe).expanduser()
        if not (path.is_file() and os.access(str(path), os.X_OK)):
            raise SimrunError(f"engine {name}: {path} does not exist or is not executable.{fix}")
        argv[0] = str(path)
    else:
        found = shutil.which(exe)
        if not found:
            raise SimrunError(f"engine {name}: {exe} is not on PATH.{fix}")
        argv[0] = found
    if engine.mpi and np > 1 and engine.launcher:
        argv = shlex.split(engine.launcher.replace("{np}", str(int(np)))) + argv
    return argv


def probe_engine(kit: Kit, name: str, timeout: float = 60) -> dict:
    """For doctor: run the engine with its check_argv. Returns {engine, cmd, ok, output}."""
    try:
        argv = engine_argv(kit, name)
    except SimrunError as exc:
        return {"engine": name, "cmd": None, "ok": False, "output": str(exc)}
    check_argv = kit.engine(name).check_argv
    if not check_argv:
        return {"engine": name, "cmd": argv, "ok": True, "output": "found"}
    try:
        proc = subprocess.run(argv + check_argv, stdin=subprocess.DEVNULL, capture_output=True,
                              text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"engine": name, "cmd": argv, "ok": False, "output": str(exc)}
    output = (proc.stdout + proc.stderr).strip()
    return {"engine": name, "cmd": argv, "ok": proc.returncode == 0,
            "output": "\n".join(output.splitlines()[-5:])}


# ── disk guard ──────────────────────────────────────────────────────────────

def free_space(kit: Kit, root=None) -> dict:
    """Free space on the file system of the runs root (or its nearest existing parent).

    Returns {path, free_gb, min_gb, warn_gb, ok, warn}: ok is False below min_gb
    (new runs are refused), warn is True below 30 GB (doctor shows a warning).
    """
    root = Path(root).expanduser() if root else kit.runs_root()
    probe = root
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    usage = shutil.disk_usage(str(probe))
    free_gb = usage.free / 1e9
    min_gb = kit.min_free()
    return {"path": str(root), "free_gb": round(free_gb, 2), "min_gb": min_gb,
            "warn_gb": WARN_FREE_GB, "ok": free_gb >= min_gb, "warn": free_gb < WARN_FREE_GB}


# ── run.sh ──────────────────────────────────────────────────────────────────

def threads_lines(names, np: int) -> list:
    """Thread variable lines of run.sh."""
    names = [n for n in (names or ()) if n]
    if not names:
        return ["OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}; export OMP_NUM_THREADS"]
    lines = []
    for var in names:
        if not _ENV_NAME.match(var):
            raise SimrunError(f"{var!r} is not a valid variable name")
        lines.append(f"{var}={int(np)}; export {var}")
    return lines


def make_run_sh(kit: Kit, body_lines, host, np: int = 1, header: str = "", *,
                threads_env=None, preamble=(), needs: str = "POSIX sh") -> str:
    """The run.sh frame around body_lines.

    Order: shebang, header comments, cd, exec >>run.out, pid, STATUS running,
    SIMRUN_RESUME export, rm -f reset_files (skipped when SIMRUN_RESUME=1), removal of
    stale "*.<digits>.tmp" files left by an interrupted atomic write, TERM/INT traps,
    thread variables, TMPDIR, PYTHONDONTWRITEBYTECODE, host preamble (host["preamble"]),
    engine preamble ({np} replaced in both), body, emptying tmp/, STATUS done.

    Intended differences from the lammps_kit frame: the resume guard on the rm line and
    the SIMRUN_RESUME line, the stale-tmp line, TMPDIR, PYTHONDONTWRITEBYTECODE and the
    tmp/ cleanup. needs is the text of the "Needs only ..." comment.
    """
    host = host or {}
    np = int(np)
    lines = ["#!/bin/sh"]
    for text in (header or "").splitlines():
        lines.append("# " + text if not text.startswith("#") else text)
    lines += [
        f"# Needs only {needs}. Start it with: sh run.sh",
        'cd "$(dirname "$0")" || exit 1',
        f"exec >>{RUN_OUT} 2>&1",
        f"echo $$ > {PID_FILE}",
        f"echo running > {STATUS_FILE}",
        "SIMRUN_RESUME=${SIMRUN_RESUME:-0}; export SIMRUN_RESUME",
    ]
    if kit.reset_files:
        files = " ".join(shlex.quote(f) for f in kit.reset_files)
        lines.append(f'[ "$SIMRUN_RESUME" = 1 ] || rm -f {files}')
    lines += [
        "find . -name '*.[0-9]*.tmp' -type f -exec rm -f {} +",
        f"trap 'echo \"failed 143\" > {STATUS_FILE}; exit 143' TERM",
        f"trap 'echo \"failed 130\" > {STATUS_FILE}; exit 130' INT",
    ]
    lines += threads_lines(threads_env, np)
    lines.append(f'TMPDIR="$(pwd)/{TMP_DIR}"; export TMPDIR')
    lines.append("PYTHONDONTWRITEBYTECODE=1; export PYTHONDONTWRITEBYTECODE")
    host_pre = host.get("preamble") or []
    if isinstance(host_pre, str):
        host_pre = [host_pre]
    if host_pre:
        lines.append("# host preamble")
        lines += [str(p).replace("{np}", str(np)) for p in host_pre]
    pre = [str(p).replace("{np}", str(np)) for p in (preamble or ())]
    if pre:
        lines.append("# engine preamble")
        lines += pre
    lines.append(f'echo "{kit.name}: start $(date)"')
    lines += list(body_lines)
    lines += [
        f"rm -rf ./{TMP_DIR} && mkdir ./{TMP_DIR}",
        f"echo done > {STATUS_FILE}",
        f'echo "{kit.name}: done $(date)"',
        "",
    ]
    return "\n".join(lines)


def _step_logs(steps) -> list:
    logs, seen = [], set()
    for i, step in enumerate(steps, 1):
        log = step.log
        if not log:
            stem = Path(step.args[0]).stem if step.args else step.engine
            stem = re.sub(r"[^A-Za-z0-9._-]", "_", stem).lstrip(".") or "step"
            log = f"{stem}.log"
            if log in seen:
                log = f"{stem}-{i}.log"
        check_name(log, "log name")
        seen.add(log)
        logs.append(log)
    return logs


def render_steps(kit: Kit, steps, host, np: int = 1, run_name: str = "") -> list:
    """The run.sh body: the run_step function, then one "run_step LOG CMD ..." per step.

    "{np}" and "{run}" in step args are replaced. Every word is shell-quoted.
    host["nice"] (an int) puts "nice -n N" in front of each step command.
    """
    np = int(np)
    host = host or {}
    nice = []
    if host.get("nice") not in (None, "", 0):
        nice = ["nice", "-n", str(int(host["nice"]))]
    lines = [
        "run_step() {",
        "  log=$1; shift",
        f'  echo "{kit.name}: step $log"',
        '  "$@" >>"$log" 2>&1',
        "  rc=$?",
        '  if [ "$rc" -ne 0 ]; then',
        f'    echo "failed $rc" > {STATUS_FILE}',
        f'    echo "{kit.name}: step $log failed with exit code $rc; last lines of $log:"',
        '    tail -n 20 -- "$log"',
        '    exit "$rc"',
        "  fi",
        "}",
    ]
    for step, log in zip(steps, _step_logs(steps)):
        argv = engine_argv(kit, step.engine, np, host)
        args = [a.replace("{np}", str(np)).replace("{run}", run_name) for a in step.args]
        words = [log] + nice + argv + args
        lines.append("run_step " + " ".join(shlex.quote(w) for w in words))
    return lines


def _threads_for(kit: Kit, steps) -> list:
    names = []
    for step in steps:
        for var in kit.engine(step.engine).threads_env:
            if var not in names:
                names.append(var)
    return names


def _preamble_for(kit: Kit, steps, host=None) -> list:
    """Engine preamble lines of the engines the steps use; for a remote host also the
    register's engines[E].preamble lines."""
    lines, used = [], []
    remote = isinstance(host, dict) and host.get("remote")
    for step in steps:
        if step.engine not in used:
            used.append(step.engine)
            lines += kit.engine(step.engine).preamble
            if remote:
                entry = (host.get("engines") or {}).get(step.engine) or {}
                lines += [str(p) for p in (entry.get("preamble") or [])]
    return lines


# ── run folders ─────────────────────────────────────────────────────────────

def new_run_dir(stem: str, root: Path) -> Path:
    """Create <root>/<stem>-N with N one above the highest existing number.

    mkdir is atomic, so a concurrent prepare that takes the same N makes this one
    try the next number.
    """
    check_name(stem, "run name")
    root.mkdir(parents=True, exist_ok=True)
    pattern = re.compile(re.escape(stem) + r"-(\d+)\Z")
    highest = 0
    for entry in root.iterdir():
        match = pattern.match(entry.name)
        if match:
            highest = max(highest, int(match.group(1)))
    n = highest + 1
    while True:
        path = root / f"{stem}-{n}"
        try:
            path.mkdir()
            return path
        except FileExistsError:
            n += 1


def read_job(run_dir) -> dict:
    path = Path(run_dir) / JOB_FILE
    try:
        job = read_json(path)
    except FileNotFoundError:
        raise SimrunError(f"{run_dir} has no {JOB_FILE}; it is not a run folder") from None
    except (ValueError, UnicodeDecodeError) as exc:
        raise SimrunError(f"{path} is not valid JSON: {exc}") from None
    except OSError as exc:
        raise SimrunError(f"cannot read {path}: {exc}") from None
    if not isinstance(job, dict):
        raise SimrunError(f"{path} does not hold a JSON object; the run folder is damaged")
    return job


def _update_job(run_dir, **fields) -> dict:
    job = read_job(run_dir)
    job.update(fields)
    write_json(Path(run_dir) / JOB_FILE, job)
    return job


def _tree_files(folder: Path) -> list:
    return sorted(p for p in folder.rglob("*") if p.is_file())


def tree_sha256(folder) -> str:
    """Checksum of a folder: sha256 over the sorted "relative path, file sha256" lines."""
    folder = Path(folder)
    digest = hashlib.sha256()
    for path in _tree_files(folder):
        line = f"{path.relative_to(folder).as_posix()}\0{sha256_file(path)}\n"
        digest.update(line.encode("utf-8"))
    return digest.hexdigest()


def _fsync_file(path: Path) -> None:
    with open(path, "rb") as handle:
        os.fsync(handle.fileno())


def stage_input(run_dir, src, role: str, parent=None, *, dest=None, record=True) -> dict:
    """Copy a file or folder src to <run_dir>/inputs/<dest>. Returns
    {role, path, sha256, bytes, parent}; path is relative to the run folder.

    dest: the name below inputs/ (default: the basename of src); it may hold one or
    more folder levels ("bulk-1/structure.extxyz"). A folder is copied whole; its
    sha256 is tree_sha256() and bytes is the sum of its file sizes. A folder that
    contains a symbolic link is refused. The copy is fsynced and renamed into place.
    record: when the run folder already has a job.json, append the dict to
    job.json["inputs"] (prepare's own inputs= are recorded by prepare).
    """
    run_dir = Path(run_dir)
    _refuse_synced(run_dir)
    src = Path(src).expanduser()
    if src.is_dir():
        is_dir = True
        for path in src.rglob("*"):
            if path.is_symlink():
                raise SimrunError(f"input {role}: {path} is a symbolic link; a staged folder must "
                                  f"hold only real files")
    elif src.is_file():
        is_dir = False
    else:
        raise SimrunError(f"input {role}: {src} is not a file or folder")
    rel = Path(str(dest) if dest else src.name)
    if rel.is_absolute() or not rel.parts:
        raise SimrunError(f"input {role}: dest {dest!r} must be a relative name")
    for part in rel.parts:
        check_name(part, f"input {role}: name part")
    target = run_dir / INPUTS_DIR / rel
    if target.exists() or target.is_symlink():
        raise SimrunError(f"input {role}: {INPUTS_DIR}/{rel.as_posix()} exists already; two inputs "
                          f"have the same file name. Give this one another name with dest=")
    target.parent.mkdir(parents=True, exist_ok=True)
    if is_dir:
        tmp = target.with_name(f"{target.name}.{os.getpid()}.tmp")
        shutil.rmtree(str(tmp), ignore_errors=True)
        try:
            shutil.copytree(str(src), str(tmp))
            for path in _tree_files(tmp):
                _fsync_file(path)
            os.replace(tmp, target)
        except BaseException:
            shutil.rmtree(str(tmp), ignore_errors=True)
            raise
        _fsync_dir(target.parent)
        sha = tree_sha256(target)
        size = sum(p.stat().st_size for p in _tree_files(target))
    else:
        with open(src, "rb") as source, atomic_open(target, "wb") as out:
            shutil.copyfileobj(source, out, 1 << 20)
        sha = sha256_file(target)
        size = target.stat().st_size
    rec = {"role": role, "path": f"{INPUTS_DIR}/{rel.as_posix()}", "sha256": sha,
           "bytes": size, "parent": parent}
    if record and (run_dir / JOB_FILE).is_file():
        job = read_job(run_dir)
        _update_job(run_dir, inputs=list(job.get("inputs") or []) + [rec])
    return rec


@contextlib.contextmanager
def _tmpdir_in(folder: Path):
    """Point tempfile and TMPDIR at folder for the duration (inline calculations)."""
    old_env = os.environ.get("TMPDIR")
    old_dir = tempfile.tempdir
    os.environ["TMPDIR"] = str(folder)
    tempfile.tempdir = str(folder)
    try:
        yield
    finally:
        tempfile.tempdir = old_dir
        if old_env is None:
            os.environ.pop("TMPDIR", None)
        else:
            os.environ["TMPDIR"] = old_env


def prepare(kit: Kit, calc, params: dict, host=None, np: int = 1, name=None, root=None,
            inputs=(), *, argv=None, seed=None) -> Path:
    """Write a self-contained run folder and return its path.

    calc: Calculation or its name. host: None, "local" or a host_settings() dict.
    name: folder stem (default: the calculation name). root: runs root override.
    inputs: (role, path) or (role, path, parent) tuples staged into inputs/ before
    calc.prepare runs. calc.prepare may stage more with stage_input/stage_parent.
    seed: stored in job.json (default params["seed"] when it is an int).
    On any failure the half-written folder is removed.
    """
    calc = kit.calculation(calc)
    if isinstance(host, dict):
        host_settings(kit, host.get("name"))   # refuses remote hosts until they are built
        host = dict(host)
    else:
        host = host_settings(kit, host)
    np = int(1 if np is None else np)
    if np < 1:
        raise SimrunError("--np must be at least 1")
    stem = check_name(name or calc.name, "run name")
    root = checked_runs_root(kit, root)
    space = free_space(kit, root)
    if not space["ok"]:
        raise SimrunError(
            f"only {space['free_gb']:.1f} GB free on the disk of {root}; {kit.name} needs "
            f"{space['min_gb']:g} GB for a new run. Delete old runs there (see: {kit.cmd} runs) "
            f"or set {kit.env_prefix}_MIN_FREE_GB lower.")
    run_dir = new_run_dir(stem, root)
    params = dict(params)
    if seed is None and isinstance(params.get("seed"), int) and not isinstance(params.get("seed"), bool):
        seed = params["seed"]
    try:
        (run_dir / INPUTS_DIR).mkdir()
        (run_dir / TMP_DIR).mkdir()
        own = kit.tool_dir / SIMRUN_FILE
        shutil.copy2(str(own if own.is_file() else Path(__file__)), str(run_dir / SIMRUN_FILE))
        staged = []
        for item in inputs:
            role, src = item[0], item[1]
            parent = item[2] if len(item) > 2 else None
            staged.append(stage_input(run_dir, src, role, parent, record=False))
        hostname = host.get("hostname") or socket.gethostname()
        job = {
            "kit": kit.name,
            "kit_version": kit.version,
            "simrun": SIMRUN_VERSION,
            "calculation": calc.name,
            "run": run_dir.name,
            "created": now_iso(),
            "host": host.get("name", "local"),
            "host_settings": host,
            "hostname": hostname,
            "prepared_on": socket.gethostname(),
            "np": np,
            "params": params,
            "inputs": staged,
            "parents": [],
            "seed": seed,
            "argv": [str(a) for a in (argv or [])],
        }
        write_json(run_dir / JOB_FILE, job)
        if calc.inline:
            with _tmpdir_in((run_dir / TMP_DIR).resolve()):
                steps = list(calc.prepare(run_dir, params, host, np) or [])
            if steps:
                raise SimrunError(f"calculation {calc.name} is inline and must not return steps")
        else:
            steps = list(calc.prepare(run_dir, params, host, np) or [])
            if not steps:
                raise SimrunError(f"calculation {calc.name} returned no step")
        # calc.prepare may have changed job.json (staged inputs, parents, its own keys):
        # start from the file and set simrun's own keys again.
        final = read_job(run_dir)
        own = {k: v for k, v in job.items() if k not in ("inputs", "parents")}
        final.update(own)
        final.setdefault("inputs", staged)
        final.setdefault("parents", [])
        if calc.inline:
            final["steps"] = []
            final["engines"] = {}
            write_json(run_dir / JOB_FILE, final)
            write_text(run_dir / STATUS_FILE, "done\n")
            return run_dir
        logs = _step_logs(steps)
        engines = {}
        for step in steps:
            if step.engine not in engines:
                argv_e = engine_argv(kit, step.engine, np, host)
                engines[step.engine] = {"cmd": " ".join(shlex.quote(a) for a in argv_e),
                                        "argv": argv_e}
        final.update({
            "steps": [{"engine": s.engine, "args": s.args, "log": log}
                      for s, log in zip(steps, logs)],
            "engines": engines,
        })
        header = (f"Written by {kit.name} {kit.version} (simrun {SIMRUN_VERSION}): "
                  f"calculation {calc.name}, host {final['host']}, np {np}.")
        body = render_steps(kit, steps, host, np, run_dir.name)
        text = make_run_sh(kit, body, host, np, header,
                           threads_env=_threads_for(kit, steps),
                           preamble=_preamble_for(kit, steps, host))
        write_json(run_dir / JOB_FILE, final)
        write_text(run_dir / RUN_SCRIPT, text)
        (run_dir / RUN_SCRIPT).chmod(0o755)
    except BaseException:
        shutil.rmtree(str(run_dir), ignore_errors=True)
        raise
    return run_dir


# ── process state ───────────────────────────────────────────────────────────

_CHILDREN = []   # Popen objects of detached runs started by this process


def _reap_children() -> None:
    """poll() the detached runs this process started, so finished ones are no zombies."""
    for proc in list(_CHILDREN):
        if proc.poll() is not None:
            _CHILDREN.remove(proc)


def _proc_stat(pid: int):
    """(state, ppid, pgrp) from /proc, or None when the process does not exist."""
    try:
        text = Path(f"/proc/{pid}/stat").read_text()
    except (FileNotFoundError, ProcessLookupError, PermissionError, OSError):
        return None
    rest = text[text.rfind(")") + 2:].split()
    try:
        return rest[0], int(rest[1]), int(rest[2])
    except (IndexError, ValueError):
        return None


def _pid_alive(pid) -> bool:
    if not pid:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    stat = _proc_stat(pid)
    if stat is not None and stat[0] in ("Z", "X"):
        _reap(pid)
        return False
    return True


def _reap(pid) -> None:
    """Collect an exited child of this process, if it is one."""
    try:
        os.waitpid(pid, os.WNOHANG)
    except (ChildProcessError, OSError):
        pass


def _belongs_to(pid: int, run_dir: Path) -> bool:
    """True when pid is the run.sh shell of run_dir (guards against recycled pids)."""
    proc = Path(f"/proc/{pid}")
    if proc.is_dir():
        try:
            args = proc.joinpath("cmdline").read_bytes().split(b"\0")
            cwd = os.readlink(str(proc / "cwd"))
        except OSError:
            return False
        if not any(a.endswith(RUN_SCRIPT.encode()) for a in args):
            return False
        return Path(cwd).resolve() == Path(run_dir).resolve()
    try:  # no /proc: fall back to ps
        out = subprocess.run(["ps", "-o", "args=", "-p", str(pid)], capture_output=True,
                             text=True, timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired):
        return False
    return RUN_SCRIPT in out


def _all_stats() -> dict:
    stats = {}
    proc = Path("/proc")
    if not proc.is_dir():
        return stats
    for entry in proc.iterdir():
        if entry.name.isdigit():
            stat = _proc_stat(int(entry.name))
            if stat is not None:
                stats[int(entry.name)] = stat
    return stats


def _group_pids(pgid: int) -> list:
    """Live (non-zombie) processes in process group pgid, from /proc."""
    if not Path("/proc").is_dir():
        return [pgid] if _pid_alive(pgid) else []
    return [pid for pid, stat in _all_stats().items()
            if stat[2] == pgid and stat[0] not in ("Z", "X")]


def _descendants(pid: int) -> list:
    """Live children, grandchildren, ... of pid, from /proc."""
    stats = _all_stats()
    found, todo = [], [pid]
    while todo:
        parent = todo.pop()
        for child, stat in stats.items():
            if stat[1] == parent and child not in found and stat[0] not in ("Z", "X"):
                found.append(child)
                todo.append(child)
    return found


def _read_status_words(run_dir: Path) -> list:
    path = run_dir / STATUS_FILE
    for attempt in range(3):
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except FileNotFoundError:
            return []
        except OSError:
            return ["unreadable"]
        if text.strip():
            return text.split()
        time.sleep(0.02)   # sh truncates STATUS before it writes; read again
    return ["running"]     # still empty: sh is between truncate and write


def read_status(run_dir) -> dict:
    """STATUS and pid of a run folder.

    state: prepared (no STATUS), running, done, failed, cancelled, or the first word.
    exit_code: int for failed, 0 for done, else None. pid: int or None.
    alive: True when pid is a live run.sh of this folder.
    """
    _reap_children()
    run_dir = Path(run_dir)
    state, code = "prepared", None
    words = _read_status_words(run_dir)
    if words:
        state = words[0]
        if state == "failed" and len(words) > 1 and re.fullmatch(r"-?\d+", words[1]):
            code = int(words[1])
        elif state == "done":
            code = 0
    pid = None
    try:
        text = (run_dir / PID_FILE).read_text(encoding="utf-8", errors="replace").strip()
        pid = int(text) if text.isdigit() else None
    except OSError:
        pass
    alive = bool(pid) and _pid_alive(pid) and _belongs_to(pid, run_dir)
    return {"state": state, "exit_code": code, "pid": pid, "alive": alive}


def _status_text(status: dict) -> str:
    text = status["state"]
    if status["state"] == "failed" and status["exit_code"] is not None:
        text += f" {status['exit_code']}"
    if status["state"] == "running" and not status.get("alive"):
        text += " (process gone)"
    return text


# ── execution ───────────────────────────────────────────────────────────────

@contextlib.contextmanager
def _run_lock(run_dir: Path, timeout: float = 30.0):
    """Exclusive lock on <run>/.lock while a run is checked and started or cancelled."""
    if fcntl is None:  # pragma: no cover - not on POSIX
        yield
        return
    fd = os.open(str(Path(run_dir) / LOCK_FILE), os.O_RDWR | os.O_CREAT, 0o644)
    try:
        deadline = time.monotonic() + timeout
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() > deadline:
                    raise SimrunError(f"another command is starting or stopping {Path(run_dir).name}; "
                                      f"try again in a moment") from None
                time.sleep(0.05)
        yield
    finally:
        os.close(fd)   # closing the descriptor releases the lock


def _terminate_group(pid: int, wait: float = 10.0) -> None:
    """TERM to the process group led by pid, then KILL after wait s.

    When pid does not lead its own group (run.sh started by hand from a script), the
    signals go to pid and its descendants, never to the caller's group.
    """
    try:
        pgid = os.getpgid(pid)
    except ProcessLookupError:
        return
    group = pgid == pid
    targets = [] if group else [pid] + _descendants(pid)

    def send(sig):
        if group:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(pgid, sig)
            return
        for target in targets:
            with contextlib.suppress(ProcessLookupError):
                os.kill(target, sig)

    def remaining():
        if group:
            return _group_pids(pgid)
        return [t for t in targets if _pid_alive(t)]

    send(signal.SIGTERM)
    deadline = time.monotonic() + wait
    while remaining() and time.monotonic() < deadline:
        _reap(pid)
        time.sleep(0.05)
    if remaining():
        send(signal.SIGKILL)
        deadline = time.monotonic() + 5
        while remaining() and time.monotonic() < deadline:
            _reap(pid)
            time.sleep(0.05)
    _reap(pid)


def _run_env(env, resume=False):
    """The environment of run.sh: SIMRUN_RESUME is 1 on resume and 0 otherwise, so a
    value inherited from the caller never leaks into a fresh run. env is applied last."""
    full = dict(os.environ)
    full["SIMRUN_RESUME"] = "1" if resume else "0"
    full.update(env or {})
    return full


def _start(run_dir: Path, env, resume: bool, detached: bool):
    """Check and start "sh run.sh" under the run lock; return the Popen object.

    Refuses when a run.sh of this folder is alive, and on resume when STATUS is done.
    Before the start STATUS is set to prepared and the old pid removed, so wait() never
    returns an old result; after the start the pid file names the new shell.
    """
    run_dir = Path(run_dir)
    _refuse_synced(run_dir)
    if not (run_dir / RUN_SCRIPT).is_file():
        raise SimrunError(f"{run_dir} has no {RUN_SCRIPT}; it cannot be run")
    with _run_lock(run_dir):
        status = read_status(run_dir)
        if status["alive"]:
            raise SimrunError(f"{run_dir.name} is still running (pid {status['pid']})")
        if resume and status["state"] == "done":
            raise SimrunError(f"{run_dir.name} is done already")
        write_text(run_dir / STATUS_FILE, "prepared\n")
        with contextlib.suppress(FileNotFoundError):
            (run_dir / PID_FILE).unlink()
        kwargs = {"cwd": str(run_dir), "stdin": subprocess.DEVNULL, "start_new_session": True,
                  "env": _run_env(env, resume)}
        if detached:
            kwargs.update(stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        proc = subprocess.Popen(["sh", str(run_dir.resolve() / RUN_SCRIPT)], **kwargs)
        # The same value sh writes as $$. A plain write: run.sh's stale-tmp cleanup could
        # remove an atomic write's "pid.<n>.tmp" file in the middle.
        with open(run_dir / PID_FILE, "w", encoding="utf-8") as handle:
            handle.write(f"{proc.pid}\n")
        if detached:
            _CHILDREN.append(proc)
    return proc


class _Stop(Exception):
    """SIGTERM or SIGHUP reached the foreground CLI."""


def _raise_stop(signum, frame):
    raise _Stop(signum)


def execute(run_dir, timeout=None, env=None, *, resume=False) -> int:
    """Run "sh run.sh" in the foreground in its own process group; return the exit code.

    Ctrl-C, SIGTERM or SIGHUP to this process, and a timeout, send TERM to the run's
    group (STATUS becomes "failed 143") and raise SimrunError with the resume command.
    resume=True sets SIMRUN_RESUME=1 and refuses a run that is done.
    """
    run_dir = Path(run_dir)
    try:
        kit_cmd = read_job(run_dir).get("kit") or "<kit>"
    except SimrunError:
        kit_cmd = "<kit>"
    fix = f"Continue it with: {kit_cmd} resume {run_dir.name}"
    proc = _start(run_dir, env, resume, detached=False)
    old = {}
    if threading.current_thread() is threading.main_thread():
        for sig in (signal.SIGTERM, signal.SIGHUP):
            previous = signal.getsignal(sig)
            if previous is not None:
                old[sig] = signal.signal(sig, _raise_stop)
    try:
        return proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        _terminate_group(proc.pid)
        proc.wait()
        raise SimrunError(f"{run_dir.name} did not finish within {timeout} s and was stopped. "
                          f"{fix}") from None
    except (KeyboardInterrupt, _Stop):
        _terminate_group(proc.pid)
        proc.wait()
        raise SimrunError(f"interrupted; {run_dir.name} was stopped. {fix}") from None
    finally:
        for sig, handler in old.items():
            signal.signal(sig, handler)


def execute_detached(run_dir, env=None, *, resume=False) -> int:
    """Start "sh run.sh" in a new session with stdin from /dev/null; return the pid.

    When it returns, the pid file names the new shell, so cancel works at once.
    """
    return _start(Path(run_dir), env, resume, detached=True).pid


def wait(run_dir, timeout=None, poll: float = 1.0, start_grace: float = 10.0) -> dict:
    """Poll STATUS until the run is no longer running; return read_status().

    Raises SimrunError on timeout. A run whose STATUS stays "prepared" without a live
    process for start_grace seconds, or that says "running" while its process is gone,
    is returned as it is.
    """
    run_dir = Path(run_dir)
    start = time.monotonic()
    while True:
        status = read_status(run_dir)
        if status["state"] not in ("running", "prepared"):
            return status
        if status["state"] == "running" and not status["alive"]:
            again = read_status(run_dir)   # STATUS may have changed after the pid check
            if again["state"] != "running" or not again["alive"]:
                return again
        if (status["state"] == "prepared" and not status["alive"]
                and time.monotonic() - start > start_grace):
            return status
        if timeout is not None and time.monotonic() - start > timeout:
            raise SimrunError(f"{run_dir.name} is still {status['state']} after {timeout} s")
        time.sleep(poll)


def cancel(kit: Kit, run_dir, wait_s: float = 10.0) -> dict:
    """Stop a running run: TERM to its process group, wait, STATUS cancelled.

    A remote run (remote.json in the folder) goes to kit.remote.cancel().
    """
    run_dir = Path(run_dir)
    _refuse_synced(run_dir)
    if getattr(kit, "remote", None) is not None and kit.remote.is_remote(run_dir):
        return kit.remote.cancel(run_dir)
    with _run_lock(run_dir):
        status = read_status(run_dir)
        live = status["alive"] and status["state"] in ("running", "prepared")
        if status["state"] != "running" and not live:
            raise SimrunError(f"{run_dir.name} is not running (STATUS: {_status_text(status)})")
        if live:
            _terminate_group(status["pid"], wait_s)
        write_text(run_dir / STATUS_FILE, "cancelled\n")
        with open(run_dir / RUN_OUT, "a", encoding="utf-8") as handle:
            handle.write(f"{kit.name}: cancelled {now_iso()}\n")
    return read_status(run_dir)


# ── checks and collect ──────────────────────────────────────────────────────

def check(name, value, unit="", lo=None, hi=None, warn_lo=None, warn_hi=None, note="") -> dict:
    """One check for result.json.

    status: skip when value is None; fail when value is outside [lo, hi] or not a
    finite number; warn when inside [lo, hi] but outside [warn_lo, warn_hi]; else pass.
    numpy scalars (anything with .item()) are stored as plain Python numbers.
    """
    value, lo, hi, warn_lo, warn_hi = (_plain(v) for v in (value, lo, hi, warn_lo, warn_hi))
    out = {"name": name, "value": value, "unit": unit, "lo": lo, "hi": hi,
           "warn_lo": warn_lo, "warn_hi": warn_hi, "status": "pass", "note": note}
    if value is None:
        out["status"] = "skip"
        return out
    try:
        number = float(value)
    except (TypeError, ValueError):
        out["status"] = "fail"
        out["value"] = value if isinstance(value, (str, int, float, bool)) else repr(value)
        out["note"] = (note + "; " if note else "") + "value is not a number"
        return out
    if number != number or number in (float("inf"), float("-inf")):
        out["status"] = "fail"
        out["value"] = None if number != number else str(number)
        out["note"] = (note + "; " if note else "") + f"value is {number}"
        return out
    if (lo is not None and number < lo) or (hi is not None and number > hi):
        out["status"] = "fail"
    elif (warn_lo is not None and number < warn_lo) or (warn_hi is not None and number > warn_hi):
        out["status"] = "warn"
    return out


def checks_summary(checks) -> str:
    """The worst status of the checks (pass < skip < warn < fail); "pass" for none."""
    worst = 0
    for item in checks or ():
        status = item.get("status", "pass")
        if status in CHECK_ORDER:
            worst = max(worst, CHECK_ORDER.index(status))
    return CHECK_ORDER[worst]


def _check_output_path(run_dir: Path, role: str, rel) -> str:
    rel = str(rel)
    path = Path(rel)
    if path.is_absolute() or ".." in path.parts:
        raise SimrunError(f"output {role}: {rel!r} must be a path inside the run folder")
    target = run_dir / path
    if not target.exists():
        raise SimrunError(f"output {role}: {rel} does not exist in {run_dir}")
    if not _is_inside(target, run_dir):
        raise SimrunError(f"output {role}: {rel} is a link that points outside {run_dir}")
    if target.is_dir():
        for inner in target.rglob("*"):
            if inner.is_symlink():
                raise SimrunError(f"output {role}: {inner} is a symbolic link; an output folder "
                                  f"must hold only real files")
    elif not target.is_file():
        raise SimrunError(f"output {role}: {rel} is not a regular file or folder")
    return rel


def collect(kit: Kit, run_dir, force: bool = False) -> dict:
    """Read a finished run folder, write result.json and return the result.

    Refuses unless STATUS is done (force=True overrides). A remote run must be fetched
    completely first (remote.json phase fetched or cleaned, fetched.complete true).
    """
    run_dir = Path(run_dir).resolve()
    _refuse_synced(run_dir)
    job = read_job(run_dir)
    if job.get("kit") not in (None, kit.name):
        raise SimrunError(f"{run_dir} is a {job.get('kit')} run, not a {kit.name} run")
    if not force:
        _require_fetched(kit, run_dir)
    status = read_status(run_dir)
    if status["state"] != "done" and not force:
        detail = tail(run_dir / RUN_OUT, 12)
        hint = (f"\nWait for it: {kit.cmd} wait {run_dir.name}" if status["alive"] else
                f"\nContinue it: {kit.cmd} resume {run_dir.name}, or collect anyway: "
                f"{kit.cmd} collect {run_dir.name} --force")
        raise SimrunError(f"{run_dir.name} is not finished (STATUS: {_status_text(status)})"
                          + (f"\nlast lines of run.out:\n{detail}" if detail else "") + hint)
    calc = kit.calculation(job["calculation"])
    returned = dict(calc.collect(run_dir, job) or {})
    outputs = {role: _check_output_path(run_dir, role, rel)
               for role, rel in (returned.get("outputs") or {}).items()}
    checks = list(returned.get("checks") or [])

    engines = {}
    for name, info in (job.get("engines") or {}).items():
        if isinstance(info, dict):
            engines[name] = {k: v for k, v in info.items() if k != "argv"}
    versions_path = run_dir / VERSIONS_FILE
    if versions_path.is_file():
        try:
            versions = read_json(versions_path)
        except (ValueError, UnicodeDecodeError, OSError):
            versions = {}
        if not isinstance(versions, dict):
            versions = {}
        for name, info in versions.items():
            if isinstance(info, dict):
                engines.setdefault(name, {}).update(info)
    hook = kit.hooks.get("engine_versions")
    if hook:
        for name, info in (hook(run_dir, job) or {}).items():
            engines.setdefault(name, {}).update(info)

    collected = now_iso()
    provenance = {
        "schema": PROVENANCE_SCHEMA,
        "simrun": SIMRUN_VERSION,
        "kit": kit.name,
        "kit_version": job.get("kit_version"),
        "calculation": job["calculation"],
        "run": run_dir.name,
        "created": job.get("created"),
        "collected": collected,
        "host": job.get("host", "local"),
        "hostname": job.get("hostname"),
        "np": job.get("np"),
        "engines": engines,
        "inputs": job.get("inputs", []),
        "parents": job.get("parents", []),
        "seed": job.get("seed"),
        "argv": job.get("argv", []),
    }
    result = {
        "kit": kit.name,
        "calculation": job["calculation"],
        "run": run_dir.name,
        "run_dir": str(run_dir),
        "host": job.get("host", "local"),
        "np": job.get("np"),
        "kit_version": job.get("kit_version"),
        "collected": collected,
        "params": job.get("params", {}),
    }
    result.update(returned)
    result["outputs"] = outputs
    result["checks"] = checks
    result["provenance"] = provenance
    result["checks_summary"] = checks_summary(checks)
    post = kit.hooks.get("post_collect")
    if post:
        changed = post(run_dir, job, result)
        if changed is not None:
            result = changed
    write_json(run_dir / RESULT_FILE, result)
    return result


def _remote_state(run_dir):
    """remote.json of a run folder as a dict, or None when the run is local."""
    path = Path(run_dir) / REMOTE_FILE
    if not path.is_file():
        return None
    try:
        data = read_json(path)
    except (ValueError, UnicodeDecodeError, OSError):
        return {"host": "?", "phase": "damaged"}
    return data if isinstance(data, dict) else {"host": "?", "phase": "damaged"}


def _require_fetched(kit: Kit, run_dir: Path) -> None:
    state = _remote_state(run_dir)
    if state is None:
        return
    fetched = state.get("fetched") if isinstance(state.get("fetched"), dict) else {}
    if state.get("phase") not in ("fetched", "cleaned") or not fetched.get("complete"):
        name = Path(run_dir).name
        raise SimrunError(f"{name} is not fetched completely from {state.get('host')}. "
                          f"Run: {kit.cmd} fetch {name}")


def _is_remote_job(run_dir: Path) -> bool:
    try:
        settings = read_job(run_dir).get("host_settings")
    except SimrunError:
        return False
    return isinstance(settings, dict) and settings.get("remote") is True


def result_exit_code(result) -> int:
    """Exit code for a CLI command: 3 when checks_summary is fail, else 0 (None: 0)."""
    return 3 if result and result.get("checks_summary") == "fail" else 0


def format_checks(result: dict) -> str:
    """Failed checks first, then warnings, then the rest."""
    order = {"fail": 0, "warn": 1, "skip": 2, "pass": 3}
    lines = []
    for item in sorted(result.get("checks") or [], key=lambda c: order.get(c.get("status"), 4)):
        rng = []
        if item.get("lo") is not None or item.get("hi") is not None:
            rng.append(f"range [{_fmt(item.get('lo'))}, {_fmt(item.get('hi'))}]")
        if item.get("warn_lo") is not None or item.get("warn_hi") is not None:
            rng.append(f"warn outside [{_fmt(item.get('warn_lo'))}, {_fmt(item.get('warn_hi'))}]")
        text = f"  {item.get('status', '?'):4}  {item.get('name')} = {_fmt(item.get('value'))}"
        if item.get("unit"):
            text += f" {item['unit']}"
        if rng:
            text += "  (" + "; ".join(rng) + ")"
        if item.get("note"):
            text += f"  {item['note']}"
        lines.append(text)
    return "\n".join(lines)


def _fmt(value) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def format_result(kit: Kit, result: dict) -> str:
    """Short terminal text: run folder, outputs, checks (failed first)."""
    lines = []
    try:
        calc = kit.calculation(result.get("calculation"))
    except SimrunError:
        calc = None
    if calc is not None and calc.format is not None:
        lines.append(calc.format(result).rstrip("\n"))
    lines.append(f"run folder: {result.get('run_dir')}")
    if result.get("outputs"):
        lines.append("outputs: " + ", ".join(f"{k}={v}" for k, v in result["outputs"].items()))
    if result.get("checks"):
        lines.append(f"checks: {result.get('checks_summary')}")
        lines.append(format_checks(result))
    return "\n".join(lines)


# ── finding runs ────────────────────────────────────────────────────────────

def _run_row(path: Path, job: dict) -> dict:
    status = read_status(path)
    summary = None
    result_path = path / RESULT_FILE
    if result_path.is_file():
        try:
            data = read_json(result_path)
        except (ValueError, UnicodeDecodeError, OSError):
            data = None
        summary = data.get("checks_summary") if isinstance(data, dict) else "damaged"
    row = {
        "kit": job.get("kit"), "run": path.name, "run_dir": str(path.resolve()),
        "calculation": job.get("calculation"), "host": job.get("host"), "np": job.get("np"),
        "created": str(job.get("created") or ""), "state": status["state"],
        "exit_code": status["exit_code"], "alive": status["alive"],
        "collected": result_path.is_file(), "checks_summary": summary,
    }
    remote = _remote_state(path)
    if remote is not None:
        seen = remote.get("last_seen")
        row["remote"] = {"host": remote.get("host"), "phase": remote.get("phase"),
                         "last_seen": seen if isinstance(seen, dict) else None}
    return row


def _remote_label(remote: dict) -> str:
    """"@gpu1 running (seen 12:03)" for the run table; offline, from remote.json."""
    seen = remote.get("last_seen") or {}
    state = seen.get("state") or remote.get("phase") or "?"
    text = f"@{remote.get('host')} {state}"
    at = str(seen.get("at") or "")
    if len(at) >= 16:
        text += f" (seen {at[11:16]})"
    return text


def _scan_root(root: Path, kit_name=None, require_kit=False) -> list:
    rows = []
    if not root.is_dir():
        return rows
    try:
        entries = list(root.iterdir())
    except OSError:
        return rows
    for path in entries:
        try:
            if not (path / JOB_FILE).is_file():
                continue
            job = read_job(path)
            if require_kit and not job.get("kit"):
                continue
            if kit_name is not None and job.get("kit") not in (None, kit_name):
                continue
            rows.append(_run_row(path, job))
        except (SimrunError, OSError):
            continue   # a damaged folder must not break the listing of the others
    return rows


def list_runs(kit=None, root=None, all_kits=False) -> list:
    """Run folders, oldest first.

    Default: the kit's runs root (or root). all_kits: every ~/*/runs/*/job.json that has
    a "kit" field, plus the folders named by environment variables ending in _RUNS.
    """
    if all_kits:
        roots = []
        home = Path.home()
        if home.is_dir():
            for entry in sorted(home.iterdir()):
                candidate = entry / "runs"
                if not entry.name.startswith(".") and candidate.is_dir():
                    roots.append(candidate)
        for key, value in sorted(os.environ.items()):
            if key.endswith("_RUNS") and value:
                candidate = Path(value).expanduser()
                if candidate.is_dir():
                    roots.append(candidate)
        if root:
            roots.append(Path(root))
        if kit is not None:
            roots.append(kit.runs_root())
        rows, seen = [], set()
        for candidate in roots:
            key = str(candidate.resolve())
            if key in seen:
                continue
            seen.add(key)
            rows += _scan_root(candidate, require_kit=True)
    else:
        if kit is None and root is None:
            raise SimrunError("list_runs needs a kit, a root or all_kits=True")
        base = Path(root) if root else kit.runs_root()
        rows = _scan_root(base, kit.name if kit is not None else None)
    rows.sort(key=lambda r: (r["created"], r["run"]))
    return rows


def _match_in_root(spec: str, root: Path, rows) -> Path:
    if (root / spec / JOB_FILE).is_file():
        return (root / spec).resolve()
    matches = [r for r in rows if r["run"].startswith(spec)]
    if len(matches) == 1:
        return Path(matches[0]["run_dir"])
    if len(matches) > 1:
        names = ", ".join(r["run"] for r in matches[:8])
        raise SimrunError(f"{spec!r} matches several runs: {names}. Give more of the name.")
    raise SimrunError(f"no run folder {spec!r} in {root}")


def find_run(kit: Kit, spec: str, root=None) -> Path:
    """A run folder from a path, a folder name, a unique prefix, or "last" (the newest)."""
    root = Path(root) if root else kit.runs_root()
    spec = str(spec)
    path = Path(spec).expanduser()
    if ("/" in spec or spec.startswith("~")) and path.is_dir():
        if (path / JOB_FILE).is_file():
            return path.resolve()
        raise SimrunError(f"{path} has no {JOB_FILE}; it is not a run folder")
    rows = list_runs(kit, root=root)
    if spec == "last":
        if not rows:
            raise SimrunError(f"no runs in {root}")
        return Path(rows[-1]["run_dir"])
    if "/" in spec:
        raise SimrunError(f"no run folder {spec!r}")
    return _match_in_root(spec, root, rows)


def runs_root_of(kit_name: str) -> Path:
    """Runs root of any kit by name: env <PREFIX>_RUNS (prefix derived from the name),
    else ~/<kit>/runs. A kit with its own env_prefix is found only through its Kit object."""
    value = os.environ.get(f"{env_prefix_for(kit_name)}_RUNS")
    return Path(value).expanduser() if value else Path.home() / kit_name / "runs"


def _looks_like_path(spec: str) -> bool:
    return "/" in spec or spec.startswith(("~", "."))


def resolve_run(spec, default_kit, *, allow_failed: bool = False):
    """A parent run for --from. Returns (kit_name, Path).

    spec: a run folder path (it contains "/" or starts with "~" or "."); "KIT:RUN"; or
    "RUN" in default_kit. default_kit is a Kit or a kit name; a Kit whose name matches
    KIT gives its own runs root. RUN is a folder name, a unique prefix, or "last" (the
    newest run of that kit with STATUS done and a result.json). Refuses when
    result.json is missing, when job.json's kit is not KIT, when STATUS is not done, or
    when checks_summary is "fail" (unless allow_failed).
    """
    spec = str(spec)
    default_name = default_kit.name if isinstance(default_kit, Kit) else str(default_kit)
    path = Path(spec).expanduser()
    expected = None
    if _looks_like_path(spec) and path.is_dir():
        if not (path / JOB_FILE).is_file():
            raise SimrunError(f"{path} has no {JOB_FILE}; it is not a run folder")
        run_dir = path.resolve()
    else:
        if "/" in spec:
            raise SimrunError(f"--from {spec}: no such run folder")
        if ":" in spec:
            kit_name, _, run_spec = spec.partition(":")
        else:
            kit_name, run_spec = default_name, spec
        check_name(kit_name, "kit name in --from")
        if run_spec != "last":
            check_name(run_spec, "run name in --from")
        expected = kit_name
        if isinstance(default_kit, Kit) and kit_name == default_kit.name:
            root = default_kit.runs_root()
        else:
            root = runs_root_of(kit_name)
        rows = [r for r in _scan_root(root) if r["kit"] == kit_name]
        rows.sort(key=lambda r: (r["created"], r["run"]))
        if run_spec == "last":
            done = [r for r in rows if r["state"] == "done" and r["collected"]]
            if not done:
                raise SimrunError(f"--from {spec}: {kit_name} has no finished and collected run "
                                  f"in {root}. Run a {kit_name} calculation first, or give the "
                                  f"path of a run folder.")
            run_dir = Path(done[-1]["run_dir"])
        else:
            run_dir = _match_in_root(run_spec, root, rows)
    job = read_job(run_dir)
    kit_name = job.get("kit")
    if expected is not None and kit_name != expected:
        raise SimrunError(f"--from {spec}: {run_dir.name} is a {kit_name or 'unknown kit'} run, "
                          f"not a {expected} run")
    status = read_status(run_dir)
    if status["state"] != "done":
        raise SimrunError(f"--from {spec}: {run_dir.name} is not done (STATUS: {_status_text(status)})")
    result_path = run_dir / RESULT_FILE
    if not result_path.is_file():
        raise SimrunError(f"--from {spec}: {run_dir.name} has no {RESULT_FILE}; "
                          f"collect it first: {kit_name or 'the kit'} collect {run_dir}")
    try:
        result = read_json(result_path)
    except (ValueError, UnicodeDecodeError, OSError) as exc:
        raise SimrunError(f"--from {spec}: {result_path} is not valid JSON: {exc}") from None
    if not isinstance(result, dict):
        raise SimrunError(f"--from {spec}: {result_path} does not hold a JSON object; "
                          f"collect the run again: {kit_name or 'the kit'} collect {run_dir} --force")
    if result.get("checks_summary") == "fail" and not allow_failed:
        raise SimrunError(f"--from {spec}: {run_dir.name} failed its checks; look at "
                          f"{result_path}, or pass --allow-failed-parent to use it anyway")
    return kit_name, run_dir


def stage_parent(kit: Kit, run_dir, spec, roles, *, parent_kit=None,
                 allow_failed: bool = False) -> list:
    """For --from: resolve a parent run, stage its outputs for roles into inputs/, and
    record them in job.json["inputs"] and job.json["parents"]. Call it from a
    calculation's prepare.

    parent_kit: the kit the parent must come from, as a name or a Kit (default: kit).
    Each output goes to inputs/<basename>; when that name is taken (two parents with
    the same file name), to inputs/<parent run>/<basename>. File and folder outputs
    both work. Returns the staged input dicts; read the paths from them.
    """
    parent_kit = parent_kit or kit
    expect = parent_kit.name if isinstance(parent_kit, Kit) else str(parent_kit)
    if expect == kit.name and not isinstance(parent_kit, Kit):
        parent_kit = kit
    kit_name, parent_dir = resolve_run(spec, parent_kit, allow_failed=allow_failed)
    if kit_name != expect:
        raise SimrunError(f"--from {spec}: {parent_dir.name} is a {kit_name} run; "
                          f"this needs a {expect} run")
    result = read_json(parent_dir / RESULT_FILE)
    outputs = result.get("outputs") or {}
    if not isinstance(outputs, dict):
        outputs = {}
    label = f"{kit_name}:{parent_dir.name}"
    staged = []
    for role in roles:
        if role not in outputs:
            have = ", ".join(sorted(outputs)) or "none"
            raise SimrunError(f"--from {spec}: {parent_dir.name} has no output {role!r} (has: {have})")
        src = parent_dir / _check_output_path(parent_dir, role, outputs[role])
        dest = None
        if (Path(run_dir) / INPUTS_DIR / src.name).exists():
            dest = f"{parent_dir.name}/{src.name}"
        staged.append(stage_input(run_dir, src, role, label, dest=dest, record=False))
    job = read_job(run_dir)
    parents = list(job.get("parents") or [])
    if not any(p.get("run_dir") == str(parent_dir) for p in parents):
        parents.append({"kit": kit_name, "run": parent_dir.name, "run_dir": str(parent_dir),
                        "result_sha256": sha256_file(parent_dir / RESULT_FILE)})
    _update_job(run_dir, inputs=list(job.get("inputs") or []) + staged, parents=parents)
    return staged


# ── CLI helpers ─────────────────────────────────────────────────────────────

def add_run_options(parser, kit: Kit) -> None:
    """The options every calculation command takes: --name, --np, --detach, --host."""
    group = parser.add_argument_group("run options")
    group.add_argument("--name", help="run folder name before the -N counter "
                                      "(default: the calculation name)")
    group.add_argument("--np", type=int, default=None, help="threads or processes (default 1)")
    remote = getattr(kit, "remote", None) is not None
    group.add_argument("--detach", action="store_true",
                       help=f"start in the background; finish later with: {kit.cmd} collect RUN"
                            + (f" (with --host: {kit.cmd} wait RUN && {kit.cmd} collect RUN)"
                               if remote else ""))
    group.add_argument("--host", default=None,
                       help=(f"local, or a host from the register ({kit.cmd} hosts)" if remote
                             else "where the run goes (only local in this kit)"))


def add_from_option(parser, required: bool = False) -> None:
    """--from (dest "from_") and --allow-failed-parent for commands that take a parent run.

    Pass args.from_ and args.allow_failed_parent on in params; the calculation's
    prepare hands them to stage_parent(..., allow_failed=...).
    """
    parser.add_argument("--from", dest="from_", required=required, metavar="RUN",
                        help="parent run: a run folder path, KIT:RUN, RUN, or KIT:last")
    parser.add_argument("--allow-failed-parent", action="store_true",
                        help="use a parent run even when its checks failed")


def run_calculation(kit: Kit, calc, params: dict, args, name=None, inputs=()):
    """prepare, then execute (or execute_detached with --detach), then collect.

    inputs: (role, path) or (role, path, parent) tuples staged into inputs/ and
    recorded in job.json. Returns the result dict, or None when detached. Raises
    SimrunError when the run fails; the run folder stays for resume. An inline
    calculation refuses --detach, --host and --np above 1.
    """
    calc = kit.calculation(calc)
    if calc.inline:
        if getattr(args, "detach", False):
            raise SimrunError(f"{calc.name} runs inside {kit.cmd} and takes no --detach")
        if getattr(args, "host", None) is not None:
            raise SimrunError(f"{calc.name} runs inside {kit.cmd} on this computer; leave out --host")
        if (getattr(args, "np", None) or 1) > 1:
            raise SimrunError(f"{calc.name} runs inside {kit.cmd} on one core; leave out --np")
    host = host_settings(kit, getattr(args, "host", None))
    np = 1 if calc.inline else resolve_np(getattr(args, "np", None), host)
    run_dir = prepare(kit, calc, params, host=host, np=np,
                      name=getattr(args, "name", None) or name or calc.name, inputs=inputs,
                      argv=list(sys.argv))
    return _launch(kit, run_dir, args, calc, resume=False)


def _launch(kit: Kit, run_dir: Path, args, calc, resume: bool):
    if not calc.inline and getattr(kit, "remote", None) is not None and _is_remote_job(run_dir):
        return kit.remote.launch(run_dir, args, calc, resume)
    if calc.inline:
        result = collect(kit, run_dir)
    elif getattr(args, "detach", False):
        pid = execute_detached(run_dir, resume=resume)
        say(args, f"started {run_dir} in the background, pid {pid}. Follow it with: "
                  f"{kit.cmd} status {run_dir.name}; finish with: {kit.cmd} wait {run_dir.name} "
                  f"&& {kit.cmd} collect {run_dir.name}")
        return None
    else:
        say(args, f"running {calc.name} in {run_dir} ...")
        code = execute(run_dir, resume=resume)
        if code != 0:
            status = read_status(run_dir)
            raise SimrunError(
                f"{run_dir.name} failed (STATUS: {_status_text(status)}).\n"
                f"last lines of run.out:\n{tail(run_dir / RUN_OUT, 15)}\n"
                f"After a fix, continue it with: {kit.cmd} resume {run_dir.name}")
        result = collect(kit, run_dir)
    if getattr(args, "json", False):
        print(json.dumps(result, indent=1, ensure_ascii=False, default=_json_default))
    else:
        print(format_result(kit, result))
    return result


def resume(kit: Kit, run_dir, args):
    """Run run.sh again in the same folder with SIMRUN_RESUME=1.

    Allowed when STATUS is prepared, failed, cancelled, or running with a dead process.
    Output files stay; run.out is appended. Returns the result, or None when detached.
    A remote run goes to kit.remote.launch(..., resume=True).
    """
    run_dir = Path(run_dir).resolve()
    _refuse_synced(run_dir)
    job = read_job(run_dir)
    if job.get("kit") not in (None, kit.name):
        raise SimrunError(f"{run_dir} is a {job.get('kit')} run, not a {kit.name} run")
    if getattr(kit, "remote", None) is not None and (kit.remote.is_remote(run_dir)
                                                     or _is_remote_job(run_dir)):
        return kit.remote.launch(run_dir, args, kit.calculation(job["calculation"]), resume=True)
    status = read_status(run_dir)
    if status["alive"]:
        raise SimrunError(f"{run_dir.name} is still running (pid {status['pid']}). Wait with: "
                          f"{kit.cmd} wait {run_dir.name}, or stop it: {kit.cmd} cancel {run_dir.name}")
    if status["state"] == "done":
        raise SimrunError(f"{run_dir.name} is done already; collect it with: "
                          f"{kit.cmd} collect {run_dir.name}")
    if status["state"] not in ("prepared", "failed", "cancelled", "running"):
        raise SimrunError(f"{run_dir.name} has STATUS {status['state']!r}; resume needs prepared, "
                          f"failed, cancelled or a dead running run")
    calc = kit.calculation(job["calculation"])
    if calc.inline:
        raise SimrunError(f"{calc.name} runs inside {kit.name} and cannot be resumed; start it again")
    host_settings(kit, job.get("host"))
    say(args, f"resuming {run_dir}")
    return _launch(kit, run_dir, args, calc, resume=True)


def _print_json(data) -> None:
    print(json.dumps(data, indent=1, ensure_ascii=False, default=_json_default))


def _runs_table(rows) -> str:
    if not rows:
        return "no runs"
    lines = []
    for r in rows:
        state = r["state"] + (f" {r['exit_code']}" if r["state"] == "failed" and r["exit_code"] is not None else "")
        if r["state"] == "running" and not r["alive"]:
            state += " (process gone)"
        if r.get("remote"):
            state = _remote_label(r["remote"])
        checks = r["checks_summary"] or ("-" if not r["collected"] else "pass")
        lines.append(f"{r['run']:28} {r['kit'] or '?':12} {state:22} checks {checks:5} {r['created']}")
    return "\n".join(lines)


def add_run_commands(kit: Kit, subparsers) -> None:
    """Add status, wait, cancel, resume, collect and runs to a kit's subparsers.

    Each sets func(args) -> exit code; call it through dispatch(args). When the kit has
    the remote extension (kit.remote), status RUN, wait and cancel hand remote runs to
    it, and its own commands (hosts, fetch, clean, remote-runs, remote-setup) are added.
    """

    def remote_of(run_dir):
        remote = getattr(kit, "remote", None)
        return remote if remote is not None and remote.is_remote(run_dir) else None

    def cmd_status(args):
        if not args.run:
            rows = list_runs(kit)[-10:]
            _print_json(rows) if args.json else print(_runs_table(rows))
            return 0
        run_dir = find_run(kit, args.run)
        if remote_of(run_dir):
            return kit.remote._cli_status(args, run_dir)
        status = read_status(run_dir)
        job = read_job(run_dir)
        info = {"run": run_dir.name, "run_dir": str(run_dir), "calculation": job.get("calculation"),
                "created": job.get("created"), **status,
                "collected": (run_dir / RESULT_FILE).is_file()}
        if args.json:
            _print_json(info)
        else:
            print(f"{run_dir.name}: {_status_text(status)}"
                  + (f", pid {status['pid']}" if status["alive"] else ""))
            last = tail(run_dir / RUN_OUT, 3)
            if last:
                print(last)
            if status["state"] == "done" and not info["collected"]:
                print(f"collect it with: {kit.cmd} collect {run_dir.name}")
        return 0

    def cmd_wait(args):
        run_dir = find_run(kit, args.run)
        if remote_of(run_dir):
            return kit.remote._cli_wait(args, run_dir)
        status = wait(run_dir, timeout=args.timeout, poll=2.0 if args.poll is None else args.poll)
        if args.json:
            _print_json({"run": run_dir.name, **status})
        else:
            print(f"{run_dir.name}: {_status_text(status)}")
            if status["state"] == "done":
                print(f"collect it with: {kit.cmd} collect {run_dir.name}")
        return 0 if status["state"] == "done" else 1

    def cmd_cancel(args):
        run_dir = find_run(kit, args.run)
        if remote_of(run_dir):
            return kit.remote._cli_cancel(args, run_dir)
        status = cancel(kit, run_dir)
        if args.json:
            _print_json({"run": run_dir.name, **status})
        else:
            print(f"{run_dir.name}: cancelled. Continue it later with: {kit.cmd} resume {run_dir.name}")
        return 0

    def cmd_resume(args):
        result = resume(kit, find_run(kit, args.run), args)
        return result_exit_code(result)

    def cmd_collect(args):
        run_dir = find_run(kit, args.run)
        result = collect(kit, run_dir, force=args.force)
        if args.json:
            _print_json(result)
        else:
            print(format_result(kit, result))
        return result_exit_code(result)

    def cmd_runs(args):
        rows = list_runs(kit, all_kits=args.all)
        _print_json(rows) if args.json else print(_runs_table(rows))
        return 0

    def add(name, help_text, func):
        p = subparsers.add_parser(name, help=help_text)
        p.add_argument("--json", action="store_true", help="print JSON")
        p.set_defaults(func=func, simrun_kit_cmd=kit.cmd)
        return p

    p = add("status", "state of one run, or of the last 10 runs", cmd_status)
    p.add_argument("run", nargs="?", help="run folder, name, unique prefix or 'last'")
    p = add("wait", "wait until a run is no longer running", cmd_wait)
    p.add_argument("run")
    p.add_argument("--timeout", type=float, default=None, help="give up after this many seconds")
    p.add_argument("--poll", type=float, default=None,
                   help="seconds between checks (default 2; 60 for a remote run, at least 10)")
    p = add("cancel", "stop a running run", cmd_cancel)
    p.add_argument("run")
    p = add("resume", "run a failed, cancelled or stopped run again in its own folder", cmd_resume)
    p.add_argument("run")
    p.add_argument("--detach", action="store_true", help="resume in the background")
    p = add("collect", "read a finished run and write result.json", cmd_collect)
    p.add_argument("run")
    p.add_argument("--force", action="store_true", help="collect even when STATUS is not done")
    p = add("runs", "list run folders", cmd_runs)
    p.add_argument("--all", action="store_true", help="runs of every kit in ~/*/runs")
    if getattr(kit, "remote", None) is not None:
        kit.remote.add_commands(subparsers)


def dispatch(args) -> int:
    """Call args.func(args); print a SimrunError for the user and return 1."""
    try:
        return int(args.func(args) or 0)
    except SimrunError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt as exc:
        if exc.args and isinstance(exc.args[0], str):   # a message with the next command
            print(exc.args[0], file=sys.stderr)
            return 130
        cmd = getattr(args, "simrun_kit_cmd", None) or "the kit"
        print(f"\nstopped. A run started in the background keeps running; check it with: "
              f"{cmd} status", file=sys.stderr)
        return 130
