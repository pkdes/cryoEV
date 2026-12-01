"""Bring files that were deleted locally back from Box, file by file, from a deletion log (TODO #100).

The CLI is `python -m cryoev fetch` (cryoev/commands/fetch.py; docs/AGENTS.md rule 3, docs/TOOLS.md "Fetch from
Box"). Local files were deleted only after their SHA-1 matched a Box file; each delete is a row of a deletion log,
a CSV with (at least) these columns:

    local_path   the file's path relative to the log's root (backslashes), e.g. 20260812\\grid1-80011.tif
    bytes        its size
    sha1         the SHA-1 of the deleted local bytes
    box_copy     the rclone path of the Box file with that content, e.g. box:<lab folder>/Raw images/<session>/x.tif.
                 Matched by content, so its name or folder may differ from local_path (no .mrc extension, a -001
                 suffix, a deduplicated copy): a fetch copies exactly that file to exactly local_path.

Config (private, never in the repo): ~/.cryoev/fetch.json, or $CJ_FETCH_CONFIG
    {"rclone": "<rclone exe>"                (or an argv list; default tools/backup_bulk.find_rclone()),
     "box_roots": ["box:<folder>/", ...]     (optional: every box_copy must be under one of these),
     "logs": [{"log": "<deletion log csv>", "root": "<the folder its local_path is relative to>",
               "original": true}, ...]}      (original: a log of instrument originals, e.g. raw images)
Only logs listed there can be fetched from; the root comes from the config, never from the log.

Plan (read only; the dry run): for each selected row,
  - skip when the local file is already there with the log's sha1; refuse when something else is there (never
    overwritten) or the place fails path_guard.fetch_restore_problem (the one exception to the protected roots);
  - logs that share a root are compared: when another log lists the same local_path with another sha1, the
    original log's row is used if exactly one side is an original log, else the file is refused;
  - Box: the file's folder is listed once (`rclone lsjson --hash --hash-type sha1`); the file must be there with
    the log's size, and Box's stored SHA-1 must equal the log's sha1 (log and Box disagree: refused);
  - the copies Box holds in the other logs' folders for the same local folder are checked too: a same-named file
    there with another SHA-1 means Box holds two versions (e.g. a corrupt local copy that was uploaded next to the
    original), and the file is refused unless this log is the original one.
Fetch (--do): `rclone copyto <box_copy> <local_path>.<pid>.fetch_part` (a temp name next to the target), size and
SHA-1 of the downloaded bytes checked against BOTH the log and Box, then renamed into place without overwriting
(a file that appeared meanwhile wins; the temp copy is removed). The temp name is reserved exclusively: a file
already there under that name is never reused or removed (that file fails). Paths over 240 characters use the
Windows long-path form. The plan lists leftover *.fetch_part / *.partial files in the target folders (never removed).
rclone is only ever run with ALLOWED_VERBS (lsjson, copyto from Box to a local temp name) and --tpslimit 8: nothing
on Box is ever written, moved or deleted.
"""
from __future__ import annotations

import csv
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from data_utils import path_guard as PG

CONFIG_ENV = "CJ_FETCH_CONFIG"
REQUIRED = ("local_path", "bytes", "sha1", "box_copy")
ALLOWED_VERBS = ("lsjson", "copyto")
TPS = ("--tpslimit", "8")
PART = ".fetch_part"
LIST_TIMEOUT_S = 600
COPY_TIMEOUT_S = 6 * 3600
SHA1 = re.compile(r"[0-9a-f]{40}")
BOX_PATH = re.compile(r"^box:")                    # the deletion logs only point at the box: remote
REMOTE_BAD = re.compile(r"(^|[/\\])\.\.([/\\]|$)|[\x00-\x1f]")
REPO = Path(__file__).resolve().parent.parent


class FetchError(Exception):
    """A problem with the config, a log or the arguments: nothing is fetched."""


# ---------------------------------------------------------------- config and logs
def config_path() -> Path:
    return Path(os.environ.get(CONFIG_ENV) or Path.home() / ".cryoev" / "fetch.json")


def load_config(path=None) -> dict:
    p = Path(path or config_path())
    try:
        c = json.loads(p.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise FetchError(f"no fetch config at {p} (${CONFIG_ENV}): it lists the deletion logs and their roots "
                         "(docs/TOOLS.md, \"Fetch from Box\")")
    except (OSError, ValueError) as e:
        raise FetchError(f"fetch config {p} can't be read: {e}")
    logs = c.get("logs") if isinstance(c, dict) else None
    if not isinstance(logs, list) or not logs or not all(
            isinstance(e, dict) and isinstance(e.get("log"), str) and isinstance(e.get("root"), str) for e in logs):
        raise FetchError(f"fetch config {p}: \"logs\" must be a list of {{\"log\": ..., \"root\": ...}}")
    r = c.get("rclone")
    if r is not None and not (isinstance(r, str) or (isinstance(r, list) and r and all(isinstance(x, str) for x in r))):
        raise FetchError(f"fetch config {p}: \"rclone\" must be a path or an argv list")
    br = c.get("box_roots")
    if br is not None and not (isinstance(br, list) and all(isinstance(x, str) and BOX_PATH.match(x) for x in br)):
        raise FetchError(f"fetch config {p}: \"box_roots\" must be a list of box: paths (box:folder/)")
    return c


def _same_file(a, b) -> bool:
    if PG.normalize(a) == PG.normalize(b):
        return True
    try:
        return os.path.samefile(a, b)
    except OSError:
        return False


def find_log(cfg: dict, log) -> dict:
    for e in cfg["logs"]:
        if _same_file(e["log"], log):
            return e
    raise FetchError(f"{log} is not a deletion log in the fetch config ({config_path()}): fetch restores only from "
                     "the logs listed there, each with its root")


def read_log(path) -> list:
    """[{rel, key, bytes, sha1, box, line, problem}] for every row; a row's problem (or None) says why it can't be
    fetched. Raises FetchError when the file or its header is wrong."""
    try:
        with open(path, encoding="utf-8-sig", newline="") as f:
            rd = csv.DictReader(f)
            missing = [c for c in REQUIRED if c not in (rd.fieldnames or [])]
            if missing:
                raise FetchError(f"{path}: not a deletion log (no column {', '.join(missing)}; header "
                                 f"{','.join(rd.fieldnames or [])})")
            raw = list(rd)
    except OSError as e:
        raise FetchError(f"can't read {path}: {e}")
    rows, seen = [], {}
    for n, x in enumerate(raw, start=2):
        rel, box = x.get("local_path") or "", (x.get("box_copy") or "").strip()
        sha, size = (x.get("sha1") or "").strip().lower(), (x.get("bytes") or "").strip()
        problem = PG.rel_problem(rel)
        problem = f"local_path {problem}" if problem else None
        if not problem and not SHA1.fullmatch(sha):
            problem = "the log's sha1 is not 40 hex characters"
        if not problem and not size.isdigit():
            problem = "the log's bytes is not a whole number"
        if not problem and (not BOX_PATH.match(box) or REMOTE_BAD.search(box) or box.endswith("/")):
            problem = f"box_copy {box!r} is not a box: file path"
        row = {"rel": rel, "key": PG.rel_key(rel), "bytes": int(size) if size.isdigit() else None, "sha1": sha,
               "box": box, "line": n, "problem": problem}
        prev = seen.get(row["key"])
        if prev is not None and prev["sha1"] != sha:
            for r in (prev, row):
                r["problem"] = r["problem"] or (f"listed twice in this log with different sha1s "
                                                f"(lines {prev['line']}, {n})")
        seen.setdefault(row["key"], row)
        rows.append(row)
    return rows


def select(rows: list, prefixes=()) -> list:
    """Rows whose local_path is a prefix or lies under one (whole path parts: "20260827" is not "20260827-2")."""
    keys = [PG.rel_key(p).strip("\\") for p in prefixes or () if str(p).strip("\\/ ")]
    if not keys:
        return list(rows)
    return [r for r in rows if any(r["key"] == k or r["key"].startswith(k + "\\") for k in keys)]


# ---------------------------------------------------------------- rclone (read only on Box)
def _bulk():
    """tools/backup_bulk.py (find_rclone, sha1_file): tools/ is not a package."""
    name = "cj_backup_bulk"
    mod = sys.modules.get(name)
    if mod is None:
        spec = importlib.util.spec_from_file_location(name, REPO / "tools" / "backup_bulk.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        try:
            spec.loader.exec_module(mod)
        except BaseException:
            sys.modules.pop(name, None)
            raise
    return mod


def sha1_file(path) -> str:
    return _bulk().sha1_file(path)


def rclone_argv(cfg: dict) -> list:
    r = cfg.get("rclone")
    if isinstance(r, list):
        return list(r)
    return [r or _bulk().find_rclone()]


def rclone(argv0: list, verb: str, *args, timeout=LIST_TIMEOUT_S) -> subprocess.CompletedProcess:
    if verb not in ALLOWED_VERBS:
        raise ValueError(f"rclone {verb} is not allowed here (only {', '.join(ALLOWED_VERBS)})")
    return subprocess.run([*argv0, verb, *args, *TPS], capture_output=True, text=True, encoding="utf-8",
                          errors="replace", timeout=timeout)


def _tail(s: str, n=300) -> str:
    s = " ".join((s or "").split())
    return s[-n:] or "(no message)"


def split_box(path: str) -> tuple:
    """box:a/b/c.tif -> ("box:a/b", "c.tif"); box:c.tif -> ("box:", "c.tif")."""
    remote, _, rest = path.partition(":")
    d, _, name = rest.rpartition("/")
    return f"{remote}:{d}", name


class Box:
    """Box folder listings with their stored SHA-1, each folder listed once per run."""

    def __init__(self, argv0: list):
        self.argv0 = argv0
        self.dirs = {}
        self.calls = 0

    def listing(self, d: str) -> dict:
        """{name casefolded: {"name", "size", "sha1"}} of the files directly in Box folder d ({} when it doesn't
        exist). Raises FetchError when rclone fails otherwise."""
        if d in self.dirs:
            got = self.dirs[d]
            if isinstance(got, FetchError):
                raise got
            return got
        self.calls += 1
        r = rclone(self.argv0, "lsjson", d, "--hash", "--hash-type", "sha1", "--files-only", "--max-depth", "1")
        if r.returncode != 0:
            if "directory not found" in (r.stderr or "").lower():
                self.dirs[d] = {}
                return {}
            self.dirs[d] = FetchError(f"rclone lsjson {d} failed: {_tail(r.stderr)}")
            raise self.dirs[d]
        try:
            items = json.loads(r.stdout or "[]")
        except ValueError:
            self.dirs[d] = FetchError(f"rclone lsjson {d}: output is not JSON")
            raise self.dirs[d]
        out = {}
        for x in items:
            if x.get("IsDir"):
                continue
            sha = ((x.get("Hashes") or {}).get("sha1") or "").lower() or None
            out[str(x.get("Name") or x.get("Path")).casefold()] = {"name": x.get("Name"), "size": x.get("Size"),
                                                                    "sha1": sha}
        self.dirs[d] = out
        return out


# ---------------------------------------------------------------- the plan
def _name(entry: dict) -> str:
    return Path(entry["log"]).name


def _local_name(rel: str) -> str:
    return rel.replace("/", "\\").rpartition("\\")[2]


def _exists(path) -> bool:
    return os.path.lexists(PG._long(path))


def plan(cfg: dict, log, prefixes=(), dest_root=None, box=None) -> dict:
    """-> {"entry", "root", "dest_root", "items": [...], "box": Box}. Each item: rel, target, bytes, sha1, box,
    box_sha1, log, state (fetch / skip / refuse), why, note. Reads only (local hashes, Box listings)."""
    entry = find_log(cfg, log)
    root = Path(entry["root"])
    if dest_root is not None:
        dest_root = Path(dest_root)
        problem = PG.protected_problem(dest_root)
        if problem:
            raise FetchError(f"--dest-root: {problem}")
        if not os.path.isdir(PG._long(dest_root)):
            raise FetchError(f"--dest-root {dest_root} is not a folder")
    elif not os.path.isdir(PG._long(root)):
        raise FetchError(f"the root of {_name(entry)}, {root}, is not a folder")
    group = [e for e in cfg["logs"] if PG.normalize(e["root"]) == PG.normalize(root)]
    tables = []
    for e in group:
        rows = read_log(e["log"])
        tables.append((e, rows, {r["key"]: r for r in rows}))
    own = next(t for t in tables if t[0] is entry)
    chosen = select(own[1], prefixes)
    if not chosen:
        raise FetchError(f"no row of {_name(entry)} matches --prefix {', '.join(map(str, prefixes))}")
    box = box or Box(rclone_argv(cfg))
    box_roots = cfg.get("box_roots") or []
    items = []

    def refuse(it, why):
        it["state"], it["why"] = "refuse", why

    for row in chosen:
        it = {"rel": row["rel"], "bytes": row["bytes"], "sha1": row["sha1"], "box": row["box"], "box_sha1": None,
              "log": entry["log"], "state": "fetch", "why": "", "note": "", "target": None}
        items.append(it)
        if row["problem"]:
            refuse(it, row["problem"])
            continue
        src = entry
        differ = [(e, idx[row["key"]]) for e, _, idx in tables
                  if e is not entry and row["key"] in idx and idx[row["key"]]["sha1"] != row["sha1"]]
        if differ:
            listed = "; ".join(f"{_name(e)} sha1 {r['sha1'][:12]}" for e, r in differ)
            originals = [(e, r) for e, r in differ if e.get("original")]
            if entry.get("original"):
                it["note"] = f"other logs list another copy ({listed}); this log is the original"
            elif len(originals) == 1 and not originals[0][1]["problem"]:
                src, orow = originals[0]
                it.update(bytes=orow["bytes"], sha1=orow["sha1"], box=orow["box"], log=src["log"])
                it["note"] = (f"resolved to the original: {_name(src)} lists sha1 {orow['sha1'][:12]}; this log's "
                              f"copy (sha1 {row['sha1'][:12]}) is not used")
            else:
                refuse(it, f"the logs disagree: {_name(entry)} sha1 {row['sha1'][:12]}, {listed}; not restored")
                continue
        if box_roots and not any(it["box"].startswith(b) for b in box_roots):
            refuse(it, f"box_copy {it['box']} is not under a configured box root")
            continue
        base = dest_root if dest_root is not None else root
        target = Path(base) / PG.rel_native(row["rel"])
        it["target"] = str(target)
        src_keys = next(idx for e, _, idx in tables if e is src)
        it["_guard"] = (str(target), str(base), row["rel"], frozenset(src_keys) if dest_root is None
                        else frozenset({row["key"]}))
        if _exists(target):
            if os.path.isfile(PG._long(target)) and not os.path.islink(PG._long(target)):
                try:
                    have = sha1_file(target)
                except OSError as e:
                    refuse(it, f"{target} exists and can't be read ({e}): not overwritten")
                    continue
                if have == it["sha1"]:
                    it["state"], it["why"] = "skip", "already here (sha1 matches)"
                else:
                    refuse(it, f"{target} exists with another sha1 ({have[:12]}, the log says {it['sha1'][:12]}): "
                               "not overwritten")
            else:
                refuse(it, f"{target} exists and is not a plain file: not overwritten")
            continue
        problem = PG.fetch_restore_problem(*it["_guard"])
        if problem:
            refuse(it, problem)

    # Box: the file itself, with Box's stored SHA-1
    for it in items:
        if it["state"] != "fetch":
            continue
        d, name = split_box(it["box"])
        try:
            b = box.listing(d).get(name.casefold())
        except FetchError as e:
            refuse(it, f"Box: {e}")
            continue
        if b is None:
            refuse(it, f"not on Box at {it['box']}")
        elif b["size"] != it["bytes"]:
            refuse(it, f"Box has {b['size']} bytes at {it['box']}, the log says {it['bytes']}")
        elif not b["sha1"]:
            refuse(it, f"Box gives no SHA-1 for {it['box']}: can't verify")
        elif b["sha1"] != it["sha1"]:
            refuse(it, f"the log and Box disagree: log sha1 {it['sha1'][:12]}, Box sha1 {b['sha1'][:12]} at "
                       f"{it['box']}; not restored")
        else:
            it["box_sha1"] = b["sha1"]

    # the other logs' Box folders for the same local folder: two different versions on Box?
    dirmaps = {}
    for it in items:
        if it["state"] != "fetch":
            continue
        src = next(e for e, _, _ in tables if PG.normalize(e["log"]) == PG.normalize(it["log"]))
        ldir = PG.rel_key(it["rel"]).rpartition("\\")[0]
        lname = _local_name(it["rel"])
        own_dir = split_box(it["box"])[0]
        for e, rows, _ in tables:
            if e is src:
                continue
            if id(e) not in dirmaps:
                m = {}
                for r in rows:
                    if not r["problem"]:
                        m.setdefault(r["key"].rpartition("\\")[0], set()).add(split_box(r["box"])[0])
                dirmaps[id(e)] = m
            for d in sorted(dirmaps[id(e)].get(ldir, ())):
                if d == own_dir:
                    continue
                try:
                    b = box.listing(d).get(lname.casefold())
                except FetchError as err:
                    refuse(it, f"can't check the copy in {_name(e)}'s Box folder ({err})")
                    break
                if not b or not b["sha1"] or b["sha1"] == it["sha1"]:
                    continue
                other = f"{d}/{b['name']} (sha1 {b['sha1'][:12]}, the Box folder of {_name(e)})"
                if src.get("original") and not e.get("original"):
                    it["note"] = (it["note"] + "; " if it["note"] else "") + f"Box also holds another copy: {other}"
                    continue
                refuse(it, f"Box holds two different versions: {it['box']} (sha1 {it['sha1'][:12]}, this log's) and "
                           f"{other}. One of them is not the real file (e.g. a corrupt local copy that was uploaded); "
                           "not restored: check which is right")
                break
            if it["state"] != "fetch":
                break
    return {"entry": entry, "root": root, "dest_root": dest_root, "items": items, "box": box,
            "leftovers": leftovers(items)}


def counts(items: list) -> dict:
    out = {}
    for it in items:
        c = out.setdefault(it["state"], {"files": 0, "bytes": 0})
        c["files"] += 1
        c["bytes"] += it["bytes"] or 0
    return out


# ---------------------------------------------------------------- the fetch
def _unlink(p):
    try:
        os.unlink(PG._long(p))
    except FileNotFoundError:
        pass


def makedirs(folder):
    """os.makedirs, long-path safe: each missing level is made on its own (os.makedirs on a long-path-prefixed
    path fails on Python 3.11 when parents are missing, WinError 123)."""
    folder = Path(os.path.abspath(str(folder)))
    missing = []
    for a in (folder, *folder.parents):
        if os.path.isdir(PG._long(a)):
            break
        missing.append(a)
    for a in reversed(missing):
        try:
            os.mkdir(PG._long(a))
        except FileExistsError:
            if not os.path.isdir(PG._long(a)):
                raise


def leftovers(items: list) -> list:
    """Temp files a stopped fetch (*.fetch_part) or rclone (*.partial) left in the target folders: listed, never
    removed."""
    folders = sorted({str(Path(it["target"]).parent) for it in items if it.get("target")})
    out = []
    for d in folders:
        try:
            names = os.listdir(PG._long(d))
        except OSError:
            continue
        out += [str(Path(d) / n) for n in sorted(names) if n.endswith((PART, ".partial"))]
    return out


def _place(tmp, target):
    """Rename tmp to target, never over an existing file (Windows rename refuses; elsewhere link + unlink)."""
    if os.name == "nt":
        os.rename(PG._long(tmp), PG._long(target))
    else:
        os.link(tmp, target)
        os.unlink(tmp)


def fetch(cfg: dict, planned: dict, out=print) -> list:
    """Fetch every planned item in state "fetch". Sets state "fetched" or "failed" (+ why). -> the items."""
    argv0 = rclone_argv(cfg)
    for it in planned["items"]:
        if it["state"] != "fetch":
            continue
        target = Path(it["target"])
        problem = PG.fetch_restore_problem(*it["_guard"])
        if problem:
            it["state"], it["why"] = "failed", f"no longer allowed: {problem}"
            continue
        tmp = target.with_name(f"{target.name}.{os.getpid()}{PART}")
        mine = False
        try:
            makedirs(target.parent)
            try:                                       # reserve the temp name: never reuse or remove another file
                os.close(os.open(PG._long(tmp), os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            except FileExistsError:
                raise RuntimeError(f"{tmp} is already there (a leftover temp file?): not touched; check and remove "
                                   "it by hand, then fetch again")
            mine = True
            r = rclone(argv0, "copyto", it["box"], str(tmp), timeout=COPY_TIMEOUT_S)
            if r.returncode != 0:
                raise RuntimeError(f"rclone copyto failed: {_tail(r.stderr)}")
            size = os.path.getsize(PG._long(tmp))
            if size != it["bytes"]:
                raise RuntimeError(f"downloaded {size} bytes, the log says {it['bytes']}")
            got = sha1_file(tmp)
            if got != it["sha1"] or got != it["box_sha1"]:
                raise RuntimeError(f"the downloaded bytes have sha1 {got[:12]}; log {it['sha1'][:12]}, Box "
                                   f"{(it['box_sha1'] or '?')[:12]}")
            if _exists(target):
                raise RuntimeError(f"{target} appeared during the fetch: not overwritten")
            _place(tmp, target)
            it["state"] = "fetched"
            out(f"  fetched  {it['rel']}")
        except (OSError, RuntimeError, subprocess.SubprocessError) as e:
            it["state"], it["why"] = "failed", str(e)[:400]
            out(f"  FAILED   {it['rel']}: {it['why']}")
        finally:
            if mine:
                _unlink(tmp)
    return planned["items"]
