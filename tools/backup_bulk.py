"""Nightly bulk backup of the laptop data folder to a cloud remote (Box) with rclone. Dry run unless --do.

  python tools/backup_bulk.py [--source <CryoAI-laptop>] [--dest <remote:path>] [--rclone <exe>]   # dry run
  python tools/backup_bulk.py --do [...]                                                            # real upload

Defaults for --dest / --rclone / --source / --private-dest come from the private config ~/.cryoev/backup_bulk.json
({"dest": ..., "rclone": ..., "source": ..., "private_dest": ...}; only ever read). Without a config, --dest is
required; --rclone falls back to $CRYOEV_RCLONE, ~/Desktop/rclone/rclone.exe, then PATH; --source to
data_utils.config.laptop_root().

Two kinds of file, both mirrored to <dest>/<same relpath>:
  text   (TEXT_EXT: json, jsonl, js, csv, txt, log, html, ...) may be rewritten (os.replace) or appended at any time.
         It is never opened with plain open() and rclone never reads it from the source: each file is read with
         jobs.common.read_shared (read+write+delete sharing) TWICE into <state>/stage/<relpath>. The two reads must
         match; an append-only log (APPEND) is cut at its last newline and only has to be a prefix of the second
         read. A file that keeps changing after RETRIES tries is "moving": its previous stage copy is uploaded and it
         is retried next night; a moving file with NO earlier stage copy is a run error. Staged files are uploaded
         with --checksum.
  bulk   everything else (images, zips, weights): write-once, uploaded straight from the source by rclone, only
         when max(mtime, ctime) is at least --min-age-min old (younger files may still be being written).
EXCLUDE_PATHS / EXCLUDE_NAMES are never uploaded (locks, temp/partial files, live/cache dirs, key/token files); the
dry run lists every excluded file. A directory that cannot be listed or a file that cannot be stat'ed is a run error,
never a silent skip. Paths over 240 characters get the Windows long-path prefix.

rclone is only ever called with the verbs in ALLOWED_VERBS (copy/copyto/checksum/cryptcheck/listremotes...; never
sync, move, delete, purge): Box keeps everything it ever got. Every copy carries --backup-dir
<dest>_versions/<YYYYMMDD-HHMMSS> (a sibling of dest, unique per run), so a file that changed is moved there before it
is overwritten, and --tpslimit 8. One run at a time: <state>/run.lock (data_utils.oslock) for the whole run.

Manifest: <state>/MANIFEST_<YYYYMMDD-HHMMSS>.sha1 (sha1sum format) and .tsv (relpath, size, sha1) list every file of
the run; on --do both go to <dest>/_manifests/. A dry run writes DRYRUN_<stamp>.* instead (never uploaded; the 3
newest are kept). Then `rclone checksum sha1 <manifest> <dest> --one-way` checks every listed file on the remote
against the manifest (Box keeps SHA-1 server side: nothing is downloaded, no live file is opened again). The check
runs even when some copies failed; copy errors and check results are reported separately. Only when everything
passed is <state>/last_ok.json written. Exit 0 = ok, 1 = any failure, 2 = usage.

Private state (encrypted): files under ~/.cryoev matching PRIVATE_INCLUDE and none of PRIVATE_EXCLUDE (session
cookies, tokens, keys, sign-in links, backups, locks, logs, thumbnails, this tool's own state) are staged the same way
into <state>/stage_private/ and copied to --private-dest with --backup-dir <private-dest>_versions/<stamp>, then
verified with `rclone cryptcheck --one-way`. Before anything is staged or copied, the private dest must be a remote
of type crypt (`rclone listremotes --long`), otherwise the run fails. Without a private dest the part is staged but
not uploaded. Excluded secrets are re-created, not restored: see docs/TOOLS.md "Restore runbook".

Dry run (the default): staging + manifest + `rclone copy --dry-run`; prints what WOULD upload (count, bytes, top
folders) and every excluded file. Writes nothing to the remote and never writes last_ok.json. Nothing is ever written
inside --source.
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from data_utils.oslock import acquire_lock  # noqa: E402
from jobs.common import read_shared  # noqa: E402

CONFIG = Path.home() / ".cryoev" / "backup_bulk.json"
STATE = Path.home() / ".cryoev" / "backup"
MANIFEST_DIR = "_manifests"           # <dest>/_manifests/MANIFEST_<stamp>.sha1|.tsv
STAMP = "%Y%m%d-%H%M%S"
KEEP_DRYRUN = 3

TEXT_EXT = {".json", ".jsonl", ".js", ".csv", ".tsv", ".txt", ".log", ".out", ".md", ".yaml", ".yml",
            ".html", ".htm", ".md5", ".sha1", ".py", ".diff", ".xml", ".ini", ".cfg"}
APPEND = ["*.jsonl", "*.log", "*.out", "_attr_log*"]          # append-only: cut at the last newline
EXCLUDE_PATHS = ["registry/live/**", "registry/cache/**", "**/.meta_locks/**", "**/__pycache__/**",
                 "**/.building_*/**", "**/.old_*/**", "**/.pull_tmp*/**", "**/keys/**"]
EXCLUDE_NAMES = ["*.lock", "*.tmp", "*.part", "*.mirror-part", ".building_*", ".old_*", ".pull_tmp*",
                 ".review_key", "*_key.txt", "token*.txt", "*token.json", "*.token"]
ALLOWED_VERBS = {"copy", "copyto", "checksum", "cryptcheck", "listremotes", "lsf", "lsjson", "size", "version"}
REFUSED_ARGS = ("--delete", "--remove", "--max-delete")        # never with copy; refused outright
RETRIES = 3

# Private state under ~/.cryoev (relpaths from there): included only when it matches PRIVATE_INCLUDE and no
# PRIVATE_EXCLUDE pattern (a pattern without "/" matches the file name, one with "/" the relpath).
PORTAL_DIRS = ["portal", "portal-access", "portal-preview", "portal-access-preview"]
PRIVATE_INCLUDE = (["portal_roster.json", "services.json", "predict_sources.json", "cloudflare_access.json",
                    "private_patterns.txt", "box_import.json", "backup_bulk.json"]
                   + [f"{d}/{p}" for d in PORTAL_DIRS
                      for p in ("audit/**", "admin.json", "feedback/**", "*.json", "*.jsonl")])
PRIVATE_EXCLUDE = ["sessions.json", "*token*", "*key*", "keys/**", "*signin_link*", "agent_tokens.json",
                   "cloudflared.token", "cloudflare_token.txt", "*.bak*", "*.lock", "*.tmp", "logs/**", "gate/**",
                   "run/**", "preview_raw/**", "**/*_thumbs/**", "demo_sources/**", "backup/**", "backups/**"]
PRIVATE_MAX_MB = 200                  # audit logs grow forever; a file over this is a run error, not staged

_BS = chr(92)                         # backslash, built so no shell or editor mangles the long-path prefix
_LP = _BS * 2 + "?" + _BS             # \\?\
LONG_PATH = 240


class Refused(RuntimeError):
    pass


def _lp(path, force=False):
    """str(path), absolute and long-path prefixed on Windows when over LONG_PATH characters (or `force`)."""
    s = str(path)
    if os.name != "nt" or s.startswith(_LP):
        return s
    s = os.path.abspath(s)
    if force or len(s) >= LONG_PATH:
        return _LP + "UNC" + _BS + s[2:] if s.startswith(_BS * 2) else _LP + s
    return s


def _glob_rx(pattern):
    """Glob -> regex on posix relpaths: `**/` = zero or more dirs, `**` = anything, `*` = within a segment."""
    out, i = "", 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            out, i = out + "(?:.*/)?", i + 3
        elif pattern.startswith("**", i):
            out, i = out + ".*", i + 2
        elif pattern[i] == "*":
            out, i = out + "[^/]*", i + 1
        elif pattern[i] == "?":
            out, i = out + "[^/]", i + 1
        else:
            out, i = out + re.escape(pattern[i]), i + 1
    return re.compile(out + r"\Z", re.IGNORECASE)


EXCLUDE_RX = [_glob_rx(p) for p in EXCLUDE_PATHS]
PRIVATE_INC_RX = [_glob_rx(p) for p in PRIVATE_INCLUDE]
PRIVATE_EXC = [(p, _glob_rx(p)) for p in PRIVATE_EXCLUDE]


def walk(root, errors, prune=None):
    """Yield (rel posix path, (size, mtime, newest)) for every file under root, long-path safe. A directory that
    cannot be listed or a file that cannot be stat'ed is appended to `errors`. `prune(rel_dir)` -> True skips a
    directory (yielded once as (rel_dir + "/", None))."""
    top = _lp(root, force=True)

    def onerror(e):
        errors.append(f"cannot list {getattr(e, 'filename', '') or ''}: {e.strerror or e}")
    for dirpath, dirnames, filenames in os.walk(top, onerror=onerror):
        reld = dirpath[len(top):].strip(_BS + "/").replace(_BS, "/")
        reld = reld + "/" if reld else ""
        keep = []
        for d in sorted(dirnames):
            if prune and prune(reld + d):
                yield reld + d + "/", None
            else:
                keep.append(d)
        dirnames[:] = keep
        for fn in sorted(filenames):
            try:
                st = os.stat(os.path.join(dirpath, fn))
            except OSError as e:
                errors.append(f"cannot stat {reld + fn}: {e.strerror or e}")
                continue
            yield reld + fn, (st.st_size, st.st_mtime, max(st.st_mtime, st.st_ctime))


def private_classify(rel):
    """'include', 'excluded' or 'not-listed' for one relpath under ~/.cryoev."""
    name = rel.rsplit("/", 1)[-1].lower()
    for p, rx in PRIVATE_EXC:
        if (rx.match(rel) if "/" in p else fnmatch.fnmatchcase(name, p.lower())):
            return "excluded"
    return "include" if any(rx.match(rel) for rx in PRIVATE_INC_RX) else "not-listed"


def private_scan(root):
    """{'files': {rel: stat}, 'excluded': [rel], 'not_listed': n, 'errors': [...]}. Excluded dirs are not entered
    (listed as `dir/`)."""
    res = {"files": {}, "excluded": [], "not_listed": 0, "errors": []}
    if not Path(root).is_dir():
        return res

    def prune(rel_dir):
        return any("/" in p and rx.match(rel_dir + "/x") for p, rx in PRIVATE_EXC)
    for rel, st in walk(root, res["errors"], prune):
        if st is None:
            res["excluded"].append(rel)
            continue
        why = private_classify(rel)
        if why == "excluded":
            res["excluded"].append(rel)
        elif why == "not-listed":
            res["not_listed"] += 1
        elif st[0] > PRIVATE_MAX_MB * 1024 * 1024:
            res["errors"].append(f"{rel}: over {PRIVATE_MAX_MB} MB, not backed up")
        else:
            res["files"][rel] = st
    return res


def classify(rel):
    """'text', 'bulk' or 'excluded' for one posix relpath."""
    if any(rx.match(rel) for rx in EXCLUDE_RX):
        return "excluded"
    name = rel.rsplit("/", 1)[-1].lower()
    if any(fnmatch.fnmatchcase(name, p) for p in EXCLUDE_NAMES):
        return "excluded"
    return "text" if os.path.splitext(name)[1] in TEXT_EXT else "bulk"


def is_append(rel):
    name = rel.rsplit("/", 1)[-1].lower()
    return any(fnmatch.fnmatchcase(name, p.lower()) for p in APPEND)


def scan(source):
    """{'text': {rel: (size, mtime, newest)}, 'bulk': {...}, 'excluded': [rel], 'errors': [...]}. Only stats."""
    out = {"text": {}, "bulk": {}, "excluded": [], "errors": []}
    for rel, st in walk(source, out["errors"]):
        kind = classify(rel)
        if kind == "excluded":
            out["excluded"].append(rel)
        else:
            out[kind][rel] = st
    return out


# ---- staging (text) ---------------------------------------------------------------------------------------

def _cut(b):
    i = b.rfind(b"\n")
    return b[:i + 1] if i >= 0 else b""


def stable_read(path, append, retries=RETRIES, pause=0.2):
    """Bytes of `path` read twice with read_shared and agreeing, or None when it kept changing."""
    path = _lp(path)
    for _ in range(retries):
        a = read_shared(path)
        b = read_shared(path)
        if append:
            a = _cut(a)
            if b.startswith(a):
                return a
        elif a == b:
            return a
        time.sleep(pause)
    return None


def _write_atomic(dst, data):
    dst = Path(_lp(dst))
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=dst.parent, prefix=".stage_", suffix=".tmp")
    with os.fdopen(fd, "wb") as f:
        f.write(data)
    os.replace(tmp, dst)


def stage(source, text, stage_dir):
    """Copy every text file into stage_dir (only rewritten when its bytes changed). Stage files whose source is
    gone are removed (inside stage_dir only). -> {'staged': n, 'changed': [...], 'moving': [rels with an earlier
    copy], 'unstaged': [moving rels with none], 'errors': [...]}"""
    res = {"staged": 0, "changed": [], "moving": [], "unstaged": [], "errors": []}
    for rel in sorted(text):
        src, dst = Path(source) / rel, Path(_lp(Path(stage_dir) / rel))
        try:
            data = stable_read(src, is_append(rel))
        except FileNotFoundError:
            continue                                   # deleted since the scan
        except OSError as e:
            res["errors"].append(f"{rel}: {e}")
            continue
        if data is None:
            if dst.is_file():
                res["moving"].append(rel)
                res["staged"] += 1
            else:
                res["unstaged"].append(rel)
            continue
        try:
            if not dst.is_file() or dst.stat().st_size != len(data) or dst.read_bytes() != data:
                _write_atomic(dst, data)
                res["changed"].append(rel)
        except OSError as e:
            res["errors"].append(f"{rel}: stage write: {e}")
            continue
        res["staged"] += 1
    keep = set(text)
    if Path(stage_dir).is_dir():
        top = _lp(stage_dir, force=True)
        for dirpath, dirnames, filenames in os.walk(top, topdown=False):
            reld = dirpath[len(top):].strip(_BS + "/").replace(_BS, "/")
            for fn in filenames:
                if (f"{reld}/{fn}" if reld else fn) not in keep:
                    os.unlink(os.path.join(dirpath, fn))
            if reld and not os.listdir(dirpath):
                os.rmdir(dirpath)
    return res


# ---- hashing / manifest -------------------------------------------------------------------------------------

def _open_shared(path):
    """Binary read handle with read+write+delete sharing (Windows), long-path safe."""
    if os.name != "nt":
        return open(path, "rb")
    import ctypes
    import msvcrt
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateFileW.restype = wintypes.HANDLE
    k32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD,
                                wintypes.DWORD, wintypes.HANDLE]
    h = k32.CreateFileW(_lp(path), 0x80000000, 0x7, None, 3, 0x80, None)
    if h == wintypes.HANDLE(-1).value or h is None:
        err = ctypes.get_last_error()
        raise OSError(err, f"cannot open {path} (Windows error {err})", str(path))
    try:
        fd = msvcrt.open_osfhandle(h, os.O_RDONLY | os.O_BINARY)
    except OSError:
        k32.CloseHandle(h)
        raise
    return os.fdopen(fd, "rb")


def sha1_file(path):
    h = hashlib.sha1()
    with _open_shared(path) as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_cache(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def build_manifest(source, bulk, stage_dir, staged_rels, cache):
    """[(rel, size, sha1)] for bulk files (from source; sha1 cached by size+mtime) and staged text (from stage)."""
    rows, errors = [], []
    for rel, (size, mtime, _) in bulk.items():
        key = f"{size}:{mtime}"
        c = cache.get(rel)
        if c and c[0] == key:
            rows.append((rel, size, c[1]))
            continue
        try:
            digest = sha1_file(Path(source) / rel)
        except OSError as e:
            errors.append(f"{rel}: hash: {e}")
            continue
        cache[rel] = [key, digest]
        rows.append((rel, size, digest))
    for rel in staged_rels:
        data = Path(_lp(Path(stage_dir) / rel)).read_bytes()
        rows.append((rel, len(data), hashlib.sha1(data).hexdigest()))
    return sorted(rows), errors


def write_manifest(rows, state, name):
    sha, tsv = Path(state) / f"{name}.sha1", Path(state) / f"{name}.tsv"
    sha.write_text("".join(f"{d}  {r}\n" for r, _, d in rows), encoding="utf-8", newline="\n")
    tsv.write_text("relpath\tsize\tsha1\n" + "".join(f"{r}\t{s}\t{d}\n" for r, s, d in rows),
                   encoding="utf-8", newline="\n")
    return sha, tsv


def prune_dryrun(state, keep=KEEP_DRYRUN):
    names = sorted({p.stem for p in Path(state).glob("DRYRUN_*.sha1")})
    for stem in names[:-keep] if keep else names:
        for ext in (".sha1", ".tsv"):
            (Path(state) / (stem + ext)).unlink(missing_ok=True)


# ---- rclone --------------------------------------------------------------------------------------------------

def versions_dir(dest, stamp):
    """<dest>_versions/<stamp>: a sibling of dest on the same remote (rclone refuses a backup dir inside dest)."""
    return dest.rstrip("/\\") + "_versions/" + stamp


def rclone(exe, verb, *args, capture=True):
    """Run rclone with an allowed verb only. -> CompletedProcess."""
    if verb not in ALLOWED_VERBS:
        raise Refused(f"rclone verb refused: {verb} (allowed: {', '.join(sorted(ALLOWED_VERBS))})")
    bad = [a for a in args if str(a).startswith(REFUSED_ARGS)]
    if bad:
        raise Refused(f"rclone flag refused: {bad[0]}")
    return subprocess.run([str(exe), verb, *map(str, args)], capture_output=capture, text=True,
                          encoding="utf-8", errors="replace")


def require_crypt(exe, pdest):
    """Raise unless `pdest` is on a crypt remote: a configured remote of type crypt (`rclone listremotes --long`) or
    an inline `:crypt,...:` connection string."""
    if pdest.startswith(":"):
        backend = re.split(r"[,:]", pdest[1:], 1)[0]
        if backend == "crypt":
            return
        raise RuntimeError(f"--private-dest is an inline {backend or '?'} remote, not crypt: refusing")
    name = pdest.split(":", 1)[0] if ":" in pdest else ""
    r = rclone(exe, "listremotes", "--long")
    if r.returncode != 0:
        raise RuntimeError(f"rclone listremotes failed: {r.stderr.strip()[-300:]}")
    types = {}
    for line in r.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 2:
            types[parts[0].rstrip(":")] = parts[1]
    if not name or types.get(name) != "crypt":
        raise RuntimeError(f"--private-dest {name or pdest!r} is {types.get(name) or 'not a configured remote'}, "
                           "not a crypt remote: refusing to copy private state")


def copy_args(dest, stamp, dry):
    a = ["--backup-dir", versions_dir(dest, stamp), "--tpslimit", "8", "--use-json-log", "--log-level", "INFO",
         "--stats", "0"]
    return a + (["--dry-run"] if dry else [])


def parse_copy_log(stderr):
    """(files, bytes, [rel], [errors]) from rclone --use-json-log output."""
    n, b, rels, errs = 0, 0, [], []
    for line in stderr.splitlines():
        try:
            j = json.loads(line)
        except ValueError:
            if line.strip():
                errs.append(line.strip())
            continue
        if j.get("level") == "error":
            errs.append(f"{j.get('object', '')}: {j.get('msg', '')}".strip(": "))
        elif j.get("skipped") == "copy" or str(j.get("msg", "")).startswith("Copied"):
            if "object" in j and j.get("objectType") != "string":
                n += 1
                b += int(j.get("size") or 0)
                rels.append(j["object"])
    return n, b, rels, errs


def copy_list(exe, src, dest, rels, stamp, dry, state, label, extra=()):
    """rclone copy <src> <dest> --files-from-raw <list>. -> (files, bytes, rels, errors)."""
    if not rels:
        return 0, 0, [], []
    lst = Path(state) / f"files_{label}.txt"
    lst.write_text("".join(r + "\n" for r in sorted(rels)), encoding="utf-8", newline="\n")
    try:
        r = rclone(exe, "copy", src, dest, "--files-from-raw", lst, *extra, *copy_args(dest, stamp, dry))
    finally:
        lst.unlink(missing_ok=True)
    n, b, done, errs = parse_copy_log(r.stderr)
    if r.returncode != 0 and not errs:
        errs.append(f"rclone copy exit {r.returncode}")
    return n, b, done, errs


def check_result(r, what):
    """'' when the rclone check/cryptcheck passed, else a one-line failure."""
    if r.returncode == 0:
        return ""
    diff = re.search(r"(\d+) differences found", r.stderr)
    miss = re.search(r"(\d+) files missing", r.stderr)
    bad = [ln.split("ERROR", 1)[-1].strip(" :") for ln in r.stderr.splitlines() if "ERROR" in ln][:10]
    return (f"{what} FAILED ({diff.group(1) if diff else '?'} differences, {miss.group(1) if miss else 0} missing): "
            + "; ".join(bad or [r.stderr.strip()[-300:]]))


def top_folders(rels, sizes):
    c, cb = Counter(), Counter()
    for r in rels:
        t = r.split("/", 1)[0] if "/" in r else "(root)"
        c[t] += 1
        cb[t] += sizes.get(r, 0)
    return sorted(((t, c[t], cb[t]) for t in c), key=lambda x: -x[2])


# ---- run -----------------------------------------------------------------------------------------------------

def private_part(scan_res, root, pdest, exe, stamp, do, state, out):
    """Stage the private state and copy it to the crypt remote; cryptcheck it on --do.
    -> (summary, run errors, copy errors, check failure)"""
    files = scan_res["files"]
    if not do:
        out("  private include: " + ", ".join(PRIVATE_INCLUDE))
        out("  private exclude: " + ", ".join(PRIVATE_EXCLUDE))
        for rel in scan_res["excluded"]:
            out(f"  private excluded: {rel}")
    pstage = Path(state) / "stage_private"
    st = stage(root, files, pstage)
    errors = scan_res["errors"] + st["errors"] + [f"{r}: kept changing, never staged" for r in st["unstaged"]]
    rels = sorted(r for r in files if Path(_lp(pstage / r)).is_file())
    for rel in st["moving"]:
        out(f"  moving (private, kept last copy): {rel}")
    if not pdest:
        return f"private: staged {len(rels)}, NOT uploaded (no --private-dest)", errors, [], ""
    n, b, _, cerr = copy_list(exe, pstage, pdest, rels, stamp, not do, state, "private")
    check = ""
    if do and rels:
        check = check_result(rclone(exe, "cryptcheck", pstage, pdest, "--one-way", "--tpslimit", "8"),
                             "private cryptcheck")
    verb = "uploaded" if do else "would upload"
    what = "skipped (dry run)" if not do else (check or "ok")
    return (f"private: staged {len(rels)} ({len(st['changed'])} changed), {verb} {n} files {b / 1e6:.2f} MB; "
            f"{len(scan_res['excluded'])} excluded; {len(cerr)} copy errors; cryptcheck {what}"), errors, cerr, check


def run(source, dest, exe, do=False, state=STATE, min_age_min=60, now=None, out=print,
        private_root=None, private_dest=None):
    t0 = time.time()
    source, state = Path(source), Path(state)
    if not source.is_dir():
        raise RuntimeError(f"source not found: {source}")
    s_res = state.resolve()
    if s_res == source.resolve() or source.resolve() in s_res.parents:
        raise RuntimeError("state dir must not be inside the source")
    if private_root is not None and private_dest:
        require_crypt(exe, private_dest)                 # before anything is staged or copied, dry run too
    state.mkdir(parents=True, exist_ok=True)
    lock = acquire_lock(state / "run.lock")
    if lock is None:
        raise RuntimeError(f"another backup_bulk run holds {state / 'run.lock'}")
    try:
        now = now or datetime.now()
        stamp = now.strftime(STAMP)
        dry = not do
        found = scan(source)
        cutoff = time.time() - min_age_min * 60
        bulk = {r: v for r, v in found["bulk"].items() if v[2] <= cutoff}
        young = len(found["bulk"]) - len(bulk)
        stage_dir = state / "stage"
        st = stage(source, found["text"], stage_dir)
        staged = sorted(r for r in found["text"] if Path(_lp(stage_dir / r)).is_file())
        cache_path = state / "hashcache.json"
        cache = load_cache(cache_path)
        rows, herr = build_manifest(source, bulk, stage_dir, staged, cache)
        cache = {r: cache[r] for r in bulk if r in cache}
        cache_path.write_text(json.dumps(cache), encoding="utf-8")
        hashed = {r for r, _, _ in rows}
        sha, tsv = write_manifest(rows, state, f"{'DRYRUN' if dry else 'MANIFEST'}_{stamp}")
        if dry:
            prune_dryrun(state)
        errors = found["errors"] + st["errors"] + herr + [f"{r}: kept changing, never staged" for r in st["unstaged"]]
        sizes = {r: v[0] for r, v in bulk.items()}
        sizes.update({r: s for r, s, _ in rows})
        n1, b1, up1, e1 = copy_list(exe, stage_dir, dest, staged, stamp, dry, state, "text", extra=["--checksum"])
        n2, b2, up2, e2 = copy_list(exe, source, dest, [r for r in bulk if r in hashed], stamp, dry, state, "bulk")
        copy_errors = e1 + e2
        checks = []
        if do:                                           # upload the manifest and check, even after copy errors
            for f in (sha, tsv):
                r = rclone(exe, "copyto", f, f"{dest.rstrip('/')}/{MANIFEST_DIR}/{f.name}",
                           *copy_args(dest, stamp, False))
                if r.returncode != 0:
                    copy_errors.append(f"manifest upload {f.name}: exit {r.returncode} {r.stderr.strip()[-300:]}")
            checks.append(check_result(rclone(exe, "checksum", "sha1", sha, dest, "--one-way", "--tpslimit", "8"),
                                       "checksum"))
        psum = ""
        if private_root is not None:
            pres = private_scan(private_root)
            psum, perr, pcerr, pcheck = private_part(pres, private_root, private_dest, exe, stamp, do, state, out)
            errors += perr
            copy_errors += pcerr
            checks.append(pcheck)
            psum = "; " + psum
        check_fail = [c for c in checks if c]
        total_b = sum(s for _, s, _ in rows)
        for t, n, b in top_folders(up1 + up2, sizes):
            out(f"  {t:32} {n:7} files {b / 1e9:9.3f} GB")
        if dry:
            for rel in found["excluded"]:
                out(f"  excluded: {rel}")
        for rel in st["moving"]:
            out(f"  moving (kept last copy, retried next run): {rel}")
        for e in errors[:50]:
            out(f"  ERROR {e}")
        for e in copy_errors[:50]:
            out(f"  COPY ERROR {e}")
        for c in check_fail:
            out(f"  CHECK {c}")
        verb = "would upload" if dry else "uploaded"
        check = "skipped (dry run)" if dry else ("FAILED" if check_fail else "ok")
        line = (f"backup_bulk {'DRY-RUN' if dry else 'DO'} {stamp}: {verb} {n1 + n2} files {(b1 + b2) / 1e9:.3f} GB "
                f"(text {n1}, bulk {n2}); manifest {sha.name} {len(rows)} files {total_b / 1e9:.3f} GB; staged "
                f"{st['staged']} ({len(st['changed'])} changed, {len(st['moving'])} moving); {young} bulk too young; "
                f"{len(found['excluded'])} excluded; {len(errors)} errors; {len(copy_errors)} copy errors; "
                f"check {check}{psum}; {time.time() - t0:.0f}s")
        out(line)
        failed = bool(errors or copy_errors or check_fail)
        if do and not failed:
            (state / "last_ok.json").write_text(json.dumps(
                {"time": now.isoformat(timespec="seconds"), "files": len(rows), "bytes": total_b,
                 "manifest": sha.name, "dest": dest, "stale_moving": st["moving"],
                 "private_dest": private_dest if private_root is not None else None}, indent=1), encoding="utf-8")
        return 1 if failed else 0
    finally:
        lock.close()


def find_rclone():
    """$CRYOEV_RCLONE, else ~/Desktop/rclone/rclone.exe when present, else `rclone` on PATH."""
    env = os.environ.get("CRYOEV_RCLONE")
    if env:
        return env
    p = Path.home() / "Desktop" / "rclone" / "rclone.exe"
    return str(p) if p.is_file() else "rclone"


def load_config(path=CONFIG):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--source", help="laptop data folder (read only; default: config, then data_utils)")
    ap.add_argument("--dest", help="rclone remote path (default: private config)")
    ap.add_argument("--rclone", help="rclone exe (default: config, $CRYOEV_RCLONE, ~/Desktop/rclone, PATH)")
    ap.add_argument("--state", type=Path, default=STATE, help="stage/manifest/lock dir (default ~/.cryoev/backup)")
    ap.add_argument("--config", type=Path, default=CONFIG)
    ap.add_argument("--min-age-min", type=float, default=60, help="bulk files younger than this wait (default 60)")
    ap.add_argument("--private-root", type=Path, default=Path.home() / ".cryoev",
                    help="private state root (default ~/.cryoev)")
    ap.add_argument("--private-dest", help="rclone crypt remote path for the private state (default: config "
                    "'private_dest'; none = staged, not uploaded)")
    ap.add_argument("--no-private", action="store_true", help="skip the private state part")
    ap.add_argument("--do", action="store_true", help="really upload (default: dry run)")
    a = ap.parse_args(argv)
    try:
        cfg = load_config(a.config)
        dest = a.dest or cfg.get("dest")
        if not dest:
            ap.error(f"--dest is required (no 'dest' in {a.config})")
        exe = a.rclone or cfg.get("rclone") or find_rclone()
        source = a.source or cfg.get("source")
        if not source:
            from data_utils.config import laptop_root
            source = laptop_root()
        return run(source, dest, exe, do=a.do, state=a.state, min_age_min=a.min_age_min,
                   private_root=None if a.no_private else a.private_root,
                   private_dest=a.private_dest or cfg.get("private_dest"))
    except (RuntimeError, OSError, ValueError) as e:
        print(f"backup_bulk: FAILED {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
