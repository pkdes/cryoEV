"""Nightly bulk backup of the laptop data folder to a cloud remote (Box) with rclone. Dry run unless --do.

  python tools/backup_bulk.py [--source <CryoAI-laptop>] [--dest <remote:path>] [--rclone <exe>]   # dry run
  python tools/backup_bulk.py --do [...]                                                            # real upload

Defaults for --dest / --rclone / --source come from the private config ~/.cryoev/backup_bulk.json
({"dest": ..., "rclone": ..., "source": ...}; only ever read). Without a config, --dest is required; --rclone falls
back to $CRYOEV_RCLONE, ~/Desktop/rclone/rclone.exe, then PATH; --source to data_utils.config.laptop_root().

Two kinds of file, both mirrored to <dest>/<same relpath>:
  text   (TEXT_EXT: json, jsonl, js, csv, txt, log, html, ...) may be rewritten (os.replace) or appended at any time.
         It is never opened with plain open() and rclone never reads it from the source: each file is read with
         jobs.common.read_shared (read+write+delete sharing) TWICE into <state>/stage/<relpath>. The two reads must
         match; an append-only log (APPEND) is cut at its last newline and only has to be a prefix of the second
         read. A file that keeps changing after RETRIES tries is reported "moving" (the previous stage copy, if any,
         stays) and is caught next night. Staged files are uploaded with --checksum.
  bulk   everything else (images, zips, weights): write-once, uploaded straight from the source by rclone, only
         when last modified at least --min-age-min ago (younger files may still be being written: next night).
EXCLUDE_PATHS / EXCLUDE_NAMES are never uploaded (locks, temp/partial files, live/cache dirs, secrets).

rclone is only ever called with the verbs in ALLOWED_VERBS (copy/copyto/checksum/...; never sync, move, delete,
purge): Box keeps everything it ever got. Every copy carries --backup-dir <dest>_versions/<YYYYMMDD> (a sibling of
dest, never inside it), so a file that changed is moved there before it is overwritten, and --tpslimit 8. One run
at a time: <state>/run.lock (data_utils.oslock) is held for the whole run.

After the upload: <state>/MANIFEST_<YYYYMMDD>.sha1 (sha1sum format, `sha1  relpath`) and .tsv (relpath, size,
sha1) list every file of this run; both go to <dest>/_manifests/. Then `rclone checksum sha1 <manifest> <dest>
--one-way` checks every listed file on the remote against the manifest's SHA-1 (Box keeps SHA-1 server side, so
nothing is downloaded and no live source file is opened again). Only when everything passed is
<state>/last_ok.json written ({time, files, bytes, manifest, dest}). Exit 0 = ok, 1 = any failure, 2 = usage.

Private state (encrypted): files under ~/.cryoev matching PRIVATE_INCLUDE and none of PRIVATE_EXCLUDE (session
cookies, tokens, keys, sign-in links, backups, locks, logs, thumbnails, this tool's own state) are staged the same way
(read_shared, two matching reads) into <state>/stage_private/ and copied to --private-dest (an rclone crypt remote;
default from the private config key "private_dest"; without one the part is staged but not uploaded) with
--backup-dir <private-dest>_versions/<YYYYMMDD>, then verified with `rclone cryptcheck --one-way` (a crypt remote
keeps no plain hashes, so `check` cannot). Not in the plain manifest. Excluded secrets are re-created, not restored:
see docs/TOOLS.md "Restore runbook".

Dry run (the default): staging + manifest + `rclone copy --dry-run`; prints what WOULD upload (count, bytes, top
folders). Writes nothing to the remote and never writes last_ok.json. Nothing is ever written inside --source.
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
MANIFEST_DIR = "_manifests"           # <dest>/_manifests/MANIFEST_<date>.sha1|.tsv

TEXT_EXT = {".json", ".jsonl", ".js", ".csv", ".tsv", ".txt", ".log", ".out", ".md", ".yaml", ".yml",
            ".html", ".htm", ".md5", ".sha1", ".py", ".diff", ".xml", ".ini", ".cfg"}
APPEND = ["*.jsonl", "*.log", "*.out", "_attr_log*"]          # append-only: cut at the last newline
EXCLUDE_PATHS = ["registry/live/**", "registry/cache/**", "**/.meta_locks/**", "**/__pycache__/**",
                 "**/.building_*/**", "**/.old_*/**", "**/.pull_tmp*/**"]
EXCLUDE_NAMES = ["*.lock", "*.tmp", "*.part", "*.mirror-part", ".building_*", ".old_*", ".pull_tmp*",
                 ".review_key", "*key*", "token*"]
KEY_NAME_OK = ["sample_key.csv"]      # a lab table (grid -> sample), not a secret: exempt from *key*
ALLOWED_VERBS = {"copy", "copyto", "checksum", "cryptcheck", "lsf", "lsjson", "size", "version"}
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
PRIVATE_MAX_MB = 200                  # audit logs grow forever; a file over this is reported, not staged


class Refused(RuntimeError):
    pass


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


def private_classify(rel):
    """'include', 'excluded' or 'not-listed' for one relpath under ~/.cryoev."""
    name = rel.rsplit("/", 1)[-1].lower()
    for p, rx in PRIVATE_EXC:
        if (rx.match(rel) if "/" in p else fnmatch.fnmatchcase(name, p.lower())):
            return "excluded"
    return "include" if any(rx.match(rel) for rx in PRIVATE_INC_RX) else "not-listed"


def private_scan(root):
    """({rel: (size, mtime)} to stage, Counter of skip reasons). Never descends into an excluded dir."""
    root, out, skipped = Path(root), {}, Counter()
    if not root.is_dir():
        return out, skipped
    for dirpath, dirnames, filenames in os.walk(root):
        reld = Path(dirpath).relative_to(root).as_posix()
        reld = "" if reld == "." else reld + "/"
        dirnames[:] = sorted(d for d in dirnames if not any(
            "/" in p and rx.match(f"{reld}{d}/x") for p, rx in PRIVATE_EXC))
        for fn in sorted(filenames):
            rel = reld + fn
            why = private_classify(rel)
            if why != "include":
                skipped[why] += 1
                continue
            try:
                st = os.stat(os.path.join(dirpath, fn))
            except OSError:
                continue
            if st.st_size > PRIVATE_MAX_MB * 1024 * 1024:
                skipped["too-big"] += 1
                continue
            out[rel] = (st.st_size, st.st_mtime)
    return out, skipped


def classify(rel):
    """'text', 'bulk' or 'excluded' for one posix relpath."""
    if any(rx.match(rel) for rx in EXCLUDE_RX):
        return "excluded"
    name = rel.rsplit("/", 1)[-1].lower()
    for p in EXCLUDE_NAMES:
        if p == "*key*" and name in KEY_NAME_OK:
            continue
        if fnmatch.fnmatchcase(name, p):
            return "excluded"
    return "text" if os.path.splitext(name)[1] in TEXT_EXT else "bulk"


def is_append(rel):
    name = rel.rsplit("/", 1)[-1].lower()
    return any(fnmatch.fnmatchcase(name, p.lower()) for p in APPEND)


def scan(source):
    """{'text': {rel: (size, mtime)}, 'bulk': {...}, 'excluded': n}. Only stats; opens nothing."""
    out = {"text": {}, "bulk": {}, "excluded": 0}
    for dirpath, dirnames, filenames in os.walk(source):
        dirnames.sort()
        for fn in sorted(filenames):
            p = os.path.join(dirpath, fn)
            rel = Path(p).relative_to(source).as_posix()
            kind = classify(rel)
            if kind == "excluded":
                out["excluded"] += 1
                continue
            try:
                st = os.stat(p)
            except OSError:
                continue
            out[kind][rel] = (st.st_size, st.st_mtime)
    return out


# ---- staging (text) ---------------------------------------------------------------------------------------

def _cut(b):
    i = b.rfind(b"\n")
    return b[:i + 1] if i >= 0 else b""


def stable_read(path, append, retries=RETRIES, pause=0.2):
    """Bytes of `path` read twice with read_shared and agreeing, or None when it kept changing."""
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
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=dst.parent, prefix=".stage_", suffix=".tmp")
    with os.fdopen(fd, "wb") as f:
        f.write(data)
    os.replace(tmp, dst)


def stage(source, text, stage_dir):
    """Copy every text file into stage_dir (only rewritten when its bytes changed). Stage files whose source is
    gone are removed (inside stage_dir only). -> {'staged': n, 'changed': [...], 'moving': [...], 'errors': [...]}"""
    res = {"staged": 0, "changed": [], "moving": [], "errors": []}
    for rel in sorted(text):
        src, dst = Path(source) / rel, Path(stage_dir) / rel
        try:
            data = stable_read(src, is_append(rel))
        except FileNotFoundError:
            continue                                   # deleted since the scan
        except OSError as e:
            res["errors"].append(f"{rel}: {e}")
            continue
        if data is None:
            res["moving"].append(rel)
            if dst.is_file():
                res["staged"] += 1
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
        for p in sorted(Path(stage_dir).rglob("*"), key=lambda q: len(q.parts), reverse=True):
            rel = p.relative_to(stage_dir).as_posix()
            if p.is_file() and rel not in keep:
                p.unlink()
            elif p.is_dir() and not any(p.iterdir()):
                p.rmdir()
    return res


# ---- hashing / manifest -------------------------------------------------------------------------------------

def _open_shared(path):
    """Binary read handle with read+write+delete sharing (Windows), so a writer's os.replace never fails on us."""
    if os.name != "nt":
        return open(path, "rb")
    import ctypes
    import msvcrt
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateFileW.restype = wintypes.HANDLE
    k32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD,
                                wintypes.DWORD, wintypes.HANDLE]
    h = k32.CreateFileW(str(path), 0x80000000, 0x7, None, 3, 0x80, None)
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
    for rel, (size, mtime) in bulk.items():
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
        p = Path(stage_dir) / rel
        data = p.read_bytes()
        rows.append((rel, len(data), hashlib.sha1(data).hexdigest()))
    return sorted(rows), errors


def write_manifest(rows, state, day):
    sha = Path(state) / f"MANIFEST_{day}.sha1"
    tsv = Path(state) / f"MANIFEST_{day}.tsv"
    sha.write_text("".join(f"{d}  {r}\n" for r, _, d in rows), encoding="utf-8", newline="\n")
    tsv.write_text("relpath\tsize\tsha1\n" + "".join(f"{r}\t{s}\t{d}\n" for r, s, d in rows),
                   encoding="utf-8", newline="\n")
    return sha, tsv


# ---- rclone --------------------------------------------------------------------------------------------------

def versions_dir(dest, day):
    """<dest>_versions/<day>: a sibling of dest on the same remote (rclone refuses a backup dir inside dest)."""
    return dest.rstrip("/\\") + "_versions/" + day


def rclone(exe, verb, *args, capture=True):
    """Run rclone with an allowed verb only. -> CompletedProcess."""
    if verb not in ALLOWED_VERBS:
        raise Refused(f"rclone verb refused: {verb} (allowed: {', '.join(sorted(ALLOWED_VERBS))})")
    bad = [a for a in args if str(a).startswith(REFUSED_ARGS)]
    if bad:
        raise Refused(f"rclone flag refused: {bad[0]}")
    return subprocess.run([str(exe), verb, *map(str, args)], capture_output=capture, text=True,
                          encoding="utf-8", errors="replace")


def copy_args(dest, day, dry):
    a = ["--backup-dir", versions_dir(dest, day), "--tpslimit", "8", "--use-json-log", "--log-level", "INFO",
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


def copy_list(exe, src, dest, rels, day, dry, state, label, extra=()):
    """rclone copy <src> <dest> --files-from-raw <list>. -> (files, bytes, rels, errors)."""
    if not rels:
        return 0, 0, [], []
    lst = Path(state) / f"files_{label}.txt"
    lst.write_text("".join(r + "\n" for r in sorted(rels)), encoding="utf-8", newline="\n")
    try:
        r = rclone(exe, "copy", src, dest, "--files-from-raw", lst, *extra, *copy_args(dest, day, dry))
    finally:
        lst.unlink(missing_ok=True)
    n, b, done, errs = parse_copy_log(r.stderr)
    if r.returncode != 0 and not errs:
        errs.append(f"rclone copy exit {r.returncode}")
    return n, b, done, errs


def top_folders(rels, sizes):
    c, cb = Counter(), Counter()
    for r in rels:
        t = r.split("/", 1)[0] if "/" in r else "(root)"
        c[t] += 1
        cb[t] += sizes.get(r, 0)
    return sorted(((t, c[t], cb[t]) for t in c), key=lambda x: -x[2])


# ---- run -----------------------------------------------------------------------------------------------------

def private_part(root, pdest, exe, day, do, state, out):
    """Stage the private state and copy it to the crypt remote; cryptcheck it on --do. -> (summary, errors)"""
    files, skipped = private_scan(root)
    if not do:
        out("  private include: " + ", ".join(PRIVATE_INCLUDE))
        out("  private exclude: " + ", ".join(PRIVATE_EXCLUDE))
    pstage = Path(state) / "stage_private"
    st = stage(root, files, pstage)
    errors = list(st["errors"])
    rels = sorted(r for r in files if (pstage / r).is_file())
    for rel in st["moving"]:
        out(f"  moving (private, kept last copy): {rel}")
    if not pdest:
        return f"private: staged {len(rels)}, NOT uploaded (no --private-dest)", errors
    n, b, _, e = copy_list(exe, pstage, pdest, rels, day, not do, state, "private")
    errors += e
    checked = ""
    if do and not errors:
        r = rclone(exe, "cryptcheck", pstage, pdest, "--one-way", "--tpslimit", "8")
        if r.returncode != 0:
            bad = [ln for ln in r.stderr.splitlines() if "ERROR" in ln][:20]
            errors.append("rclone cryptcheck failed: " + "; ".join(bad or [r.stderr.strip()[-300:]]))
        else:
            checked = ", cryptcheck ok"
    verb = "uploaded" if do else "would upload"
    return (f"private: staged {len(rels)} ({len(st['changed'])} changed), {verb} {n} files {b / 1e6:.2f} MB; "
            f"{skipped['excluded']} excluded, {skipped['too-big']} too big{checked}"), errors


def run(source, dest, exe, do=False, state=STATE, min_age_min=60, now=None, out=print,
        private_root=None, private_dest=None):
    t0 = time.time()
    source, state = Path(source), Path(state)
    if not source.is_dir():
        raise RuntimeError(f"source not found: {source}")
    s_res = state.resolve()
    if s_res == source.resolve() or source.resolve() in s_res.parents:
        raise RuntimeError("state dir must not be inside the source")
    state.mkdir(parents=True, exist_ok=True)
    lock = acquire_lock(state / "run.lock")
    if lock is None:
        raise RuntimeError(f"another backup_bulk run holds {state / 'run.lock'}")
    try:
        now = now or datetime.now()
        day = now.strftime("%Y%m%d")
        found = scan(source)
        cutoff = time.time() - min_age_min * 60
        bulk = {r: v for r, v in found["bulk"].items() if v[1] <= cutoff}
        young = len(found["bulk"]) - len(bulk)
        stage_dir = state / "stage"
        st = stage(source, found["text"], stage_dir)
        staged = sorted(r for r in found["text"] if (stage_dir / r).is_file())
        cache_path = state / "hashcache.json"
        cache = load_cache(cache_path)
        rows, herr = build_manifest(source, bulk, stage_dir, staged, cache)
        cache = {r: cache[r] for r in bulk if r in cache}
        cache_path.write_text(json.dumps(cache), encoding="utf-8")
        hashed = {r for r, _, _ in rows}
        sha, tsv = write_manifest(rows, state, day)
        errors = st["errors"] + herr
        dry = not do
        sizes = {r: v[0] for r, v in bulk.items()}
        sizes.update({r: s for r, s, _ in rows})
        n1, b1, up1, e1 = copy_list(exe, stage_dir, dest, staged, day, dry, state, "text", extra=["--checksum"])
        n2, b2, up2, e2 = copy_list(exe, source, dest, [r for r in bulk if r in hashed], day, dry, state, "bulk")
        errors += e1 + e2
        checked = ""
        if do and not errors:
            for f in (sha, tsv):
                r = rclone(exe, "copyto", f, f"{dest.rstrip('/')}/{MANIFEST_DIR}/{f.name}",
                           *copy_args(dest, day, False))
                if r.returncode != 0:
                    errors.append(f"manifest upload {f.name}: exit {r.returncode} {r.stderr.strip()[-300:]}")
            if not errors:
                r = rclone(exe, "checksum", "sha1", sha, dest, "--one-way", "--tpslimit", "8")
                if r.returncode != 0:
                    bad = [ln for ln in r.stderr.splitlines() if "ERROR" in ln][:20]
                    errors.append("rclone checksum failed: " + "; ".join(bad or [r.stderr.strip()[-300:]]))
                else:
                    checked = ", checksum ok"
        psum = ""
        if private_root is not None:
            psum, perr = private_part(private_root, private_dest, exe, day, do, state, out)
            errors += perr
            psum = "; " + psum
        total_b = sum(s for _, s, _ in rows)
        for t, n, b in top_folders(up1 + up2, sizes):
            out(f"  {t:32} {n:7} files {b / 1e9:9.3f} GB")
        for rel in st["moving"]:
            out(f"  moving (kept last copy, retried next run): {rel}")
        for e in errors[:50]:
            out(f"  ERROR {e}")
        verb = "would upload" if dry else "uploaded"
        line = (f"backup_bulk {'DRY-RUN' if dry else 'DO'} {day}: {verb} {n1 + n2} files {(b1 + b2) / 1e9:.3f} GB "
                f"(text {n1}, bulk {n2}); manifest {len(rows)} files {total_b / 1e9:.3f} GB; staged {st['staged']} "
                f"({len(st['changed'])} changed, {len(st['moving'])} moving); {young} bulk too young; "
                f"{found['excluded']} excluded; {len(errors)} errors{checked}{psum}; {time.time() - t0:.0f}s")
        out(line)
        if do and not errors:
            (state / "last_ok.json").write_text(json.dumps(
                {"time": now.isoformat(timespec="seconds"), "files": len(rows), "bytes": total_b,
                 "manifest": sha.name, "dest": dest,
                 "private_dest": private_dest if private_root is not None else None}, indent=1), encoding="utf-8")
        return 1 if errors else 0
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
    ap.add_argument("--rclone", help="rclone exe (default: config, then rclone on PATH)")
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
