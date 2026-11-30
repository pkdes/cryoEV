"""
Predict, raw from Box: the portal pulls a raw session's files from Box (rclone) straight into a raw upload session's
files/ folder, the bytes a browser upload would send, so nothing passes through anyone's own computer. The upload
then converts as any raw upload does (upload_create -> new_conversion -> convert -> register), with
source.origin = "box" and the remote folder recorded on the conversion and its session record. PKD 2026-11-30.

Read only on Box: rclone lsjson / copy / check / hashsum, never sync, move, delete or any write to the remote. Only
folders under a root in the config, only for the people it lists. The config (never in the repo):

    %USERPROFILE%\\.cryoev\\box_import.json   (or $CJ_BOX_IMPORT_CONFIG)
    {"rclone": "C:/Users/pujan/Desktop/rclone/rclone.exe",
     "roots": ["box:Carney Lab Shared/Data/Cryo EM/", ...],
     "people": ["pujan"]}

The rclone config (the Box token) is rclone's own; it is never read, copied or logged here.
"""
from __future__ import annotations

import fnmatch
import json
import os
import re
import subprocess
import tempfile
import threading
import time
from pathlib import Path

from jobs import predict_set as PS
from portal.predict_parts.common import PART, RAW_EXT, Refusal

CONFIG_ENV = "CJ_BOX_IMPORT_CONFIG"
CONFIG_DEFAULT = Path.home() / ".cryoev" / "box_import.json"
META = "upload.json"
FILES = "files"
TOUCH_S = 30                    # the pull keeps upload.json fresh, so the scratch sweep (1 h) never takes it
STALE_S = 180                   # "pulling" with upload.json older than this: the portal stopped mid-pull
LIST_TIMEOUT_S = 300
BOX_MAX_FILES = 2000
REMOTE_BAD = re.compile(r"(^|[/\\])\.\.([/\\]|$)|[\x00-\x1f]")
_PULLS: dict = {}               # upload id -> thread (one pull per upload)
_PULL_LOCK = threading.Lock()


# ---------------------------------------------------------------- config and the allowlist
def config() -> dict:
    p = Path(os.environ.get(CONFIG_ENV) or CONFIG_DEFAULT)
    try:
        c = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise Refusal("Import from Box is not set up on this server. Ask the admin.", 503,
                      tech=f"no readable config at {p}")
    if not isinstance(c, dict) or not isinstance(c.get("roots"), list) or not c.get("rclone"):
        raise Refusal("Import from Box is not set up on this server. Ask the admin.", 503, tech="bad config")
    return c


def _norm(path: str) -> str:
    return re.sub(r"/+", "/", str(path or "").replace("\\", "/").strip())


def check_remote(cfg_bi: dict, user: dict, remote) -> str:
    """The folder asked for -> its normalised rclone path, or Refusal: the person must be listed, the folder must sit
    under a configured root, and the path must not climb out of it."""
    if user.get("id") not in (cfg_bi.get("people") or []):
        raise Refusal("Import from Box is not open to you yet. Ask the admin.", 403)
    r = _norm(remote).rstrip("/")
    if not r or REMOTE_BAD.search(r):
        raise Refusal("That Box folder is not valid.", 400)
    for root in cfg_bi["roots"]:
        root = _norm(root)
        if r + "/" == root or r.startswith(root if root.endswith("/") else root + "/"):
            return r
    raise Refusal("That folder is outside the Box folders this server may read.", 403,
                  tech=f"roots: {cfg_bi['roots']}")


def _rclone(cfg_bi: dict, args: list, timeout=None) -> subprocess.CompletedProcess:
    return subprocess.run([cfg_bi["rclone"], *args], capture_output=True, text=True, timeout=timeout,
                          encoding="utf-8", errors="replace",
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def _tail(text: str, n=400) -> str:
    return " ".join((text or "").split())[-n:]


# ---------------------------------------------------------------- listing (also the CLI's dry run)
def _matches(name: str, pats) -> bool:
    return any(fnmatch.fnmatchcase(name.lower(), p.strip().lower()) for p in pats if p.strip())


def list_remote(cfg_bi: dict, remote: str, include=(), exclude=()) -> dict:
    """The raw files directly in `remote` (no sub-folders) -> {"files": [{name, size}], "left": [{name, why}]}.
    include / exclude: shell patterns on the file name (case ignored); include empty = every file."""
    r = _rclone(cfg_bi, ["lsjson", "--files-only", "--max-depth", "1", remote], timeout=LIST_TIMEOUT_S)
    if r.returncode != 0:
        raise Refusal("Could not list that Box folder.", 502, tech=_tail(r.stderr))
    try:
        items = json.loads(r.stdout or "[]")
    except ValueError:
        raise Refusal("Could not list that Box folder.", 502, tech="lsjson output unreadable")
    files, left = [], []
    for it in sorted(items, key=lambda x: str(x.get("Name"))):
        name = str(it.get("Name") or "")
        if include and not _matches(name, include):
            continue
        if exclude and _matches(name, exclude):
            left.append({"name": name, "why": "excluded"})
            continue
        if not name.lower().endswith(RAW_EXT):
            left.append({"name": name, "why": "not a raw file"})
            continue
        files.append({"name": name, "size": int(it.get("Size") or 0)})
    if len(files) > BOX_MAX_FILES:
        raise Refusal(f"{len(files)} files: at most {BOX_MAX_FILES} at a time. Narrow it with include.", 400)
    return {"remote": remote, "files": files, "left": left, "total": sum(f["size"] for f in files)}


# ---------------------------------------------------------------- the pull
def box_state(d: Path, meta: dict) -> dict | None:
    """meta["box"] as the API shows it; a pull whose portal stopped reads as failed."""
    b = meta.get("box")
    if not isinstance(b, dict):
        return None
    out = {k: b.get(k) for k in ("remote", "state", "error", "started", "finished", "n_files", "bytes")}
    if b.get("state") == "pulling" and meta.get("id") not in _PULLS:
        try:
            age = time.time() - (d / META).stat().st_mtime
        except OSError:
            age = STALE_S + 1
        if age > STALE_S:
            out["state"], out["error"] = "failed", "the portal stopped during the pull; start again"
    return out


def start_pull(cfg_bi: dict, d: Path, meta: dict, remote: str, finish) -> dict:
    """Start (or report) the pull of this raw upload's declared files from `remote`. The declared list must be the
    folder's own (names and sizes as listed now). finish(d, meta, name) marks one complete file (the same content
    check a browser piece gets: an odd raw file is left out, not the whole upload). -> box_state."""
    if meta.get("kind") != "raw":
        raise Refusal("Only a raw upload can be pulled from Box.", 400)
    uid = meta["id"]
    with _PULL_LOCK:
        cur = box_state(d, meta)
        if cur and cur["state"] in ("pulling", "done"):
            return cur
        listed = list_remote(cfg_bi, remote, include=[f for f in meta["declared"]])
        have = {f["name"]: f["size"] for f in listed["files"]}
        if have != meta["declared"]:
            raise Refusal("The Box folder does not hold exactly the files this upload declared (names and sizes). "
                          "Start again.", 409)
        meta["box"] = {"remote": remote, "state": "pulling", "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "n_files": len(have), "bytes": sum(have.values())}
        PS.write_json_atomic(d / META, meta)
        t = threading.Thread(target=_pull, args=(cfg_bi, d, uid, remote, sorted(have), finish), daemon=True,
                             name=f"box-pull-{uid}")
        _PULLS[uid] = t
        t.start()
    return box_state(d, meta)


def _pull(cfg_bi, d: Path, uid: str, remote: str, names: list, finish):
    files = d / FILES
    lst = None
    stop = threading.Event()

    def toucher():
        while not stop.wait(TOUCH_S):
            try:
                os.utime(d / META)
            except OSError:
                return
    threading.Thread(target=toucher, daemon=True).start()
    try:
        fd, lst = tempfile.mkstemp(prefix="box_", suffix=".txt", dir=d)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write("\n".join(names) + "\n")
        common = ["--files-from-raw", lst, "--max-depth", "1", "--tpslimit", "8"]
        r = _rclone(cfg_bi, ["copy", remote, str(files), *common, "--transfers", "4"])
        if r.returncode != 0:
            raise RuntimeError("copy failed: " + _tail(r.stderr))
        r = _rclone(cfg_bi, ["check", remote, str(files), *common, "--one-way"])
        if r.returncode != 0:
            raise RuntimeError("check failed (a file differs from Box): " + _tail(r.stderr))
        r = _rclone(cfg_bi, ["hashsum", "sha1", remote, *common])
        sha1 = {}
        if r.returncode == 0:
            for line in r.stdout.splitlines():
                parts = line.split(None, 1)
                if len(parts) == 2 and re.fullmatch(r"[0-9a-f]{40}", parts[0]):
                    sha1[parts[1].strip()] = parts[0]
        meta = json.loads((d / META).read_text(encoding="utf-8"))
        for n in names:
            p = files / n
            if not p.is_file() or p.stat().st_size != meta["declared"][n]:
                raise RuntimeError(f"{n}: missing or wrong size after the copy")
        for n in names:
            if n not in set(meta.get("done") or []):
                finish(d, meta, n)
        meta["box"].update({"state": "done", "finished": time.strftime("%Y-%m-%dT%H:%M:%S"),
                            "sha1": sha1 or None, "error": None})
        PS.write_json_atomic(d / META, meta)
    except BaseException as e:                       # noqa: BLE001  (the state says why; the session stays to retry)
        try:
            meta = json.loads((d / META).read_text(encoding="utf-8"))
            meta.setdefault("box", {}).update({"state": "failed", "error": str(e)[:500],
                                               "finished": time.strftime("%Y-%m-%dT%H:%M:%S")})
            PS.write_json_atomic(d / META, meta)
        except Exception:                            # noqa: BLE001  (the session folder is gone)
            pass
    finally:
        stop.set()
        if lst:
            try:
                os.unlink(lst)
            except OSError:
                pass
        with _PULL_LOCK:
            _PULLS.pop(uid, None)


def finish_file(file_problem, skip_raw_file):
    """-> finish(d, meta, name) for start_pull: the browser piece's last step (receive_piece), for a pulled file."""
    def finish(d: Path, meta: dict, name: str):
        final = d / FILES / name
        problem = file_problem("raw", final)
        if problem:
            skip_raw_file(d, meta, name, problem)
        else:
            meta["done"] = list(meta.get("done") or []) + [name]
        try:
            (d / FILES / (name + PART)).unlink()
        except FileNotFoundError:
            pass
    return finish


def source_extra(meta: dict) -> dict:
    """What a Box upload adds to the conversion's source (convert.json) and so to its session record."""
    b = meta.get("box")
    if not isinstance(b, dict) or b.get("state") != "done":
        return {}
    out = {"origin": "box", "remote": b.get("remote")}
    if b.get("sha1"):
        out["sha1"] = b["sha1"]
    return out
