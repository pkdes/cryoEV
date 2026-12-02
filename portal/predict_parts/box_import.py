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

SmartScope (TODO #116): a SmartScope session keeps its high-mag fields one or two folders down
(<session>/<n>_<grid name>/raw/<grid name>_square<S>_hole<H>_0_hm.mrc + .mrc.mdoc). list_remote tells that layout
from the folder's own top level (smartscope_layout) and lists only the folders that can hold fields, in one rclone
call (never the per-field folders). Only the fields count against BOX_MAX_FILES; atlas, square and hole maps are
listed as left out. Each field is pulled under a flat name, <grid folder>__<file> (flat_name), so equal file names in
two grid folders never collide in the upload's files/ folder, and convert_raw reads the grid (and its label) back from
that name. The pull copies the files by their own paths into a staging folder beside files/, checks them against Box
there, then moves each to its flat name. A plain (montage) folder lists and pulls exactly as before.
"""
from __future__ import annotations

import fnmatch
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path

from jobs import convert_raw as CR
from jobs import predict_set as PS
from portal.predict_parts.common import NAME_BAD, PART, RAW_EXT, Refusal

CONFIG_ENV = "CJ_BOX_IMPORT_CONFIG"
CONFIG_DEFAULT = Path.home() / ".cryoev" / "box_import.json"
META = "upload.json"
FILES = "files"
TOUCH_S = 30                    # the pull keeps upload.json fresh, so the scratch sweep (1 h) never takes it
STALE_S = 180                   # "pulling" with upload.json older than this: the portal stopped mid-pull
LIST_TIMEOUT_S = 300
BOX_MAX_FILES = 2000
BOX_MAX_DIRS = 500              # sub-folder names a listing returns (the page opens one at a time)
REMOTE_BAD = re.compile(r"(^|[/\\])\.\.([/\\]|$)|[\x00-\x1f]")
FIELD_FILE = re.compile(r"_0_hm\.mrc(\.mdoc)?$", re.IGNORECASE)     # a SmartScope high-mag field: MRC + sidecar
NOT_FIELD = "SmartScope: not a high-mag field (*_0_hm.mrc): an atlas, square or hole map"
STAGE = ".box_pull"             # a SmartScope pull lands here (the files' own paths), then moves to files/<flat name>
NAME_MAX = 150                  # an upload file name (uploads.safe_name)
STAGE_MAX = 250                 # a staged path (<upload>/.box_pull/<path below the remote>): Windows long paths are off
UPLOAD_ID_LEN = len("us_") + 12  # create.scratch: us_<6 bytes hex>, always this long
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


def page_info(user: dict) -> dict | None:
    """What the raw page needs to offer Import from Box to this person: {"roots": [rclone path, ...]} when the config
    is readable and lists them, else None (the panel is not rendered). Display only: the API (check_remote) checks
    the person and the folder again on every call."""
    try:
        c = config()
    except Refusal:
        return None
    if user.get("id") not in (c.get("people") or []):
        return None
    roots = [_norm(r).rstrip("/") for r in c["roots"] if isinstance(r, str)]
    return {"roots": [r for r in roots if r]}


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


def _lsjson(cfg_bi: dict, args: list) -> list:
    r = _rclone(cfg_bi, ["lsjson", *args], timeout=LIST_TIMEOUT_S)
    if r.returncode != 0:
        raise Refusal("Could not list that Box folder.", 502, tech=_tail(r.stderr))
    try:
        items = json.loads(r.stdout or "[]")
    except ValueError:
        raise Refusal("Could not list that Box folder.", 502, tech="lsjson output unreadable")
    return items if isinstance(items, list) else []


def is_grid_folder(name: str) -> bool:
    """A SmartScope grid folder ("<n>_<name>") or a flattened copy's grid<N>: convert_raw's own patterns."""
    return CR.grid_folder(name) != (None, None)


def flat_name(folder: str, name: str) -> str:
    """The upload name of a SmartScope file: <grid folder>__<file> (convert_raw.field_origin reads it back)."""
    return f"{folder}{CR.FLAT_SEP}{name}"


def smartscope_layout(items: list) -> str | None:
    """What a folder's top-level listing says it may be: "grid" (a raw/ sub-folder, and fields or no montage sidecar
    here: both levels are listed), "raw" (it holds *_0_hm.mrc.mdoc fields: a grid's raw/ folder), "session" (no
    montage sidecar, grid folders <n>_<name> or grid<N>), else None (a plain folder: listed as before). A "grid" or
    "session" with no field below it is a plain folder after all (_smartscope -> None): a Glacios session with a
    raw/ sub-folder is never SmartScope."""
    names = [str(it.get("Name") or "") for it in items if not it.get("IsDir")]
    dirs = [str(it.get("Name") or "") for it in items if it.get("IsDir")]
    fields = any(CR.field_match(n) for n in names)
    montage = any(n.lower().endswith((".mrc.mdoc", ".idoc")) and not CR.field_match(n) for n in names)
    if any(x.lower() == "raw" for x in dirs) and (fields or not montage):
        return "grid"
    if fields:
        return "raw"
    if montage:
        return None
    if any(is_grid_folder(x) for x in dirs):
        return "session"
    return None


def stage_estimate(tmp_root) -> Path:
    """Where a pull into a new upload under `tmp_root` (<raw base>/.portal) stages its files: the same length as the
    real one (upload ids have one length), so a listing refuses exactly the paths the pull would."""
    return Path(tmp_root) / ("u" * UPLOAD_ID_LEN) / STAGE


def _size(it) -> int:
    try:
        return int(it.get("Size") or 0)
    except (TypeError, ValueError):
        return 0


def _smartscope(cfg_bi: dict, remote: str, items: list, layout: str, include, exclude, stage=None) -> dict | None:
    """list_remote for a SmartScope folder (module docstring). -> the listing, or None when a "grid" or "session"
    holds no field (it is then listed as a plain folder)."""
    segs = [x for x in remote.rstrip("/").replace(":", "/").split("/") if x]
    here = segs[-1] if segs else ""
    up = segs[-2] if len(segs) > 1 else ""
    top = [it for it in items if not it.get("IsDir")]
    entries = []                                  # (grid folder, path below remote, file name, size)
    if layout == "raw":
        folder = up if here.lower() == "raw" else here
        entries = [(folder, str(it.get("Name")), str(it.get("Name")), _size(it)) for it in top]
    elif layout == "grid":
        raw = next(str(it.get("Name")) for it in items if it.get("IsDir") and str(it.get("Name")).lower() == "raw")
        entries = [(here, str(it.get("Name")), str(it.get("Name")), _size(it)) for it in top]
        entries += [(here, f"{raw}/{it.get('Name')}", str(it.get("Name")), _size(it))
                    for it in _lsjson(cfg_bi, ["--max-depth", "1", "--files-only", f"{remote}/{raw}"])]
    else:
        # one call over the grid folders and their raw/ only (rclone enters no other folder, so the per-field
        # folders are never listed): <grid>/raw/*.mrc(.mdoc) (fields, and the maps left out), <grid>/*_0_hm.*
        args = ["-R", "--files-only", "--max-depth", "3", "--ignore-case"]
        for rule in ("+ /*/raw/*.mrc", "+ /*/raw/*.mrc.mdoc", "+ /*/*_0_hm.mrc", "+ /*/*_0_hm.mrc.mdoc", "- **"):
            args += ["--filter", rule]
        for it in _lsjson(cfg_bi, [*args, remote]):
            rel = str(it.get("Path") or "")
            parts = rel.split("/")
            if len(parts) in (2, 3) and is_grid_folder(parts[0]) and (len(parts) == 2 or parts[1].lower() == "raw"):
                entries.append((parts[0], rel, parts[-1], _size(it)))
    if not any(FIELD_FILE.search(n) for _f, _r, n, _s in entries):
        return None
    files, left, seen, grid_of = [], [], {}, {}
    # a field both in <grid>/raw/ and beside it: the raw/ one is pulled, the other left out
    entries.sort(key=lambda e: (0 if "/raw/" in f"/{e[1].lower()}" else 1, e[1].lower()))
    for folder, rel, name, size in entries:
        # a folder that is not a grid folder says nothing convert_raw can read back: the file keeps its own name
        flat = flat_name(folder, name) if is_grid_folder(folder) else name
        if include and not _matches(flat, include):
            continue
        if exclude and _matches(flat, exclude):
            left.append({"name": flat, "why": "excluded"})
        elif not name.lower().endswith(RAW_EXT):
            left.append({"name": flat, "why": "not a raw file"})
        elif not FIELD_FILE.search(name):
            left.append({"name": flat, "why": NOT_FIELD})
        elif len(flat) > NAME_MAX or NAME_BAD.search(flat) or REMOTE_BAD.search(rel):
            left.append({"name": flat, "why": "its name can't be an upload file name"})
        elif stage is not None and len(str(Path(stage) / rel)) > STAGE_MAX:
            left.append({"name": flat, "why": f"its path is too long to stage on the portal "
                                              f"({len(str(Path(stage) / rel))} > {STAGE_MAX} characters; Windows "
                                              f"long paths are off): move the session to a shorter Box folder"})
        elif flat.lower() in seen:
            left.append({"name": flat, "why": f"a second copy of {seen[flat.lower()]} (that one is pulled)"})
        else:
            seen[flat.lower()], grid_of[rel] = rel, folder
            files.append({"name": flat, "size": size, "path": rel})
    low = {f["name"].lower() for f in files}

    def pair(n):
        return n[:-len(".mdoc")] if n.lower().endswith(".mdoc") else n + ".mdoc"
    lone = [f for f in files if pair(f["name"]).lower() not in low]
    for f in lone:
        left.append({"name": f["name"], "why": "a SmartScope field without its "
                     + (".mrc" if f["name"].lower().endswith(".mdoc") else ".mrc.mdoc")})
    files = sorted((f for f in files if f not in lone), key=lambda f: f["name"].lower())
    if len(files) > BOX_MAX_FILES:
        raise Refusal(f"{len(files)} files: at most {BOX_MAX_FILES} at a time. Narrow it with include.", 400)
    grids = {}
    for f in files:
        g = grids.setdefault(grid_of[f["path"]], {"fields": 0, "bytes": 0})
        g["fields"] += 1 if f["name"].lower().endswith(".mrc") else 0
        g["bytes"] += f["size"]
    dirs = sorted(str(it.get("Name")) for it in items if it.get("IsDir") and it.get("Name")
                  and not REMOTE_BAD.search(str(it.get("Name"))) and "/" not in str(it.get("Name"))
                  and "\\" not in str(it.get("Name")))
    return {"remote": remote, "files": files, "left": sorted(left, key=lambda x: x["name"].lower()),
            "total": sum(f["size"] for f in files), "dirs": dirs[:BOX_MAX_DIRS],
            "smartscope": {"layout": layout, "grids": [{"folder": k, **v} for k, v in sorted(grids.items())]}}


def list_remote(cfg_bi: dict, remote: str, include=(), exclude=(), stage=None) -> dict:
    """The raw files directly in `remote` -> {"files": [{name, size}], "left": [{name, why}], "dirs": [name]}.
    include / exclude: shell patterns on the file name (case ignored); include empty = every file. "dirs": the
    sub-folder names (one level, never entered; at most BOX_MAX_DIRS), so the page can open a grid folder.
    A SmartScope folder (smartscope_layout) lists its high-mag fields below it instead: each file also carries
    "path" (below `remote`), its name is the flat <grid folder>__<file> (which the patterns match), and the listing
    adds "smartscope": {"layout", "grids": [{folder, fields, bytes}]}. stage: the folder a pull would stage into
    (start_pull: the upload's own; the page's listing: stage_estimate); a field whose staged path would pass
    STAGE_MAX characters is left out, saying why."""
    items = _lsjson(cfg_bi, ["--max-depth", "1", remote])
    layout = smartscope_layout(items)
    if layout:
        listed = _smartscope(cfg_bi, remote, items, layout, include, exclude, stage)
        if listed is not None:
            return listed
    files, left, dirs = [], [], []
    for it in sorted(items, key=lambda x: str(x.get("Name"))):
        name = str(it.get("Name") or "")
        if it.get("IsDir"):
            if name and not REMOTE_BAD.search(name) and "/" not in name and "\\" not in name:
                dirs.append(name)
            continue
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
    return {"remote": remote, "files": files, "left": left, "total": sum(f["size"] for f in files),
            "dirs": dirs[:BOX_MAX_DIRS]}


# ---------------------------------------------------------------- the pull
def _arrived(d: Path) -> int | None:
    """Bytes in the session's files/ folder now (rclone's partial copies included), and in a SmartScope pull's
    staging folder: the page's progress bar."""
    try:
        with os.scandir(d / FILES) as it:
            n = sum(e.stat().st_size for e in it if e.is_file())
    except OSError:
        return None
    for root, _dirs, names in os.walk(d / STAGE):
        for x in names:
            try:
                n += os.stat(os.path.join(root, x)).st_size
            except OSError:
                pass
    return n


def box_state(d: Path, meta: dict) -> dict | None:
    """meta["box"] as the API shows it; a pull whose portal stopped reads as failed. While pulling, "arrived" = the
    bytes copied so far (a hint for the progress bar; the copy is checked against Box at the end)."""
    b = meta.get("box")
    if not isinstance(b, dict):
        return None
    out = {k: b.get(k) for k in ("remote", "state", "error", "started", "finished", "n_files", "bytes", "warning")}
    if b.get("state") == "pulling" and meta.get("id") not in _PULLS:
        try:
            age = time.time() - (d / META).stat().st_mtime
        except OSError:
            age = STALE_S + 1
        if age > STALE_S:
            out["state"], out["error"] = "failed", "the portal stopped during the pull; start again"
    if out["state"] == "pulling":
        out["arrived"] = _arrived(d)
    return out


MAX_PULLING = 2                 # one person's sessions pulling from Box at once (each is its own rclone)


def too_many_pulls(n_pulling: int) -> None:
    """Refusal (429) when a person already has MAX_PULLING sessions pulling from Box."""
    if n_pulling >= MAX_PULLING:
        raise Refusal(f"You already have {n_pulling} pulls from Box running (at most {MAX_PULLING} at a time). "
                      f"Wait for one to finish, then try again.", 429)


def start_pull(cfg_bi: dict, d: Path, meta: dict, remote: str, finish, others_pulling=None) -> dict:
    """Start (or report) the pull of this raw upload's declared files from `remote`. The declared list must be the
    folder's own (names and sizes as listed now). finish(d, meta, name) marks one complete file (the same content
    check a browser piece gets: an odd raw file is left out, not the whole upload). others_pulling(): how many OTHER
    sessions of this person are pulling now, asked under the pull lock (MAX_PULLING). -> box_state."""
    if meta.get("kind") != "raw":
        raise Refusal("Only a raw upload can be pulled from Box.", 400)
    uid = meta["id"]
    with _PULL_LOCK:
        cur = box_state(d, meta)
        if cur and cur["state"] in ("pulling", "done"):
            return cur
        if others_pulling is not None:
            too_many_pulls(others_pulling())
        listed = list_remote(cfg_bi, remote, include=[f for f in meta["declared"]], stage=d / STAGE)
        have = {f["name"]: f["size"] for f in listed["files"]}
        if have != meta["declared"]:
            raise Refusal("The Box folder does not hold exactly the files this upload declared (names and sizes). "
                          "Start again.", 409)
        paths = {f["name"]: f["path"] for f in listed["files"] if f.get("path", f["name"]) != f["name"]}
        meta["box"] = {"remote": remote, "state": "pulling", "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "n_files": len(have), "bytes": sum(have.values())}
        if paths:                                    # SmartScope: upload name -> its own path below the remote
            meta["box"]["paths"] = paths
        PS.write_json_atomic(d / META, meta)
        t = threading.Thread(target=_pull, args=(cfg_bi, d, uid, remote, sorted(have), finish, paths), daemon=True,
                             name=f"box-pull-{uid}")
        _PULLS[uid] = t
        t.start()
    return box_state(d, meta)


def _pull(cfg_bi, d: Path, uid: str, remote: str, names: list, finish, paths=None):
    """rclone copy / check / hashsum of `names` from `remote`, then finish() for each. paths {name: path below the
    remote} (a SmartScope pull): copied, checked and hashed by those paths in the STAGE folder, then each moved to
    files/<name> (a failed pull leaves STAGE for the next try: rclone copies only what differs). Without, straight
    into files/, one level, as always."""
    files = d / FILES
    paths = paths or {}
    nested = any(paths.get(n, n) != n for n in names)
    dest = d / STAGE if nested else files
    by_rel = {paths.get(n, n): n for n in names}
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
            fh.write("\n".join(by_rel) + "\n")
        common = ["--files-from-raw", lst, *([] if nested else ["--max-depth", "1"]), "--tpslimit", "8"]
        r = _rclone(cfg_bi, ["copy", remote, str(dest), *common, "--transfers", "4"])
        if r.returncode != 0:
            raise RuntimeError("copy failed: " + _tail(r.stderr))
        r = _rclone(cfg_bi, ["check", remote, str(dest), *common, "--one-way"])
        if r.returncode != 0:
            raise RuntimeError("check failed (a file differs from Box): " + _tail(r.stderr))
        r = _rclone(cfg_bi, ["hashsum", "sha1", remote, *common])
        sha1 = {}
        if r.returncode == 0:
            for line in r.stdout.splitlines():
                parts = line.split(None, 1)
                if len(parts) == 2 and re.fullmatch(r"[0-9a-f]{40}", parts[0]):
                    sha1[by_rel.get(parts[1].strip(), parts[1].strip())] = parts[0]
        if nested:                                   # checked against Box where rclone wrote them: now the names
            for rel, n in by_rel.items():
                os.replace(dest / rel, files / n)
            shutil.rmtree(dest, ignore_errors=True)
        meta = json.loads((d / META).read_text(encoding="utf-8"))
        for n in names:
            p = files / n
            if not p.is_file() or p.stat().st_size != meta["declared"][n]:
                raise RuntimeError(f"{n}: missing or wrong size after the copy")
        for n in names:
            if n not in set(meta.get("done") or []):
                finish(d, meta, n)
        miss = sorted(set(names) - set(sha1))
        warning = None
        if miss:                                     # the copy was still checked against Box (rclone check)
            warning = (f"Box SHA-1 not recorded for {len(miss)} of {len(names)} file(s) (rclone hashsum "
                       + (f"failed: {_tail(r.stderr, 200)}" if r.returncode != 0 else "listed no hash for them")
                       + "); the files were still checked against Box by rclone check")
        meta["box"].update({"state": "done", "finished": time.strftime("%Y-%m-%dT%H:%M:%S"),
                            "sha1": sha1 or None, "error": None, "warning": warning})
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
    if b.get("paths"):                               # SmartScope: each file's own path below the remote
        out["paths"] = b["paths"]
    return out
