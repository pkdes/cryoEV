"""
One guard for "never write under these folders" (Box, Cryo-image-processing), shared by
inference/inference_check.py and annotation/apply_review_edits.py. Standard library only.

protected_problem(path, roots) refuses a path when, after normalization, it is a protected root or lies
under one. It closes the holes the plain abspath + string-prefix check had on Windows:
  - \\\\?\\ and \\\\.\\ prefixes (\\\\?\\C:\\... is stripped; \\\\.\\ device paths and \\\\?\\UNC\\ are refused)
  - UNC paths and admin shares (\\\\localhost\\C$\\..., \\\\127.0.0.1\\c$\\...): refused outright, they can
    name a local folder by another spelling
  - trailing spaces / dots in a component (Windows drops them: "Box \\x" is "Box\\x")
  - case and / vs \\ (normcase)
  - links, junctions and 8.3 short names: the deepest existing ancestor is resolved with realpath, and
    each existing ancestor is compared with each existing root by os.path.samefile

fetch_restore_problem() is the one narrow exception, for `cryoev fetch` only (data_utils/box_fetch.py): a file
listed in a deletion log may be put back at exactly its logged place under the log's root, when nothing is there.
"""
from __future__ import annotations

import ntpath
import os
from pathlib import Path

from data_utils.config import protected_roots

PROTECTED_ROOTS = protected_roots()  # (Cryo-image-processing (env and found copies), ~/Box)


def _strip_prefix(s: str) -> tuple[str, str | None]:
    """-> (path, problem). Drops \\\\?\\ before a drive; refuses device and UNC forms."""
    s = str(s)
    if s.startswith(("\\\\?\\", "//?/")):
        rest = s[4:]
        if rest[:4].upper() in ("UNC\\", "UNC/"):
            return s, "is a UNC path (\\\\?\\UNC\\...)"
        s = rest
    if s.startswith(("\\\\.\\", "//./")):
        return s, "is a device path (\\\\.\\...)"
    if os.name == "nt" and s.startswith(("\\\\", "//")):
        return s, "is a UNC / network path (e.g. an admin share); write to a local drive path"
    return s, None


def normalize(path) -> str:
    """Absolute, case-folded, separator-normalized, with Windows' trailing space/dot trimming per component."""
    s, _ = _strip_prefix(str(path))
    s = os.path.abspath(s)
    if os.name == "nt":
        drive, rest = ntpath.splitdrive(s)
        parts = [p.rstrip(" .") if p not in (".", "..") else p for p in rest.replace("/", "\\").split("\\")]
        s = os.path.abspath(drive + "\\".join(parts))
    return os.path.normcase(s)


def _under(p: str, r: str) -> bool:
    return p == r or p.startswith(r.rstrip("\\/") + os.sep)


def _existing_ancestors(s: str):
    p = Path(s)
    for a in (p, *p.parents):
        try:
            if a.exists():
                yield a
        except OSError:
            continue


def protected_problem(path, roots=PROTECTED_ROOTS) -> str | None:
    """Why `path` may not be written to (it is, or is under, a protected root), or None."""
    raw, problem = _strip_prefix(str(path))
    if problem:
        return f"{path} {problem}"
    p = normalize(raw)
    ancestors = list(_existing_ancestors(p))
    real = None
    if ancestors:  # resolve links / junctions / short names on the part that exists, keep the rest as typed
        deepest = ancestors[0]
        tail = os.path.relpath(p, os.path.normcase(os.path.abspath(deepest))) if str(deepest) != p else ""
        real = normalize(os.path.join(os.path.realpath(deepest), tail) if tail and tail != "." else os.path.realpath(deepest))
    for root in roots:
        r = normalize(root)
        rr = normalize(os.path.realpath(r)) if os.path.exists(r) else r
        for cand in {p, real} - {None}:
            if _under(cand, r) or _under(cand, rr):
                return f"{path} is under {root}, which is read-only"
        if os.path.exists(r):
            for a in ancestors:
                try:
                    if os.path.samefile(a, r):
                        return f"{path} is under {root}, which is read-only"
                except OSError:
                    continue
    return None


# ---------------------------------------------------------------- the one exception: `cryoev fetch` restores
def box_roots(roots=PROTECTED_ROOTS) -> tuple:
    """The Box roots among the protected ones, plus the current home's Box: never written, by fetch either."""
    found = [r for r in roots if Path(r).name.lower() == "box"] + [Path.home() / "Box"]
    return tuple(dict.fromkeys(found))


RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}


def rel_problem(rel) -> str | None:
    """Why `rel` is not a clean relative file path (a deletion log's local_path), or None. Refused: empty, a drive
    or a leading separator, '.' / '..' / empty parts, ':' (a drive or an NTFS stream), control characters, parts
    ending in a space or a dot (Windows drops those, so the path would name another file) and reserved device names
    (CON, NUL, COM1, ... with or without an extension)."""
    s = str(rel or "")
    if not s.strip():
        return "is empty"
    if any(ord(c) < 32 for c in s):
        return "has a control character"
    if ":" in s or s.startswith(("\\", "/")) or ntpath.splitdrive(s)[0]:
        return "is not a relative path"
    for part in s.replace("/", "\\").split("\\"):
        if part in ("", ".", ".."):
            return "has an empty, '.' or '..' part"
        if part != part.rstrip(" ."):
            return "has a part ending in a space or a dot"
        if part.split(".")[0].rstrip(" ").upper() in RESERVED:
            return f"has a reserved Windows name ({part})"
    return None


def rel_native(rel) -> str:
    """A log path (backslashes, as written on Windows) with this system's separator."""
    return str(rel).replace("\\", os.sep).replace("/", os.sep)


def rel_key(rel) -> str:
    """A log path as compared: backslashes, case-folded (Windows names are case-insensitive)."""
    return str(rel).replace("/", "\\").casefold()


def fetch_restore_problem(path, root, rel, logged) -> str | None:
    """The one narrow exception to protected_problem, for `cryoev fetch` only (docs/AGENTS.md rule 3): putting a
    file that was deleted locally, after its Box copy was verified, back where it was. `root` is a deletion log's
    root (from the fetch config, never from the log), `rel` the log's local_path, `logged` the set of rel_key()s of
    that log's rows. Allowed only when ALL hold, else the reason:
      - `rel` is clean (rel_problem) and listed in `logged`;
      - `path` is exactly root/rel (after normalize());
      - nothing is at `path` (lexists: a dangling link counts as there): a restore never overwrites;
      - the real path of the deepest existing ancestor of `path` stays under the real `root` (no link, junction or
        8.3 name leads out of it);
      - neither `path` nor `root` is under Box, or a UNC / device path.
    Every other write under a protected root stays refused by protected_problem (import-raw, pulls, the rest)."""
    problem = rel_problem(rel)
    if problem:
        return f"{rel!r} {problem}"
    if rel_key(rel) not in logged:
        return f"{rel} is not a local_path in the deletion log: fetch restores only logged files"
    for p in (path, root):
        raw, problem = _strip_prefix(str(p))
        if problem:
            return f"{p} {problem}"
        problem = protected_problem(raw, box_roots())
        if problem:
            return f"{problem} (Box is never written)"
    want = normalize(os.path.join(str(root), rel_native(rel)))
    if normalize(path) != want:
        return f"{path} is not the logged place {want}"
    if os.path.lexists(_long(path)):
        return f"{path} exists: fetch never overwrites"
    real_root = normalize(os.path.realpath(_long(root)))
    p = Path(normalize(path))
    deepest = next((a for a in (p, *p.parents) if os.path.exists(_long(a))), None)   # long-path safe
    real = normalize(os.path.realpath(_long(deepest))) if deepest is not None else None
    if real is None or not _under(real, real_root):
        return f"{path}: its existing folder {deepest or '(none)'} is not inside {root} " \
               f"(real path {real}); the root must exist and no link may lead out of it"
    return None


def _long(path) -> str:
    """`path` as a string, with the Windows long-path prefix (and its UNC form for a share) when it is over 240
    characters: without LongPathsEnabled, lexists / isfile / open / rename fail or answer False on > 260 characters.
    data_utils/longpath.py long_path()."""
    from data_utils.longpath import long_path
    return str(long_path(path))
