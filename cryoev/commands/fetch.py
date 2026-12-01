"""fetch: bring files deleted locally back from Box, file by file, from a deletion log (data_utils/box_fetch.py).

  python -m cryoev fetch --log <deletion log csv> [--prefix <local path prefix or session> ...] [--dest-root DIR]
                         [--all] [--do]

The log must be listed in the private fetch config (~/.cryoev/fetch.json, or $CJ_FETCH_CONFIG) with its root; a
file goes back to <root>\\<local_path>, the one place a write under a protected root is allowed
(data_utils/path_guard.py fetch_restore_problem: only logged paths, only when nothing is there). --dest-root puts
the files under another folder instead (it must be outside the protected roots, the data folders and the repo).
Dry run (default): reads the log, the local files and Box's listings (with stored SHA-1) and prints what would be
fetched, skipped (already here) or refused, with why. --do copies each file with `rclone copyto` to a temp name next
to it, checks its SHA-1 against both the log and Box, then renames it into place. Box is only read (lsjson,
copyto from Box; --tpslimit 8); nothing local is ever overwritten.
Exit: 0 everything fetched / already here; 2 anything refused or failed (the rest is still fetched with --do).
"""
from __future__ import annotations

from pathlib import Path

from cryoev import common as CM

SHOW = 40                                           # skip lines shown without --all


def add(sub):
    p = sub.add_parser("fetch", help="bring deleted files back from Box, from a deletion log (dry run unless --do)")
    p.add_argument("--log", type=Path, required=True, help="a deletion log CSV listed in the fetch config")
    p.add_argument("--prefix", action="append", default=[],
                   help="only rows whose local_path is or lies under this (e.g. a session 20260812); repeatable")
    p.add_argument("--dest-root", type=Path, help="put the files under this folder instead of the log's root")
    p.add_argument("--all", action="store_true", help="list every skipped file too")
    CM.write_flags(p)
    p.set_defaults(func=run)


def _bf():
    from data_utils import box_fetch as BF
    return BF


def _mb(n) -> str:
    n = n or 0
    return f"{n / 2 ** 20:,.1f} MB" if n >= 2 ** 20 else f"{n / 1024:,.1f} KB" if n >= 1024 else f"{n} B"


def show(planned, show_all=False) -> None:
    BF = _bf()
    items = planned["items"]
    print(f"log:  {planned['entry']['log']}")
    print(f"root: {planned['dest_root'] or planned['root']}" + ("   (--dest-root)" if planned["dest_root"] else ""))
    skipped = 0
    for it in items:
        if it["state"] == "skip" and not show_all:
            skipped += 1
            if skipped > SHOW:
                continue
        tag = {"fetch": "FETCH", "skip": "skip", "refuse": "REFUSED"}.get(it["state"], it["state"])
        line = f"  {tag:<8} {_mb(it['bytes']):>12}  {it['rel']}"
        if it["state"] == "fetch" and BF.split_box(it["box"])[1] != BF._local_name(it["rel"]):
            line += f"   <- {it['box']}"
        print(line)
        for extra in (it["why"], it["note"]):
            if extra and not (it["state"] == "skip" and extra.startswith("already here")):
                print(f"             {extra}")
    if skipped > SHOW:
        print(f"  ... and {skipped - SHOW} more already here (--all lists them)")
    c = BF.counts(items)
    print("\n" + ", ".join(f"{k}: {v['files']} file(s), {_mb(v['bytes'])}" for k, v in sorted(c.items())))
    print(f"Box folders listed: {planned['box'].calls}")
    if planned.get("leftovers"):
        print(f"\nleftover temp files in the target folders ({len(planned['leftovers'])}; not removed, check and "
              "delete by hand):")
        for x in planned["leftovers"]:
            print(f"  {x}")


def run(a) -> int:
    BF = _bf()
    if a.dest_root is not None:
        problem = CM.out_problem(a.dest_root)
        if problem:
            raise CM.CliError(f"refused: --dest-root {problem}")
    try:
        cfg = BF.load_config()
    except BF.FetchError as e:
        raise CM.CliError(f"refused: {e}")
    state = {}

    def planned():
        if "p" not in state:
            try:
                state["p"] = BF.plan(cfg, a.log, a.prefix, a.dest_root)
            except BF.FetchError as e:
                raise CM.CliError(f"refused: {e}")
        return state["p"]

    def plan() -> int:
        p = planned()
        show(p, a.all)
        c = BF.counts(p["items"])
        return 2 if c.get("refuse") else 0

    def act(who, via):
        p = planned()
        show(p, a.all)
        print("\nfetching:")
        BF.fetch(cfg, p)
        c = BF.counts(p["items"])
        for it in p["items"]:
            if it["state"] in ("refuse", "failed"):
                print(f"  {it['state']:<8} {it['rel']}: {it['why']}")
        print(", ".join(f"{k}: {v['files']} file(s), {_mb(v['bytes'])}" for k, v in sorted(c.items())))
        rc = 2 if c.get("refuse") or c.get("failed") else 0
        return rc, {k: v["files"] for k, v in c.items()} | {
            "bytes_fetched": (c.get("fetched") or {}).get("bytes", 0),
            "not_fetched": [it["rel"] for it in p["items"] if it["state"] in ("refuse", "failed")][:50]}

    return CM.run_write(a, "fetch", str(a.log), {"log": str(a.log), "prefix": a.prefix,
                                                 "dest_root": str(a.dest_root) if a.dest_root else None},
                        plan, act)
