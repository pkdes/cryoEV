"""import-raw: a raw session straight from Box into a CryoEV conversion (portal/predict_parts/box_import.py).

The portal pulls the files itself (rclone, read only on Box) into a raw upload session, checks them against Box's
SHA-1, then converts them as any raw upload: the conversion, its session record (origin box + the folder) and the
keep-days sweep of the raw copy are the upload's own. Nothing passes through this computer's folders.

A SmartScope session (or grid, or raw/) folder is listed as its high-mag fields (*_0_hm.mrc + .mrc.mdoc, one tile each;
box_import.smartscope_layout), pulled as <grid folder>__<file>; --include / --exclude match that name. The dry run
counts fields per grid folder and what is left out by reason.

Dry run (no portal needed): lists the folder with this machine's rclone and the Box config, and prints what would be
pulled. --do: the portal API with a read + write token ($CRYOEV_URL, $CRYOEV_TOKEN; docs/API.md), the person's own.

  python -m cryoev import-raw --from "box:Carney Lab Shared/Data/Cryo EM/Pujan/20261125" --session 20261125 \\
      --include "grid1-*,grid2-*" --exclude "*atlas*" --samples "1=Plasma UC (26190),2=Plasma SEC (26191)" [--do]
"""
from __future__ import annotations

import os
import sys

from cryoev import common as CM


def add(sub):
    p = sub.add_parser("import-raw", help="a raw session from Box into a conversion (portal-side pull; write)")
    p.add_argument("--from", dest="remote", required=True, help='rclone path, e.g. "box:Carney Lab Shared/..."')
    p.add_argument("--session", required=True, help="the imaging date YYYYMMDD (or YYYYMMDD-n)")
    p.add_argument("--samples", default="", help='"1=label,2=label": the sample on each grid')
    p.add_argument("--include", default="", help="comma-separated name patterns (default: every raw file)")
    p.add_argument("--exclude", default="*atlas*", help='comma-separated name patterns (default "*atlas*")')
    p.add_argument("--recipe", default="default")
    p.add_argument("--gpu", action="store_true")
    p.add_argument("--no-create", action="store_true", help="pull only; convert later from the portal")
    CM.write_flags(p)
    p.set_defaults(func=run)


def _pats(text: str) -> list:
    return [x.strip() for x in (text or "").split(",") if x.strip()]


def samples(text: str) -> dict:
    out = {}
    for part in (text or "").split(","):
        if not part.strip():
            continue
        g, sep, label = part.partition("=")
        if not sep or not g.strip().isdigit() or not label.strip():
            raise CM.CliError(f'--samples: "{part.strip()}" is not grid=label')
        out[int(g)] = " ".join(label.split())
    return out


def fields(a) -> dict:
    f = {"session": a.session, "recipe": a.recipe}
    if a.gpu:
        f["gpu"] = "yes"
    for g, label in samples(a.samples).items():
        f[f"sample_{g}"] = label
    return f


def print_smartscope(listed: dict, show=6) -> None:
    """The dry run of a SmartScope folder: fields per grid folder, a few of the pulled names, and what is left out
    counted by reason (a session leaves out hundreds of atlas / square / hole maps)."""
    ss = listed["smartscope"]
    n = sum(g["fields"] for g in ss["grids"])
    print(f"\nSmartScope {ss['layout']} folder: {n} high-mag field(s) (*_0_hm.mrc + .mrc.mdoc, one tile each), "
          f"{len(listed['files'])} file(s), {listed['total'] / 2 ** 30:.2f} GiB would be pulled:")
    for g in ss["grids"]:
        print(f"  {g['folder']:<40} {g['fields']:>4} field(s) {g['bytes'] / 2 ** 30:>8.2f} GiB")
    if listed["files"]:
        print("\npulled as <grid folder>__<file> (so equal names in two grids never collide), e.g.:")
        for x in listed["files"][:show]:
            print(f"  {x['name']:<60} <- {x['path']}")
        if len(listed["files"]) > show:
            print(f"  ... and {len(listed['files']) - show} more")
    if listed["left"]:
        why = {}
        for x in listed["left"]:
            why[x["why"]] = why.get(x["why"], 0) + 1
        print(f"\nleft out ({len(listed['left'])}):")
        for w, k in sorted(why.items(), key=lambda kv: -kv[1]):
            print(f"  {k:>5}  {w}")


def _box():
    from portal.predict_parts import box_import as BOX
    return BOX


def run(a) -> int:
    inc, exc = _pats(a.include), _pats(a.exclude)
    f = fields(a)

    def plan() -> int:
        BOX = _box()
        try:
            bi = BOX.config()
            who, _ = CM.identity(getattr(a, "who", None))
            remote = BOX.check_remote(bi, {"id": who}, a.remote)
            listed = BOX.list_remote(bi, remote, inc, exc)
        except BOX.Refusal as e:
            print(f"refused: {e.msg}" + (f" [{e.tech}]" if e.tech else ""))
            return 2
        print(f"from:    {remote}")
        print(f"session: {a.session}   recipe: {a.recipe}   gpu: {'yes' if a.gpu else 'no'}")
        print("samples: " + (", ".join(f"grid {k[7:]} = {v}" for k, v in f.items() if k.startswith("sample_"))
                             or "(none)"))
        ss = listed.get("smartscope")
        if ss:
            print_smartscope(listed)
        else:
            print(f"\n{len(listed['files'])} file(s), {listed['total'] / 2 ** 30:.2f} GiB would be pulled:")
            for x in listed["files"]:
                print(f"  {x['name']:<40} {x['size'] / 2 ** 20:>9.1f} MB")
            if listed["left"]:
                print(f"\nleft out ({len(listed['left'])}):")
                for x in listed["left"]:
                    print(f"  {x['name']:<40} {x['why']}")
        print("\nthen: the portal checks each file against Box SHA-1, converts it (a raw upload's conversion) and "
              "registers the session." if not a.no_create else "\nthen: pull only (--no-create).")
        return 0 if listed["files"] else 2

    def act(who, via):
        url, tok = os.environ.get("CRYOEV_URL"), os.environ.get("CRYOEV_TOKEN")
        if not url or not tok:
            raise CM.CliError("--do talks to the portal: set CRYOEV_URL and CRYOEV_TOKEN (a read + write token of "
                              f"{who}'s own; docs/API.md)")
        C = CM.load("cryoev_client", "client/cryoev_client.py")
        c = C.Client(url, tok)

        def progress(box):
            print(f"  box pull: {box.get('state')}", file=sys.stderr)
        out = c.import_box(a.remote, f, inc, exc, create=not a.no_create, progress=progress)
        for g in out.get("gave_up") or []:          # TODO #117: never silent
            print(f"gave up your agent's earlier open upload {g} (not converted; replaced by this one)")
        box = out.get("box") or {}
        print(f"upload {out['upload']}: pull {box.get('state')}" + (f" ({box.get('error')})" if box.get("error")
                                                                      else ""))
        if out.get("conversion"):
            print(f"conversion {out['conversion']} started: {url.rstrip('/')}{out['href']}")
        rc = 0 if box.get("state") == "done" else 2
        return rc, {"upload": out["upload"], "conversion": out.get("conversion"), "box_state": box.get("state"),
                    "files": box.get("n_files"), "bytes": box.get("bytes"), "gave_up": out.get("gave_up") or []}

    return CM.run_write(a, "import-raw", a.remote, {"session": a.session, "include": inc, "exclude": exc,
                                                    "samples": samples(a.samples), "recipe": a.recipe,
                                                    "gpu": a.gpu, "create": not a.no_create}, plan, act)
