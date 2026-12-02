"""import-raw: a raw session straight from Box into a CryoEV conversion (portal/predict_parts/box_import.py).

The portal pulls the files itself (rclone, read only on Box) into a raw upload session, checks them against Box's
SHA-1, then converts them as any raw upload: the conversion, its session record (origin box + the folder) and the
keep-days sweep of the raw copy are the upload's own. Nothing passes through this computer's folders.

A SmartScope session (or grid, or raw/) folder is listed as its high-mag fields (*_0_hm.mrc + .mrc.mdoc, one tile each;
box_import.smartscope_layout), pulled as <grid folder>__<file>; --include / --exclude match that name. The dry run
counts fields per grid folder and what is left out by reason.

--no-create leaves the pulled upload open: convert it from the portal's Uploads page. (Converting an existing upload
from the CLI is not available yet: TODO.) An agent's finished pull that is not converted is never given up by its
next upload (the portal refuses, naming it) and is kept the raw keep days (CJ_RAW_KEEP_DAYS); to let it go:

  python -m cryoev import-raw --cancel <upload id> [--do]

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
    p.add_argument("--from", dest="remote", help='rclone path, e.g. "box:Carney Lab Shared/..." (required unless '
                                                 '--cancel)')
    p.add_argument("--session", help="the imaging date YYYYMMDD (or YYYYMMDD-n) (required unless --cancel)")
    p.add_argument("--cancel", metavar="UPLOAD", help="cancel one of your open uploads (e.g. a --no-create pull) "
                                                      "instead of importing")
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


def _client(who):
    url, tok = os.environ.get("CRYOEV_URL"), os.environ.get("CRYOEV_TOKEN")
    if not url or not tok:
        raise CM.CliError("--do talks to the portal: set CRYOEV_URL and CRYOEV_TOKEN (a read + write token of "
                          f"{who}'s own; docs/API.md)")
    C = CM.load("cryoev_client", "client/cryoev_client.py")
    return url, C.Client(url, tok)


def cancel(a) -> int:
    """--cancel <upload id>: one of the person's own open uploads given up, through the portal's cancel (it answers
    404 for an upload that is not theirs). Dry run: says what would be cancelled and, when the portal is reachable
    ($CRYOEV_URL / $CRYOEV_TOKEN), what that upload holds now."""
    uid = a.cancel.strip()
    if not uid or any(c in uid for c in "/\?#") or uid in (".", ".."):
        raise CM.CliError(f"--cancel: {uid!r} is not an upload id")

    def plan() -> int:
        print(f"would cancel upload {uid} (its staged files are deleted; nothing on Box is touched)")
        if not (os.environ.get("CRYOEV_URL") and os.environ.get("CRYOEV_TOKEN")):
            print("(not checked: set CRYOEV_URL and CRYOEV_TOKEN to see what it holds)")
            return 0
        try:
            st = _client(None)[1].upload_state(uid)
        except Exception as e:                       # noqa: BLE001  (404: not yours, or gone)
            print(f"refused: the portal does not show you an upload {uid} ({e})")
            return 2
        box = st.get("box") or {}
        print(f"it holds: {st.get('kind')} upload, {len(st.get('done') or [])} file(s) done"
              + (f", a pull from {box.get('remote')} ({box.get('state')}, {box.get('n_files')} files)" if box else ""))
        return 0

    def act(who, via):
        _url, c = _client(who)
        c.cancel_upload(uid)
        print(f"upload {uid} cancelled")
        return 0, {"upload": uid, "cancelled": True}

    return CM.run_write(a, "import-raw-cancel", uid, {"upload": uid}, plan, act)


def run(a) -> int:
    if getattr(a, "cancel", None):
        return cancel(a)
    if not a.remote or not a.session:
        raise CM.CliError("import-raw needs --from and --session (or --cancel <upload id>)")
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
        url, c = _client(who)

        def progress(box):
            print(f"  box pull: {box.get('state')}", file=sys.stderr)

        def said(gave_up):                           # TODO #117: never silent
            for g in gave_up or []:
                print(f"gave up your earlier open upload {g} (not converted: replaced by this one, or swept)")
        try:
            out = c.import_box(a.remote, f, inc, exc, create=not a.no_create, progress=progress)
        except Exception as e:
            said(getattr(e, "gave_up", None))
            if getattr(e, "upload", None):
                print(f"upload {e.upload} is open: convert it from the portal's Uploads page, or "
                      f"python -m cryoev import-raw --cancel {e.upload}", file=sys.stderr)
            raise
        said(out.get("gave_up"))
        box = out.get("box") or {}
        print(f"upload {out['upload']}: pull {box.get('state')}" + (f" ({box.get('error')})" if box.get("error")
                                                                      else ""))
        if box.get("warning"):
            print(f"warning: {box['warning']}")
        if out.get("conversion"):
            print(f"conversion {out['conversion']} started: {url.rstrip('/')}{out['href']}")
        elif box.get("state") == "done":
            print(f"upload {out['upload']} holds the pull: convert it from the portal's Uploads page, or let it go "
                  f"with python -m cryoev import-raw --cancel {out['upload']}")
        rc = 0 if box.get("state") == "done" else 2
        return rc, {"upload": out["upload"], "conversion": out.get("conversion"), "box_state": box.get("state"),
                    "files": box.get("n_files"), "bytes": box.get("bytes"), "gave_up": out.get("gave_up") or [],
                    "warnings": [box["warning"]] if box.get("warning") else []}

    return CM.run_write(a, "import-raw", a.remote, {"session": a.session, "include": inc, "exclude": exc,
                                                    "samples": samples(a.samples), "recipe": a.recipe,
                                                    "gpu": a.gpu, "create": not a.no_create}, plan, act)
