"""register: bring the registry up to date with work done outside the tools, then regenerate the history page.

Dry run: the importer's own dry run (registry/importers.py Importer.scan + write(dry_run=True), = `registry.py import
--dry-run`: what it would append), plus the PRODUCTION restatement the real import would make (importers.PRODUCTION:
when the production model's current line no longer says production, the import re-appends the user's recorded
decision, `set-status <model> production --who <user>`, never stamped with an agent), plus the history-page command
that would follow (its output is not checked in a dry run).
--do: `registry/registry.py import` (append-only), then `registry/history_page.py`, which REGENERATES
<registry>/history.html (the whole file is rewritten).
Removal guard (round 18): the dry run also prints, per entity.field, what the new lines would remove or change against
the current ones (importers.record_diff). A removal other than a `*_gap` reason going away (importers.removal_ok)
makes the dry run say refused and --do refuse before importing, unless --allow-removals is given.
Image lists (round 19, #112 c): both also print whether every dataset / export line's image list file is in
<registry>/lists and matches its recorded sha256 (importers.Importer.list_problems; a list the import writes counts
as there). Report only: a missing or different list never refuses the import. --do prints it once (the import's
own output), or before refusing.
No processing root (round 19 QC): without `Cryo-image-processing` (or $CRYOEV_PROCESSING_ROOT) the session / grid /
image records can't be checked (a missing folder would look like data to drop), so the dry run says so and is refused,
and --do refuses before importing (exit 2).
"""
from __future__ import annotations

import os

from cryoev import common as CM


def add(sub):
    p = sub.add_parser("register", help="registry import + regenerate the history page (dry run unless --do)")
    CM.write_flags(p)
    p.add_argument("--allow-removals", action="store_true",
                   help="import even when the new lines would remove fields from current records")
    p.set_defaults(func=run)


def _history():
    from registry import history_page
    return history_page


def _importers():
    from registry import importers
    return importers


def production_restatement(importers, reg, root, imp) -> str | None:
    """The production model the real import would restate (importers._write's last step), or None."""
    prod_id, _ = importers.PRODUCTION
    cur = reg.current(root=root).get(prod_id)
    if cur is not None:
        return prod_id if cur.get("status") != "production" else None
    return prod_id if any(e == "model" and r.get("id") == prod_id for e, r in imp.out) else None


def field_report(I, imp, allow) -> int:
    """Print the dry write's field diff (after imp.write(dry_run=True)); -> 2 when it would remove fields and
    removals are not allowed, else 0."""
    removed, changed, blocking = imp.field_diff()
    print(f"   field diff vs the current lines: {len(removed)} removed, {len(changed)} changed")
    for line in I.diff_summary(removed, changed):
        print(f"     {line}")
    if blocking and not allow:
        print(f"   REFUSED: {len(blocking)} field(s) would be removed from current records (above). Check why (a "
              f"source moved off this machine?); pass --allow-removals to import anyway.")
        return 2
    return 0


def processing_problem(I) -> str | None:
    """None when the processing root (Cryo-image-processing) is found, else the one line that says where it was
    looked for and what that means."""
    proc = I.config.processing_root()
    if proc is not None and proc.is_dir():
        return None
    env = os.environ.get("CRYOEV_PROCESSING_ROOT")
    where = f"$CRYOEV_PROCESSING_ROOT ({env})" if env else f"{I.config.PROCESSING} above {I.config.REPO}"
    return f"no processing root found at {where}; session/grid/image records can't be checked"


def run(a) -> int:
    root = CM.registry_root()
    page = root / "history.html"

    def plan():
        I, reg = _importers(), CM.registry()
        noproc = processing_problem(I)
        if noproc:
            print(f"WARNING: {noproc}. --do is refused until it is found.")
        print(f"1. python registry/registry.py --root {root} import --dry-run:")
        imp = I.Importer(root).scan()
        appended = imp.write(dry_run=True)
        prod = production_restatement(I, reg, root, imp)
        if prod:
            appended["model (set-status production)"] += 1
        cur = reg.current(root=root)
        by = I.Counter((v["schema"].split("/")[0], v.get("status") or "-") for v in cur.values())
        I.print_result({"appended": appended, "refused": imp.refused, "examples": dict(imp.examples),
                        "excluded": imp.excluded, "current": by, "dry_run": True,
                        "list_problems": imp.list_problems()})
        if prod:
            print(f"   would restate production for {prod} as recorded by the user ({I.PRODUCTION[1]}): one "
                  f"set-status line, never stamped with an agent")
        rc = field_report(I, imp, a.allow_removals)
        print(f"2. then: python registry/history_page.py  -> regenerates {page} (rewritten whole; outputs not "
              f"checked in a dry run)")
        if noproc:
            print(f"   REFUSED: {noproc}.")
            rc = 2
        return rc

    def act(who, via):
        I = _importers()
        noproc = processing_problem(I)
        if noproc:
            print(f"REFUSED: {noproc}.")
            raise CM.CliError(f"refused: {noproc}; nothing written. Set $CRYOEV_PROCESSING_ROOT or run where the "
                              "processing folder is.")
        imp = I.Importer(root).scan()
        imp.write(dry_run=True)
        if field_report(I, imp, a.allow_removals):
            I.print_list_problems(imp.list_problems())      # the import's own output prints it when it runs
            raise CM.CliError("refused: the import would remove fields from current records (see above); nothing "
                              "written. Pass --allow-removals to import anyway.")
        rc, text = CM.call_main(CM.registry().main, ["--root", str(root), "import"], capture=True)
        appended = next((ln for ln in text.splitlines() if ln.startswith("appended")), "")
        if rc:
            return rc, {"import": appended or f"exit {rc}", "history_page": "not regenerated (import failed)"}
        hrc, _ = CM.call_main(_history().main, ["--registry", str(root), "--out", str(page)])
        print(f"history page regenerated: {page}" if hrc == 0 else f"history page NOT regenerated (exit {hrc})")
        return hrc, {"import": appended[:200], "history_page": "regenerated" if hrc == 0 else f"failed (exit {hrc})"}

    return CM.run_write(a, "registry import", "registry", {}, plan, act)
