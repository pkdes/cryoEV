"""Raw from Box (portal/predict_parts/box_import.py), with a LOCAL folder as the rclone remote (no Box, no network):
the allowlist, the listing, the pull into an upload session (check + sha1, each file through `finish`), a folder that
changed since it was declared, the stale-pull state, the convert.json source fields and the session record entry."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import time
import unittest
from pathlib import Path

from portal.predict_parts import box_import as BOX
from portal.predict_parts.common import Refusal
from portal import upload_sessions as US

RCLONE = os.environ.get("CJ_TEST_RCLONE") or r"C:\Users\pujan\Desktop\rclone\rclone.exe"


@unittest.skipUnless(Path(RCLONE).is_file(), "rclone not installed")
class BoxImport(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="cj_box_"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.root = self.tmp / "remote"
        self.src = self.root / "Pujan" / "20261125"
        self.src.mkdir(parents=True)
        self.files = {"grid1-pos1.mrc": b"MRC1" * 1000, "grid1-pos1.mrc.mdoc": b"[T = x]\n",
                      "grid1-atlas.mrc": b"A" * 10, "grid1-atlas.mrc.mdoc": b"a", "notes.jpg": b"j",
                      "grid2-pos1.mrc": b"MRC2" * 500, "grid2-pos1.mrc.mdoc": b"[T = y]\n"}
        for n, b in self.files.items():
            (self.src / n).write_bytes(b)
        self.bi = {"rclone": RCLONE, "roots": [self.root.as_posix() + "/"], "people": ["pujan"]}
        self.remote = self.src.as_posix()

    def session(self, names):
        d = self.tmp / "portal" / "us_abc123"
        (d / BOX.FILES).mkdir(parents=True)
        meta = {"id": d.name, "kind": "raw", "owner": "pujan",
                "declared": {n: len(self.files[n]) for n in names}, "done": [], "skipped": []}
        (d / BOX.META).write_text(json.dumps(meta), encoding="utf-8")
        return d, meta

    def wait(self, d, timeout=60):
        end = time.time() + timeout
        while True:
            meta = json.loads((d / BOX.META).read_text(encoding="utf-8"))
            st = BOX.box_state(d, meta)
            if st["state"] != "pulling" or time.time() > end:
                return meta, st
            time.sleep(0.2)

    # ---- the allowlist
    def test_allowlist(self):
        self.assertEqual(BOX.check_remote(self.bi, {"id": "pujan"}, self.remote + "/"), self.remote)
        for who, remote, status in (("alyssia", self.remote, 403),               # not a listed person
                                    ("pujan", self.tmp.as_posix() + "/other", 403),  # outside every root
                                    ("pujan", self.remote + "/../../..", 400),     # climbing out
                                    ("pujan", "", 400)):
            with self.assertRaises(Refusal) as cm:
                BOX.check_remote(self.bi, {"id": who}, remote)
            self.assertEqual(cm.exception.status, status, remote)
        # a root that is only a prefix of the asked folder's name is not a parent of it
        bi = dict(self.bi, roots=[self.src.as_posix()[:-2]])
        with self.assertRaises(Refusal):
            BOX.check_remote(bi, {"id": "pujan"}, self.remote)

    # ---- the listing
    def test_list_include_exclude(self):
        got = BOX.list_remote(self.bi, self.remote, include=["grid1-*", "grid2-*"], exclude=["*atlas*"])
        self.assertEqual([f["name"] for f in got["files"]],
                         ["grid1-pos1.mrc", "grid1-pos1.mrc.mdoc", "grid2-pos1.mrc", "grid2-pos1.mrc.mdoc"])
        self.assertEqual(got["total"], sum(len(self.files[f["name"]]) for f in got["files"]))
        self.assertEqual({x["name"] for x in got["left"]}, {"grid1-atlas.mrc", "grid1-atlas.mrc.mdoc"})
        every = BOX.list_remote(self.bi, self.remote)
        self.assertIn({"name": "notes.jpg", "why": "not a raw file"}, every["left"])

    # ---- the pull
    def test_pull_copies_checks_and_finishes_every_file(self):
        names = ["grid1-pos1.mrc", "grid1-pos1.mrc.mdoc", "grid2-pos1.mrc", "grid2-pos1.mrc.mdoc"]
        d, meta = self.session(names)
        seen = []

        def finish(d_, meta_, name):
            seen.append(name)
            meta_["done"] = list(meta_.get("done") or []) + [name]
        st = BOX.start_pull(self.bi, d, meta, self.remote, finish)
        self.assertIn(st["state"], ("pulling", "done"))
        meta, st = self.wait(d)
        self.assertEqual(st["state"], "done", st)
        self.assertEqual(sorted(seen), sorted(names))
        for n in names:                                   # the known answer: byte-identical to the source
            self.assertEqual((d / BOX.FILES / n).read_bytes(), self.files[n])
        want = {n: hashlib.sha1(self.files[n]).hexdigest() for n in names}
        self.assertEqual(meta["box"]["sha1"], want)
        self.assertFalse(list(d.glob("box_*.txt")))       # the files-from list is removed
        self.assertFalse((d / BOX.FILES / "grid1-atlas.mrc").exists())   # only what was declared
        extra = BOX.source_extra(meta)
        self.assertEqual((extra["origin"], extra["remote"]), ("box", self.remote))
        # asking again once done starts nothing new
        self.assertEqual(BOX.start_pull(self.bi, d, meta, self.remote, finish)["state"], "done")
        self.assertEqual(len(seen), len(names))

    def test_finish_leaves_an_odd_file_out(self):
        d, meta = self.session(["grid1-pos1.mrc", "grid1-pos1.mrc.mdoc"])
        (d / BOX.FILES / "grid1-pos1.mrc").write_bytes(b"x")
        skipped = []
        fin = BOX.finish_file(lambda kind, p: f"{p.name}: not an MRC" if p.suffix == ".mrc" else None,
                              lambda d_, m, n, why: skipped.append((n, why)))
        fin(d, meta, "grid1-pos1.mrc")
        fin(d, meta, "grid1-pos1.mrc.mdoc")
        self.assertEqual(skipped, [("grid1-pos1.mrc", "grid1-pos1.mrc: not an MRC")])
        self.assertEqual(meta["done"], ["grid1-pos1.mrc.mdoc"])

    def test_a_folder_that_changed_since_it_was_declared_is_refused(self):
        d, meta = self.session(["grid1-pos1.mrc", "grid1-pos1.mrc.mdoc"])
        (self.src / "grid1-pos1.mrc").write_bytes(b"changed")
        with self.assertRaises(Refusal) as cm:
            BOX.start_pull(self.bi, d, meta, self.remote, lambda *a: None)
        self.assertEqual(cm.exception.status, 409)
        self.assertNotIn("box", json.loads((d / BOX.META).read_text(encoding="utf-8")))
        self.assertFalse(any((d / BOX.FILES).iterdir()))   # nothing was copied

    def test_a_failed_copy_is_reported_and_not_done(self):
        d, meta = self.session(["grid1-pos1.mrc", "grid1-pos1.mrc.mdoc"])
        bi = dict(self.bi, rclone=RCLONE)
        real = BOX._rclone

        def broken(cfg, args, timeout=None):
            if args[0] == "copy":
                args = ["copy", self.tmp.as_posix() + "/nope", *args[2:]]
            return real(cfg, args, timeout)
        BOX._rclone = broken
        self.addCleanup(setattr, BOX, "_rclone", real)
        BOX.start_pull(bi, d, meta, self.remote, lambda *a: None)
        meta, st = self.wait(d)
        self.assertEqual(st["state"], "failed")
        self.assertTrue(st["error"])
        self.assertEqual(BOX.source_extra(meta), {})       # a failed pull never marks a conversion as from Box

    def test_a_pull_whose_portal_stopped_reads_as_failed(self):
        d, meta = self.session(["grid1-pos1.mrc"])
        meta["box"] = {"remote": self.remote, "state": "pulling"}
        (d / BOX.META).write_text(json.dumps(meta), encoding="utf-8")
        self.assertEqual(BOX.box_state(d, meta)["state"], "pulling")       # fresh: still running
        old = time.time() - BOX.STALE_S - 5
        os.utime(d / BOX.META, (old, old))
        self.assertEqual(BOX.box_state(d, meta)["state"], "failed")

    def test_config_missing_is_503(self):
        os.environ[BOX.CONFIG_ENV] = str(self.tmp / "none.json")
        self.addCleanup(os.environ.pop, BOX.CONFIG_ENV, None)
        with self.assertRaises(Refusal) as cm:
            BOX.config()
        self.assertEqual(cm.exception.status, 503)


class SessionEntry(unittest.TestCase):
    def test_box_origin_reaches_the_session_record_and_the_schema_takes_it(self):
        from jobs import predict_set as PSET
        REG = PSET.registry_module()
        d = Path(tempfile.mkdtemp(prefix="cj_conv_"))
        self.addCleanup(shutil.rmtree, d, True)
        conv = d / "20261125_abcdef"
        conv.mkdir()
        src = {"kind": "upload", "files": ["a.mrc"], "origin": "box", "remote": "box:Lab/Cryo EM/20261125"}
        e = US.conversion_entry(conv, {"owner": "pujan", "source": src}, "20261125")
        self.assertEqual((e["origin"], e["remote"]), ("box", "box:Lab/Cryo EM/20261125"))
        e0 = US.conversion_entry(conv, {"owner": "pujan", "source": {"kind": "upload"}}, "20261125")
        self.assertNotIn("origin", e0)                     # a browser upload: unchanged
        rec = US.merge_session(None, "20261125", e)
        rec["logged"] = "2026-11-30T10:00:00"
        self.assertEqual(REG.check_record(rec, REG.schemas()), [])
        bad = json.loads(json.dumps(rec))
        bad["conversions"][0]["origin"] = "dropbox"
        self.assertNotEqual(REG.check_record(bad, REG.schemas()), [])     # control: the enum bites


if __name__ == "__main__":
    unittest.main()
