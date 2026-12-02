"""Raw from Box, SmartScope sessions (TODO #116), with a LOCAL folder as the rclone remote (no Box, no network), as in
test_box_import.py: which layout a folder is, the listing one and two folders down (fields only; maps left out;
per-field folders never entered), flat names that keep equal file names in two grid folders apart, BOX_MAX_FILES
counting fields only, and the pull: copied and checked by their own paths, then moved to their flat names, sha1 per
flat name, the staging folder gone. A plain montage folder is listed as before (test_box_import.py)."""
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
from portal.predict_parts import uploads as UP
from portal.predict_parts.common import Refusal

RCLONE = os.environ.get("CJ_TEST_RCLONE") or r"C:\Users\pujan\Desktop\rclone\rclone.exe"


def field(stem):
    return {f"{stem}_0_hm.mrc": b"MRC" + stem.encode() * 40, f"{stem}_0_hm.mrc.mdoc": b"[ZValue = 0]\n" + stem.encode()}


class Layout(unittest.TestCase):
    def test_layout_from_the_top_level(self):
        f = lambda n: {"Name": n, "IsDir": False}            # noqa: E731
        d = lambda n: {"Name": n, "IsDir": True}             # noqa: E731
        self.assertEqual(BOX.smartscope_layout([f("X_square1_hole2_0_hm.mrc.mdoc"), f("X_atlas.mrc.mdoc")]), "raw")
        self.assertEqual(BOX.smartscope_layout([d("raw"), d("X_atlas"), f("preprocessing.json")]), "grid")
        self.assertEqual(BOX.smartscope_layout([d("4_HEK293_noPLL"), d("5_HEK293_noPLL"), f("proc.out")]), "session")
        self.assertEqual(BOX.smartscope_layout([d("grid1"), d("grid2")]), "session")
        # a SerialEM montage folder is never SmartScope, whatever its sub-folders are called
        self.assertIsNone(BOX.smartscope_layout([f("grid1-pos1.mrc.mdoc"), d("raw"), d("1_old")]))
        self.assertIsNone(BOX.smartscope_layout([f("grid1-1.idoc"), d("2_x")]))
        self.assertIsNone(BOX.smartscope_layout([d("20260416_run"), d("notes")]))   # a dated folder is no grid


@unittest.skipUnless(Path(RCLONE).is_file(), "rclone not installed")
class SmartScope(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="cj_box_ss_"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.root = self.tmp / "remote"
        self.s = self.root / "Pujan" / "20260416_20260416_Pujan"
        tree = {"4_HEK293_noPLL/raw": {**field("HEK293_noPLL_square212_hole17"),
                                       **field("HEK293_noPLL_square212_hole58"),
                                       "HEK293_noPLL_atlas.mrc": b"A" * 9, "HEK293_noPLL_atlas.mrc.mdoc": b"a",
                                       "HEK293_noPLL_square212.mrc": b"S" * 7, "HEK293_noPLL_square212.mrc.mdoc": b"s"},
                # grid 5 has the same grid name: its field file names repeat grid 4's
                "5_HEK293_noPLL/raw": {k: v + b" grid 5" for k, v in field("HEK293_noPLL_square212_hole17").items()},
                "6_HEK293_PLL/raw": {**field("HEK293_PLL_square118_hole26"),
                                     "HEK293_PLL_square118_hole33_0_hm.mrc": b"lone"},   # its .mdoc is missing
                # SmartScope's per-field and atlas folders: never entered (a field-like name there must not count)
                "4_HEK293_noPLL/HEK293_noPLL_square212_hole17_0_hm": {
                    "ctf.mrc": b"c", "x_metadata.pkl": b"p", "decoy_0_hm.mrc": b"d", "decoy_0_hm.mrc.mdoc": b"d"},
                "4_HEK293_noPLL/HEK293_noPLL_atlas": {"HEK293_noPLL_atlas.mrc": b"A" * 9},
                "4_HEK293_noPLL": {"preprocessing.json": b"{}"},
                "": {"proc.out": b"", "run.out": b""}}
        self.files = {}
        for sub, files in tree.items():
            (self.s / sub).mkdir(parents=True, exist_ok=True)
            for n, b in files.items():
                (self.s / sub / n).write_bytes(b)
                self.files[f"{sub}/{n}".lstrip("/")] = b
        self.bi = {"rclone": RCLONE, "roots": [self.root.as_posix() + "/"], "people": ["pujan"]}
        self.remote = self.s.as_posix()

    WANT = ["4_HEK293_noPLL__HEK293_noPLL_square212_hole17_0_hm.mrc",
            "4_HEK293_noPLL__HEK293_noPLL_square212_hole17_0_hm.mrc.mdoc",
            "4_HEK293_noPLL__HEK293_noPLL_square212_hole58_0_hm.mrc",
            "4_HEK293_noPLL__HEK293_noPLL_square212_hole58_0_hm.mrc.mdoc",
            "5_HEK293_noPLL__HEK293_noPLL_square212_hole17_0_hm.mrc",
            "5_HEK293_noPLL__HEK293_noPLL_square212_hole17_0_hm.mrc.mdoc",
            "6_HEK293_PLL__HEK293_PLL_square118_hole26_0_hm.mrc",
            "6_HEK293_PLL__HEK293_PLL_square118_hole26_0_hm.mrc.mdoc"]

    # ---- the listing
    def test_session_listing(self):
        got = BOX.list_remote(self.bi, self.remote)
        self.assertEqual([f["name"] for f in got["files"]], self.WANT)
        paths = {f["name"]: f["path"] for f in got["files"]}
        self.assertEqual(paths[self.WANT[0]], "4_HEK293_noPLL/raw/HEK293_noPLL_square212_hole17_0_hm.mrc")
        self.assertEqual(paths[self.WANT[4]], "5_HEK293_noPLL/raw/HEK293_noPLL_square212_hole17_0_hm.mrc")
        for f in got["files"]:                                    # sizes are Box's own
            self.assertEqual(f["size"], len(self.files[f["path"]]))
        why = {x["name"]: x["why"] for x in got["left"]}
        self.assertEqual(why["4_HEK293_noPLL__HEK293_noPLL_atlas.mrc"], BOX.NOT_FIELD)
        self.assertEqual(why["4_HEK293_noPLL__HEK293_noPLL_square212.mrc.mdoc"], BOX.NOT_FIELD)
        self.assertIn("without its .mrc.mdoc", why["6_HEK293_PLL__HEK293_PLL_square118_hole33_0_hm.mrc"])
        self.assertFalse(any("decoy" in x["name"] or "ctf" in x["name"] for x in got["left"] + got["files"]))
        self.assertEqual(got["smartscope"]["layout"], "session")
        self.assertEqual([(g["folder"], g["fields"]) for g in got["smartscope"]["grids"]],
                         [("4_HEK293_noPLL", 2), ("5_HEK293_noPLL", 1), ("6_HEK293_PLL", 1)])
        self.assertEqual(got["total"], sum(f["size"] for f in got["files"]))
        self.assertIn("4_HEK293_noPLL", got["dirs"])
        # every name is one an upload takes (declared_files: the same check a browser upload gets)
        decl = UP.declared_files("raw", [{"name": f["name"], "size": f["size"]} for f in got["files"]])
        self.assertEqual(sorted(decl), self.WANT)

    def test_grid_and_raw_folder_listings(self):
        want4 = self.WANT[:4]
        for remote in (self.remote + "/4_HEK293_noPLL", self.remote + "/4_HEK293_noPLL/raw"):
            with self.subTest(remote=remote.rsplit("/", 1)[-1]):
                got = BOX.list_remote(self.bi, remote)
                self.assertEqual([f["name"] for f in got["files"]], want4)
                self.assertEqual([(g["folder"], g["fields"]) for g in got["smartscope"]["grids"]],
                                 [("4_HEK293_noPLL", 2)])
                self.assertFalse(any("decoy" in f["name"] for f in got["files"]))

    def test_patterns_match_the_flat_names(self):
        got = BOX.list_remote(self.bi, self.remote, include=["5_*", "6_*"], exclude=["*hole26*"])
        self.assertEqual([f["name"] for f in got["files"]], self.WANT[4:6])
        self.assertIn({"name": self.WANT[6], "why": "excluded"}, got["left"])

    def test_the_cap_counts_fields_only(self):
        old = BOX.BOX_MAX_FILES
        self.addCleanup(setattr, BOX, "BOX_MAX_FILES", old)
        BOX.BOX_MAX_FILES = len(self.WANT)                       # the maps left out are not counted
        self.assertEqual(len(BOX.list_remote(self.bi, self.remote)["files"]), len(self.WANT))
        BOX.BOX_MAX_FILES = len(self.WANT) - 1
        with self.assertRaises(Refusal) as cm:
            BOX.list_remote(self.bi, self.remote)
        self.assertEqual(cm.exception.status, 400)

    def test_a_session_without_fields_lists_as_a_plain_folder(self):
        plain = self.root / "Pujan" / "other"
        (plain / "1_notes").mkdir(parents=True)
        (plain / "grid1-pos1.mrc").write_bytes(b"m")
        got = BOX.list_remote(self.bi, plain.as_posix())
        self.assertNotIn("smartscope", got)
        self.assertEqual([f["name"] for f in got["files"]], ["grid1-pos1.mrc"])
        self.assertEqual(got["dirs"], ["1_notes"])

    # ---- the pull
    def test_pull_by_path_into_flat_names(self):
        listed = BOX.list_remote(self.bi, self.remote)
        d = self.tmp / "portal" / "us_ss0001"
        (d / BOX.FILES).mkdir(parents=True)
        meta = {"id": d.name, "kind": "raw", "owner": "pujan", "done": [], "skipped": [],
                "declared": {f["name"]: f["size"] for f in listed["files"]}}
        (d / BOX.META).write_text(json.dumps(meta), encoding="utf-8")
        seen = []

        def finish(d_, meta_, name):
            seen.append(name)
            meta_["done"] = list(meta_.get("done") or []) + [name]
        BOX.start_pull(self.bi, d, meta, self.remote, finish)
        end = time.time() + 60
        while True:
            meta = json.loads((d / BOX.META).read_text(encoding="utf-8"))
            st = BOX.box_state(d, meta)
            if st["state"] != "pulling" or time.time() > end:
                break
            time.sleep(0.2)
        self.assertEqual(st["state"], "done", st)
        self.assertEqual(sorted(seen), self.WANT)
        paths = {f["name"]: f["path"] for f in listed["files"]}
        self.assertEqual(sorted(p.name for p in (d / BOX.FILES).iterdir()), self.WANT)   # flat: no sub-folders
        for n in self.WANT:                                       # the known answer: the bytes of its own path
            self.assertEqual((d / BOX.FILES / n).read_bytes(), self.files[paths[n]])
        # grids 4 and 5: the same file name, two different files, both kept
        self.assertNotEqual((d / BOX.FILES / self.WANT[0]).read_bytes(), (d / BOX.FILES / self.WANT[4]).read_bytes())
        self.assertEqual(meta["box"]["sha1"], {n: hashlib.sha1(self.files[paths[n]]).hexdigest() for n in self.WANT})
        self.assertEqual(meta["box"]["paths"], paths)
        self.assertFalse((d / BOX.STAGE).exists())
        self.assertFalse(list(d.glob("box_*.txt")))
        extra = BOX.source_extra(meta)
        self.assertEqual((extra["origin"], extra["paths"]), ("box", paths))
        for n in ("x_metadata.pkl", "ctf.mrc", "HEK293_noPLL_atlas.mrc"):     # only what was declared
            self.assertFalse(any(p.name.endswith(n) for p in d.rglob("*")), n)


if __name__ == "__main__":
    unittest.main()
