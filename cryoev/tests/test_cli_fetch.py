"""`cryoev fetch` (TODO #100): deleted files back from Box, from a deletion log, with a fake rclone (no network).

A temp "Box" folder stands in for the remote; the fake rclone answers lsjson (with SHA-1, or an overridden stored
hash) and copyto, and records every call. Known answers:
- a renamed Box copy (`grid2-run3-1,mrc` for `grid2-run3-1-001.mrc`) lands under the LOCAL name, byte-identical;
- an existing file is never overwritten: same sha1 -> skipped, other bytes -> refused and left as it was;
- log sha1 != Box's stored SHA-1 -> refused, nothing copied;
- the 20260812 grid1-80012 case: the processed log's row is a corrupt copy whose sha1 matches its own Box copy, while
  the lab raw folder holds the good original -> refused (two versions on Box); when the raw (original) log lists
  the file, the original's bytes are restored instead. Control: a normal raw file in the same folder fetches.
- the guard: only logged paths, only when absent, never under Box; the normal guard still refuses the same place.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
import textwrap
import unittest
from pathlib import Path

from cryoev.tests import cli_fixture as F
from data_utils import box_fetch as BF
from data_utils import path_guard as PG

FAKE = textwrap.dedent('''\
    import json, os, shutil, sys, hashlib
    S = json.load(open(SETTINGS, encoding="utf-8"))
    argv = sys.argv[1:]
    with open(S["calls"], "a", encoding="utf-8") as f:
        f.write(json.dumps(argv) + "\\n")
    def local(p):
        assert p.startswith("box:"), p
        return os.path.join(S["box"], p[4:].replace("/", os.sep))
    verb = argv[0]
    if verb == "lsjson":
        d = local(argv[1])
        if not os.path.isdir(d):
            sys.stderr.write("ERROR : error listing: directory not found\\n"); sys.exit(3)
        out = []
        for n in sorted(os.listdir(d)):
            p = os.path.join(d, n)
            if os.path.isdir(p):
                continue
            key = argv[1].rstrip("/") + "/" + n
            sha = S["hash"].get(key, hashlib.sha1(open(p, "rb").read()).hexdigest())
            out.append({"Path": n, "Name": n, "Size": os.path.getsize(p), "IsDir": False,
                        "Hashes": {"sha1": sha} if sha else {}})
        print(json.dumps(out)); sys.exit(0)
    if verb == "copyto":                       # like rclone: long local paths work (long-path prefix past 240)
        src, dst = local(argv[1]), os.path.abspath(argv[2])
        if len(dst) > 240:
            dst = chr(92) * 2 + "?" + chr(92) + dst
        assert not argv[2].startswith("box:")
        if argv[1] in S["garble"]:
            open(dst, "wb").write(b"X" * os.path.getsize(src))     # right size, wrong bytes
        else:
            shutil.copyfile(src, dst)
        sys.exit(0)
    sys.stderr.write("fake rclone: verb not allowed: " + verb + "\\n"); sys.exit(99)
''')

GOOD = b"good original 80012 " * 50
CORRUPT = b"\x00" * len(GOOD)


def sha1(b: bytes) -> str:
    return hashlib.sha1(b).hexdigest()


class FetchBase(F.Platform):
    def setUp(self):
        super().setUp()
        t = self.tmp
        self.box = t / "fakebox"
        self.root = t / "proc"                     # stands for Cryo-image-processing (a protected root)
        self.root.mkdir()
        self.calls = t / "rclone_calls.jsonl"
        self.settings = t / "fake_rclone.json"
        self.fake = t / "fake_rclone.py"
        self.fake.write_text(f"SETTINGS = {str(self.settings)!r}\n" + FAKE, encoding="utf-8")
        self.set_box()
        self.logs = t / "logs"
        self.logs.mkdir()
        self.raw_rows, self.proc_rows = [], []
        # raw (original) log: a renamed file and a plain one; the lab raw folder also holds the good 80012
        self.put_box("Lab/Raw/S1/grid2-run3-1,mrc", b"renamed raw bytes")
        self.raw_rows.append(("S1\\raw\\grid2-run3-1-001.mrc", b"renamed raw bytes", "box:Lab/Raw/S1/grid2-run3-1,mrc"))
        self.put_box("Lab/Raw/S2/grid1-80011.tif", b"tile 80011")
        self.raw_rows.append(("S2\\grid1-80011.tif", b"tile 80011", "box:Lab/Raw/S2/grid1-80011.tif"))
        self.put_box("Lab/Raw/S2/grid1-80012.tif", GOOD)
        self.raw_rows.append(("S2\\grid1-80012.tif", GOOD, "box:Lab/Raw/S2/grid1-80012.tif"))
        # processed log: the corrupt local 80012 was uploaded to the project folder and deleted against it
        self.put_box("Proj/S2/grid1-80012.tif", CORRUPT)
        self.proc_rows.append(("S2\\grid1-80012.tif", CORRUPT, "box:Proj/S2/grid1-80012.tif"))
        self.put_box("Proj/S2/montages/m1.png", b"montage one")
        self.proc_rows.append(("S2\\montages\\m1.png", b"montage one", "box:Proj/S2/montages/m1.png"))
        self.write_logs()

    # ---- helpers
    def set_box(self, hash_override=None, garble=()):
        self.settings.write_text(json.dumps({"box": str(self.box), "calls": str(self.calls),
                                             "hash": hash_override or {}, "garble": list(garble)}), encoding="utf-8")

    def put_box(self, rel, data: bytes):
        p = self.box / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)

    def write_logs(self):
        self.raw_log, self.proc_log = self.logs / "raw_deleted.csv", self.logs / "processed_deleted.csv"
        for path, rows in ((self.raw_log, self.raw_rows), (self.proc_log, self.proc_rows)):
            with open(path, "w", encoding="utf-8", newline="") as f:      # quoted as the real logs are
                w = csv.writer(f)
                w.writerow(["deleted_at", "local_path", "bytes", "sha1", "box_copy"])
                w.writerows(["2026-11-29T16:33:44", rel, len(b), sha1(b), box] for rel, b, box in rows)
        cfg = self.tmp / "fetch.json"
        cfg.write_text(json.dumps({"rclone": [sys.executable, str(self.fake)], "box_roots": ["box:Lab/", "box:Proj/"],
                                   "logs": [{"log": str(self.raw_log), "root": str(self.root), "original": True},
                                            {"log": str(self.proc_log), "root": str(self.root)}]}), encoding="utf-8")
        os.environ["CJ_FETCH_CONFIG"] = str(cfg)

    def rclone_calls(self) -> list:
        return [json.loads(x) for x in self.calls.read_text(encoding="utf-8").splitlines()] if self.calls.exists() \
            else []

    def fetch(self, log, *extra, do=True):
        return self.cli("fetch", "--log", log, *extra, *(["--do", "--who", "pujan"] if do else []))


class Fetch(FetchBase):
    def test_renamed_file_lands_under_its_local_name(self):
        target = self.root / "S1" / "raw" / "grid2-run3-1-001.mrc"
        self.assertIsNotNone(PG.protected_problem(target, (self.root,)))   # control: the normal guard refuses it
        rc, out, err = self.fetch(self.raw_log, "--prefix", "S1")
        self.assertEqual(rc, 0, out + err)
        self.assertEqual(target.read_bytes(), b"renamed raw bytes")
        self.assertEqual(sorted(p.name for p in target.parent.iterdir()), ["grid2-run3-1-001.mrc"])   # no temp left
        self.assertIn("<- box:Lab/Raw/S1/grid2-run3-1,mrc", out)
        calls = self.rclone_calls()
        self.assertEqual({c[0] for c in calls}, {"lsjson", "copyto"})
        self.assertTrue(all(c[-2:] == ["--tpslimit", "8"] for c in calls))
        copy = [c for c in calls if c[0] == "copyto"]
        self.assertEqual(len(copy), 1)
        self.assertEqual(copy[0][1], "box:Lab/Raw/S1/grid2-run3-1,mrc")
        self.assertTrue(copy[0][2].endswith(".fetch_part"), copy[0])
        act = self.action_log()
        self.assertEqual([(x["action"], x["detail"]["phase"]) for x in act],
                         [("fetch", "requested"), ("fetch", "result")])
        self.assertEqual(act[1]["detail"]["result"]["fetched"], 1)

    def test_dry_run_writes_nothing_and_reads_box_only(self):
        before = self.snapshot()
        rc, out, _ = self.fetch(self.raw_log, do=False)
        after = self.snapshot()
        self.assertEqual(rc, 0, out)
        after.pop("rclone_calls.jsonl")
        self.assertEqual(before, after)
        self.assertIn("FETCH", out)
        self.assertEqual({c[0] for c in self.rclone_calls()}, {"lsjson"})

    def test_existing_file_never_overwritten(self):
        same = self.root / "S2" / "grid1-80011.tif"
        same.parent.mkdir(parents=True)
        same.write_bytes(b"tile 80011")
        other = self.root / "S1" / "raw" / "grid2-run3-1-001.mrc"
        other.parent.mkdir(parents=True)
        other.write_bytes(b"something else")
        rc, out, err = self.fetch(self.raw_log)
        self.assertEqual(rc, 2, out + err)
        self.assertEqual((same.read_bytes(), other.read_bytes()), (b"tile 80011", b"something else"))
        self.assertRegex(out, r"skip .*grid1-80011\.tif")
        self.assertRegex(out, r"REFUSED .*grid2-run3-1-001\.mrc\s+.*exists with another sha1.*not overwritten")
        self.assertFalse([c for c in self.rclone_calls() if c[0] == "copyto" and "80011" in c[1]])
        self.assertTrue((self.root / "S2" / "grid1-80012.tif").exists())  # the raw log's good original, see below

    def test_log_and_box_disagree_refused(self):
        self.set_box(hash_override={"box:Lab/Raw/S2/grid1-80011.tif": "1" * 40})
        rc, out, _ = self.fetch(self.raw_log, "--prefix", "S2\\grid1-80011.tif")
        self.assertEqual(rc, 2)
        self.assertIn("the log and Box disagree", out)
        self.assertFalse((self.root / "S2").exists())
        self.assertFalse([c for c in self.rclone_calls() if c[0] == "copyto"])

    def test_box_without_sha1_or_missing_refused(self):
        self.set_box(hash_override={"box:Lab/Raw/S2/grid1-80011.tif": ""})
        (self.box / "Lab/Raw/S1/grid2-run3-1,mrc").unlink()
        rc, out, _ = self.fetch(self.raw_log, do=False)
        self.assertEqual(rc, 2)
        self.assertIn("no SHA-1", out)
        self.assertIn("not on Box at box:Lab/Raw/S1/grid2-run3-1,mrc", out)

    def test_bytes_garbled_in_transit_never_placed(self):
        self.set_box(garble=["box:Lab/Raw/S2/grid1-80011.tif"])
        rc, out, err = self.fetch(self.raw_log, "--prefix", "S2")
        self.assertEqual(rc, 2, out + err)
        self.assertFalse((self.root / "S2" / "grid1-80011.tif").exists())
        self.assertEqual(sorted(p.name for p in (self.root / "S2").iterdir()), ["grid1-80012.tif"])   # no temp left
        self.assertIn("the downloaded bytes have sha1", out)


LONG_REL = "L\\" + "a" * 120 + "\\" + "b" * 120 + "\\f.bin"     # under any temp root: well over 260 characters


def lp(p) -> str:
    return PG._long(p)


class LongPaths(FetchBase):
    """Paths over 260 characters (207 CryoAI rows are > 240) with Windows long paths OFF in the process: the
    long-path form is what makes the existence check, the temp file and the rename work."""

    def setUp(self):
        super().setUp()
        self.put_box("Lab/Raw/L/f.bin", b"long path bytes")
        self.raw_rows.append((LONG_REL, b"long path bytes", "box:Lab/Raw/L/f.bin"))
        self.write_logs()
        self.target = self.root / LONG_REL.replace("\\", os.sep)
        self.assertGreater(len(str(self.target)), 260)
        self.assertTrue(lp(self.target).startswith("\\\\?\\"))

    def names(self, folder) -> list:
        return sorted(os.listdir(lp(folder)))

    def test_long_fetch_succeeds_and_leaves_no_temp(self):
        rc, out, err = self.fetch(self.raw_log, "--prefix", "L")
        self.assertEqual(rc, 0, out + err)
        with open(lp(self.target), "rb") as f:
            self.assertEqual(f.read(), b"long path bytes")
        self.assertEqual(self.names(self.target.parent), ["f.bin"])

    def test_long_existing_different_target_refused(self):
        BF.makedirs(self.target.parent)
        with open(lp(self.target), "wb") as f:
            f.write(b"other bytes")
        rc, out, _ = self.fetch(self.raw_log, "--prefix", "L")
        self.assertEqual(rc, 2)
        self.assertIn("exists with another sha1", out)
        with open(lp(self.target), "rb") as f:
            self.assertEqual(f.read(), b"other bytes")
        self.assertEqual(self.names(self.target.parent), ["f.bin"])
        self.assertFalse([c for c in self.rclone_calls() if c[0] == "copyto"])

    def test_long_failed_download_leaves_no_part_file(self):
        self.set_box(garble=["box:Lab/Raw/L/f.bin"])
        rc, out, err = self.fetch(self.raw_log, "--prefix", "L")
        self.assertEqual(rc, 2, out + err)
        self.assertIn("the downloaded bytes have sha1", out)
        self.assertEqual(self.names(self.target.parent), [])

    def test_deep_dest_root_missing_parents(self):
        dest = self.tmp / ("d" * 100) / ("e" * 100)
        BF.makedirs(dest)
        rc, out, err = self.fetch(self.raw_log, "--prefix", "S1", "--prefix", "L", "--dest-root", dest)
        self.assertEqual(rc, 0, out + err)
        with open(lp(dest / LONG_REL.replace("\\", os.sep)), "rb") as f:
            self.assertEqual(f.read(), b"long path bytes")
        with open(lp(dest / "S1" / "raw" / "grid2-run3-1-001.mrc"), "rb") as f:
            self.assertEqual(f.read(), b"renamed raw bytes")


class TempFiles(FetchBase):
    def test_existing_temp_name_never_reused_or_removed(self):
        target = self.root / "S1" / "raw" / "grid2-run3-1-001.mrc"
        target.parent.mkdir(parents=True)
        other = target.with_name(f"{target.name}.{os.getpid()}.fetch_part")     # the name this process would use
        other.write_bytes(b"someone else's file")
        rc, out, _ = self.fetch(self.raw_log, "--prefix", "S1", do=False)
        self.assertEqual(rc, 0)
        self.assertIn("leftover temp files", out)
        self.assertIn(str(other), out)
        rc, out, _ = self.fetch(self.raw_log, "--prefix", "S1")
        self.assertEqual(rc, 2)
        self.assertIn("is already there (a leftover temp file?): not touched", out)
        self.assertEqual(other.read_bytes(), b"someone else's file")
        self.assertFalse(target.exists())
        self.assertFalse([c for c in self.rclone_calls() if c[0] == "copyto"])

    def test_rclone_partial_listed_never_removed(self):
        d = self.root / "S2"
        d.mkdir()
        (d / "grid1-80011.tif.a1b2.partial").write_bytes(b"half")
        rc, out, _ = self.fetch(self.raw_log, "--prefix", "S2", do=False)
        self.assertEqual(rc, 0, out)
        self.assertIn("grid1-80011.tif.a1b2.partial", out)
        rc, out, _ = self.fetch(self.raw_log, "--prefix", "S2")
        self.assertEqual(rc, 0, out)
        self.assertEqual((d / "grid1-80011.tif.a1b2.partial").read_bytes(), b"half")

    def test_non_box_remote_and_reserved_names_refused(self):
        self.raw_rows += [("S7\\x.txt", b"x", "gdrive:Lab/S7/x.txt"), ("S7\\NUL.txt", b"x", "box:Lab/S7/x.txt")]
        self.write_logs()
        rc, out, _ = self.fetch(self.raw_log, "--prefix", "S7", do=False)
        self.assertEqual(rc, 2)
        self.assertIn("'gdrive:Lab/S7/x.txt' is not a box: file path", out)
        self.assertIn("reserved Windows name (NUL.txt)", out)


class Known80012(FetchBase):
    def setUp(self):
        super().setUp()
        self.raw_rows = [r for r in self.raw_rows if "80012" not in r[0]]
        self.write_logs()

    def test_corrupt_copy_refused_and_control_fetches(self):
        """The raw log does not list 80012 (as on 2026-11-29): the processed row's sha1 matches its own Box copy,
        yet the lab raw folder holds another version -> refused, nothing written."""
        rc, out, err = self.fetch(self.proc_log, "--prefix", "S2\\grid1-80012.tif")
        self.assertEqual(rc, 2, out + err)
        self.assertIn("Box holds two different versions", out)
        self.assertIn(f"box:Lab/Raw/S2/grid1-80012.tif (sha1 {sha1(GOOD)[:12]}", out)
        self.assertFalse((self.root / "S2" / "grid1-80012.tif").exists())
        self.assertFalse([c for c in self.rclone_calls() if c[0] == "copyto"])
        # control: the same folder's processed montage and the raw log's 80011 fetch normally
        rc, out, err = self.fetch(self.proc_log, "--prefix", "S2\\montages")
        self.assertEqual(rc, 0, out + err)
        rc, out, err = self.fetch(self.raw_log, "--prefix", "S2")
        self.assertEqual(rc, 0, out + err)
        self.assertEqual((self.root / "S2" / "grid1-80011.tif").read_bytes(), b"tile 80011")
        self.assertFalse((self.root / "S2" / "grid1-80012.tif").exists())


class Resolved80012(FetchBase):
    def test_original_log_row_wins(self):
        """The raw (original) log lists 80012 with the good sha1: the processed log's fetch restores the original."""
        rc, out, err = self.fetch(self.proc_log, "--prefix", "S2\\grid1-80012.tif")
        self.assertEqual(rc, 0, out + err)
        self.assertIn("resolved to the original", out)
        self.assertEqual(sha1((self.root / "S2" / "grid1-80012.tif").read_bytes()), sha1(GOOD))
        self.assertEqual([c[1] for c in self.rclone_calls() if c[0] == "copyto"], ["box:Lab/Raw/S2/grid1-80012.tif"])

    def test_two_non_original_logs_disagree_refused(self):
        cfg = json.loads(Path(os.environ["CJ_FETCH_CONFIG"]).read_text(encoding="utf-8"))
        cfg["logs"][0]["original"] = False
        Path(os.environ["CJ_FETCH_CONFIG"]).write_text(json.dumps(cfg), encoding="utf-8")
        rc, out, _ = self.fetch(self.proc_log, "--prefix", "S2\\grid1-80012.tif")
        self.assertEqual(rc, 2)
        self.assertIn("the logs disagree", out)
        self.assertFalse((self.root / "S2").exists())


class Guard(FetchBase):
    def test_fetch_restore_problem(self):
        logged = {PG.rel_key("S2\\grid1-80011.tif")}
        ok = self.root / "S2" / "grid1-80011.tif"
        self.assertIsNone(PG.fetch_restore_problem(ok, self.root, "S2\\grid1-80011.tif", logged))
        self.assertIsNone(PG.fetch_restore_problem(ok, self.root, "s2/GRID1-80011.TIF", logged))  # case, separators
        self.assertIn("not a local_path in the deletion log",
                      PG.fetch_restore_problem(self.root / "S2" / "x.tif", self.root, "S2\\x.tif", logged))
        self.assertIn("'..'", PG.fetch_restore_problem(self.root / "x.tif", self.root, "S2\\..\\x.tif", logged))
        self.assertIn("not a relative path", PG.fetch_restore_problem(ok, self.root, "C:\\S2\\grid1-80011.tif", logged))
        self.assertIn("not the logged place",
                      PG.fetch_restore_problem(self.root / "other.tif", self.root, "S2\\grid1-80011.tif", logged))
        self.assertIn("space or a dot", PG.rel_problem("S2 \\x.tif"))
        ok.parent.mkdir()
        ok.write_bytes(b"x")
        self.assertIn("never overwrites", PG.fetch_restore_problem(ok, self.root, "S2\\grid1-80011.tif", logged))
        box = self.home / "Box"
        (box / "S2").mkdir(parents=True)
        self.assertIn("Box is never written",
                      PG.fetch_restore_problem(box / "S2" / "grid1-80011.tif", box, "S2\\grid1-80011.tif", logged))
        missing = self.tmp / "no_such_root"
        self.assertIn("must exist", PG.fetch_restore_problem(missing / "S2" / "grid1-80011.tif", missing,
                                                             "S2\\grid1-80011.tif", logged))
        # the normal guard is unchanged: the same place is still refused for everything else
        self.assertIsNotNone(PG.protected_problem(ok, (self.root,)))

    @unittest.skipUnless(os.name == "nt", "junctions are Windows only")
    def test_junction_out_of_the_root_refused(self):
        import subprocess
        outside = self.tmp / "outside"
        outside.mkdir()
        r = subprocess.run(["cmd", "/c", "mklink", "/J", str(self.root / "S2"), str(outside)], capture_output=True)
        if r.returncode:
            self.skipTest("mklink /J failed")
        logged = {PG.rel_key("S2\\grid1-80011.tif")}
        self.assertIn("not inside", PG.fetch_restore_problem(self.root / "S2" / "grid1-80011.tif", self.root,
                                                             "S2\\grid1-80011.tif", logged))

    def test_log_not_in_config_refused(self):
        stray = self.tmp / "stray.csv"
        stray.write_text(self.raw_log.read_text(encoding="utf-8"), encoding="utf-8")
        rc, _, err = self.fetch(stray, do=False)
        self.assertEqual(rc, 2)
        self.assertIn("is not a deletion log in the fetch config", err)

    def test_bad_rows_and_header(self):
        self.raw_log.write_text("deleted_at,local_path,bytes,sha1,box_copy\n"
                                f"x,..\\escape.txt,1,{'a' * 40},box:Lab/x\n"
                                f"x,ok.txt,1,{'a' * 40},box:Lab/../Proj/x\n", encoding="utf-8")
        rc, out, _ = self.fetch(self.raw_log, do=False)
        self.assertEqual(rc, 2)
        self.assertIn("local_path has an empty, '.' or '..' part", out)
        self.assertIn("is not a box: file path", out)
        self.raw_log.write_text("local_path,bytes,sha1\nx,1,2\n", encoding="utf-8")
        rc, _, err = self.fetch(self.raw_log, do=False)
        self.assertEqual(rc, 2)
        self.assertIn("no column box_copy", err)

    def test_box_root_not_configured_refused(self):
        self.put_box("Elsewhere/S9/f.txt", b"f")
        self.raw_rows.append(("S9\\f.txt", b"f", "box:Elsewhere/S9/f.txt"))
        self.write_logs()
        rc, out, _ = self.fetch(self.raw_log, "--prefix", "S9", do=False)
        self.assertEqual(rc, 2)
        self.assertIn("not under a configured box root", out)

    def test_dest_root(self):
        dest = self.tmp / "scratch"
        dest.mkdir()
        rc, out, err = self.fetch(self.raw_log, "--prefix", "S1", "--dest-root", dest)
        self.assertEqual(rc, 0, out + err)
        self.assertEqual((dest / "S1" / "raw" / "grid2-run3-1-001.mrc").read_bytes(), b"renamed raw bytes")
        self.assertFalse((self.root / "S1").exists())
        for bad in (self.lap / "x", self.cai / "x", F.REPO / "x"):
            rc, _, err = self.fetch(self.raw_log, "--dest-root", bad, do=False)
            self.assertEqual(rc, 2, bad)
            self.assertIn("refused: --dest-root", err)

    def test_prefix_whole_parts(self):
        rows = BF.read_log(self.raw_log)
        self.assertEqual([r["rel"] for r in BF.select(rows, ["S2"])], ["S2\\grid1-80011.tif", "S2\\grid1-80012.tif"])
        self.assertEqual(BF.select(rows, ["S"]), [])
        self.assertEqual(len(BF.select(rows, [])), 3)

    def test_only_read_verbs(self):
        with self.assertRaises(ValueError):
            BF.rclone(["rclone"], "delete", "box:Lab/x")
        self.assertEqual(BF.ALLOWED_VERBS, ("lsjson", "copyto"))


if __name__ == "__main__":
    unittest.main()
