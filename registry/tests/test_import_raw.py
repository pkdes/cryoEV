"""Raw imaging import (2026-11-05): grid fields from imaged_grids_master.csv, session acquisition summary from the
raw .mdoc/.idoc (canonical cryoem_core parse_metadata), image montage / source_file, the `YYYYMMDD-N` grid fix.

- Synthetic tree with known answers: a MontSection, an atlas and a 2,600x search map that would change the
  defocus / mag answers if counted (controls); the excluded session's mdoc is never parsed; the processing tree
  and the parser folder are unchanged afterwards; the per-file cache re-parses only a changed file.
- A temp copy of the real registry (skipped when not present): 20260827-2 tiles all get their grid; grids match
  master rows read here with csv; 20261027 instrument / mag / px / defocus match an independent regex read of
  the raw .mdoc (no parse_metadata); nothing removed or changed in any existing record (all differences reported
  at once, short allowlist); sessions without raw keep their last line's acquisition fields; the mdoc cache keeps
  every entry; re-import adds 0; the page builds.
- Raw gone (round 18, #104, RawGone): raw moved off -> fields carried; raw back -> recomputed, gap cleared; upload
  session's top-level fields kept; cache entries of a session without raw kept (control: an emptied carry list
  loses the fields; a file gone from a raw folder that is read is dropped from the cache).
  Real sample labels and scope names are read from the workspace at test time, never written here.
"""
import contextlib
import csv
import hashlib
import io
import json
import os
import re
import shutil
import statistics
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path

REG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REG.parent))                   # the repo root: `from registry import ...`
from registry import history_page as hp  # noqa: E402
from registry import importers  # noqa: E402
from registry import store as registry  # noqa: E402
from registry import validate  # noqa: E402

PARSER = importers.load_metadata_parser()
PROC = importers.PROCESSING
LAPTOP = importers.find_sibling("CryoAI-laptop")
REAL_REG = LAPTOP / "registry" if LAPTOP else None
SCOPE = "Scope 0000 at Example Lab"
RAW = importers.RAW_DIR


def w(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def header(day="02-Jan-99"):
    return (f"PixelSpacing = 7.362\nVoltage = 200\nImageSize = 2880 2046\nMontage = 1\n\n"
            f"[T = SerialEM: {SCOPE}                   {day}  07:00:00    ]\n\n"
            "[T =     Tilt axis angle = 0.0, binning = 2  spot = 5  camera = 0]\n\n")


def zsec(n, mag, px, defocus, dose, t, target=-3, binning=2, tag="ZValue"):
    return (f"[{tag} = {n}]\nMagnification = {mag}\nPixelSpacing = {px}\nDefocus = {defocus}\nExposureDose = {dose}\n"
            f"TargetDefocus = {target}\nBinning = {binning}\nDateTime = 02-Jan-2099  {t}\n\n")


def tree_digest(root):
    h = hashlib.md5()
    for p in sorted(Path(root).rglob("*")):
        h.update(str(p.relative_to(root)).encode())
        if p.is_file():
            h.update(p.read_bytes())
            h.update(str(p.stat().st_mtime_ns).encode())
    return h.hexdigest()


def build_proc(proc):
    w(proc / "imaged_grids_master.csv",
      "session_date,session_grid,inventory_id,sample_label,project,prep_date,grid_type,replicate,glow_discharge,"
      "storage,n_montages,key_source,flags,notes\n"
      '2099-01-01,1,9901,Sample A,PRJ,2098-12-30,Type X,2,"25 mA, 45 s",box 1 / slot 1,3,'
      "20990101/1. Notes + reports/sample_key.csv,,first look\n"
      "2099-01-01,5,9905,Sample E,,bad date,Type Y,1,,box 2,4,20990101-2/1. Notes + reports/sample_key.csv,"
      "check id,second session\n"
      "2099-01-05,2,9901,Sample A (renamed later),PRJ,2098-12-30,Type X,2,,box 3 / slot 2,10,20990105/sample_key.csv,,re-image\n"
      "2026-10-12,3,9912,Excluded,,,,,,,1,20261012/x.csv,,\n")
    w(proc / "20990101/1. Notes + reports/sample_key.csv", "#,Label\n1,Sample A\n")
    w(proc / "20990101/5. Model + labeling/model_input_MANIFEST.csv",
      "output_name,source_file,grid,montage,nm_per_px\ntile_a.png,grid1_1_r0c0_t00.jpg,1,grid1_1,1.4\n")
    s2 = proc / "20990101-2"
    w(s2 / "1. Notes + reports/sample_key.csv", "#,Label\n5,Sample E\n")
    w(s2 / "5. Model + labeling/model_input_MANIFEST.csv",
      "output_name,source_file,grid,montage,nm_per_px\n"
      "e1.png,grid5_1_r0c0_t00.jpg,5,grid5_1,0.67\ne2.png,grid5_1_r0c1_t01.jpg,5,grid5_1,0.67\n")
    raw = s2 / RAW
    # idoc: 2 images at 45k (target -2)
    w(raw / "grid5/grid5-area1.idoc",
      header().replace("7.362", "6.674") + "".join(
          zsec(0, 45000, 6.674, d, 16.0, t, target=-2, tag="Image").replace("[Image = 0]", f"[Image = grid5-area1000{i}.tif]")
          for i, (d, t) in enumerate([(-8.0, "07:00:00"), (-4.0, "07:00:10")])))
    # mdoc montage: 3 images at 11k + a MontSection whose -50 must not count
    w(raw / "grid5-pos1.mrc.mdoc",
      header() + zsec(0, 11000, 7.362, -5.0, 3.6, "07:10:00") + zsec(1, 11000, 7.362, -3.0, 3.6, "07:10:05")
      + zsec(2, 11000, 7.362, -2.0, 3.6, "08:00:00") + zsec(0, 11000, 7.362, -50.0, 3.6, "07:10:00", tag="MontSection"))
    # atlas (counts for dates/scope only) and a dose-0 search map (defocus -100: left out of the stats)
    w(raw / "grid5-atlas.mrc.mdoc", header() + zsec(0, 210, 2739.6, 0.0, 0.0, "06:50:00", binning=4))
    w(raw / "grid5-search.mrc.mdoc", header() + zsec(0, 2600, 30.1, -100.0, 0.0, "06:55:00"))
    w(proc / "20261012" / RAW / "never.mrc.mdoc", header() + zsec(0, 11000, 7.0, -1.0, 1.0, "07:00:00"))


SERIAL = "0000"              # the synthetic scope's serial (SCOPE above)


def cache_text_without_sigs(text):
    """The mdoc cache as text with every files[*].sig removed. A sig is [st_mtime_ns, st_size]: an mtime_ns ending
    0000 is ~1% per file, which made a plain substring test for the serial fail in a few percent of runs
    (2026-11-06). Everything else (summaries, paths, hashes) is still checked as a plain substring."""
    d = json.loads(text)
    for e in (d.get("files") or {}).values():
        e.pop("sig", None)
    return json.dumps(d)


def leaks(token, text):
    return token in text


class CountingParser:
    def __init__(self):
        self.paths = []

    def __call__(self, path):
        self.paths.append(path)
        return PARSER(path)


@unittest.skipUnless(PARSER, "canonical parser cryoem_core/metadata.py not found")
class SyntheticRaw(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        t = Path(cls.tmp.name)
        cls.proc, cls.root = t / "proc", t / "registry"
        (t / "CryoAI-laptop").mkdir()
        (t / "CryoAI" / "training images").mkdir(parents=True)
        (t / "CryoAI" / "training outputs").mkdir(parents=True)
        cls.lap, cls.cache = t / "CryoAI-laptop", t / "CryoAI"
        build_proc(cls.proc)
        cls.before = tree_digest(cls.proc)
        cls.parser = CountingParser()
        cls.res = importers.run(cls.root, laptop=cls.lap, cache=cls.cache, processing=cls.proc, parser=cls.parser)
        cls.after = tree_digest(cls.proc)
        cls.cur = registry.current(root=cls.root)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def imp(self, parser):
        return importers.Importer(self.root, laptop=self.lap, cache=self.cache, processing=self.proc, parser=parser).scan()

    def test_processing_tree_read_only(self):
        self.assertEqual(self.before, self.after)
        self.assertFalse(list(self.proc.rglob("__pycache__")))

    def test_excluded_session_never_parsed(self):
        self.assertEqual(len(self.parser.paths), 4)
        self.assertFalse([p for p in self.parser.paths if "20261012" in p])
        self.assertNotIn("9912", self.cur)
        self.assertNotIn("20261012", json.dumps(self.cur))

    def test_session_acquisition_known_answers(self):
        s = self.cur["20990101-2"]
        self.assertEqual(s["instrument"], "Scope")                      # model only: no serial, no site
        cache = (self.root / importers.MDOC_CACHE).read_text(encoding="utf-8")
        for t in (SERIAL, "Example Lab"):
            self.assertFalse(leaks(t, json.dumps(s)), t)
            self.assertFalse(leaks(t, cache_text_without_sigs(cache)), t)
        self.assertEqual((s["n_imaging"], s["n_other"], s["other_magnification"]), (2, 1, [2600]))
        self.assertEqual(s["magnification"], [11000, 45000])            # 210 (atlas) and 2600 (search) left out
        self.assertEqual(s["pixel_size_a"], [6.674, 7.362])
        # defocus of the 5 imaging images: -8 -5 -4 -3 -2; MontSection -50 and search -100 would change min
        self.assertEqual(s["defocus_um"], {"min": -8.0, "median": -4.0, "max": -2.0})
        self.assertEqual(s["target_defocus_um"], [-3, -2])
        self.assertEqual(s["dose"], {"min": 3.6, "median": 3.6, "max": 16.0})
        self.assertEqual((s["voltage_kv"], s["binning"]), ([200], [2]))  # atlas binning 4 left out
        self.assertEqual(s["acq_dates"], {"first": "2099-01-02T06:50:00", "last": "2099-01-02T08:00:00"})
        self.assertEqual(s["n_mdoc"], 4)
        self.assertNotIn("acquisition_gap", s)
        self.assertEqual(s["sample_labels"], {"5": "Sample E"})
        self.assertEqual(s["local_folder"], "proc/20990101-2")
        self.assertEqual(s["session_grids"], {"5": "9905"})
        self.assertEqual(self.cur["20990101"]["session_grids"], {"1": "9901"})   # -2's slot belongs to -2 only

    def test_leak_check_control(self):
        """Control for the leak test above: it still sees the serial where it is a word (the raw header, a record
        field) and ignores the same digits inside a longer number such as a cache mtime_ns."""
        self.assertTrue(leaks(SERIAL, SCOPE))
        for bad in ("SN0000", "Scope0000", "0000.mdoc", "Glacios 0000.0"):     # must-catch, record side
            self.assertTrue(leaks(SERIAL, json.dumps({"instrument": bad})), bad)
            self.assertTrue(leaks(SERIAL, cache_text_without_sigs(json.dumps({"files": {"a": {"sig": [1, 2], "s": bad}}}))), bad)
        sig_only = json.dumps({"files": {"a": {"sig": [1793999666509720000, 10000], "s": {"instrument": "Scope"}}}})
        self.assertTrue(leaks(SERIAL, sig_only))                                 # raw text would flake ...
        self.assertFalse(leaks(SERIAL, cache_text_without_sigs(sig_only)))       # ... the stripped cache does not
        self.assertTrue(leaks(SERIAL, json.dumps({"instrument": "Scope 0000"})))
        self.assertTrue(leaks("Example Lab", SCOPE))

    def test_session_gaps(self):
        self.assertIn("no `2. Raw images/` folder", self.cur["20990101"]["acquisition_gap"])
        self.assertEqual(self.cur["20990101"]["sample_labels"], {"1": "Sample A"})
        self.assertIn("no local session folder", self.cur["20990105"]["acquisition_gap"])
        self.assertNotIn("local_folder", self.cur["20990105"])

    def test_grid_fields(self):
        g = self.cur["9901"]
        self.assertEqual((g["sample_label"], g["project"], g["prep_date"], g["grid_type"], g["replicate"]),
                         ("Sample A", "PRJ", "2098-12-30", "Type X", 2))   # prep fields: earliest session's
        self.assertEqual((g["glow_discharge"], g["storage"], g["n_montages"]), ("25 mA, 45 s", "box 3 / slot 2", 13))
        # storage: the latest session's (where the grid is now)
        self.assertEqual(g["notes"], "20990101: first look; 20990105: re-image")
        self.assertNotIn("flags", g)
        e = self.cur["9905"]
        self.assertEqual((e["notes"], e["flags"], e["n_montages"]), ("second session", "check id", 4))
        self.assertNotIn("prep_date", e)                                 # "bad date" is not written

    def test_second_session_grid_fix_and_manifest_fields(self):
        for k in ("20990101-2__e1_png", "20990101-2__e2_png"):
            self.assertEqual(self.cur[k]["grid"], "9905")
            self.assertEqual(self.cur[k]["montage"], "grid5_1")
        a = self.cur["20990101__tile_a_png"]
        self.assertEqual((a["grid"], a["montage"], a["source_file"]), ("9901", "grid1_1", "grid1_1_r0c0_t00.jpg"))

    def test_control_date_key_alone_misses_second_session(self):
        """The bug's mechanism: the master keys rows by date, so (folder, slot) needs key_source."""
        self.assertEqual(validate.master_folder("20990101", "20990101-2/1. Notes + reports/sample_key.csv"), "20990101-2")
        self.assertEqual(validate.master_folder("20990101", "20990101/x.csv + 20990101/y.csv"), "20990101")
        self.assertEqual(validate.master_folder("20990101", "20990102-2/x.csv"), "20990101")   # other day: ignored

    def test_cache_parses_only_changed_files(self):
        self.assertTrue((self.root / importers.MDOC_CACHE).is_file())
        p2 = CountingParser()
        imp = self.imp(p2)
        self.assertEqual((p2.paths, imp.mdoc_cache.hits), ([], 4))
        self.assertEqual(sum(imp.write(dry_run=True).values()), 0)          # same records from the cache
        f = self.proc / "20990101-2" / RAW / "grid5-search.mrc.mdoc"
        try:
            f.write_text(f.read_text(encoding="utf-8") + "\n", encoding="utf-8")
            p3 = CountingParser()
            self.imp(p3)
            self.assertEqual([Path(x).name for x in p3.paths], ["grid5-search.mrc.mdoc"])
        finally:
            f.write_text(f.read_text(encoding="utf-8")[:-1], encoding="utf-8")
        cache_file = self.root / importers.MDOC_CACHE
        self.assertEqual(json.loads(cache_file.read_text(encoding="utf-8"))["parser_sha256"],
                         importers.sha256_file(importers.parser_path(self.proc)))
        other = importers.MdocCache(cache_file, "0" * 64)                 # parser changed: everything re-parsed
        self.assertEqual((other.files, other.dirty), ({}, True))

    def test_reimport_adds_nothing(self):
        res = importers.run(self.root, laptop=self.lap, cache=self.cache, processing=self.proc, parser=CountingParser())
        self.assertEqual(sum(res["appended"].values()), 0, res["appended"])

    def test_records_validate(self):
        sch = registry.schemas()
        for r in self.cur.values():
            self.assertEqual(validate.check_record(r, sch), [], r["id"])


@unittest.skipUnless(PARSER, "canonical parser cryoem_core/metadata.py not found")
class RawGone(unittest.TestCase):
    """Round 18 (#104): raw moved off the machine -> the session keeps its last line's acquisition fields; raw back ->
    recomputed, gap cleared. The mdoc cache keeps the entries of a session whose raw is gone. 20990101 gets a raw
    .mdoc of its own here, so one session's raw is still read (the cache is rewritten) while the other's is gone."""
    SID = "20990101-2"
    UPLOAD = "20990105"                     # no local folder: its line is the portal's (top-level acquisition)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        t = Path(self.tmp.name)
        self.proc, self.root = t / "proc", t / "registry"
        for d in ("CryoAI-laptop", "CryoAI/training images", "CryoAI/training outputs"):
            (t / d).mkdir(parents=True)
        self.kw = dict(laptop=t / "CryoAI-laptop", cache=t / "CryoAI", processing=self.proc)
        build_proc(self.proc)
        self.other = self.proc / "20990101" / RAW / "grid1-pos1.mrc.mdoc"
        w(self.other, header() + zsec(0, 11000, 7.362, -4.0, 3.6, "09:00:00"))
        registry.append({"schema": "session/1", "id": self.UPLOAD, "date": "2099-01-05", "status": "processed",
                         "instrument": "Glacios", "magnification": [11000], "pixel_size_a": [7.362], "n_mdoc": 20,
                         "conversions": [{"id": f"{self.UPLOAD}_a1b2c3", "uploaded_by": "adv", "grids": [2],
                                          "n_tiles": 3}],
                         "recorded_by": "portal/upload_sessions.py"}, self.root)
        self.run_import()
        self.first = registry.current(root=self.root)
        self.raw = self.proc / self.SID / RAW

    def tearDown(self):
        self.tmp.cleanup()

    def run_import(self):
        return importers.run(self.root, parser=CountingParser(), **self.kw)

    def session(self, sid=None):
        return registry.current("session", self.root)[sid or self.SID]

    def cache_keys(self):
        return set(json.loads((self.root / importers.MDOC_CACHE).read_text(encoding="utf-8"))["files"])

    def move_raw_off(self):
        self.raw.rename(self.raw.with_name("raw moved to Box"))

    def test_raw_removed_carried_then_restored_recomputed(self):
        s1 = self.first[self.SID]
        self.assertEqual((s1["n_mdoc"], s1["defocus_um"]["max"]), (4, -2.0))
        self.assertNotIn("acquisition_gap", s1)
        self.move_raw_off()
        self.assertEqual(self.run_import()["appended"]["session"], 1)       # only the gap note is new
        s2 = self.session()
        for k in importers.ACQ_KEYS:
            self.assertEqual(s2.get(k), s1.get(k), k)
        self.assertIn("no `2. Raw images/` folder", s2["acquisition_gap"])
        self.assertIn(importers.ACQ_CARRIED, s2["acquisition_gap"])
        self.assertEqual(sum(self.run_import()["appended"].values()), 0)   # rerun: nothing new
        # raw back, with one value changed: recomputed from the raw, not carried, and no gap
        self.raw.with_name("raw moved to Box").rename(self.raw)
        f = self.raw / "grid5-pos1.mrc.mdoc"
        f.write_text(f.read_text(encoding="utf-8").replace("Defocus = -2.0", "Defocus = -1.0"), encoding="utf-8")
        imp = importers.Importer(self.root, parser=CountingParser(), **self.kw).scan()
        imp.write(dry_run=True)
        removed, changed, blocking = imp.field_diff()             # the register guard's view: a gap clearing is fine
        self.assertEqual([(e, i, k) for e, i, k, _, _ in removed], [("session", self.SID, "acquisition_gap")])
        self.assertEqual(blocking, [])
        self.assertIn(("session", self.SID, "defocus_um"), [(e, i, k) for e, i, k, _, _ in changed])
        self.run_import()
        s3 = self.session()
        self.assertNotIn("acquisition_gap", s3)
        self.assertEqual((s3["n_mdoc"], s3["defocus_um"]["max"], s3["instrument"]), (4, -1.0, "Scope"))

    def test_every_file_unreadable_is_carried(self):
        """Raw there but no file parses (cache miss): nothing was read, so the last line's values stay (control: one
        readable file -> recomputed from it, no carry)."""
        s1 = self.first[self.SID]

        def broken(path):
            if self.SID in path:
                raise ValueError("unreadable")
            return PARSER(path)
        (self.root / importers.MDOC_CACHE).unlink()
        importers.run(self.root, parser=broken, **self.kw)
        s2 = self.session()
        for k in importers.ACQ_KEYS:
            self.assertEqual(s2.get(k), s1.get(k), k)
        self.assertIn("all 4 .mdoc/.idoc files unreadable", s2["acquisition_gap"])
        self.assertIn(importers.ACQ_CARRIED, s2["acquisition_gap"])

        def one_readable(path):
            if self.SID in path and "pos1" not in path:
                raise ValueError("unreadable")
            return PARSER(path)
        (self.root / importers.MDOC_CACHE).unlink()
        importers.run(self.root, parser=one_readable, **self.kw)
        s3 = self.session()
        self.assertEqual((s3["n_imaging"], s3["magnification"]), (1, [11000]))        # from grid5-pos1 alone
        self.assertNotIn(importers.ACQ_CARRIED, s3["acquisition_gap"])

    def test_control_without_carry_fields_are_lost(self):
        """The check above can see a loss: with the carry list emptied the same move drops the fields."""
        self.move_raw_off()
        with mock.patch.object(importers, "ACQ_KEYS", ()):
            self.run_import()
        s = self.session()
        self.assertFalse([k for k in importers.ACQ_KEYS if k in s])
        self.assertNotIn(importers.ACQ_CARRIED, s["acquisition_gap"])

    def test_upload_session_top_level_kept(self):
        s = self.session(self.UPLOAD)
        self.assertEqual((s["instrument"], s["magnification"], s["pixel_size_a"], s["n_mdoc"]),
                         ("Glacios", [11000], [7.362], 20))
        self.assertEqual(s["conversions"][0]["id"], f"{self.UPLOAD}_a1b2c3")
        self.assertIn("no local session folder", s["acquisition_gap"])
        self.assertIn(importers.ACQ_CARRIED, s["acquisition_gap"])

    def test_mdoc_cache_keeps_sessions_without_raw(self):
        before = self.cache_keys()
        self.assertEqual(len([k for k in before if k.startswith(self.SID + "/")]), 4)
        self.move_raw_off()
        w(self.other, self.other.read_text(encoding="utf-8") + "\n")         # a changed file: the cache is rewritten
        imp = importers.Importer(self.root, parser=CountingParser(), **self.kw).scan()
        self.assertEqual(imp.mdoc_cache.parsed, 1)
        imp.write()
        self.assertEqual(self.cache_keys(), before)                          # 20990101-2's 4 entries kept
        # control: a file gone from a raw folder that IS read is dropped
        self.other.unlink()
        w(self.other.with_name("grid1-pos2.mrc.mdoc"), header() + zsec(0, 11000, 7.362, -4.0, 3.6, "09:30:00"))
        self.run_import()
        after = self.cache_keys()
        self.assertNotIn(self.other.relative_to(self.proc).as_posix(), after)
        self.assertEqual(after - before, {"20990101/" + RAW + "/grid1-pos2.mrc.mdoc"})


EXPORT, EXPORT_PARENT = "roboflow - 20990101 synth v1", "roboflow - 20990101 synth v0"


def build_export(cache, coco=True, extras=True, splits=("train", "valid"), report=True, split_csv=True):
    """A training export in <cache>/training images: COCO train / valid (2 + 1 images; tile_a_png is a registered
    legacy image, e1/e2 are not), SPLIT_REPORT.md (derived_from) and split_assignment.csv (split_file). coco / extras
    False leave all COCO / both extra files out; splits, report, split_csv leave out single parts."""
    d = cache / "training images" / EXPORT
    d.mkdir(parents=True, exist_ok=True)
    if coco:
        for split, names in (("train", ["e1_png.rf.0a.jpg", "tile_a_png.rf.0b.jpg"]), ("valid", ["e2_png.rf.0c.jpg"])):
            if split not in splits:
                continue
            w(d / split / "_annotations.coco.json", json.dumps(
                {"images": [{"id": i, "file_name": n} for i, n in enumerate(names)],
                 "annotations": [{"id": 0, "image_id": 0, "category_id": 1}],
                 "categories": [{"id": 0, "name": "evs", "supercategory": "none"},
                                {"id": 1, "name": "ev", "supercategory": "evs"}]}))
    if extras and report:
        w(d / "SPLIT_REPORT.md", f"# split\nSource: `{EXPORT_PARENT}`\n")
    if extras and split_csv:
        w(d / "split_assignment.csv", "image,batch,split\ne1.png,20990101-2 x,train\ntile_a.png,20990101 x,train\n"
                                      "e2.png,20990101-2 x,valid\n")
    return d


def strip_meta(recs):
    return {i: {k: v for k, v in r.items() if k not in importers.META} for i, r in recs.items()}


def files_digest(root, sub="lists"):
    """{registry-relative path: bytes} of every file under <root>/<sub> (the image lists)."""
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted((Path(root) / sub).rglob("*"))
            if p.is_file()}


@unittest.skipUnless(PARSER, "canonical parser cryoem_core/metadata.py not found")
class FolderGone(unittest.TestCase):
    """Round 19 (#112): a whole session folder moved off this machine (session still in the master), or a training
    export folder left empty. The lines keep their last values + folder_gap; nothing is removed or changed except the
    flag (and the round-18 acquisition note); the folder back -> every record, list and the mdoc cache as if it
    never left. Image lists: a missing / different list of a kept record is reported, never rewritten.
    Controls: all folders present -> 0 diff; the carry switched off -> the same move removes fields (the check sees
    a loss); a list the import can rebuild is repaired, not reported."""
    SID = "20990101-2"

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        t = Path(self.tmp.name)
        self.proc, self.root, self.box = t / "proc", t / "registry", t / "moved to Box"
        for d in ("CryoAI-laptop", "CryoAI/training images", "CryoAI/training outputs", "moved to Box"):
            (t / d).mkdir(parents=True)
        self.lap, self.cache = t / "CryoAI-laptop", t / "CryoAI"
        self.kw = dict(laptop=self.lap, cache=self.cache, processing=self.proc)
        build_proc(self.proc)
        w(self.proc / "20990101" / RAW / "grid1-pos1.mrc.mdoc", header() + zsec(0, 11000, 7.362, -4.0, 3.6, "09:00:00"))
        # a legacy (tracked) image whose session / grid only its MANIFEST row gives
        w(self.lap / "tracking" / "v2" / "prelipo_tracking.csv", "stem,session_date,grid_id,grid\ntile_a_png,,,\n")
        self.export_dir = build_export(self.cache)
        res = self.run_import()
        self.assertFalse(res["refused"], res["refused"])
        self.first = registry.current(root=self.root)
        self.first_files = files_digest(self.root) | {"cache": (self.root / importers.MDOC_CACHE).read_bytes()}
        self.list_rel = self.first[EXPORT]["image_list"]["file"]

    def tearDown(self):
        self.tmp.cleanup()

    def run_import(self):
        return importers.run(self.root, parser=CountingParser(), **self.kw)

    def dry(self):
        imp = importers.Importer(self.root, parser=CountingParser(), **self.kw).scan()
        appended = imp.write(dry_run=True)
        return imp, appended

    def files_now(self):
        return files_digest(self.root) | {"cache": (self.root / importers.MDOC_CACHE).read_bytes()}

    def move_off(self, sid):
        (self.proc / sid).rename(self.box / sid)

    def move_back(self, sid):
        (self.box / sid).rename(self.proc / sid)

    def empty_export(self):
        for p in list(self.export_dir.iterdir()):
            shutil.rmtree(p) if p.is_dir() else p.unlink()

    def test_fixture_has_what_a_move_would_lose(self):
        s, e, im = self.first[self.SID], self.first[EXPORT], self.first["tile_a_png"]
        self.assertEqual((s["status"], s["date_basis"], s["local_folder"], s["sample_labels"]),
                         ("processed", "folder", f"proc/{self.SID}", {"5": "Sample E"}))
        self.assertNotIn("acquisition_gap", s)
        self.assertEqual((e["derived_from"], e["split_file"], e["not_listed"]),
                         (EXPORT_PARENT, "split_assignment.csv", {"not_in_registry": 2}))
        self.assertEqual(e["image_list"]["method"], "export COCO split folders")
        self.assertEqual((im["session"], im["grid"], im["session_date_basis"], im["session_grid"]),
                         ("20990101", "9901", "folder", "1"))
        self.assertIn(f"{self.SID}__e1_png", self.first)
        self.assertIn(self.list_rel, self.first_files)

    def test_control_all_present_zero_diff(self):
        imp, appended = self.dry()
        self.assertEqual(sum(appended.values()), 0, appended)
        self.assertEqual(imp.field_diff(), ([], [], []))
        self.assertEqual(imp.list_problems(), [])

    def test_session_folder_gone_then_back(self):
        self.move_off(self.SID)
        imp, appended = self.dry()
        removed, changed, blocking = imp.field_diff()
        self.assertEqual((removed, changed), ([], []))
        self.assertEqual(dict(appended), {"session": 1})                    # the session line only: the flag
        self.run_import()
        cur = registry.current(root=self.root)
        s, s1 = cur[self.SID], self.first[self.SID]
        for k in importers.FOLDER_KEYS + importers.ACQ_KEYS:
            self.assertEqual(s.get(k), s1.get(k), k)
        self.assertEqual(s[importers.FOLDER_GAP], importers.GAP_SESSION)
        self.assertIn(importers.ACQ_CARRIED, s["acquisition_gap"])           # round 18's note, as before
        added = {k for k in s if k not in s1} - set(importers.META)
        self.assertEqual(added, {importers.FOLDER_GAP, "acquisition_gap"})
        others = strip_meta({i: r for i, r in cur.items() if i != self.SID})
        self.assertEqual(others, strip_meta({i: r for i, r in self.first.items() if i != self.SID}))   # images too
        self.assertEqual(self.files_now(), self.first_files)                 # lists and mdoc cache untouched
        self.assertEqual(sum(self.run_import()["appended"].values()), 0)     # rerun: nothing new
        self.move_back(self.SID)
        imp, _ = self.dry()
        removed, changed, blocking = imp.field_diff()
        self.assertEqual(sorted(k for _, i, k, _, _ in removed), ["acquisition_gap", importers.FOLDER_GAP])
        self.assertEqual((changed, blocking), ([], []))                     # register --do accepts the restore
        self.run_import()
        self.assertEqual(strip_meta(registry.current(root=self.root)), strip_meta(self.first))
        self.assertEqual(self.files_now(), self.first_files)

    def test_control_without_carry_session_fields_are_lost(self):
        """The check above sees a loss: with carry_folder switched off the same move removes / changes fields."""
        self.move_off(self.SID)
        with mock.patch.object(importers.Importer, "carry_folder", staticmethod(lambda rec, old: rec)):
            imp, _ = self.dry()
        removed, changed, blocking = imp.field_diff()
        self.assertEqual({k for _, i, k, _, _ in removed if i == self.SID}, {"local_folder", "sample_labels"})
        self.assertEqual({k for _, i, k, _, _ in changed if i == self.SID}, {"status", "date_basis"})
        self.assertTrue(blocking)

    def test_legacy_image_fields_from_manifest_kept(self):
        self.move_off("20990101")
        imp, appended = self.dry()
        self.assertEqual(imp.field_diff()[:2], ([], []))
        self.assertFalse(imp.refused, imp.refused)
        self.assertEqual(dict(appended), {"session": 1, "image": 1})
        self.run_import()
        im = registry.current("image", self.root)["tile_a_png"]
        self.assertEqual(im.pop(importers.FOLDER_GAP), importers.GAP_IMAGE)
        self.assertEqual(strip_meta({"x": im}), strip_meta({"x": self.first["tile_a_png"]}))
        self.move_back("20990101")
        self.run_import()
        self.assertEqual(strip_meta(registry.current(root=self.root)), strip_meta(self.first))
        # control: without carry_image the image would arrive without its session (refused, never written)
        self.move_off("20990101")
        with mock.patch.object(importers.Importer, "carry_image", staticmethod(lambda rec, old: rec)):
            imp, _ = self.dry()
        self.assertIn("image: existing key arrives with a different session", imp.refused)

    def export_kept_then_back(self, parts, reason):
        """Export folder rebuilt with only `parts` (build_export kwargs): its line kept whole + folder_gap naming
        `reason`, no list rewritten, 0 removed / changed; rebuilt whole: identical to the first import."""
        self.empty_export()
        build_export(self.cache, **parts)
        list_path = self.root / self.list_rel
        mtime = list_path.stat().st_mtime_ns
        imp, appended = self.dry()
        self.assertEqual(imp.field_diff()[:2], ([], []))
        self.assertEqual(dict(appended), {"roboflow_export": 1})               # the flag; no list file
        self.assertNotIn(self.list_rel, imp.lists)
        self.run_import()
        e = registry.current("roboflow_export", self.root)[EXPORT]
        self.assertEqual(e.pop(importers.FOLDER_GAP), importers.folder_gap_text("export folder", [reason]))
        self.assertEqual(strip_meta({"x": e}), strip_meta({"x": self.first[EXPORT]}))
        self.assertEqual((self.files_now(), list_path.stat().st_mtime_ns), (self.first_files, mtime))
        self.assertEqual(sum(self.run_import()["appended"].values()), 0)
        self.empty_export()
        build_export(self.cache)                                               # back
        self.run_import()
        self.assertEqual(strip_meta(registry.current(root=self.root)), strip_meta(self.first))
        self.assertEqual(self.files_now(), self.first_files)

    def test_export_partial_loss_kept_whole_then_back(self):
        """QC round 19: one split's COCO gone (train kept) / the split file gone (COCO kept). d7186f0 rebuilt the
        record from what was left: counts / list / not_listed changed, the list tsv rewritten 3 -> 2 rows."""
        for what, parts, reason in (
                ("valid COCO missing", {"splits": ("train",)}, "COCO missing for split valid"),
                ("split file missing", {"split_csv": False}, "split_assignment.csv missing"),
                ("SPLIT_REPORT missing", {"report": False}, "SPLIT_REPORT.md missing (derived_from)")):
            with self.subTest(what):
                self.export_kept_then_back(parts, reason)

    def test_control_registered_images_change_not_listed_not_a_loss(self):
        """Every split's COCO here: not_listed / counts_listed follow the registry (an image registered later), they
        are no reason to keep the old record."""
        registry.append({"schema": "image/1", "id": "e1_png", "session": None, "grid": None}, self.root)
        imp, appended = self.dry()
        self.assertNotIn(EXPORT, imp.kept_exports)
        e = imp.replaced[EXPORT][1]
        self.assertEqual((e["not_listed"], e["counts_listed"]), ({"not_in_registry": 1}, {"train": 2}))
        self.assertNotIn(importers.FOLDER_GAP, e)

    def test_kept_export_reason_says_what_was_lost(self):
        """A placeholder (no COCO ever) whose tracking/v2 list went `unread`: kept, and the reason says tracking, not
        'no COCO' (QC round 19)."""
        imp = importers.Importer(self.root, parser=CountingParser(), **self.kw)
        old = {"schema": "roboflow_export/1", "id": "roboflow - ph", "path": "p", "counts": {}, "classes": [],
               "image_list": {"file": "lists/exports/ph.tsv", "sha256": "0" * 64, "method": "tracking/v2 x", "n": 1}}
        imp._cur_exports = {"roboflow - ph": old}
        new = {"id": "roboflow - ph", "path": "p", "counts": {}, "classes": [], "image_list": None,
               "image_list_gap": "unread"}
        kept = imp.kept_export("roboflow - ph", new)
        self.assertEqual(kept[importers.FOLDER_GAP],
                         importers.folder_gap_text("export folder", ["tracking/v2 no longer lists its images"]))
        self.assertIsNone(imp.kept_export("roboflow - ph", dict(old)))          # control: nothing lost -> None

    def test_export_folder_emptied_kept_whole_then_back(self):
        for what, (coco, extras), reason in (
                ("emptied", (False, False), "COCO missing for split train, valid; SPLIT_REPORT.md missing "
                                            "(derived_from); split_assignment.csv missing"),
                ("COCO files missing", (False, True), "COCO missing for split train, valid")):
            with self.subTest(what):
                self.export_kept_then_back({"coco": coco, "extras": extras}, reason)

    def test_control_without_kept_export_fields_are_lost(self):
        self.empty_export()
        with mock.patch.object(importers.Importer, "kept_export", lambda self, eid, rec: None):
            imp, _ = self.dry()
        removed, changed, blocking = imp.field_diff()
        self.assertEqual({k for _, i, k, _, _ in removed if i == EXPORT},
                         {"derived_from", "split_file", "not_listed", "counts_listed"})
        self.assertEqual({k for _, i, k, _, _ in changed if i == EXPORT}, {"counts", "classes", "image_list"})
        self.assertTrue(blocking)

    def test_list_missing_or_wrong_sha_reported(self):
        self.empty_export()                                                    # the list can't be rebuilt now
        self.run_import()
        list_path = self.root / self.list_rel
        good = list_path.read_bytes()
        for what, change, why in (("missing", list_path.unlink, "missing"),
                                  ("wrong sha", lambda: list_path.write_bytes(good + b"x_png\ttrain\n"),
                                   "sha256 differs from the record")):
            with self.subTest(what):
                change()
                imp, _ = self.dry()
                self.assertEqual(imp.list_problems(), [("roboflow_export", EXPORT, self.list_rel, why)])
                res = self.run_import()                                        # --do: reported, not refused
                self.assertEqual(res["list_problems"], [("roboflow_export", EXPORT, self.list_rel, why)])
                self.assertEqual(sum(res["appended"].values()), 0)
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    importers.print_result(res)
                self.assertIn("image lists: 1 PROBLEM(S)", out.getvalue())
                self.assertIn(f"{EXPORT}: {self.list_rel}: {why}", out.getvalue())
                list_path.write_bytes(good)
        self.assertEqual(self.run_import()["list_problems"], [])

    def test_control_rebuildable_list_is_repaired_not_reported(self):
        (self.root / self.list_rel).unlink()                                   # export folder still here
        imp, appended = self.dry()
        self.assertEqual(imp.list_problems(), [])
        self.assertEqual(appended["(image list files)"], 1)
        self.run_import()
        self.assertEqual(self.files_now(), self.first_files)

    def tracking(self, dup):
        w(self.lap / "tracking" / "v2" / "prelipo_tracking.csv",
          f"stem,session_date,grid_id,grid,duplicate_of\ntile_a_png,,,,{dup}\n")

    def test_image_carry_only_manifest_fields(self):
        """QC round 19: tracking clears duplicate_of while the folder is away. Only the MANIFEST's fields (session,
        grid, basis, slot) are carried, so the removal shows now (a real change) and the restore has no blocking
        removal. d7186f0 kept the stale duplicate_of and blocked the restore."""
        self.tracking("tile_b_png")
        self.run_import()
        self.assertEqual(registry.current("image", self.root)["tile_a_png"]["duplicate_of"], "tile_b_png")
        self.move_off("20990101")
        self.tracking("")
        imp, _ = self.dry()
        removed, _, _ = imp.field_diff()
        self.assertIn(("image", "tile_a_png", "duplicate_of"), [(e, i, k) for e, i, k, _, _ in removed])
        self.run_import(), self.run_import()                                   # the user accepts the real change
        im = registry.current("image", self.root)["tile_a_png"]
        self.assertNotIn("duplicate_of", im)
        self.assertEqual((im["session"], im["grid"], im[importers.FOLDER_GAP]), ("20990101", "9901",
                                                                                 importers.GAP_IMAGE))
        self.move_back("20990101")
        imp, _ = self.dry()
        removed, _, blocking = imp.field_diff()
        self.assertEqual((blocking, [k for _, i, k, _, _ in removed if i == "tile_a_png"]),
                         ([], [importers.FOLDER_GAP]))

    def test_no_processing_root_carries_nothing(self):
        """QC round 19: processing=None (no root found) is not 'every folder gone': no folder_gap anywhere (cryoev
        register refuses --do then; cryoev/tests). Control: the root there but the folder not -> carried."""
        for proc in (None, self.proc.parent / "no such root"):
            with self.subTest(proc=str(proc)):
                imp = importers.Importer(self.root, laptop=self.lap, cache=self.cache, processing=proc,
                                         parser=CountingParser()).scan()
                imp.write(dry_run=True)
                self.assertFalse([i for i, (_, n) in imp.replaced.items() if importers.FOLDER_GAP in n])
                self.assertFalse(imp.folder_gone(self.first[self.SID]))
        self.move_off(self.SID)
        imp = importers.Importer(self.root, parser=CountingParser(), **self.kw)
        self.assertTrue(imp.folder_gone(self.first[self.SID]))


class Helpers(unittest.TestCase):
    def test_acq_time_and_scope(self):
        self.assertEqual(importers.acq_time("27-Oct-2026  16:27:27"), "2026-10-27T16:27:27")
        self.assertEqual(importers.acq_time("27-Oct-26 16:27:27"), "2026-10-27T16:27:27")
        self.assertIsNone(importers.acq_time("yesterday"))
        self.assertEqual(importers.scope_name(f"SerialEM: {SCOPE}        27-Oct-26  16:27:16    ]"), SCOPE)
        for hdr, model in ((f"SerialEM: {SCOPE}   27-Oct-26  16:27:16 ]", "Scope"),
                           ("SerialEM: Titan Krios G4 1234 at Somewhere   1-Jan-26  1:00:00 ]", "Titan Krios G4"),
                           ("SerialEM: Glacios   1-Jan-26  1:00:00 ]", "Glacios"), ("", None)):
            self.assertEqual(importers.scope_model(hdr), model)

    def test_raw_files_layouts(self):
        with tempfile.TemporaryDirectory() as t:
            s = Path(t)
            for rel in ("a.mdoc", "a.mdoc~", "grid1/b.idoc", "grid1/deep/c.mdoc", "montages/d.mdoc",
                        "raw/x/e.mdoc", "raw/_excluded/f.mdoc"):
                w(s / rel, "x")
            names = lambda fs: sorted(f.relative_to(s).as_posix() for f in fs)   # noqa: E731
            self.assertEqual(names(importers.raw_files(s, importers.RAW_LAYOUT["20260817"])), ["a.mdoc", "grid1/b.idoc"])
            self.assertEqual(names(importers.raw_files(s, importers.RAW_LAYOUT["20260812"])), ["a.mdoc"])
            self.assertEqual(names(importers.raw_files(s, {"dir": "raw", "recursive": True, "skip": ("_excluded",)})),
                             ["raw/x/e.mdoc"])
            self.assertIsNone(importers.raw_files(s, importers.DEFAULT_LAYOUT))

    @unittest.skipUnless(PROC and (PROC / "processing scripts" / "datasets").is_dir(), "processing scripts not found")
    def test_raw_layout_matches_processing_configs(self):
        """RAW_LAYOUT can't drift from the dataset configs (grepped, never imported)."""
        ds = PROC / "processing scripts" / "datasets"
        src = lambda s: (ds / f"process_{s.replace('-', '_')}.py").read_text(encoding="utf-8")   # noqa: E731
        L = importers.RAW_LAYOUT
        self.assertIn("DATASET_DIR / 'raw'", src("20260727"))
        self.assertEqual(L["20260727"]["dir"], "raw")
        # 20260804's config reads Box; the local copy it names in SOURCE.md is `1. Raw-mrc/`
        self.assertRegex(src("20260804"), r"RAW_DIR\s*=\s*Path\(r\"[^\"]*\\20260804\"\)")
        self.assertIn("`1. Raw-mrc/`", (PROC / "20260804" / "SOURCE.md").read_text(encoding="utf-8"))
        self.assertEqual((L["20260804"]["dir"], L["20260804"]["skip"]), ("1. Raw-mrc", ("_excluded",)))
        for s, layout in (("20260812", "FlatGridRegionLayout"), ("20260817", "GridSubfolderLayout")):
            self.assertIn(f"layout={layout}()", src(s))
            self.assertNotIn("raw_subdir", src(s))                        # dataset root
            self.assertEqual(L[s]["dir"], "")
        self.assertEqual(L["20260817"]["subdirs"], "grid*")
        for s in ("20260827", "20260827-2", "20261007", "20261021", "20261027"):
            m = re.search(r"raw_subdir\s*=\s*'([^']+)'", src(s))
            self.assertEqual(m.group(1), importers.RAW_LAYOUT.get(s, importers.DEFAULT_LAYOUT)["dir"], s)

    def test_file_summary_without_dose_keeps_all_images(self):
        s = importers.file_summary({"Voltage": "300"}, [{"_section": "ZValue", "Magnification": "5000", "Defocus": "-1"}])
        self.assertEqual((s["mag"], s["defocus"], s["kv"], s["n_imaging"]), ([5000], [-1.0], [300.0], 1))

    def test_uncalibrated_dose_is_still_imaging(self):
        """20260804: every 45,000x / 73,000x image records ExposureDose 0. Mag decides imaging; dose stays null."""
        ims = [{"_section": "ZValue", "Magnification": m, "Defocus": d, "ExposureDose": "0"}
               for m, d in (("45000", "-6"), ("73000", "-4"), ("210", "0"))]
        s = importers.file_summary({}, ims)
        self.assertEqual((s["mag"], s["other_mag"], s["defocus"], s["n_imaging"]), ([45000, 73000], [210], [-6.0, -4.0], 2))
        a = importers.session_acquisition([("grid1-1.mrc.mdoc", s)])
        self.assertEqual((a["magnification"], a["dose"], a["defocus_um"]["median"]), ([45000, 73000], None, -5.0))

    @unittest.skipUnless(PARSER and PROC, "canonical parser not found")
    def test_parser_load_writes_no_bytecode(self):
        d = PROC / importers.PARSER_REL.parent
        snap = lambda: {str(p): p.stat().st_mtime_ns for p in d.rglob("*")}   # noqa: E731
        before = snap()
        importers.load_metadata_parser(PROC)
        self.assertEqual(before, snap())


# ---------------------------------------------------------------- real data (temp copy of the live registry)
def regex_mdoc(path):
    """Independent read of a SerialEM .mdoc (no parse_metadata): scope + per-[ZValue] key values."""
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    scope = re.search(r"^\[T = SerialEM:\s*(.*?)\s+\d{1,2}-[A-Za-z]{3}-\d{2,4}\s+\d", text, re.M).group(1)
    secs = []
    for block in re.split(r"^\[", text, flags=re.M)[1:]:
        if block.startswith("ZValue"):
            secs.append(dict(re.findall(r"^(\w+) = (.*?)\s*$", block, re.M)))
    return scope, secs


def record_diff(old, cur, allowed):
    """importers.record_diff as readable lines: ([removed], [changed])."""
    removed, changed = importers.record_diff(old, cur, allowed)
    return ([f"{i}: record removed" if k is None else f"{e} {i}.{k} removed (was {json.dumps(v)[:80]})"
             for e, i, k, v, _ in removed],
            [f"{e} {i}.{k}: {json.dumps(v)[:80]} -> {json.dumps(n)[:80]}" for e, i, k, v, n in changed])


@unittest.skipUnless(REAL_REG and REAL_REG.is_dir() and PROC and PARSER, "real registry / processing root not found")
class RealRegistryCopy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name) / "registry"
        cls.root.mkdir()
        for f in REAL_REG.glob("*.jsonl"):                      # never append to the real registry
            shutil.copy2(f, cls.root / f.name)
        if (REAL_REG / "lists").is_dir():
            shutil.copytree(REAL_REG / "lists", cls.root / "lists")
        cache = REAL_REG / importers.MDOC_CACHE                  # the mdoc cache too: its entries must survive
        cls.cache_before = json.loads(cache.read_text(encoding="utf-8")) if cache.is_file() else None
        if cls.cache_before is not None:
            (cls.root / importers.MDOC_CACHE).parent.mkdir(parents=True)
            shutil.copy2(cache, cls.root / importers.MDOC_CACHE)
        cls.real_sizes = {f.name: f.stat().st_size for f in REAL_REG.glob("*.jsonl")}
        cls.old = registry.current(root=cls.root)
        cls.first = importers.run(cls.root)
        cls.second = importers.run(cls.root)
        cls.cur = registry.current(root=cls.root)
        cls.page = Path(cls.tmp.name) / "page" / "h.html"
        hp.build([cls.root], cls.page)
        with open(PROC / "imaged_grids_master.csv", newline="", encoding="utf-8-sig") as fh:
            cls.master = list(csv.DictReader(fh))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_real_registry_untouched(self):
        self.assertEqual(self.real_sizes, {f.name: f.stat().st_size for f in REAL_REG.glob("*.jsonl")})

    def test_reimport_adds_nothing(self):
        self.assertEqual(sum(self.second["appended"].values()), 0, self.second["appended"])

    def test_second_session_images_all_get_their_grid(self):
        mf = PROC / "20260827-2" / "5. Model + labeling" / "model_input_MANIFEST.csv"
        with open(mf, newline="", encoding="utf-8-sig") as fh:
            n = sum(1 for _ in csv.DictReader(fh))
        slot_inv = {r["session_grid"]: r["inventory_id"] for r in self.master
                    if r["key_source"].startswith("20260827-2/") and r["inventory_id"]}
        ims = [r for r in self.cur.values() if r["schema"] == "image/1" and r["session"] == "20260827-2"]
        self.assertEqual(len(ims), n)
        self.assertEqual([r["id"] for r in ims if r["grid"] is None], [])
        for r in ims:
            self.assertEqual(r["grid"], slot_inv[r["session_grid"]], r["id"])
            self.assertTrue(r["montage"] and r["source_file"], r["id"])

    def test_grid_labels_match_master(self):
        for gid in ("2694", "26109", "26162", "26161"):                  # hand-checked rows (one grid row each)
            row = next(r for r in self.master if r["inventory_id"] == gid)
            g = self.cur[gid]
            self.assertEqual(g["sample_label"], row["sample_label"], gid)
            self.assertEqual(g.get("prep_date"), row["prep_date"] or None, gid)
            self.assertEqual(g.get("storage"), row["storage"] or None, gid)
            self.assertEqual(g.get("n_montages"), int(row["n_montages"]) if row["n_montages"] else None, gid)
        rows = [r for r in self.master if r["inventory_id"] == "26103"]        # imaged in two sessions
        self.assertEqual(len(rows), 2)
        self.assertEqual(self.cur["26103"]["n_montages"], sum(int(r["n_montages"]) for r in rows))

    def test_20261027_acquisition_matches_raw_mdoc(self):
        s = self.cur["20261027"]
        raw = PROC / "20261027" / RAW
        scope, secs = regex_mdoc(raw / "grid2-pos1.mrc.mdoc")
        self.assertEqual(s["instrument"], scope.split()[0])                # model name only
        self.assertIn(int(secs[0]["Magnification"]), s["magnification"])
        self.assertIn(float(secs[0]["PixelSpacing"]), s["pixel_size_a"])
        d = float(secs[0]["Defocus"])
        self.assertTrue(s["defocus_um"]["min"] <= d <= s["defocus_um"]["max"])
        # control: session median recomputed here from every non-atlas .mdoc, mag >= 5000, by regex
        vals, mags = [], set()
        for f in sorted(raw.glob("*.mdoc")):
            if "atlas" in f.name.lower():
                continue
            for z in regex_mdoc(f)[1]:
                if int(z["Magnification"]) >= 5000:
                    vals.append(float(z["Defocus"]))
                    mags.add(int(z["Magnification"]))
        self.assertEqual(s["defocus_um"]["median"], round(statistics.median(vals), 3))
        self.assertEqual(s["magnification"], sorted(mags))
        self.assertEqual(s["n_mdoc"], len(list(raw.glob("*.mdoc"))))

    # Sessions with raw .mdoc/.idoc on this laptop. 2026-11-06: 8 of 9 local session folders (20260804's
    # `1. Raw-mrc/` was moved off). 2026-11-29: raw of 20260727-20261012 moved to Box, leaving 20261021 and 20261027
    # (round 18, #104): their records keep the acquisition fields of their last line (checked below).
    RAW_SESSIONS_FLOOR = 2

    def test_coverage_all_local_sessions(self):
        """Every local session folder (excluded one aside) is either fully covered (raw metadata on disk ->
        instrument, magnification, n_mdoc) or carries `acquisition_gap` (raw moved off the laptop: the importer
        reports a gap, never crashes). "Has raw metadata" is importers.raw_files, the importer's own rule."""
        local = [d.name for d in PROC.iterdir() if d.is_dir() and validate.ids.is_id("session", d.name)
                 and d.name[:8] not in validate.EXCLUDED_SESSIONS]
        has_raw = [sid for sid in local
                   if importers.raw_files(PROC / sid, importers.RAW_LAYOUT.get(sid, importers.DEFAULT_LAYOUT))]
        gaps = sorted(set(local) - set(has_raw))
        self.assertGreaterEqual(len(has_raw), self.RAW_SESSIONS_FLOOR,
                                f"sessions with raw metadata fell below the floor {self.RAW_SESSIONS_FLOOR}; without raw now: {gaps}. "
                                "If raw data was moved off on purpose, lower RAW_SESSIONS_FLOOR and note the session")
        for sid in gaps:
            self.assertIn("acquisition_gap", self.cur[sid], f"{sid} has no raw .mdoc/.idoc and no acquisition_gap (gap sessions: {gaps})")
        # raw gone: the acquisition fields of the last line stay (#104); not vacuous: some gap session had them
        had = [sid for sid in gaps if any(k in self.old.get(sid, {}) for k in importers.ACQ_KEYS)]
        self.assertTrue(had, f"no session without raw had acquisition fields before (gap sessions: {gaps})")
        for sid in had:
            for k in importers.ACQ_KEYS:
                self.assertEqual(self.cur[sid].get(k), self.old[sid].get(k), f"{sid}.{k} not kept from the last line")
            self.assertIn(importers.ACQ_CARRIED, self.cur[sid]["acquisition_gap"], sid)
        for sid in has_raw:
            s = self.cur[sid]
            self.assertNotIn("acquisition_gap", s, sid)
            self.assertTrue(s["instrument"] and s["magnification"] and s["n_mdoc"], sid)

    def test_mdoc_cache_keeps_sessions_without_raw(self):
        """#104: an import over the registry whose sessions mostly lack raw keeps every cached summary (the cache is
        only valid for the parser that wrote it: a parser change re-parses, so the check needs the same parser)."""
        before = self.cache_before
        if before is None or before.get("parser_sha256") != importers.sha256_file(importers.parser_path(PROC)):
            self.skipTest("no real mdoc cache, or it was written by another parser version")
        after = json.loads((self.root / importers.MDOC_CACHE).read_text(encoding="utf-8"))
        lost = sorted(set(before["files"]) - set(after["files"]))
        self.assertEqual(lost, [], f"{len(lost)} cache entries dropped")
        gone = {k.split("/", 1)[0] for k in before["files"]} - {sid for sid in self.cur if (PROC / sid).is_dir() and
                importers.raw_files(PROC / sid, importers.RAW_LAYOUT.get(sid, importers.DEFAULT_LAYOUT))}
        self.assertTrue(gone, "control: some cached session has no raw now")

    def test_no_scope_serial_or_site_anywhere(self):
        """The raw header names a serial and a site: neither may reach a record or the cache (read here, not
        written in this file)."""
        hdr = re.search(r"^\[T = SerialEM:\s*(.*?)\s+\d{1,2}-[A-Za-z]{3}-\d", (PROC / "20261027" / RAW / "grid2-pos1.mrc.mdoc")
                        .read_text(encoding="utf-8", errors="replace"), re.M).group(1)
        serial = [x for x in hdr.split() if x.isdigit()]
        site = hdr.split(" at ", 1)[1] if " at " in hdr else None
        self.assertTrue(serial and site)                                    # control: the header does carry them
        text = json.dumps([r for r in self.cur.values() if r["schema"] == "session/1"]) + \
            (self.root / importers.MDOC_CACHE).read_text(encoding="utf-8")
        for t in serial + [site]:
            self.assertNotIn(t, text)

    def allowed_change(self, i, k, v, nv):
        """The known corrections: image grid null -> Grid# (20260827-2), and 20260827 losing the slots its master
        rows give to 20260827-2 (moved, not lost)."""
        if (i, k) == ("20260827", "session_grids"):
            second = self.cur["20260827-2"].get("session_grids") or {}
            return isinstance(nv, dict) and {**nv, **second} == v and not set(nv) & set(second)
        return (k == "grid" and v is None and self.cur[i].get("session") == "20260827-2"
                and isinstance(nv, str) and re.fullmatch(r"\d{4,}", nv) is not None)

    def test_additive_only(self):
        """Every existing record and field keeps its value, every entity: all differences (record or field removed,
        value changed) are collected and reported in one failure, except allowed_change's known corrections."""
        removed, changed = record_diff(self.old, self.cur, self.allowed_change)
        self.assertEqual((removed, changed), ([], []),
                         f"{len(removed)} removed, {len(changed)} changed:\n" + "\n".join(removed + changed))

    def test_additive_check_control(self):
        """Control: record_diff sees a removed field, a changed value and a removed record in one pass, and the
        allowlist passes only its own shape."""
        some = next(i for i, r in self.cur.items() if r["schema"] == "image/1" and r.get("session") == "20260827-2")
        self.assertTrue(self.allowed_change(some, "grid", None, "26103"))
        self.assertFalse(self.allowed_change(some, "grid", "26103", "26104"))          # a real change
        self.assertFalse(self.allowed_change(some, "session", None, "26103"))          # another field
        old = {"a": {"schema": "session/1", "id": "a", "x": 1, "y": 2, "logged": "t1"},
               "b": {"schema": "grid/1", "id": "b"}}
        new = {"a": {"schema": "session/1", "id": "a", "x": 3, "logged": "t2", "z": 9}}
        removed, changed = record_diff(old, new, lambda *a: False)
        self.assertEqual(removed, ["session a.y removed (was 2)", "b: record removed"])
        self.assertEqual(changed, ["session a.x: 1 -> 3"])
        self.assertEqual(record_diff(old, new, lambda i, k, v, nv: k == "x")[1], [])

    def test_page_builds_and_excluded_session_absent(self):
        html = self.page.read_text(encoding="utf-8")
        self.assertIn("acq_dates", html)
        self.assertNotIn("20261012/", html)


if __name__ == "__main__":
    unittest.main()
