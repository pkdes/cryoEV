"""jobs/convert_raw.py, SmartScope high-mag fields (TODO #116): one frame each, no stitching.

  * Stub (always runs; the stand-in processing repo of test_convert_raw.py): which files are fields in SmartScope's
    own layout (session, grid folder, raw/), a flattened grid<N>/ copy and the portal's flat Box names; grid numbers
    from both naming styles; equal field names in two grid folders; what is skipped and said; a montage named like a
    field stays a montage; the default recipe's sampling range takes 3.681 A/px; stitch / acquisition for fields.
  * Real (needs CJ_PROCESSING_REPO): a synthetic field through the real pipeline, labelled from its grid folder
    (and from a sample key that names only some grids). Known answer: when the processing repo holds the stopgap
    smartscope_hm_tiles.py, convert_raw's tile is md5-identical to the stopgap's render of the same frame.
"""
import hashlib
import importlib.util
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS))
import test_convert_raw as T  # noqa: E402  (module only: its TestCase classes are not collected again here)

CR = T.CR


def write_frame(folder: Path, stem: str, ps=3.681, shape=(60, 80), frames=None, seed=0, pieces=False) -> Path:
    """A SmartScope-style single frame: <stem>.mrc (2-D, or (frames, h, w)) + <stem>.mrc.mdoc with one [ZValue = 0]
    and no PieceCoordinates (pieces=True adds one: a montage that happens to have such a name)."""
    import mrcfile
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    h, w = shape
    data = (700 + 60 * rng.standard_normal((h, w))).astype(np.int16)
    yy, xx = np.mgrid[:h, :w]
    data[(yy - h // 2) ** 2 + (xx - w // 2) ** 2 < (min(h, w) // 5) ** 2] -= 250
    if frames:
        data = np.stack([data] * frames)
    with mrcfile.new(str(folder / f"{stem}.mrc"), overwrite=True) as m:
        m.set_data(data)
    lines = [f"PixelSpacing = {ps}", "Voltage = 200", f"ImageFile = {stem}.mrc", f"ImageSize = {w} {h}",
             "DataMode = 1", "", "[T = SerialEM: Glacios 0000000 at Somewhere   17-Sep-25  15:52:02    ]", "",
             "[ZValue = 0]", "Magnification = 11000", f"PixelSpacing = {ps}", "Defocus = -5.1",
             "ExposureDose = 3.3", "ExposureTime = 2.996", "DateTime = 17-Sep-2025  15:52:01", "Binning = 1"]
    if pieces:
        lines.append("PieceCoordinates = 0 0 0")
    (folder / f"{stem}.mrc.mdoc").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return folder / f"{stem}.mrc.mdoc"


def smartscope_session(root: Path, shape=(60, 80)) -> Path:
    """<root>/S: grids 4 and 5 share the grid name HEK293_noPLL (so field file names repeat across them), grid 6;
    maps, a per-field folder (ctf.mrc, pkl, png) and an atlas folder as SmartScope leaves them."""
    s = root / "S"
    write_frame(s / "4_HEK293_noPLL" / "raw", "HEK293_noPLL_square212_hole17_0_hm", shape=shape, seed=1)
    write_frame(s / "4_HEK293_noPLL" / "raw", "HEK293_noPLL_square212_hole58_0_hm", shape=shape, seed=2)
    write_frame(s / "4_HEK293_noPLL" / "raw", "HEK293_noPLL_square212", shape=shape)          # a square map
    write_frame(s / "4_HEK293_noPLL" / "raw", "HEK293_noPLL_atlas", shape=shape)              # the atlas
    write_frame(s / "5_HEK293_noPLL" / "raw", "HEK293_noPLL_square212_hole17_0_hm", shape=shape, seed=3)
    write_frame(s / "6_HEK293_PLL" / "raw", "HEK293_PLL_square118_hole26_0_hm", shape=shape, seed=4)
    per_field = s / "4_HEK293_noPLL" / "HEK293_noPLL_square212_hole17_0_hm"
    per_field.mkdir(parents=True)
    for n in ("ctf.mrc", "ctf.png", "HEK293_noPLL_square212_hole17_0_hm_metadata.pkl"):
        (per_field / n).write_bytes(b"x")
    (s / "4_HEK293_noPLL" / "HEK293_noPLL_atlas").mkdir()
    (s / "4_HEK293_noPLL" / "HEK293_noPLL_atlas" / "HEK293_noPLL_atlas.mrc").write_bytes(b"x")
    (s / "4_HEK293_noPLL" / "preprocessing.json").write_text("{}", encoding="utf-8")
    (s / "proc.out").write_text("", encoding="utf-8")
    return s


SESSION_FIELDS = ["grid4_HEK293_noPLL_square212_hole17", "grid4_HEK293_noPLL_square212_hole58",
                  "grid5_HEK293_noPLL_square212_hole17", "grid6_HEK293_PLL_square118_hole26"]


class Stub(unittest.TestCase):
    setUp_stub, tearDown = T.StubRepo.setUp, T.StubRepo.tearDown
    convert = T.StubRepo.convert

    def setUp(self):
        self.setUp_stub()
        # the real module has load_tiles (swapped for fields); the stub's export never calls it
        edt = self.repo / "export_detector_tiles.py"
        stub = "\n\ndef load_tiles(*a, **kw):\n    raise SystemExit('stub')\n"
        edt.write_text(edt.read_text(encoding="utf-8") + stub, encoding="utf-8")

    def core(self):
        return CR.import_pipeline(self.repo)[1]

    def find(self, inputs):
        return CR.find_montages(inputs, self.core())

    # ---- which files are fields, in every layout
    def test_session_grid_and_raw_folders(self):
        s = smartscope_session(self.tmp)
        for inp, want in ((s, SESSION_FIELDS), (s / "4_HEK293_noPLL", SESSION_FIELDS[:2]),
                          (s / "4_HEK293_noPLL" / "raw", SESSION_FIELDS[:2])):
            with self.subTest(inp=inp.name):
                ms, warns = self.find([inp])
                self.assertEqual([m.basename for m in ms], want)
                self.assertTrue(all(CR.is_field(m) for m in ms))
                self.assertEqual({m.grid for m in ms}, {int(b[4]) for b in want})
                self.assertEqual({m.field_label for m in ms if m.grid in (4, 5)}, {"HEK293_noPLL"})
                note = [w for w in warns if w.startswith("SmartScope: skipped")]
                self.assertEqual(len(note), 1, warns)                 # one line for the rest, not one per file
                self.assertIn("2 .mrc.mdoc", note[0])                 # the square map + the atlas sidecars
                self.assertFalse(any("not a montage of a known layout" in w for w in warns), warns)
        # equal file names in grids 4 and 5: two fields, two names
        ms, _ = self.find([s])
        g45 = [m for m in ms if m.idoc_path.name == "HEK293_noPLL_square212_hole17_0_hm.mrc.mdoc"]
        self.assertEqual(sorted(m.grid for m in g45), [4, 5])
        self.assertEqual(len({m.basename for m in g45}), 2)
        # the per-field folder's files are counted as skipped from a grid folder, never taken
        _ms, warns = self.find([s / "4_HEK293_noPLL"])
        self.assertTrue(any("ctf.mrc" in w or ".pkl" in w for w in warns), warns)

    def test_flattened_grid_copy_and_field_named_grid(self):
        f = self.tmp / "flat"
        write_frame(f / "grid1", "grid-1_square320_hole28_0_hm")
        write_frame(f / "grid2", "grid-2_square304_hole21_0_hm")
        write_frame(f / "grid1", "grid-1_square320_hole28")              # a hole map: not a field
        ms, warns = self.find([f])
        self.assertEqual([(m.grid, m.basename, m.field_label) for m in ms],
                         [(1, "grid-1_square320_hole28", None), (2, "grid-2_square304_hole21", None)])
        # the SmartScope session form of the same naming: <n>_grid-<n>/raw/
        write_frame(self.tmp / "s2" / "3_grid-3" / "raw", "grid-3_square1_hole2_0_hm")
        ms, _ = self.find([self.tmp / "s2"])
        self.assertEqual([(m.grid, m.basename, m.field_label) for m in ms], [(3, "grid-3_square1_hole2", "grid-3")])
        # the field name and the folder disagree: the field name wins, and it is said
        write_frame(self.tmp / "s3" / "1_grid-2" / "raw", "grid-2_square1_hole1_0_hm")
        ms, warns = self.find([self.tmp / "s3"])
        self.assertEqual(ms[0].grid, 2)
        self.assertTrue(any("grid 2 is used" in w for w in warns), warns)

    def test_portal_flat_names(self):
        d = self.tmp / "input"                                          # a portal conversion's input/ folder
        a = write_frame(d, "4_HEK293_noPLL__HEK293_noPLL_square212_hole17_0_hm")
        b = write_frame(d, "5_HEK293_noPLL__HEK293_noPLL_square212_hole17_0_hm")
        c = write_frame(d, "3_a__b__a__b_square1_hole2_0_hm")            # "__" inside the grid name too
        e = write_frame(d, "1_grid-1__grid-1_square320_hole28_0_hm")
        ms, warns = self.find([a, b, c, e])
        got = {(m.grid, m.basename, m.field_label) for m in ms}
        self.assertEqual(got, {(4, "grid4_HEK293_noPLL_square212_hole17", "HEK293_noPLL"),
                               (5, "grid5_HEK293_noPLL_square212_hole17", "HEK293_noPLL"),
                               (3, "grid3_a__b_square1_hole2", "a__b"),
                               (1, "grid-1_square320_hole28", "grid-1")})
        self.assertFalse(warns, warns)
        # the frame is the sidecar's own pair, never its (unprefixed) ImageFile
        self.assertEqual(CR.field_frame(ms[0]).name, ms[0].idoc_path.name[:-len(".mdoc")])

    def test_unknown_grid_is_zero_with_a_warning(self):
        side = write_frame(self.tmp / "20250917_utcl", "sq1_hole2_0_hm")     # a dated folder is not a grid folder
        ms, warns = self.find([side])
        self.assertEqual((ms[0].grid, ms[0].basename), (0, "grid0_sq1_hole2"))
        self.assertTrue(any("no grid number" in w for w in warns), warns)

    def test_a_montage_named_like_a_field_stays_a_montage(self):
        side = write_frame(self.tmp / "m", "grid7-pos1_0_hm", pieces=True)
        ms, _ = self.find([side])
        self.assertFalse(CR.is_field(ms[0]))

    def test_named_map_is_skipped_not_fatal(self):
        s = smartscope_session(self.tmp)
        raw = s / "4_HEK293_noPLL" / "raw"
        ms, warns = self.find([raw / "HEK293_noPLL_square212.mrc", raw / "HEK293_noPLL_square212_hole17_0_hm.mrc"])
        self.assertEqual([m.basename for m in ms], ["grid4_HEK293_noPLL_square212_hole17"])
        self.assertTrue(any(w.startswith("skipped HEK293_noPLL_square212.mrc.mdoc: one frame") for w in warns), warns)
        with self.assertRaisesRegex(CR.ConvertError, "no montages found"):
            self.convert([raw / "HEK293_noPLL_atlas.mrc.mdoc"], self.tmp / "o")

    def test_one_frame_only(self):
        side = write_frame(self.tmp / "6_X" / "raw", "X_square1_hole1_0_hm", frames=2)
        m = self.find([side])[0][0]
        with self.assertRaisesRegex(CR.ConvertError, "2 frame"):
            CR.check_montage(m, self.core())
        side = write_frame(self.tmp / "6_X" / "raw", "X_square1_hole2_0_hm", frames=1)   # (1, h, w): one frame
        m = self.find([side])[0][0]
        self.assertEqual(CR.check_montage(m, self.core())[1], 60 * 80 * CR.BYTES_PER_MONTAGE_PX)
        (side.parent / "X_square1_hole2_0_hm.mrc").unlink()
        with self.assertRaisesRegex(CR.ConvertError, "no X_square1_hole2_0_hm.mrc beside it"):
            CR.check_montage(m, self.core())

    # ---- a conversion
    def test_convert_fields_default_recipe_stitch_and_acquisition(self):
        s = smartscope_session(self.tmp)
        out, mont, acq = self.tmp / "out", self.tmp / "mont", self.tmp / "acq.json"
        res = self.convert([s], out, montages_out=mont, acquisition_out=acq)
        rows = {r["montage"]: r for r in T.read_manifest(out)}          # provenance: the frame's own sha1 + path
        r = rows["grid5_HEK293_noPLL_square212_hole17"]
        frame = s / "5_HEK293_noPLL" / "raw" / "HEK293_noPLL_square212_hole17_0_hm.mrc"
        self.assertEqual((r["source_sha1"], r["source_rel"]),
                         (hashlib.sha1(frame.read_bytes()).hexdigest(),
                          "5_HEK293_noPLL/raw/HEK293_noPLL_square212_hole17_0_hm.mrc"))
        self.assertNotEqual(r["source_sha1"], rows["grid4_HEK293_noPLL_square212_hole17"]["source_sha1"])
        self.assertEqual(res["montages"], SESSION_FIELDS)
        self.assertEqual(res["fields"], SESSION_FIELDS)
        # 3.681 A/px is exactly 0.5x the default recipe's 7.362: inside its range (said, not refused)
        self.assertEqual(set(res["a_px"].values()), {3.681})
        self.assertTrue(any("is not a sampling of recipe 20261012" in w for w in res["warnings"]))
        self.assertTrue(any("grid folder's name" in w for w in res["warnings"]), res["warnings"])
        stitch = json.loads((mont / "stitch.json").read_text(encoding="utf-8"))
        self.assertEqual((stitch["state"], stitch["n"], stitch["fields"]), ("done", 0, 4))
        self.assertEqual(json.loads((mont / "layout.json").read_text(encoding="utf-8"))["montages"], [])
        doc = json.loads(acq.read_text(encoding="utf-8"))
        self.assertEqual([e["montage"] for e in doc["montages"]], SESSION_FIELDS)
        self.assertTrue(all(e["single_frame"] and e["n_pieces"] == 1 and e["mag"] == 11000 and e["pixel_A"] == 3.681
                            for e in doc["montages"]))

    def test_montage_conversion_does_not_swap_the_loader(self):
        T.StubRepo.stub_mdoc(self, "grid1-pos1")
        edt = CR.import_pipeline(self.repo)[0]
        orig = edt.load_tiles
        ms, _ = self.find([self.raw])
        with CR._fields_loaded(edt, ms):
            self.assertIs(edt.load_tiles, orig)
        res = self.convert([self.raw], self.tmp / "out")
        self.assertEqual(res["fields"], [])
        head = (self.tmp / "out" / "MANIFEST.csv").read_text(encoding="utf-8").splitlines()[0]
        self.assertNotIn("source_sha1", head)                       # a montage MANIFEST is the export's own


@unittest.skipUnless(os.environ.get(CR.REPO_ENV), f"{CR.REPO_ENV} not set: real-pipeline tests skipped")
class Real(unittest.TestCase):
    def setUp(self):
        T.purge_pipeline()
        self.tmp = Path(tempfile.mkdtemp(prefix="cj_convert_ss_"))
        self.syspath = list(sys.path)

    def tearDown(self):
        T.purge_pipeline()
        sys.path[:] = self.syspath
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_fields_through_the_real_pipeline(self):
        s = self.tmp / "S"
        write_frame(s / "4_HEK293_noPLL" / "raw", "HEK293_noPLL_square212_hole17_0_hm", shape=(400, 560), seed=5)
        write_frame(s / "6_HEK293_PLL" / "raw", "HEK293_PLL_square118_hole26_0_hm", shape=(400, 560), seed=6,
                    frames=1)                                       # a (1, h, w) stack: its one frame
        key = self.tmp / "sample_key.csv"
        key.write_text("#,Label\n4,UTCL noPLL\n", encoding="utf-8")    # names grid 4 only
        out = self.tmp / "out"
        res = CR.convert([s], out, sample_key=key, log=io.StringIO())
        rows = {r["montage"]: r for r in T.read_manifest(out)}
        self.assertEqual(sorted(rows), ["grid4_HEK293_noPLL_square212_hole17", "grid6_HEK293_PLL_square118_hole26"])
        self.assertEqual(rows["grid4_HEK293_noPLL_square212_hole17"]["sample_label"], "UTCL noPLL")   # the key
        self.assertEqual(rows["grid6_HEK293_PLL_square118_hole26"]["sample_label"], "HEK293_PLL")     # its folder
        self.assertTrue(any("names no grid 6" in w for w in res["warnings"]), res["warnings"])
        for r in rows.values():                                     # known answer: 560x400 at 3.681 -> /4
            self.assertEqual((r["source_size"], r["output_size"], r["nm_per_px"]), ("560x400", "140x100", "1.47240"))
            self.assertEqual(r["md5"], T.md5(out / r["output_name"]))
        self.assertEqual(sorted(p.name for p in out.iterdir()), sorted([*(r["output_name"] for r in rows.values()),
                                                                        "MANIFEST.csv"]))
        # the control: the stopgap's own render of the same frames gives the same bytes
        stopgap = Path(os.environ[CR.REPO_ENV]) / "smartscope_hm_tiles.py"
        if not stopgap.is_file():
            self.skipTest("no smartscope_hm_tiles.py in the processing repo: md5 control skipped")
        import cv2
        from PIL import Image
        spec = importlib.util.spec_from_file_location("_cj_stopgap", stopgap)
        sg = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sg)
        cfg = sg.recipe()
        cfg.use_gpu = False
        for r in rows.values():
            grid = r["montage"].split("_", 1)[0][4:]
            name = r["montage"].split("_", 1)[1]
            mrc = next(s.glob(f"{grid}_*/raw/{name}_0_hm.mrc"))
            md = sg.mdoc(mrc.with_name(mrc.name + ".mdoc"))
            grey, _shape = sg.render(cfg, mrc, float(md["PixelSpacing"]), int(float(md["Magnification"])))
            f = sg.TARGET_A_PX / float(md["PixelSpacing"])
            new = (int(round(grey.shape[1] / f)), int(round(grey.shape[0] / f)))
            ref = self.tmp / f"stopgap_{grid}.png"
            Image.fromarray(cv2.resize(grey, new, interpolation=cv2.INTER_AREA)).save(ref)
            self.assertEqual(T.md5(out / r["output_name"]), T.md5(ref), r["montage"])


if __name__ == "__main__":
    unittest.main()
