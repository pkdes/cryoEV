"""
Import from Box on the raw form (TODO #102; backend: portal/predict_parts/box_import.py). The panel is rendered only
for the people the server's Box config lists (no config, or not listed: no panel; the API refuses them anyway); the
config's folder names are escaped; the listing gives the sub-folders (one level) so the page can open a grid folder;
refused folders answer with a clear error; the pull's progress ("arrived"); a new upload never drops a session that
rclone is still writing into. In a browser (real portal + Edge, a LOCAL folder as the rclone remote: no Box, no
network): open folders, tick grids, pull, and the conversion starts; Box names are set as text only.

Temp roster / config / predict root only; never the real ones (the Box config comes from $CJ_BOX_IMPORT_CONFIG).

  python -m unittest portal.tests.test_box_panel -v
"""
import json
import os
import re
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cjtest as T  # noqa: E402
from portal.modules import predict as P  # noqa: E402
from portal.predict_parts import box_import as BOX  # noqa: E402
import test_predict_convert as TPC  # noqa: E402
from test_box_import import RCLONE  # noqa: E402

sys.path.append(str(Path(__file__).resolve().parents[2] / "tests"))
from cryoev_testkit import browser  # noqa: E402
try:                                    # the Browser class drives Edge through test_predict_convert's helpers; this
    from playwright.sync_api import sync_playwright  # noqa: F401,E402  import makes it a browser file for the gate
except ImportError:  # pragma: no cover
    sync_playwright = None

HAVE_RCLONE = Path(RCLONE).is_file()
XSS_DIR = "x&amp;y 'q'"                # literally this name on disk: it would read "x&y 'q'" if it went in as HTML
AMP_DIR = "a&b 'c'"                    # a plain & and quotes: must show exactly so (never "&amp;": not escaped twice)
AMP_FILE = "grid3 & 'x'.mrc"


def make_remote(base: Path) -> Path:
    """<base>/remote/Lab/20261125: grid1 montage + atlas + a non-raw file, sub-folders grid2/ (a montage), XSS_DIR and
    AMP_DIR (a file whose name has & and quotes)."""
    root = base / "remote"
    src = root / "Lab" / "20261125"
    (src / "grid2").mkdir(parents=True)
    (src / XSS_DIR).mkdir()
    (src / AMP_DIR).mkdir()
    (src / AMP_DIR / AMP_FILE).write_bytes(TPC.mrc_bytes())
    (src / AMP_DIR / (AMP_FILE + ".mdoc")).write_text(TPC.MDOC, encoding="utf-8")
    (src / "grid1-pos1.mrc").write_bytes(TPC.mrc_bytes())
    (src / "grid1-pos1.mrc.mdoc").write_text(TPC.MDOC, encoding="utf-8")
    (src / "grid1-atlas.mrc").write_bytes(TPC.mrc_bytes())
    (src / "grid1-atlas.mrc.mdoc").write_text(TPC.MDOC, encoding="utf-8")
    (src / "notes.jpg").write_bytes(b"j")
    (src / "grid2" / "grid2-pos1.mrc").write_bytes(TPC.mrc_bytes())
    (src / "grid2" / "grid2-pos1.mrc.mdoc").write_text(TPC.MDOC, encoding="utf-8")
    return root


class Panel(TPC.Base):
    """The page and the API through the app (TestClient)."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.saved_cfg = os.environ.get(BOX.CONFIG_ENV)
        cls.root = make_remote(cls.w.tmp)
        cls.remote = (cls.root / "Lab" / "20261125").as_posix()
        cls.cfg_file = cls.w.tmp / "box_import.json"
        cls.write_cfg({"rclone": RCLONE, "roots": [cls.root.as_posix() + "/"], "people": ["adv"]})
        os.environ[BOX.CONFIG_ENV] = str(cls.cfg_file)

    @classmethod
    def tearDownClass(cls):
        if cls.saved_cfg is None:
            os.environ.pop(BOX.CONFIG_ENV, None)
        else:
            os.environ[BOX.CONFIG_ENV] = cls.saved_cfg
        super().tearDownClass()

    @classmethod
    def write_cfg(cls, doc):
        cls.cfg_file.write_text(json.dumps(doc), encoding="utf-8")

    def setUp(self):
        super().setUp()
        self.addCleanup(self.write_cfg, {"rclone": RCLONE, "roots": [self.root.as_posix() + "/"], "people": ["adv"]})

    # ---- the page
    def test_panel_only_for_listed_people(self):
        page = self.page("/predict/new/raw/", "advanced")                       # adv: listed
        self.assertIn('id="cj-predict-box" data-cj-box hidden', page)
        self.assertIn(f'data-cj-box-root="{self.root.as_posix()}"', page)
        self.assertIn("Or upload from this computer", page)
        box = re.search(r'<fieldset[^>]*data-cj-box.*?</fieldset>', page, re.S).group(0)
        self.assertNotIn(" name=", box)                  # never part of the upload's fields
        for who in ("adv2", "admin"):                                           # raw roles, not listed
            with self.subTest(who=who):
                other = self.page("/predict/new/raw/", who)
                self.assertNotIn("data-cj-box", other)
                self.assertIn("<legend>Raw files</legend>", other)
        self.assertNotIn("data-cj-box", self.page("/predict/new/raw/", "basic", status=403))

    def test_no_config_no_panel(self):
        for doc in ("not json", json.dumps({"roots": "x"}),
                    json.dumps({"rclone": RCLONE, "roots": [], "people": ["adv"]}),
                    json.dumps({"rclone": RCLONE, "roots": [self.root.as_posix()]})):        # nobody listed
            with self.subTest(doc=doc[:20]):
                self.cfg_file.write_text(doc, encoding="utf-8")
                page = self.page("/predict/new/raw/", "advanced")
                if "people" in doc:                                  # readable, listed, no roots: no picks
                    self.assertIn("data-cj-box", page)
                    self.assertNotIn("data-cj-box-root", page)
                else:
                    self.assertNotIn("data-cj-box", page)

    def test_config_names_escaped(self):
        self.write_cfg({"rclone": RCLONE, "roots": ['box:Lab "<b>x</b>"/'], "people": ["adv"]})
        page = self.page("/predict/new/raw/", "advanced")
        self.assertNotIn("<b>x</b>", page)
        self.assertIn('data-cj-box-root="box:Lab &quot;&lt;b&gt;x&lt;/b&gt;&quot;"', page)

    def test_refused_page_keeps_the_panel(self):
        r = self.form("/predict/new/raw/", {"session": "20261125"}, "advanced")
        self.assertEqual(r.status_code, 400)
        self.assertIn("data-cj-box", r.text)

    # ---- the API the panel calls
    @unittest.skipUnless(HAVE_RCLONE, "rclone not installed")
    def test_list_gives_sub_folders_and_clear_refusals(self):
        r = self.jpost("/predict/api/box/list", {"remote": self.remote}, "advanced")
        self.assertEqual(r.status_code, 200, r.text)
        j = r.json()
        self.assertEqual(sorted(j["dirs"]), sorted(["grid2", XSS_DIR, AMP_DIR]))
        # names round-trip exactly: the JSON carries the raw name (no HTML escaping on the server)
        amp = self.jpost("/predict/api/box/list", {"remote": self.remote + "/" + AMP_DIR}, "advanced")
        self.assertEqual(amp.status_code, 200, amp.text)
        self.assertNotIn("&amp;", amp.text)
        self.assertNotIn("&#x27;", amp.text)
        self.assertEqual(amp.json()["remote"], self.remote + "/" + AMP_DIR)
        self.assertEqual([f["name"] for f in amp.json()["files"]], [AMP_FILE, AMP_FILE + ".mdoc"])
        self.assertEqual([f["name"] for f in j["files"]],
                         ["grid1-atlas.mrc", "grid1-atlas.mrc.mdoc", "grid1-pos1.mrc", "grid1-pos1.mrc.mdoc"])
        self.assertIn({"name": "notes.jpg", "why": "not a raw file"}, j["left"])
        sub = self.jpost("/predict/api/box/list", {"remote": self.remote + "/grid2"}, "advanced").json()
        self.assertEqual((sub["dirs"], len(sub["files"])), ([], 2))
        for who, remote, status, words in (
                ("adv2", self.remote, 403, "not open to you"),
                ("advanced", (self.w.tmp / "elsewhere").as_posix(), 403, "outside the Box folders"),
                ("advanced", self.remote + "/../../..", 400, "not valid"),
                ("advanced", "", 400, "not valid")):
            with self.subTest(who=who, remote=remote):
                r = self.jpost("/predict/api/box/list", {"remote": remote}, who)
                self.assertEqual(r.status_code, status, r.text)
                self.assertIn(words, r.json()["error"])
                self.assertNotIn(self.root.as_posix(), r.json()["error"])      # roots only on the admin's line

    def test_new_upload_keeps_a_session_being_pulled(self):
        decl = [{"name": "grid1-pos1.mrc", "size": 4096}, {"name": "grid1-pos1.mrc.mdoc", "size": len(TPC.MDOC)}]
        r = self.jpost("/predict/api/upload", {"kind": "raw", "fields": {"session": "20261125", "recipe": "default"},
                                               "files": decl}, "advanced")
        self.assertEqual(r.status_code, 200, r.text)
        first = r.json()["upload"]
        d = P.upload_dir(self.w.cfg, first)
        meta = json.loads((d / BOX.META).read_text(encoding="utf-8"))
        meta["box"] = {"remote": self.remote, "state": "pulling", "n_files": 2, "bytes": 5000}
        (d / BOX.META).write_text(json.dumps(meta), encoding="utf-8")
        (d / BOX.FILES / "grid1-pos1.mrc").write_bytes(b"x" * 1234)             # what rclone has copied so far
        st = self.get(f"/predict/api/upload/{first}", "advanced").json()["box"]
        self.assertEqual((st["state"], st["arrived"]), ("pulling", 1234))
        r = self.jpost("/predict/api/upload", {"kind": "raw", "fields": {"session": "20261125", "recipe": "default"},
                                               "files": decl}, "advanced")
        self.assertEqual(r.status_code, 200, r.text)
        self.assertNotEqual(r.json()["upload"], first)
        self.assertTrue(d.is_dir())                                             # still there
        # control: a session not pulling is given up as before
        second = P.upload_dir(self.w.cfg, r.json()["upload"])
        r = self.jpost("/predict/api/upload", {"kind": "raw", "fields": {"session": "20261125", "recipe": "default"},
                                               "files": decl}, "advanced")
        self.assertEqual(r.status_code, 200, r.text)
        self.assertFalse(second.exists())


    def test_the_sweep_keeps_a_finished_pull_for_the_keep_days(self):
        """TODO #117 QC: a finished pull not converted yet outlives the 1 h scratch sweep (the raw keep days); what
        the sweep does drop for this person is named in the next upload's "gave_up"."""
        decl = [{"name": "grid1-pos1.mrc", "size": 4096}, {"name": "grid1-pos1.mrc.mdoc", "size": len(TPC.MDOC)}]
        body = {"kind": "raw", "fields": {"session": "20261125", "recipe": "default"}, "files": decl}

        def start():
            r = self.jpost("/predict/api/upload", body, "advanced")
            self.assertEqual(r.status_code, 200, r.text)
            return r.json()

        def age(d, hours):
            t = time.time() - hours * 3600
            for p in (d, d / BOX.META):
                os.utime(p, (t, t))
        held = start()["upload"]
        d = P.upload_dir(self.w.cfg, held)
        meta = json.loads((d / BOX.META).read_text(encoding="utf-8"))
        meta["box"] = {"remote": self.remote, "state": "done", "n_files": 2, "bytes": 5000}
        (d / BOX.META).write_text(json.dumps(meta), encoding="utf-8")
        age(d, 3)                                                     # past the 1 h sweep, inside 7 keep days
        self.assertEqual(P.sweep_scratch(self.w.cfg), 0)
        self.assertTrue(d.is_dir())
        age(d, 24 * 8)                                                # past the keep days: swept, and said
        dropped = []
        self.assertEqual(P.sweep_scratch(self.w.cfg, dropped=dropped), 1)
        self.assertFalse(d.exists())
        self.assertEqual([(x["upload"], x["owner"]) for x in dropped], [(held, "adv")])   # "advanced" is user adv
        # an ordinary stale upload of this person, swept by the next start: named in its gave_up
        stale = start()["upload"]
        age(P.upload_dir(self.w.cfg, stale), 2)
        self.assertIn(stale, start().get("gave_up") or [])

    def test_at_most_two_pulls_per_person(self):
        decl = [{"name": "grid1-pos1.mrc", "size": 4096}, {"name": "grid1-pos1.mrc.mdoc", "size": len(TPC.MDOC)}]
        body = {"kind": "raw", "fields": {"session": "20261125", "recipe": "default"}, "files": decl}

        def start(who="advanced", **extra):
            return self.jpost("/predict/api/upload", {**body, **extra}, who)

        def mark(uid, state="pulling"):
            d = P.upload_dir(self.w.cfg, uid)
            meta = json.loads((d / BOX.META).read_text(encoding="utf-8"))
            meta["box"] = {"remote": self.remote, "state": state, "n_files": 2, "bytes": 5000}
            (d / BOX.META).write_text(json.dumps(meta), encoding="utf-8")
        pulls = []
        for _ in range(BOX.MAX_PULLING):
            r = start(box=True)
            self.assertEqual(r.status_code, 200, r.text)
            pulls.append(r.json()["upload"])
            mark(pulls[-1])
        # a third Box import is refused before anything is held
        r = start(box=True)
        self.assertEqual(r.status_code, 429, r.text)
        self.assertIn("at most 2 at a time", r.json()["error"])
        self.assertEqual(r.headers.get("retry-after"), "60")
        # a session made anyway (no box flag: an older page, the CLI) cannot start a third pull
        r = start()
        self.assertEqual(r.status_code, 200, r.text)
        third = r.json()["upload"]
        r = self.jpost(f"/predict/api/upload/{third}/box", {"remote": self.remote}, "advanced")
        self.assertEqual(r.status_code, 429, r.text)
        self.assertIn("2 pulls from Box running", r.json()["error"])
        self.assertNotIn("box", json.loads((P.upload_dir(self.w.cfg, third) / BOX.META).read_text(encoding="utf-8")))
        # another person is not counted against this one
        self.assertEqual(start("adv2", box=True).status_code, 200)
        # control: once one pull has finished, a new Box import starts
        mark(pulls[0], "done")
        self.assertEqual(start(box=True).status_code, 200)


class Arrived(unittest.TestCase):
    def test_arrived_only_while_pulling(self):
        d = Path(tempfile.mkdtemp(prefix="cj_boxarr_"))
        self.addCleanup(shutil.rmtree, d, True)
        (d / BOX.FILES).mkdir()
        (d / BOX.FILES / "a.mrc").write_bytes(b"1" * 10)
        (d / BOX.FILES / "b.partial").write_bytes(b"1" * 5)
        (d / BOX.META).write_text("{}", encoding="utf-8")
        meta = {"id": "us_x", "box": {"state": "pulling", "bytes": 100}}
        self.assertEqual(BOX.box_state(d, meta)["arrived"], 15)
        meta["box"]["state"] = "done"
        self.assertNotIn("arrived", BOX.box_state(d, meta))
        shutil.rmtree(d / BOX.FILES)
        meta["box"]["state"] = "pulling"
        self.assertIsNone(BOX.box_state(d, meta)["arrived"])


@browser
@unittest.skipUnless(HAVE_RCLONE, "rclone not installed")
class Browser(TPC.Browser):
    """Edge on the real portal: list, open sub-folders, a refused folder, Up, then pull grid 1 and convert."""

    @classmethod
    def setUpClass(cls):
        cls.saved_cfg = os.environ.get(BOX.CONFIG_ENV)
        super().setUpClass()
        cls.root = make_remote(cls.w.tmp)
        cls.cfg_file = cls.w.tmp / "box_import.json"
        cls.cfg_file.write_text(json.dumps({"rclone": RCLONE, "roots": [cls.root.as_posix() + "/"],
                                            "people": ["adv"]}), encoding="utf-8")
        os.environ[BOX.CONFIG_ENV] = str(cls.cfg_file)

    @classmethod
    def tearDownClass(cls):
        if cls.saved_cfg is None:
            os.environ.pop(BOX.CONFIG_ENV, None)
        else:
            os.environ[BOX.CONFIG_ENV] = cls.saved_cfg
        super().tearDownClass()

    def listed(self, page, text):
        page.wait_for_selector(f'[data-cj-box-out] .cj-predict-box-path:text-is("Folder: {text}")', timeout=30000)

    def test_list_open_pull_convert(self):
        root = self.root.as_posix()
        for width in (1280, 390):
            ctx, page, rec = self.session(width, "advanced")
            try:
                page.goto(self.p.origin + "/predict/new/raw/")
                page.wait_for_selector("#cj-predict-box:not([hidden])")
                page.fill('input[name="session"]', "20261125")
                page.fill('input[name="sample_1"]', "EV prep A")
                # a folder outside the roots: a clear refusal, nothing listed
                page.fill("[data-cj-box-path]", (self.w.tmp / "elsewhere").as_posix())
                page.click("[data-cj-box-list]")
                msg = page.wait_for_selector("[data-cj-box-msg]:not([hidden])", timeout=30000)
                self.assertIn("outside the Box folders this server may read", msg.text_content())
                self.shot(page, f"box_refused_{width}")
                # the root, then sub-folders by click
                page.click("[data-cj-box-root]")
                self.listed(page, root)
                self.assertTrue(page.is_disabled("[data-cj-box-up]"))          # at a root: no Up
                page.click('.cj-predict-box-dirs button:text-is("Lab/")')
                self.listed(page, root + "/Lab")
                page.click('.cj-predict-box-dirs button:text-is("20261125/")')
                self.listed(page, root + "/Lab/20261125")
                names = page.eval_on_selector_all(".cj-predict-box-dirs button", "bs => bs.map(b => b.textContent)")
                self.assertEqual(sorted(names), sorted(["grid2/", XSS_DIR + "/", AMP_DIR + "/"]))   # text, not HTML
                groups = page.eval_on_selector_all(".cj-predict-box-pick b", "bs => bs.map(b => b.textContent)")
                self.assertEqual(groups, ["Grid 1"])                            # the atlas pair is not offered
                self.assertIn("3 files left out", page.text_content("[data-cj-box-out]"))
                self.assertIn("2 files chosen", page.text_content("[data-cj-box-info]"))
                self.shot(page, f"box_listed_{width}")
                # a name with & and quotes shows exactly as on disk: chip, Folder: line, the Files list, the path box
                page.click(".cj-predict-box-dirs button >> text=" + json.dumps(AMP_DIR + "/"))
                want = root + "/Lab/20261125/" + AMP_DIR
                page.wait_for_function("w => { const p = document.querySelector('.cj-predict-box-path');"
                                       " return p && p.textContent === 'Folder: ' + w; }", arg=want, timeout=30000)
                page.click(".cj-predict-box-group summary")
                files = page.eval_on_selector_all(".cj-predict-box-files li", "ls => ls.map(l => l.textContent)")
                self.assertEqual([f.split(" (")[0] for f in files], [AMP_FILE, AMP_FILE + ".mdoc"])
                self.assertEqual(page.input_value("[data-cj-box-path]"), want)
                text = page.text_content("#cj-predict-box")
                self.assertNotIn("&amp;", text.replace(XSS_DIR, ""))
                self.assertNotIn("&#", text)
                self.shot(page, f"box_amp_{width}")
                page.click("[data-cj-box-up]")
                self.listed(page, root + "/Lab/20261125")
                # Up, and back down into grid2 (a grid folder)
                page.click("[data-cj-box-up]")
                self.listed(page, root + "/Lab")
                page.click('.cj-predict-box-dirs button:text-is("20261125/")')
                self.listed(page, root + "/Lab/20261125")
                if width == 390:
                    page.click('.cj-predict-box-dirs button:text-is("grid2/")')
                    self.listed(page, root + "/Lab/20261125/grid2")
                    self.assertEqual(page.eval_on_selector_all(".cj-predict-box-pick b",
                                                               "bs => bs.map(b => b.textContent)"), ["Grid 2"])
                    self.check_clean_but(rec, 403)
                    continue
                # pull grid 1 and convert
                page.click("[data-cj-box-go]")
                page.wait_for_url(re.compile(r".*/predict/convert/20261125_[0-9a-f]{6}/$"), timeout=60000)
                cid = page.url.rstrip("/").split("/")[-1]
                meta = json.loads((self.w.root / P.RAW_TILES / cid / "convert.json").read_text(encoding="utf-8"))
                self.assertEqual((meta["source"]["origin"], meta["source"]["remote"]),
                                 ("box", root + "/Lab/20261125"))
                self.assertEqual(sorted(meta["source"]["sha1"]), ["grid1-pos1.mrc", "grid1-pos1.mrc.mdoc"])
                self.assertEqual(self.wait_done(cid)["state"], "done")
                posts = [u for m, u, _ in rec["requests"] if m == "POST"]
                self.assertTrue(any(u.endswith("/box") for u in posts))
                self.assertFalse([u for u in posts if "/file?" in u])         # no bytes from the browser
                self.shot(page, f"box_converted_{width}")
                self.check_clean_but(rec, 403)
            finally:
                ctx.close()

    def check_clean_but(self, rec, refused):
        """check_clean, except the one refused listing the test asked for (the browser logs its status)."""
        self.assertEqual([b for b in rec["bad"] if b[0] != refused], [])
        self.assertEqual(len([b for b in rec["bad"] if b[0] == refused]), 1)
        self.assertEqual(rec["foreign"], [])
        self.assertEqual(rec["errors"], [])
        self.assertEqual([m for m in rec["console"] if f"status of {refused}" not in m], [])


# only this class's own tests: the inherited ones run in test_predict_convert
for _n in [n for n in dir(TPC.Browser) if n.startswith("test") and n not in Browser.__dict__]:
    setattr(Browser, _n, None)

if __name__ == "__main__":
    unittest.main()
