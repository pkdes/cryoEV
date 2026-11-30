"""tools/backup_bulk.py on temp roots only, with a plain local folder standing in for the Box remote and an ad-hoc
local crypt remote for the private part.

Known answers: key/token/lock/temp files never reach the remote; a staged file survives a writer doing os.replace on
it in a loop; refused rclone verbs never run; a changed file's old copy lands in <dest>_versions/<stamp>, unique per
run; the manifest matches the remote; last_ok.json only after a passing run; a dry run writes nothing to the remote;
a non-crypt private dest is refused before anything runs; unlistable dirs, unstat-able files and files that never
settle are errors; a > 260-character path is backed up; the check still runs after a copy error.
Needs rclone ($CRYOEV_RCLONE, ~/Desktop/rclone/rclone.exe or PATH) for the end-to-end classes; skips without it.
"""
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))
import backup_bulk as B  # noqa: E402

RCLONE = B.find_rclone()
HAVE_RCLONE = shutil.which(RCLONE) is not None or Path(RCLONE).is_file()

FILES = {
    "registry/registry.jsonl": b'{"id": 1}\n{"id": 2}\n',
    "review/pkg1/edits/img_a.png.json": b'{"edit": {}}',
    "review/pkg1/data.js": b"window.DATA = {};\n",
    "review/pkg1/edits/_attr_log.jsonl": b'{"a": 1}\n',
    "review/pkg1/img_a.png": b"\x89PNG" + bytes(range(256)) * 40,
    "review/pkg1/keyframe.png": b"\x89PNGkf",                 # "key" in a name is not a secret by itself
    "predict/raw_tiles/c1/input/sample_key.csv": b"grid,sample\nA,1\n",
    "job_bundles/ds_x.zip": b"PK" + os.urandom(5000),
}
SECRETS = {
    "review/pkg1/.review_key": b"SECRETVALUE",
    "inference_checks/x/review/token.txt": b"SECRETVALUE",
    "registry/keys/api.json": b"SECRETVALUE",
    "review/pkg1/signing_key.txt": b"SECRETVALUE",
    "jobs/agent_token.json": b"SECRETVALUE",
    "jobs/tunnel.token": b"SECRETVALUE",
    "registry/.registry.lock": b"",
    "registry/live/live.json": b"{}",
    "registry/cache/parse.json": b"{}",
    "review/pkg1/edits/img_b.json.tmp": b"{}",
    "job_bundles/big.zip.part": b"xx",
    "labels/.meta_locks/a.json": b"{}",
    "labels/.building_lv_2/x.json": b"{}",
    "tools/__pycache__/m.pyc": b"x",
}
N_BULK = sum(1 for r in FILES if B.classify(r) == "bulk")


def make_tree(root, files, age_h=3):
    for rel, data in files.items():
        p = Path(root) / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        old = time.time() - age_h * 3600
        os.utime(p, (old, old))


def tree(root):
    root = Path(root)
    if not root.exists():
        return {}
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def stamp(day, hms="000000"):
    return datetime.strptime(day + hms, "%Y%m%d%H%M%S")


class Classify(unittest.TestCase):
    def test_secrets_and_temp_excluded(self):
        for rel in SECRETS:
            self.assertEqual(B.classify(rel), "excluded", rel)

    def test_kinds(self):
        self.assertEqual(B.classify("predict/raw_tiles/c1/input/sample_key.csv"), "text")
        self.assertEqual(B.classify("review/pkg1/edits/x.json"), "text")
        self.assertEqual(B.classify("review/pkg1/data.js"), "text")
        self.assertEqual(B.classify("review/pkg1/img.png"), "bulk")
        self.assertEqual(B.classify("review/pkg1/keyframe.png"), "bulk")
        self.assertEqual(B.classify("job_bundles/ds.zip"), "bulk")
        self.assertTrue(B.is_append("review/p/edits/_attr_log.jsonl"))
        self.assertTrue(B.is_append("jobs/apply_runs.jsonl"))
        self.assertFalse(B.is_append("review/p/edits/a.json"))


class Staging(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="bkb_"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def test_append_log_cut_at_last_newline(self):
        p = self.tmp / "a.jsonl"
        p.write_bytes(b'{"a":1}\n{"b":')
        self.assertEqual(B.stable_read(p, append=True), b'{"a":1}\n')

    def test_moving_file_with_earlier_copy_keeps_it(self):
        src, st = self.tmp / "src", self.tmp / "stage"
        make_tree(src, {"edits/a.json": b"v1"})
        B.stage(src, {"edits/a.json": (2, 0, 0)}, st)
        n = iter(range(1000))
        with mock.patch.object(B, "read_shared", side_effect=lambda p: f"v{next(n)}".encode()):
            res = B.stage(src, {"edits/a.json": (2, 0, 0)}, st)
        self.assertEqual((res["moving"], res["unstaged"]), (["edits/a.json"], []))
        self.assertEqual((st / "edits/a.json").read_bytes(), b"v1")

    def test_moving_file_without_earlier_copy_is_unstaged(self):
        src, st = self.tmp / "src", self.tmp / "stage"
        make_tree(src, {"edits/a.json": b"v1"})
        n = iter(range(1000))
        with mock.patch.object(B, "read_shared", side_effect=lambda p: f"v{next(n)}".encode()):
            res = B.stage(src, {"edits/a.json": (2, 0, 0)}, st)
        self.assertEqual((res["moving"], res["unstaged"]), ([], ["edits/a.json"]))

    def test_uses_read_shared_only(self):
        src, st = self.tmp / "src", self.tmp / "stage"
        make_tree(src, {"edits/a.json": b"v1"})
        real_open = open

        def guarded(f, *a, **k):
            if str(src) in str(f):
                raise AssertionError(f"plain open() on a source file: {f}")
            return real_open(f, *a, **k)
        with mock.patch("builtins.open", guarded):
            res = B.stage(src, {"edits/a.json": (2, 0, 0)}, st)
        self.assertEqual(res["errors"], [])
        self.assertEqual((st / "edits/a.json").read_bytes(), b"v1")

    @unittest.skipUnless(os.name == "nt", "delete-sharing semantics are Windows-only")
    def test_concurrent_os_replace_never_fails(self):
        """Staging never errors and every staged copy is a whole version while a writer os.replace-s the file in a
        loop. Known limit (measured): on a local NTFS file, MoveFileEx onto a target that ANY handle holds open
        fails with PermissionError even with delete sharing, so a writer must retry briefly; one that retries
        10 x 10 ms never fails. read_shared holds the handle ~0.1 ms per read."""
        src, st = self.tmp / "src", self.tmp / "stage"
        target = src / "edits" / "a.json"
        target.parent.mkdir(parents=True)
        versions = [json.dumps({"v": i, "pad": "x" * 20000}).encode() for i in range(5)]
        target.write_bytes(versions[0])
        stop, failures, writes = threading.Event(), [], [0]

        def writer():
            i = 0
            while not stop.is_set():
                tmp = target.with_suffix(".tmp")
                tmp.write_bytes(versions[i % 5])
                for _ in range(10):
                    try:
                        os.replace(tmp, target)
                        writes[0] += 1
                        break
                    except PermissionError:
                        time.sleep(0.01)
                else:
                    failures.append(i)
                i += 1
        th = threading.Thread(target=writer)
        th.start()
        seen = []
        try:
            t_end = time.time() + 3
            while time.time() < t_end:
                res = B.stage(src, {"edits/a.json": (0, 0, 0)}, st)
                self.assertEqual(res["errors"], [])
                if (st / "edits/a.json").is_file():
                    seen.append((st / "edits/a.json").read_bytes())
        finally:
            stop.set()
            th.join()
        self.assertEqual(failures, [], "writer's os.replace failed while staging")
        self.assertGreater(writes[0], 20)
        self.assertTrue(seen)
        self.assertTrue(all(s in versions for s in seen), "a staged copy is not a whole version")


class ScanErrors(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="bkb_"))
        self.addCleanup(shutil.rmtree, B._lp(self.tmp, force=True), ignore_errors=True)

    def test_unlistable_dir_is_an_error(self):
        def fake_walk(top, onerror=None, **k):
            onerror(PermissionError(13, "Access is denied", top + "/locked"))
            return iter([])
        with mock.patch.object(B.os, "walk", fake_walk):
            res = B.scan(self.tmp)
        self.assertEqual(len(res["errors"]), 1)
        self.assertIn("cannot list", res["errors"][0])

    def test_stat_failure_is_an_error(self):
        make_tree(self.tmp, {"a/ok.png": b"1", "a/bad.png": b"2"})
        real = os.stat

        def fake_stat(p, *a, **k):
            if str(p).endswith("bad.png"):
                raise PermissionError(13, "Access is denied", str(p))
            return real(p, *a, **k)
        with mock.patch.object(B.os, "stat", fake_stat):
            res = B.scan(self.tmp)
        self.assertEqual(list(res["bulk"]), ["a/ok.png"])
        self.assertEqual(len(res["errors"]), 1)
        self.assertIn("a/bad.png", res["errors"][0])

    @unittest.skipUnless(os.name == "nt", "the 260-character limit is Windows-only")
    def test_long_path_scanned_staged_and_hashed(self):
        deep = "/".join(["d" * 50] * 5)                       # > 260 characters with the temp prefix
        rel_t, rel_b = f"{deep}/edits/a.json", f"{deep}/img.png"
        for rel, data in ((rel_t, b'{"x": 1}'), (rel_b, b"PNGDATA")):
            p = Path(B._lp(self.tmp / rel, force=True))
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
        self.assertGreater(len(str(self.tmp / rel_t)), 260)
        res = B.scan(self.tmp)
        self.assertEqual(res["errors"], [])
        self.assertEqual((list(res["text"]), list(res["bulk"])), ([rel_t], [rel_b]))
        st = B.stage(self.tmp, res["text"], self.tmp.parent / (self.tmp.name + "_stage"))
        self.addCleanup(shutil.rmtree, B._lp(self.tmp.parent / (self.tmp.name + "_stage"), force=True), True)
        self.assertEqual((st["errors"], st["changed"]), ([], [rel_t]))
        self.assertEqual(B.sha1_file(self.tmp / rel_b), hashlib.sha1(b"PNGDATA").hexdigest())


class Refusals(unittest.TestCase):
    def test_refused_verbs_never_run(self):
        with mock.patch.object(B.subprocess, "run") as run:
            for verb in ("sync", "move", "moveto", "delete", "deletefile", "purge", "rmdir", "rmdirs", "cleanup",
                         "dedupe", "bisync"):
                with self.assertRaises(B.Refused):
                    B.rclone("rclone", verb, "a", "b")
            with self.assertRaises(B.Refused):
                B.rclone("rclone", "copy", "a", "b", "--delete-after")
            run.assert_not_called()

    def test_private_dest_must_be_crypt(self):
        listing = subprocess.CompletedProcess([], 0, "box:      box\nboxcrypt: crypt\ngdrive:   drive\n", "")
        with mock.patch.object(B, "rclone", return_value=listing):
            B.require_crypt("rclone", "boxcrypt:state")
            for bad in ("box:state", "gdrive:x", "nosuch:x", "C:/backup/state", "/tmp/state"):
                with self.assertRaises(RuntimeError, msg=bad):
                    B.require_crypt("rclone", bad)
        B.require_crypt("rclone", ":crypt,remote='/x',password='y':state")
        with self.assertRaises(RuntimeError):
            B.require_crypt("rclone", ":local:/x")

    def test_non_crypt_private_dest_refused_before_anything(self):
        tmp = Path(tempfile.mkdtemp(prefix="bkb_"))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        make_tree(tmp / "src", {"a.json": b"{}"})
        listing = subprocess.CompletedProcess([], 0, "box: box\n", "")
        calls = []

        def fake(exe, verb, *a, **k):
            calls.append(verb)
            return listing
        with mock.patch.object(B, "rclone", fake):
            for do in (False, True):
                with self.assertRaises(RuntimeError):
                    B.run(tmp / "src", str(tmp / "dest"), "rclone", do=do, state=tmp / "state",
                          private_root=tmp / "home", private_dest="box:state")
        self.assertEqual(set(calls), {"listremotes"})
        self.assertFalse((tmp / "state").exists())


@unittest.skipUnless(HAVE_RCLONE, "rclone not found")
class EndToEnd(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="bkb_"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.src, self.state = self.tmp / "CryoAI-laptop", self.tmp / "state"
        self.dest = str(self.tmp / "remote" / "CryoAI-laptop")
        make_tree(self.src, {**FILES, **SECRETS})

    def go(self, do, when=None, min_age_min=0, **kw):
        out = io.StringIO()
        rc = B.run(self.src, self.dest, RCLONE, do=do, state=self.state, now=when or stamp("20261201"),
                   min_age_min=min_age_min, out=lambda s: print(s, file=out), **kw)
        return rc, out.getvalue()

    def test_dry_run_writes_nothing_to_dest_and_lists_excluded(self):
        before = tree(self.src)
        rc, out = self.go(do=False)
        self.assertEqual(rc, 0, out)
        self.assertFalse((self.tmp / "remote").exists())
        self.assertFalse((self.state / "last_ok.json").exists())
        self.assertIn(f"would upload {len(FILES)} files", out)
        self.assertEqual(tree(self.src), before, "dry run touched the source")
        self.assertTrue((self.state / "DRYRUN_20261201-000000.sha1").is_file())
        self.assertFalse(list(self.state.glob("MANIFEST_*")))
        for rel in SECRETS:
            self.assertIn(f"excluded: {rel}", out)

    def test_dry_run_manifests_pruned(self):
        for s in range(5):
            self.assertEqual(self.go(do=False, when=stamp("20261201", f"10000{s}"))[0], 0)
        self.assertEqual(len(list(self.state.glob("DRYRUN_*.sha1"))), B.KEEP_DRYRUN)

    def test_do_uploads_all_but_secrets_with_manifest_and_check(self):
        before = tree(self.src)
        rc, out = self.go(do=True)
        self.assertEqual(rc, 0, out)
        self.assertIn("check ok", out)
        got = tree(self.dest)
        for rel, data in FILES.items():
            self.assertEqual(got.get(rel), data, rel)
        for rel in SECRETS:
            self.assertNotIn(rel, got, f"excluded file uploaded: {rel}")
        self.assertFalse(any(b"SECRETVALUE" in v for v in got.values()))
        man = got[f"{B.MANIFEST_DIR}/MANIFEST_20261201-000000.sha1"].decode().splitlines()
        self.assertEqual(len(man), len(FILES))
        for line in man:
            digest, rel = line.split("  ", 1)
            self.assertEqual(hashlib.sha1(FILES[rel]).hexdigest(), digest)
        ok = json.loads((self.state / "last_ok.json").read_text())
        self.assertEqual((ok["files"], ok["dest"]), (len(FILES), self.dest))
        self.assertEqual(tree(self.src), before, "run touched the source")
        self.assertFalse(any(self.state.glob("files_*.txt")))

    def test_same_day_runs_get_their_own_manifest_and_versions(self):
        self.assertEqual(self.go(do=True, when=stamp("20261202", "010000"))[0], 0)
        rel = "review/pkg1/edits/img_a.png.json"
        (self.src / rel).write_bytes(b'{"edit": {"new": 1}}')
        rc, out = self.go(do=True, when=stamp("20261202", "010005"))
        self.assertEqual(rc, 0, out)
        (self.src / rel).write_bytes(b'{"edit": {"new": 2}}')
        rc, out = self.go(do=True, when=stamp("20261202", "010010"))
        self.assertEqual(rc, 0, out)
        self.assertEqual(Path(self.dest, rel).read_bytes(), b'{"edit": {"new": 2}}')
        vers = Path(self.dest + "_versions")
        self.assertEqual(Path(vers, "20261202-010005", rel).read_bytes(), FILES[rel])
        self.assertEqual(Path(vers, "20261202-010010", rel).read_bytes(), b'{"edit": {"new": 1}}')
        self.assertFalse(Path(self.dest, "_versions").exists(), "versions must be a sibling, not inside dest")
        mans = sorted(p.name for p in Path(self.dest, B.MANIFEST_DIR).glob("*.sha1"))
        self.assertEqual(mans, [f"MANIFEST_20261202-0100{s}.sha1" for s in ("00", "05", "10")])
        self.assertIn("uploaded 1 files", out)

    def test_last_ok_only_on_success(self):
        real = B.rclone

        def failing_check(exe, verb, *a, **k):
            if verb == "checksum":
                return subprocess.CompletedProcess([], 1, "", "ERROR : x: files differ\n1 differences found")
            return real(exe, verb, *a, **k)
        with mock.patch.object(B, "rclone", failing_check):
            rc, out = self.go(do=True)
        self.assertEqual(rc, 1)
        self.assertIn("checksum FAILED (1 differences", out)
        self.assertFalse((self.state / "last_ok.json").exists())

    def test_check_runs_after_copy_error_and_both_reported(self):
        real_copy, verbs = B.copy_list, []
        real = B.rclone

        def rec(exe, verb, *a, **k):
            verbs.append(verb)
            return real(exe, verb, *a, **k)

        def broken_bulk(exe, src, dest, rels, st, dry, state, label, extra=()):
            if label == "bulk":
                return 0, 0, [], ["job_bundles/ds_x.zip: simulated upload failure"]
            return real_copy(exe, src, dest, rels, st, dry, state, label, extra)
        with mock.patch.object(B, "copy_list", broken_bulk), mock.patch.object(B, "rclone", rec):
            rc, out = self.go(do=True)
        self.assertEqual(rc, 1)
        self.assertIn("checksum", verbs)
        self.assertIn("COPY ERROR job_bundles/ds_x.zip: simulated upload failure", out)
        self.assertIn(f"CHECK checksum FAILED (0 differences, {N_BULK} missing)", out)
        self.assertIn("1 copy errors", out)
        self.assertFalse((self.state / "last_ok.json").exists())

    def test_unstaged_moving_file_fails_the_run(self):
        real, n = B.read_shared, iter(range(10**6))

        def flaky(p):
            return f"v{next(n)}".encode() if str(p).endswith("img_a.png.json") else real(p)
        with mock.patch.object(B, "read_shared", flaky):
            rc, out = self.go(do=True)
        self.assertEqual(rc, 1, out)
        self.assertIn("kept changing, never staged", out)
        self.assertFalse((self.state / "last_ok.json").exists())

    def test_age_gate_uses_ctime(self):
        """make_tree backdates mtime, but the files were just created (ctime = now): all bulk files must wait."""
        rc, out = self.go(do=True, min_age_min=60)
        self.assertEqual(rc, 0, out)
        self.assertIn(f"{N_BULK} bulk too young", out)
        self.assertFalse(Path(self.dest, "review/pkg1/img_a.png").exists())

    def test_second_run_with_nothing_changed_uploads_nothing(self):
        self.assertEqual(self.go(do=True)[0], 0)
        rc, out = self.go(do=True, when=stamp("20261202"))
        self.assertEqual(rc, 0, out)
        self.assertIn("uploaded 0 files", out)

    @unittest.skipUnless(os.name == "nt", "the 260-character limit is Windows-only")
    def test_long_path_uploaded(self):
        rel = "/".join(["d" * 50] * 5) + "/img_long.png"
        p = Path(B._lp(self.src / rel, force=True))
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"LONGPNG")
        self.addCleanup(shutil.rmtree, B._lp(self.tmp, force=True), True)
        rc, out = self.go(do=True)
        self.assertEqual(rc, 0, out)
        self.assertEqual(Path(B._lp(Path(self.dest) / rel, force=True)).read_bytes(), b"LONGPNG")

    def test_run_lock_blocks_second_run(self):
        self.state.mkdir(parents=True)
        held = B.acquire_lock(self.state / "run.lock")
        try:
            with self.assertRaises(RuntimeError):
                self.go(do=False)
        finally:
            held.close()


PRIVATE_OK = {
    "portal_roster.json": b'{"users": []}',
    "services.json": b"{}",
    "portal/audit/portal.jsonl": b'{"e": 1}\n{"e": 2}\n',
    "portal/feedback.jsonl": b'{"f": 1}\n',
    "portal-access-preview/roster.json": b"{}",
}
PRIVATE_SECRET = {
    "portal/sessions.json": b"COOKIESECRET",
    "agent_tokens.json": b"TOKENSECRET",
    "cloudflared.token": b"TUNNELSECRET",
    "cloudflare_token.txt": b"CFSECRET",
    "keys/review.key": b"KEYSECRET",
    "someone_signin_link.txt": b"LINKSECRET",
    "portal_roster.json.bak-20261106": b"BAKSECRET",
    "portal/audit/portal.jsonl.lock": b"",
    "portal/data_thumbs/0f/a.jpg": b"jpg",
    "demo_sources/t.json": b"{}",
    "logs/x.log": b"x\n",
    "gate/timings.jsonl": b"{}\n",
    "backup/stage/r.json": b"{}",
}


class PrivateScan(unittest.TestCase):
    def test_secrets_never_staged(self):
        tmp = Path(tempfile.mkdtemp(prefix="bkb_"))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        make_tree(tmp / "home", {**PRIVATE_OK, **PRIVATE_SECRET})
        res = B.private_scan(tmp / "home")
        self.assertEqual(set(res["files"]), set(PRIVATE_OK))
        self.assertEqual(res["errors"], [])
        for rel in ("portal/sessions.json", "agent_tokens.json", "keys/", "demo_sources/", "backup/"):
            self.assertIn(rel, res["excluded"])
        B.stage(tmp / "home", res["files"], tmp / "stage")
        staged = tree(tmp / "stage")
        self.assertEqual(set(staged), set(PRIVATE_OK))
        self.assertFalse(any(b"SECRET" in v for v in staged.values()))


@unittest.skipUnless(HAVE_RCLONE, "rclone not found")
class PrivateCrypt(unittest.TestCase):
    """The private part against an ad-hoc local crypt remote (`:crypt,remote=<dir>,password=<obscured>:`)."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="bkb_"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.src, self.state, self.home = self.tmp / "data", self.tmp / "state", self.tmp / "home"
        make_tree(self.src, {"review/p/a.json": b"{}"})
        make_tree(self.home, {**PRIVATE_OK, **PRIVATE_SECRET})
        pw = subprocess.run([RCLONE, "obscure", "test-only-pw"], capture_output=True, text=True).stdout.strip()
        self.enc = self.tmp / "enc"
        self.crypt = f":crypt,remote='{self.enc.as_posix()}',password='{pw}':"

    def go(self, do, when=None):
        out = io.StringIO()
        rc = B.run(self.src, str(self.tmp / "remote" / "d"), RCLONE, do=do, state=self.state,
                   now=when or stamp("20261201"), min_age_min=0, out=lambda s: print(s, file=out),
                   private_root=self.home, private_dest=self.crypt + "state")
        return rc, out.getvalue()

    def test_dry_run_uploads_nothing_and_prints_lists(self):
        rc, out = self.go(do=False)
        self.assertEqual(rc, 0, out)
        self.assertIn("private include:", out)
        self.assertIn("private exclude:", out)
        self.assertIn("private excluded: portal/sessions.json", out)
        self.assertIn(f"would upload {len(PRIVATE_OK)} files", out.split("private:")[-1])
        self.assertEqual(tree(self.enc), {})

    def test_do_encrypts_cryptchecks_and_versions(self):
        rc, out = self.go(do=True)
        self.assertEqual(rc, 0, out)
        self.assertIn("cryptcheck ok", out)
        enc = tree(self.enc)
        self.assertTrue(enc)
        blob = b"".join(enc.values()) + "".join(enc).encode()
        for needle in (b"COOKIESECRET", b"TOKENSECRET", b"users", b"portal_roster", b"audit"):
            self.assertNotIn(needle, blob, "plaintext on the crypt remote")
        (self.home / "portal_roster.json").write_bytes(b'{"users": [1]}')
        rc, out = self.go(do=True, when=stamp("20261201", "000007"))
        self.assertEqual(rc, 0, out)
        restore = self.tmp / "restore"
        subprocess.run([RCLONE, "copy", self.crypt + "state_versions/20261201-000007", str(restore)], check=True)
        self.assertEqual((restore / "portal_roster.json").read_bytes(), b'{"users": []}')
        self.assertTrue((self.state / "last_ok.json").is_file())

    def test_cryptcheck_failure_blocks_last_ok(self):
        real = B.rclone

        def failing(exe, verb, *a, **k):
            if verb == "cryptcheck":
                return subprocess.CompletedProcess([], 1, "", "ERROR : x: files differ")
            return real(exe, verb, *a, **k)
        with mock.patch.object(B, "rclone", failing):
            rc, out = self.go(do=True)
        self.assertEqual(rc, 1)
        self.assertIn("private cryptcheck FAILED", out)
        self.assertFalse((self.state / "last_ok.json").exists())


if __name__ == "__main__":
    unittest.main()
