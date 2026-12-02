"""cryoev import-raw's dry run of a SmartScope folder (TODO #116): fields per grid folder, the flat names they are
pulled as, and what is left out counted by reason (a session leaves out hundreds of maps; they are not listed one
by one)."""
import contextlib
import io
import unittest

from cryoev.commands import importraw as IR


class DryRun(unittest.TestCase):
    def test_smartscope_listing_is_summarised(self):
        files = [{"name": f"4_HEK__HEK_square1_hole{i}_0_hm.mrc{x}", "size": 2 ** 20, "path": f"4_HEK/raw/f{i}{x}"}
                 for i in range(5) for x in ("", ".mdoc")]
        left = [{"name": f"4_HEK__HEK_square{i}.mrc", "why": "SmartScope: not a high-mag field"} for i in range(40)]
        left.append({"name": "4_HEK__HEK_atlas.mrc", "why": "excluded"})
        grids = [{"folder": "4_HEK", "fields": 5, "bytes": 10 * 2 ** 20}]
        listed = {"files": files, "left": left, "total": 10 * 2 ** 20,
                  "smartscope": {"layout": "session", "grids": grids}}
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            IR.print_smartscope(listed, show=3)
        out = buf.getvalue()
        self.assertIn("SmartScope session folder: 5 high-mag field(s)", out)
        self.assertIn("4_HEK", out)
        self.assertIn("... and 7 more", out)
        self.assertIn("   40  SmartScope: not a high-mag field", out)
        self.assertIn("    1  excluded", out)
        self.assertNotIn("HEK_square7.mrc", out)          # the left-out maps are counted, not listed


class Cancel(unittest.TestCase):
    def test_cancel_dry_run_writes_nothing_and_needs_no_from(self):
        import os
        import subprocess
        import sys
        from pathlib import Path
        env = {k: v for k, v in os.environ.items() if k not in ("CRYOEV_URL", "CRYOEV_TOKEN")}
        repo = Path(__file__).resolve().parent.parent.parent
        p = subprocess.run([sys.executable, "-m", "cryoev", "import-raw", "--cancel", "us_0123456789ab"], cwd=repo,
                           env=env, capture_output=True, text=True, timeout=120)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("would cancel upload us_0123456789ab", p.stdout)
        self.assertIn("DRY RUN: nothing was written", p.stdout)
        p = subprocess.run([sys.executable, "-m", "cryoev", "import-raw", "--cancel", "../x"], cwd=repo, env=env,
                           capture_output=True, text=True, timeout=120)
        self.assertNotEqual(p.returncode, 0)
        p = subprocess.run([sys.executable, "-m", "cryoev", "import-raw"], cwd=repo, env=env,
                           capture_output=True, text=True, timeout=120)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("--from and --session", p.stdout + p.stderr)


if __name__ == "__main__":
    unittest.main()
