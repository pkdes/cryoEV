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


if __name__ == "__main__":
    unittest.main()
