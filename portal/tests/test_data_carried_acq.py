"""Data pages for a session whose raw is not on this machine (round 18, #104).

The registry importer keeps the acquisition values of a session's last line when its raw is not read, and ends
acquisition_gap with ACQ_CARRIED. The session page and the lineage step then show the values with a muted "from the
last import" note, never "Acquisition details are not available". An upload session whose summary is one of its
conversions' keeps "Acquisition read from: the uploaded raw files" after the importer adds a local_folder.
Controls: a plain gap (no values) still says "not available"; a lab session with its own values is not called an
upload's. No files, no registry: records are built here.

  python -m unittest portal.tests.test_data_carried_acq -v
"""
import ast
import re
import sys
import unittest
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from portal import upload_sessions as US  # noqa: E402
from portal.modules.data import details as DT  # noqa: E402
from portal.modules.data import lineage as LN  # noqa: E402
from portal.modules.data import render as RD  # noqa: E402

NOT_AVAILABLE = "Acquisition details are not available"
ACQ = {"instrument": "Glacios", "magnification": [11000], "pixel_size_a": [7.362], "n_mdoc": 24}


def session(sid="20991125", **kw):
    return {"schema": "session/1", "id": sid, "date": f"{sid[:4]}-{sid[4:6]}-{sid[6:8]}", "status": "processed",
            "logged": "2099-01-01T00:00:00", **kw}


def records_of(record):
    recs = defaultdict(dict)
    recs["session"][record["id"]] = record
    return recs


def carried(gap="no `2. Raw images/` folder: raw metadata not read"):
    return f"{gap}; {US.ACQ_CARRIED}"


class CarriedAcquisition(unittest.TestCase):
    def setUp(self):
        for mod in (DT, LN):
            p = mock.patch.object(mod, "session_images", lambda *a, **k: [])
            p.start()
            self.addCleanup(p.stop)

    def page(self, record):
        d = DT.detail_session(records_of(record), record)
        return d, RD.render_detail(d, None)

    def lineage_note(self, record):
        viewer = SimpleNamespace(user={"role": "admin"})
        return LN.Lineage(records_of(record), viewer).describe_session(record["id"], record)[4]

    def test_suffix_matches_the_importer(self):
        src = (ROOT / "registry" / "importers.py").read_text(encoding="utf-8")
        self.assertEqual(ast.literal_eval(re.search(r"^ACQ_CARRIED = (\"[^\"]+\")", src, re.M).group(1)),
                         US.ACQ_CARRIED)

    def test_carried_values_shown_with_a_muted_note(self):
        rec = session(local_folder="proc/20991125", acquisition_gap=carried(), **ACQ)
        d, html = self.page(rec)
        self.assertTrue(d["gap_carried"])
        self.assertEqual(dict((f[0], f[1]) for f in d["fields"]).get("Instrument"), "Glacios")
        self.assertIn(f'<p class="cj-mut">{US.CARRIED_NOTE}</p>', html)
        self.assertNotIn(NOT_AVAILABLE, html)
        self.assertEqual(self.lineage_note(rec), US.CARRIED_NOTE)

    def test_control_plain_gap_still_not_available(self):
        rec = session(local_folder="proc/20991125", acquisition_gap="no `2. Raw images/` folder: raw metadata not read")
        d, html = self.page(rec)
        self.assertFalse(d["gap_carried"])
        self.assertIn(NOT_AVAILABLE, html)
        self.assertNotIn(US.CARRIED_NOTE, html)
        self.assertTrue(self.lineage_note(rec).startswith(NOT_AVAILABLE))
        # the suffix without any values (nothing was carried) is not a carried summary either
        self.assertFalse(US.acquisition_carried(session(acquisition_gap=carried())))

    def test_upload_session_keeps_upload_wording_after_local_folder(self):
        """20261125: the portal made the session from an upload (top-level = a conversion's summary); the importer
        later added local_folder (and the carried gap). Still 'read from the uploaded raw files', no gap note."""
        conv = [{"id": "20991125_b50f11", "uploaded_by": "adv", "acquisition": dict(ACQ)},
                {"id": "20991125_1c5996", "uploaded_by": "adv", "acquisition": dict(ACQ, n_mdoc=20)}]
        for extra in ({}, {"local_folder": "proc/20991125", "acquisition_gap": carried()}):
            with self.subTest(extra=sorted(extra)):
                rec = session(conversions=conv, **ACQ, **extra)
                d, html = self.page(rec)
                self.assertIn(["Acquisition read from", "the uploaded raw files", None], d["fields"])
                self.assertNotIn(NOT_AVAILABLE, html)
                self.assertNotIn(US.CARRIED_NOTE, html)

    def test_control_lab_values_are_not_called_an_upload(self):
        """A lab session with an upload whose own summary differs from every conversion's: the lab read it."""
        conv = [{"id": "20991125_b50f11", "uploaded_by": "adv", "acquisition": dict(ACQ, n_mdoc=20)}]
        rec = session(conversions=conv, local_folder="proc/20991125", **ACQ)
        d, _ = self.page(rec)
        self.assertNotIn(["Acquisition read from", "the uploaded raw files", None], d["fields"])
        self.assertFalse(US.acquisition_is_upload(rec))


if __name__ == "__main__":
    unittest.main()
