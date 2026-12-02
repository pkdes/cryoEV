"""Data pages for records whose folder is not on this machine (round 19, #112).

The registry importer keeps a session's, an image's, a training export's or a dataset's values from its last line
when the folder they come from is gone (moved to Box), and says so in folder_gap (ending FOLDER_CARRIED). The
session, dataset and export pages and their lineage steps then show a muted note. Controls: the same records without
folder_gap show no note; a folder_gap that does not end with the importer's suffix is not a carry; the gap text is
never rendered (only the fixed note, escaped). No files, no registry: records are built here.

  python -m unittest portal.tests.test_data_folder_gone -v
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
from portal.modules.data import details as DT  # noqa: E402
from portal.modules.data import lineage as LN  # noqa: E402
from portal.modules.data import records as RC  # noqa: E402
from portal.modules.data import render as RD  # noqa: E402

NOTE_HTML = f'<p class="cj-mut">{RC.esc(RC.FOLDER_NOTE)}</p>'
EVIL = "<script>alert(1)</script>"


def gap(reason="session folder not on this machine: local_folder, sample_labels"):
    return f"{reason} {EVIL} {RC.FOLDER_CARRIED}"


def session(sid="20991125", **kw):
    return {"schema": "session/1", "id": sid, "date": f"{sid[:4]}-{sid[4:6]}-{sid[6:8]}", "status": "processed",
            "local_folder": f"Cryo-image-processing/{sid}", "sample_labels": {"1": "Sample A"},
            "logged": "2099-01-01T00:00:00", **kw}


def dataset(did="roboflow_20991125_synth", **kw):
    return {"schema": "dataset/1", "id": did, "status": "trained", "created": "2099-11-25T00:00:00",
            "source": {"kind": "roboflow_export", "id": "roboflow - synth"}, "export": "roboflow - synth",
            "counts_trained": {"train": 2, "valid": 1}, "logged": "2099-01-01T00:00:00", **kw}


def export(eid="roboflow - synth", **kw):
    return {"schema": "roboflow_export/1", "id": eid, "path": "x", "counts": {"train": {"images": 2}},
            "classes": ["ev"], "derived_from": "roboflow - synth v0", "logged": "2099-01-01T00:00:00", **kw}


def records_of(*recs):
    out = defaultdict(dict)
    for r in recs:
        out[r["schema"].split("/")[0]][r["id"]] = r
    return out


class FolderGoneNote(unittest.TestCase):
    def setUp(self):
        for mod in (DT, LN):
            p = mock.patch.object(mod, "session_images", lambda *a, **k: [])
            p.start()
            self.addCleanup(p.stop)
        self.viewer = SimpleNamespace(user={"role": "admin", "id": "adm"}, cfg=None, can_see=lambda *a, **k: True,
                                      may_see=lambda *a, **k: True)

    def test_suffix_matches_the_importer(self):
        src = (ROOT / "registry" / "importers.py").read_text(encoding="utf-8")
        self.assertEqual(ast.literal_eval(re.search(r"^FOLDER_CARRIED = (\"[^\"]+\")", src, re.M).group(1)),
                         RC.FOLDER_CARRIED)
        self.assertEqual(re.search(r'^FOLDER_GAP = "([^"]+)"', src, re.M).group(1), "folder_gap")

    def pages(self, rec):
        recs = records_of(rec)
        kind = rec["schema"].split("/")[0]
        if kind == "session":
            d = DT.detail_session(recs, rec)
        elif kind == "dataset":
            d = DT.detail_dataset(recs, rec, self.viewer, None)
        else:
            d = DT.detail_images(recs, kind, rec, self.viewer, None)
        return d, RD.render_detail(d, None)

    def lineage_note(self, rec):
        walker = LN.Lineage(records_of(rec), SimpleNamespace(user={"role": "admin"}))
        kind = rec["schema"].split("/")[0]
        with mock.patch.object(LN, "list_trace", lambda *a, **k: None):
            if kind == "session":
                return walker.describe_session(rec["id"], rec)[4]
            if kind == "dataset":
                return walker.describe_dataset(rec["id"], rec)[4]
            return walker.describe_export(rec["id"], rec)[4]

    def test_note_on_session_dataset_export_pages_and_lineage(self):
        for rec in (session(folder_gap=gap()), dataset(folder_gap=gap("source export not here:")),
                    export(folder_gap=gap("export folder has no COCO:"))):
            with self.subTest(rec["schema"]):
                d, html = self.pages(rec)
                self.assertTrue(d["folder_carried"])
                self.assertIn(NOTE_HTML, html)
                self.assertNotIn(EVIL, html)                    # the gap text itself is never rendered
                note = self.lineage_note(rec)
                self.assertTrue(note.endswith(RC.FOLDER_NOTE), note)

    def test_session_keeps_lab_labels_while_its_folder_is_away(self):
        """local_folder carried: the portal still reads sample_labels as the lab's, not an upload's."""
        from portal import upload_sessions as US
        rec = session(folder_gap=gap())
        self.assertEqual(US.lab_labels(rec), {"1": "Sample A"})
        self.assertEqual(US.upload_labels(rec), {})

    def test_control_no_gap_no_note(self):
        for rec in (session(), dataset(), export()):
            with self.subTest(rec["schema"]):
                d, html = self.pages(rec)
                self.assertFalse(d["folder_carried"])
                self.assertNotIn(RC.esc(RC.FOLDER_NOTE), html)
                note = self.lineage_note(rec)
                self.assertTrue(note is None or RC.FOLDER_NOTE not in note, note)

    def test_control_other_gap_text_is_not_a_carry(self):
        self.assertFalse(RC.folder_carried(session(folder_gap="something else")))
        self.assertFalse(RC.folder_carried(session(folder_gap=None)))
        self.assertFalse(RC.folder_carried({"folder_gap": ["x", RC.FOLDER_CARRIED]}))
        self.assertTrue(RC.folder_carried(session(folder_gap=gap())))


if __name__ == "__main__":
    unittest.main()
