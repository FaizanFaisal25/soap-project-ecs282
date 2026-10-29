from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from soap_data.adapters.aci_bench import load as load_aci
from soap_data.adapters.omi_health import load as load_omi
from soap_data.adapters.primock57 import parse_textgrid
from soap_data.normalize import parse_soap_sections, text


class NormalizationTests(unittest.TestCase):
    def test_text_preserves_words_and_normalizes_line_endings(self) -> None:
        self.assertEqual(text("  10 mg\r\nnot taking  "), "10 mg\nnot taking")

    def test_soap_parser_is_best_effort(self) -> None:
        parsed, status = parse_soap_sections("S: symptoms\nO: vitals\nA: likely viral\nP: follow up")
        self.assertEqual(status, "parsed")
        self.assertEqual(parsed["subjective"], "symptoms")
        self.assertEqual(parsed["plan"], "follow up")
        self.assertEqual(parse_soap_sections("free text"), (None, "unparsed"))


class AdapterTests(unittest.TestCase):
    def test_aci_json_adapter(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "train.json"
            path.write_text(json.dumps([{"id": "x1", "dialogue": "Doctor: Hello\nPatient: Pain", "note": "S: pain\nO: none\nA: headache\nP: rest"}]), encoding="utf-8")
            records = load_aci(root)
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["source"]["source_split"], "train")
            self.assertEqual(len(records[0]["conversation"]["turns"]), 2)

    def test_primock_textgrid_intervals(self) -> None:
        sample = '''File type = "ooTextFile"\nObject class = "TextGrid"\nxmin = 0\nxmax = 4\ntiers? <exists>\nsize = 1\nitem []:\n    item [1]:\n        class = "IntervalTier"\n        name = "Doctor"\n        xmin = 0\n        xmax = 4\n        intervals: size = 2\n        intervals [1]:\n            xmin = 0\n            xmax = 1\n            text = ""\n        intervals [2]:\n            xmin = 1\n            xmax = 4\n            text = "Take 10 mg."\n'''
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "sample.TextGrid"
            path.write_text(sample, encoding="utf-8")
            turns = parse_textgrid(path, "Doctor")
            self.assertEqual(len(turns), 1)
            self.assertEqual(turns[0]["text"], "Take 10 mg.")
            self.assertEqual(turns[0]["start"], 1.0)

    def test_omi_selection_is_stable_and_disjoint(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rows = [{"dialogue": f"Doctor: visit {i}\nPatient: symptom {i}", "soap": f"S: symptom {i}\nO: none\nA: dx {i}\nP: follow up"} for i in range(12)]
            (root / "test.json").write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
            (root / "validation.json").write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
            first = load_omi(root, seed=8, test_sample_size=5, validation_sample_size=4)
            second = load_omi(root, seed=8, test_sample_size=5, validation_sample_size=4)
            self.assertEqual([r["example_id"] for r in first[0]], [r["example_id"] for r in second[0]])
            self.assertEqual(len(first[1]), 4)
            self.assertTrue(all(r["study"]["partition"] == "development" for r in first[1]))


if __name__ == "__main__":
    unittest.main()
