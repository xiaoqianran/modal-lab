import unittest

from scripts.inspect_blenderworld import summarize_rows


class TestBlenderWorldInspection(unittest.TestCase):
    def test_streaming_summary(self):
        rows = ({"task_id": i, "modality": "image", "metadata": {"category": "scene"} if i else None,
                 "reference_images": ["image.png"] if i else [], "query": "x" * 400}
                for i in range(8))
        result = summarize_rows(rows)
        self.assertEqual(result["TASKS"], 8)
        self.assertEqual(result["COUNT_MODALITY"], [("image", 8)])
        self.assertEqual(dict(result["COUNT_CATEGORY"]), {"missing": 1, "scene": 7})
        self.assertEqual(result["RESOURCE_reference_images"], {"total": 7, "tasks": 7})
        self.assertEqual(len(result["SAMPLES"]), 6)
        self.assertEqual(len(result["SAMPLES"][0]["query"]), 350)

    def test_empty_stream(self):
        result = summarize_rows(iter(()))
        self.assertEqual(result["TASKS"], 0)
        self.assertEqual(result["FIELDS"], [])
        self.assertEqual(result["SAMPLES"], [])
