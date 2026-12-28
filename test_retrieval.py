import unittest
from unittest.mock import Mock

from streamlit.testing.v1 import AppTest

from retrieval import ranked_search, search_sample


class SearchTests(unittest.TestCase):
    def test_equipment_ids(self):
        self.assertEqual(search_sample("P-10"), [])
        self.assertEqual(search_sample("  "), [])
        self.assertEqual(search_sample("p-101 vibration")[0][2], ["p-101", "vibration"])

    def test_merge_with_failure(self):
        a, b, broken = Mock(), Mock(), Mock()
        a.similarity_search_with_score.return_value = [("x", .4), ("y", .5)]
        b.similarity_search_with_score.return_value = [("z", .2)]
        broken.similarity_search_with_score.side_effect = RuntimeError()
        hits, failed = ranked_search({"a": a, "b": b, "c": broken}, "pump", 2)
        self.assertEqual(hits, [("z", .2), ("x", .4)])
        self.assertEqual(failed, ["c"])
        a.similarity_search_with_score.assert_called_once_with("pump", k=2)

    def test_demo(self):
        ui = AppTest.from_file("app.py", default_timeout=30).run()
        ui.toggle[0].set_value(True).run()
        self.assertFalse(ui.exception)
        self.assertEqual(ui.metric[2].value, "2")
        ui.text_input[0].set_value("unlisted").run()
        self.assertEqual(ui.metric[1].value, "0")

    def test_search_without_generation(self):
        from types import SimpleNamespace
        store = Mock()
        doc = SimpleNamespace(metadata={"source": "pump.txt"}, page_content="Check WO-42")
        store.similarity_search_with_score.return_value = [(doc, 0.15)]
        ui = AppTest.from_file("app.py", default_timeout=30)
        ui.session_state["file_vectorstores"] = {"pump.txt": store}
        ui.session_state["indices_restored"] = True
        ui.run()
        ui.checkbox[0].set_value(True)
        next(b for b in ui.button if b.label == "Run Intelligence Query").click().run()
        self.assertFalse(ui.exception)
        self.assertIn("Check WO-42", [element.value for element in ui.text])
