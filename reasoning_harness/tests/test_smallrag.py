from importlib.util import find_spec
from unittest import TestCase, skipUnless




@skipUnless(find_spec("onnxruntime") and find_spec("tokenizers"), "install the rag extra")
class GroundingTests(TestCase):
    @classmethod
    def setUpClass(cls):
        from smallrag import Reader
        cls.reader = Reader()

    def test_file_identity_and_offsets_survive_windowing(self):
        text = "Café notes. " * 230 + "The observatory telescope was built in Lisbon."
        docs = {"archive": "The aquarium opens at noon.", "handbook": text}
        result = self.reader.ask(docs, "Where was the observatory telescope built?")
        self.assertEqual((result["source"], result["answer"]), ("handbook", "Lisbon"))
        self.assertEqual(text[result["start"]:result["end"]], result["answer"])

    def test_missing_answer(self):
        docs = {"notes": "The observatory opens at nine in the morning. Its telescope was built in Lisbon."}
        self.assertIsNone(self.reader.ask(docs, "How much does a ticket cost?")["answer"])
        self.assertIsNone(self.reader.ask({"blank": "  "}, "Where?")["answer"])
