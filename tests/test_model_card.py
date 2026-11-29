"""The model card describes the checkpoint that actually ships, and the AI documentation stays accurate."""
import hashlib
import json
import os
import re
import unittest

from novuspipeline import gnn_model, local_llm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CARD = gnn_model.MODEL_CARD_PATH


def read(path: str) -> str:
    with open(path, encoding="utf-8") as f:
        return f.read()


class TestModelCard(unittest.TestCase):

    def setUp(self) -> None:
        self.card = read(CARD)
        self.metadata = json.loads(read(gnn_model.METADATA_PATH))

    def test_card_identifies_the_shipped_checkpoint(self):
        with open(gnn_model.CHECKPOINT_PATH, "rb") as f:
            digest = hashlib.sha256(f.read()).hexdigest()
        self.assertIn(digest, self.card, "the checkpoint changed: update MODEL_CARD.md (identity, metrics, provenance)")
        self.assertEqual(gnn_model.checkpoint_sha256(), digest)
        self.assertIn(self.metadata["trained_at"], self.card)

    def test_card_covers_every_label_and_the_headline_metrics(self):
        for label in self.metadata["labels"]:
            self.assertIn(f"`{label}`", self.card)
        for split in ("val", "val_real", "test", "test_real", "test_external"):
            numbers = self.metadata[split]
            self.assertIn(f"{numbers['samples']:,}", self.card, split)
            self.assertIn(str(numbers["macro_f1"]), self.card, split)

    def test_card_states_which_labels_lack_real_code_evidence(self):
        real = ("val_real", "test_real", "test_external")
        for label in self.metadata["labels"]:
            positives = sum(self.metadata[s]["support"][label] for s in real)
            if positives <= 2:
                row = next(line for line in self.card.splitlines() if line.startswith(f"| `{label}`") and "/" in line)
                self.assertRegex(row, r"unmeasured", label)

    def test_provenance_is_recorded_or_the_gap_is_declared(self):
        if "provenance" in self.metadata:
            self.assertNotIn("Provenance gap for this checkpoint", self.card,
                             "metadata.json now records provenance: describe it in the card")
        else:
            self.assertIn("Provenance gap for this checkpoint", self.card)

    def test_status_points_to_the_card(self):
        status = gnn_model.get_gnn_status()
        self.assertEqual(status["model_card"], CARD)
        self.assertRegex(status["checkpoint_sha256"] or "", r"^[0-9a-f]{64}$")

    def test_card_ships_with_the_package(self):
        self.assertEqual(os.path.dirname(CARD), os.path.dirname(gnn_model.CHECKPOINT_PATH))


class TestAiDocumentation(unittest.TestCase):

    def test_documented_defaults_and_settings_match_the_code(self):
        doc = read(os.path.join(ROOT, "docs", "ai.md"))
        self.assertIn(f"`{local_llm.DEFAULT_BASE_MODEL}`", doc)
        worker = read(local_llm.WORKER_SCRIPT) + read(local_llm.__file__)
        for variable in sorted(set(re.findall(r"NOVUS_LLM_[A-Z_]+", worker)) - {"NOVUS_LLM_ALLOWED_MODELS"}):
            self.assertIn(f"`{variable}`", doc, f"{variable} is read by the code but not documented in docs/ai.md")
        self.assertIn(local_llm.SYSTEM_PROMPT[:60], doc.replace("\n", " "))


if __name__ == "__main__":
    unittest.main()
