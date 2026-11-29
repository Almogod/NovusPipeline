"""Which local LLM may load: the policy's `llm_models` allowlist, revision pinning, no telemetry."""
import importlib.util
import json
import os
import tempfile
import unittest
from unittest import mock

from novuspipeline import local_llm, policy
from test_enterprise import PolicyTestCase

MODEL = "unsloth/Qwen3.5-2B"


def load_worker(env: dict[str, str]):
    """A fresh copy of llm_worker.py (it reads its settings at import, like the real worker process)."""
    spec = importlib.util.spec_from_file_location("llm_worker_under_test", local_llm.WORKER_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    with mock.patch.dict(os.environ, env, clear=False):
        spec.loader.exec_module(module)
    return module


class TestModelPolicy(PolicyTestCase):

    def test_unset_allows_any_model(self):
        self.set_policy("allow_llm = true\n")
        self.assertIsNone(policy.current().model_denial(MODEL, ""))

    def test_names_revisions_and_the_empty_list(self):
        self.set_policy(f'llm_models = ["{MODEL}", "acme/coder@abc123"]\n')
        active = policy.current()
        self.assertIsNone(active.model_denial(MODEL, ""))
        self.assertIsNone(active.model_denial(MODEL, "anything"))
        self.assertIsNone(active.model_denial("acme/coder", "abc123"))
        self.assertIn("at revision `def456`", active.model_denial("acme/coder", "def456"))
        self.assertIn("no revision pinned", active.model_denial("acme/coder", ""))
        self.assertIn("allowed:", active.model_denial("other/model", ""))
        self.set_policy("llm_models = []\n")
        self.assertIn("allows no local LLM model", policy.current().model_denial(MODEL, ""))
        self.assertIn("llm_models = []", policy.current().describe())  # shown even though empty

    def test_several_policy_files_only_allow_what_all_allow(self):
        with open(self.system_policy, "w", encoding="utf-8") as f:
            f.write(f'llm_models = ["{MODEL}", "acme/coder"]\n')
        self.set_policy('llm_models = ["acme/coder", "third/model"]\n')
        active = policy.current()
        self.assertEqual(active.llm_models, ("acme/coder",))
        self.assertIsNotNone(active.model_denial(MODEL, ""))
        self.assertIsNotNone(active.model_denial("third/model", ""))
        self.assertIsNone(active.model_denial("acme/coder", ""))

    def test_a_wrong_type_fails_closed(self):
        self.set_policy('llm_models = "not a list"\n')
        with self.assertRaises(policy.PolicyError):
            policy.current()


class TestConfiguredModel(unittest.TestCase):

    def test_base_model_and_revision_from_the_environment(self):
        with mock.patch.dict(os.environ, {"NOVUS_LLM_BASE_MODEL": "acme/coder", "NOVUS_LLM_REVISION": " abc ",
                                          "NOVUS_LLM_PATH": ""}):
            self.assertEqual(local_llm.configured_model(), ("acme/coder", "abc"))

    def test_an_adapter_names_its_base_model(self):
        with tempfile.TemporaryDirectory() as adapter:
            with open(os.path.join(adapter, "adapter_config.json"), "w", encoding="utf-8") as f:
                json.dump({"base_model_name_or_path": "acme/base"}, f)
            with mock.patch.dict(os.environ, {"NOVUS_LLM_PATH": adapter, "NOVUS_LLM_ADAPTER": "1",
                                              "NOVUS_LLM_REVISION": ""}):
                self.assertEqual(local_llm.configured_model(), ("acme/base", ""))
            with mock.patch.dict(os.environ, {"NOVUS_LLM_PATH": adapter, "NOVUS_LLM_ADAPTER": "0",
                                              "NOVUS_LLM_BASE_MODEL": MODEL}):
                self.assertEqual(local_llm.configured_model()[0], MODEL)


class TestWorkerStart(PolicyTestCase):

    def start(self):
        worker = local_llm.LLMWorker()
        with mock.patch.object(local_llm, "llm_python", return_value="python"), \
                mock.patch.object(local_llm.subprocess, "Popen") as popen, \
                mock.patch.object(local_llm.threading, "Thread"), \
                mock.patch.dict(os.environ, {"NOVUS_LLM_BASE_MODEL": MODEL, "NOVUS_LLM_PATH": "",
                                             "NOVUS_DATA_DIR": self.admin.name}):
            try:
                worker._start()
            except RuntimeError as e:
                return popen, str(e)
        return popen, None

    def test_a_refused_model_never_starts_the_worker(self):
        self.set_policy('llm_models = ["acme/coder"]\n')
        popen, error = self.start()
        popen.assert_not_called()
        self.assertIn("does not allow", error)

    def test_the_worker_gets_the_allowlist_and_no_telemetry(self):
        self.set_policy(f'llm_models = ["{MODEL}"]\nllm_offline = true\n')
        popen, error = self.start()
        self.assertIsNone(error)
        env = popen.call_args.kwargs["env"]
        self.assertEqual(env["HF_HUB_DISABLE_TELEMETRY"], "1")
        self.assertEqual(json.loads(env["NOVUS_LLM_ALLOWED_MODELS"]), [MODEL])
        self.assertEqual(env["NOVUS_LLM_OFFLINE"], "1")

    def test_without_a_policy_list_the_worker_is_not_restricted(self):
        popen, error = self.start()
        self.assertIsNone(error)
        self.assertNotIn("NOVUS_LLM_ALLOWED_MODELS", popen.call_args.kwargs["env"])

    def test_proposals_fall_back_to_rules_and_say_why(self):
        self.set_policy('llm_models = ["acme/coder"]\n')
        with mock.patch.dict(os.environ, {"NOVUS_FAST_TEST": "0", "NOVUS_LLM_BASE_MODEL": MODEL, "NOVUS_LLM_PATH": ""}), \
                mock.patch.object(local_llm._WORKER, "request", side_effect=AssertionError("worker used")):
            proposal = local_llm.propose_modernization("def f():\n    return 1\n", "")
        self.assertEqual(proposal["engine"], "rule-based")
        self.assertIn("does not allow", proposal["error"])


class TestWorkerCheck(unittest.TestCase):

    def test_the_worker_checks_the_model_it_loads(self):
        worker = load_worker({"NOVUS_LLM_ALLOWED_MODELS": json.dumps([MODEL, "acme/coder@abc"]),
                              "NOVUS_LLM_REVISION": ""})
        self.assertTrue(worker.model_allowed(MODEL, None))
        self.assertTrue(worker.model_allowed("acme/coder", "abc"))
        self.assertFalse(worker.model_allowed("acme/coder", None))
        self.assertFalse(worker.model_allowed("other/model", None))

    def test_revision_pin_and_unrestricted_default(self):
        worker = load_worker({"NOVUS_LLM_REVISION": "deadbeef", "NOVUS_LLM_ALLOWED_MODELS": ""})
        self.assertEqual(worker.REVISION, "deadbeef")
        self.assertTrue(worker.model_allowed("any/model", "deadbeef"))


if __name__ == "__main__":
    unittest.main()
