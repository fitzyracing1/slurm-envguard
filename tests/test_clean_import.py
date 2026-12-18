import os
import unittest
from pathlib import Path
from unittest import mock

from slurm_envguard import build_clean_env, check_clean_import

FIX = Path(__file__).resolve().parent / "fixtures"
BROKEN = FIX / "broken_pkg"
FIXED = FIX / "fixed_pkg"


class CleanImportTests(unittest.TestCase):
    def test_broken_module_fails_without_hf_cache_remote(self):
        rep = check_clean_import("configs.slurm", cwd=BROKEN, pythonpath=BROKEN)
        self.assertFalse(rep.ok)
        self.assertIn("TypeError", rep.results[0].stderr)
        self.assertIn("clean-env check failed", rep.format())

    def test_broken_cli_help_fails(self):
        rep = check_clean_import(cli_module="cli_broken", cwd=BROKEN, pythonpath=BROKEN)
        self.assertFalse(rep.ok)

    def test_fixed_module_and_cli_pass(self):
        rep = check_clean_import(
            "configs.slurm", "cli_fixed", cwd=FIXED, pythonpath=[FIXED]
        )
        self.assertTrue(rep.ok, rep.format())
        self.assertEqual(len(rep.results), 2)

    def test_parent_env_var_is_blanked(self):
        with mock.patch.dict(os.environ, {"HF_CACHE_REMOTE": "/real/cache"}):
            rep = check_clean_import("configs.slurm", cwd=BROKEN, pythonpath=BROKEN)
        self.assertFalse(rep.ok, "blanked var should behave like unset")

    def test_removed_without_dotenv(self):
        env, _ = build_clean_env(cwd=BROKEN, base_env={"HF_CACHE_REMOTE": "/x"})
        self.assertNotIn("HF_CACHE_REMOTE", env)

    def test_dotenv_does_not_leak(self):
        rep = check_clean_import("leak_check", cwd=FIXED, pythonpath=FIXED)
        self.assertTrue(rep.ok, rep.format())

    def test_build_clean_env_lists_dotenv_keys(self):
        env, stripped = build_clean_env(cwd=FIXED, base_env={"PATH": "/bin", "SLURM_JOB_ID": "1"})
        self.assertIn("HF_CACHE_REMOTE", stripped)
        self.assertIn("SLURM_JOB_ID", stripped)
        # In .env, so blanked (blocks the leak) rather than removed.
        self.assertEqual(env["HF_CACHE_REMOTE"], "")
        self.assertNotIn("SLURM_JOB_ID", env)
        self.assertEqual(env["PATH"], "/bin")

    def test_extra_strip_var(self):
        env, stripped = build_clean_env(["MY_VAR"], (), base_env={"MY_VAR": "x", "HF_A": "y"})
        self.assertEqual(stripped, ["MY_VAR"])
        self.assertEqual(env["HF_A"], "y")

    def test_timeout(self):
        rep = check_clean_import("slow", cwd=FIXED, pythonpath=FIXED, timeout=0.5)
        self.assertFalse(rep.ok)
        self.assertTrue(rep.results[0].timed_out)

    def test_requires_target(self):
        with self.assertRaises(ValueError):
            check_clean_import()

    def test_missing_module(self):
        rep = check_clean_import("no_such_module_xyz")
        self.assertFalse(rep.ok)


if __name__ == "__main__":
    unittest.main()
