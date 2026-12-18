import os
import unittest
from dataclasses import dataclass
from unittest import mock

from slurm_envguard import (
    EnvPath,
    MissingEnvConfigError,
    ProfileSpec,
    env_path,
    validate_profile,
)

HF_FIELDS = {
    "hf_home": "HF_CACHE_REMOTE",
    "hf_hub_cache": "HF_CACHE_REMOTE",
    "hf_assets_cache": "HF_CACHE_REMOTE",
    "hf_datasets_cache": "HF_CACHE_REMOTE",
}


@dataclass(frozen=True)
class Marenostrum:
    hf_home: str | None = None
    hf_hub_cache: str | None = None
    hf_assets_cache: str | None = None
    hf_datasets_cache: str | None = None


class EnvPathTests(unittest.TestCase):
    def test_unset_returns_none_without_typeerror(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(env_path("HF_CACHE_REMOTE", "huggingface"))

    def test_blank_and_whitespace_count_as_unset(self):
        for value in ("", "   ", "\t"):
            with mock.patch.dict(os.environ, {"HF_CACHE_REMOTE": value}):
                self.assertIsNone(env_path("HF_CACHE_REMOTE", "huggingface/hub"))

    def test_default_used_when_unset(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(env_path("SCRATCH", "x", default="/tmp/x"), "/tmp/x")

    def test_joins_parts(self):
        with mock.patch.dict(os.environ, {"HF_CACHE_REMOTE": "/scratch/cache"}):
            self.assertEqual(
                env_path("HF_CACHE_REMOTE", "huggingface/hub"),
                "/scratch/cache/huggingface/hub",
            )
            self.assertEqual(env_path("HF_CACHE_REMOTE"), "/scratch/cache")

    def test_expands_tilde(self):
        with mock.patch.dict(os.environ, {"SCRATCH": "~/scratch"}):
            self.assertEqual(env_path("SCRATCH", "a"), os.path.expanduser("~/scratch/a"))

    def test_lazy_envpath_reads_env_when_used(self):
        p = EnvPath("HF_CACHE_REMOTE", "huggingface")
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(p.resolve())
            self.assertFalse(p.is_resolved)
            self.assertEqual(p, None)
            with self.assertRaises(TypeError):
                os.fspath(p)
        with mock.patch.dict(os.environ, {"HF_CACHE_REMOTE": "/c"}):
            self.assertEqual(os.fspath(p), "/c/huggingface")
            self.assertEqual(str(p), "/c/huggingface")
            self.assertEqual(p, "/c/huggingface")


class ValidateProfileTests(unittest.TestCase):
    def test_message_matches_amalia_pr3_for_mapping(self):
        with self.assertRaises(MissingEnvConfigError) as cm:
            validate_profile("marenostrum", Marenostrum(), HF_FIELDS)
        self.assertEqual(
            str(cm.exception),
            "SLURM profile 'marenostrum' needs HF_CACHE_REMOTE to be set "
            "(in the environment or in .env); unresolved: hf_home, hf_hub_cache, "
            "hf_assets_cache, hf_datasets_cache",
        )
        self.assertIsInstance(cm.exception, ValueError)
        self.assertEqual(cm.exception.missing_vars, ["HF_CACHE_REMOTE"])
        self.assertEqual(len(cm.exception.unresolved_fields), 4)

    def test_sequence_of_fields(self):
        with self.assertRaises(MissingEnvConfigError) as cm:
            validate_profile("marenostrum", Marenostrum(), ["hf_home"])
        self.assertIn("has required settings that are not set", str(cm.exception))
        self.assertIn("unresolved: hf_home", str(cm.exception))

    def test_passes_when_resolved(self):
        cfg = Marenostrum("/c/h", "/c/hub", "/c/a", "/c/d")
        self.assertIsNone(validate_profile("marenostrum", cfg, HF_FIELDS))

    def test_multiple_vars_all_listed(self):
        cfg = {"hf_home": None, "activate_env": ""}
        with self.assertRaises(MissingEnvConfigError) as cm:
            validate_profile(
                "m", cfg, {"hf_home": "HF_CACHE_REMOTE", "activate_env": "ACTIVATE_ENV"}
            )
        msg = str(cm.exception)
        self.assertIn("needs HF_CACHE_REMOTE, ACTIVATE_ENV to be set", msg)
        self.assertIn("unresolved: hf_home, activate_env", msg)

    def test_missing_attribute_counts_as_unresolved(self):
        with self.assertRaises(MissingEnvConfigError):
            validate_profile("m", object(), ["nope"])

    def test_envpath_field(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(MissingEnvConfigError):
                validate_profile("m", {"p": EnvPath("X_DIR")}, {"p": "X_DIR"})
        with mock.patch.dict(os.environ, {"X_DIR": "/x"}):
            validate_profile("m", {"p": EnvPath("X_DIR")}, {"p": "X_DIR"})

    def test_check_exists(self):
        with self.assertRaises(MissingEnvConfigError) as cm:
            validate_profile(
                "m", {"p": "/definitely/not/here"}, ["p"], check_exists=True
            )
        self.assertIn("not found on disk: p", str(cm.exception))
        validate_profile("m", {"p": os.getcwd()}, ["p"], check_exists=True)

    def test_profile_spec(self):
        spec = ProfileSpec("marenostrum", HF_FIELDS)
        self.assertFalse(spec.is_valid(Marenostrum()))
        self.assertEqual(len(spec.unresolved_fields(Marenostrum())), 4)
        ok = Marenostrum("a", "b", "c", "d")
        self.assertTrue(spec.is_valid(ok))
        spec.validate(ok)


if __name__ == "__main__":
    unittest.main()
