import tempfile
import unittest
from pathlib import Path

from slurm_envguard import check_dotenv, parse_dotenv

TEMPLATE = """# Environment configuration
ACTIVATE_ENV="/path_to_env/py312_amalia/bin/activate"
HF_CACHE_REMOTE="/path_to_hf_cache/.cache"
DEFAULT_EVAL_OUTPUT_DIR="path_to_default_output_dir/eval_outputs"

CODE_EVAL_FILE_PATH="path/code_eval.py"

# optional
REMOTE_USER_STREAMLIT="your_remote_user"
"""


class ParserTests(unittest.TestCase):
    def test_parse_variants(self):
        values, problems = parse_dotenv(
            "\n".join(
                [
                    "# comment",
                    "",
                    "A=1",
                    "export B=two",
                    'C="quoted value" # trailing',
                    "D='single # not comment'",
                    "E=plain # inline comment",
                    "F=",
                    "  G = spaced ",
                    "not a pair",
                    "H",
                ]
            )
        )
        self.assertEqual(problems.__len__(), 2)
        self.assertEqual(values["A"], "1")
        self.assertEqual(values["B"], "two")
        self.assertEqual(values["C"], "quoted value")
        self.assertEqual(values["D"], "single # not comment")
        self.assertEqual(values["E"], "plain")
        self.assertEqual(values["F"], "")
        self.assertEqual(values["G"], "spaced")


class DoctorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        (self.dir / ".env_copy").write_text(TEMPLATE)

    def tearDown(self):
        self.tmp.cleanup()

    def write_env(self, text):
        (self.dir / ".env").write_text(text)

    def doctor(self, **kw):
        return check_dotenv(self.dir / ".env", self.dir / ".env_copy", **kw)

    def test_good_env(self):
        self.write_env(
            "ACTIVATE_ENV=/e\nHF_CACHE_REMOTE=/c\nDEFAULT_EVAL_OUTPUT_DIR=/o\n"
            "CODE_EVAL_FILE_PATH=/x\nREMOTE_USER_STREAMLIT=u\n"
        )
        rep = self.doctor()
        self.assertTrue(rep.ok, rep.format())
        self.assertEqual(rep.issues, [])

    def test_missing_empty_typo_extra(self):
        self.write_env(
            "ACTIVATE_ENV=/e\nHF_CACHE_REMOT=/c\nDEFAULT_EVAL_OUTPUT_DIR=\n"
            "CODE_EVAL_FILE_PATH=/x\nMY_OWN_KEY=1\n"
        )
        rep = self.doctor()
        self.assertFalse(rep.ok)
        self.assertIn("HF_CACHE_REMOTE", rep.missing)
        self.assertIn("REMOTE_USER_STREAMLIT", rep.missing)
        self.assertEqual(rep.empty, ["DEFAULT_EVAL_OUTPUT_DIR"])
        self.assertEqual(rep.typos, {"HF_CACHE_REMOT": "HF_CACHE_REMOTE"})
        self.assertIn("MY_OWN_KEY", rep.extra)
        text = rep.format()
        self.assertIn("probably a typo", text)
        self.assertIn("looks like a typo of HF_CACHE_REMOTE", text)
        self.assertIn("doctor failed", text)

    def test_missing_env_file(self):
        rep = self.doctor()
        self.assertFalse(rep.ok)
        self.assertIn("not found", rep.format())
        self.assertIn("HF_CACHE_REMOTE", rep.missing)

    def test_required_keys(self):
        self.write_env("HF_CACHE_REMOTE=/c\n")
        rep = check_dotenv(self.dir / ".env", None, ["HF_CACHE_REMOTE", "WANDB_DIR"])
        self.assertEqual(rep.missing, ["WANDB_DIR"])

    def test_strict_extra_and_allow_empty(self):
        self.write_env(
            "ACTIVATE_ENV=/e\nHF_CACHE_REMOTE=/c\nDEFAULT_EVAL_OUTPUT_DIR=\n"
            "CODE_EVAL_FILE_PATH=/x\nREMOTE_USER_STREAMLIT=u\nZZZ_OTHER=1\n"
        )
        self.assertFalse(self.doctor().ok)
        relaxed = self.doctor(empty_is_error=False)
        self.assertTrue(relaxed.ok)
        self.assertFalse(self.doctor(empty_is_error=False, strict_extra=True).ok)

    def test_missing_template_is_warning(self):
        self.write_env("A=1\n")
        rep = check_dotenv(self.dir / ".env", self.dir / "nope")
        self.assertTrue(rep.ok)
        self.assertIn("template", rep.warnings[0].message)


if __name__ == "__main__":
    unittest.main()
