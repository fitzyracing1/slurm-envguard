import contextlib
import io
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from slurm_envguard.cli import main

FIX = Path(__file__).resolve().parent / "fixtures"


def run(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = main(argv)
        except SystemExit as exc:
            code = exc.code
    return code, out.getvalue(), err.getvalue()


class CliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_no_command_prints_help(self):
        code, out, _ = run([])
        self.assertEqual(code, 0)
        self.assertIn("preflight", out)

    def test_console_script_help(self):
        proc = subprocess.run(
            [sys.executable, "-m", "slurm_envguard", "--help"],
            capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("check-import", proc.stdout)

    def test_preflight(self):
        code, out, _ = run(["preflight", f"--path=cache={self.dir}", "--offline"])
        self.assertEqual(code, 0, out)
        code, out, _ = run(["preflight", "--path", "SLURM_ENVGUARD_UNSET_VAR_X", "--offline"])
        self.assertEqual(code, 1)
        self.assertIn("path is not set", out)

    def test_preflight_env_and_json(self):
        os.environ["SLURM_ENVGUARD_TEST_DIR"] = str(self.dir)
        try:
            code, out, _ = run(["preflight", "--path", "c=$SLURM_ENVGUARD_TEST_DIR",
                                "--path", "SLURM_ENVGUARD_TEST_DIR", "--offline", "--json"])
        finally:
            del os.environ["SLURM_ENVGUARD_TEST_DIR"]
        self.assertEqual(code, 0, out)
        self.assertIn('"ok": true', out)

    def test_doctor(self):
        (self.dir / ".env_copy").write_text("HF_CACHE_REMOTE=/x\nACTIVATE_ENV=/y\n")
        (self.dir / ".env").write_text("HF_CACHE_REMOT=/c\nACTIVATE_ENV=/y\n")
        code, out, _ = run(["doctor", "--env", str(self.dir / ".env"),
                            "--template", str(self.dir / ".env_copy")])
        self.assertEqual(code, 1)
        self.assertIn("typo", out)
        (self.dir / ".env").write_text("HF_CACHE_REMOTE=/c\nACTIVATE_ENV=/y\n")
        code, out, _ = run(["doctor", "--env", str(self.dir / ".env"),
                            "--template", str(self.dir / ".env_copy")])
        self.assertEqual(code, 0, out)

    def test_check_import(self):
        fixed = FIX / "fixed_pkg"
        code, out, _ = run(["check-import", "--module", "configs.slurm", "--cli", "cli_fixed",
                            "--cwd", str(fixed), "--pythonpath", str(fixed)])
        self.assertEqual(code, 0, out)
        broken = FIX / "broken_pkg"
        code, out, _ = run(["check-import", "--module", "configs.slurm",
                            "--cwd", str(broken), "--pythonpath", str(broken)])
        self.assertEqual(code, 1)
        self.assertIn("TypeError", out)
        code, _, err = run(["check-import"])
        self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
