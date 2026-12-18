import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from slurm_envguard import PreflightError, hf_repo_dir, preflight


def make_repo(cache: Path, folder: str, snapshots: bool = True) -> None:
    d = cache / folder
    d.mkdir(parents=True)
    if snapshots:
        snap = d / "snapshots" / "abc123"
        snap.mkdir(parents=True)
        (snap / "config.json").write_text("{}")
    else:
        (d / "snapshots").mkdir()


class PreflightTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_existing_writable_dir_ok(self):
        rep = preflight({"cache": str(self.root)}, offline=False)
        self.assertTrue(rep.ok, rep.format())

    def test_unset_path_is_error(self):
        rep = preflight({"HF_CACHE_REMOTE": None, "blank": "  "}, offline=False)
        self.assertFalse(rep.ok)
        self.assertEqual(len(rep.errors), 2)
        self.assertIn("path is not set", rep.format())

    def test_missing_dir_with_writable_parent_warns(self):
        rep = preflight({"new": str(self.root / "a" / "b")}, offline=False)
        self.assertTrue(rep.ok)
        self.assertEqual(len(rep.warnings), 1)
        self.assertIn("can be created", rep.warnings[0])

    def test_file_instead_of_dir_is_error(self):
        f = self.root / "file"
        f.write_text("x")
        rep = preflight({"f": str(f)}, offline=False)
        self.assertFalse(rep.ok)
        self.assertIn("not a directory", rep.errors[0])

    @unittest.skipIf(os.geteuid() == 0, "root ignores permissions")
    def test_unwritable_dir_is_error(self):
        ro = self.root / "ro"
        ro.mkdir()
        ro.chmod(0o555)
        try:
            rep = preflight({"ro": str(ro)}, offline=False)
            self.assertFalse(rep.ok)
            self.assertIn("not writable", rep.errors[0])
            rep2 = preflight({"ro": str(ro)}, offline=False, check_writable=False)
            self.assertTrue(rep2.ok)
        finally:
            ro.chmod(0o755)

    def test_min_free_gb(self):
        ok = preflight({"c": str(self.root)}, min_free_gb=0.000001, offline=False)
        self.assertTrue(ok.ok)
        bad = preflight({"c": str(self.root)}, min_free_gb=1e12, offline=False)
        self.assertFalse(bad.ok)
        self.assertIn("GB free, need", bad.errors[0])

    def test_offline_cache_checks(self):
        cache = self.root / "hub"
        make_repo(cache, "models--org--name")
        make_repo(cache, "datasets--squad")
        make_repo(cache, "models--empty--repo", snapshots=False)
        rep = preflight(
            offline=True,
            hf_hub_cache=str(cache),
            hf_models=["org/name", "empty/repo", "missing/model"],
            hf_datasets=["squad"],
        )
        self.assertFalse(rep.ok)
        self.assertEqual(len(rep.errors), 2, rep.format())
        text = rep.format()
        self.assertIn("offline model org/name: cached", text)
        self.assertIn("snapshots", text)

    def test_offline_detected_from_env(self):
        cache = self.root / "hub"
        cache.mkdir()
        with mock.patch.dict(os.environ, {"HF_HUB_OFFLINE": "1"}):
            rep = preflight(hf_hub_cache=str(cache), hf_models=["a/b"])
        self.assertFalse(rep.ok)
        with mock.patch.dict(os.environ, {"HF_HUB_OFFLINE": "0"}):
            rep = preflight(hf_hub_cache=str(cache), hf_models=["a/b"])
        self.assertTrue(rep.ok)
        self.assertIn("online", rep.format())

    def test_offline_missing_cache_dir(self):
        rep = preflight(offline=True, hf_hub_cache=str(self.root / "nope"), hf_models=["a"])
        self.assertFalse(rep.ok)
        self.assertIn("does not exist", rep.errors[0])

    def test_raise_on_error(self):
        with self.assertRaises(PreflightError) as cm:
            preflight({"x": None}, offline=False, raise_on_error=True)
        self.assertFalse(cm.exception.report.ok)

    def test_repo_dir_names_and_dict(self):
        self.assertEqual(hf_repo_dir("org/name"), "models--org--name")
        self.assertEqual(hf_repo_dir("org/name", "dataset"), "datasets--org--name")
        d = preflight(offline=False).to_dict()
        self.assertTrue(d["ok"])


if __name__ == "__main__":
    unittest.main()
