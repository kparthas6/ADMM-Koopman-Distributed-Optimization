"""The README's tables equal the tables generated from the committed result files (experiments/go1_tables.py)."""
import os, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_readme_tables_match_results():
    r = subprocess.run([sys.executable, os.path.join(ROOT, "experiments", "go1_tables.py"), "--check"], capture_output=True, text=True)
    assert r.returncode == 0, "README.md tables differ from results/*.json: run experiments/go1_tables.py --update-readme" + r.stderr
