"""The README's tables are generated from results/*.json (experiments/tables.py): the README cannot drift from them."""
import subprocess, sys, os

HERE = os.path.dirname(os.path.abspath(__file__))


def test_readme_tables_match_the_results():
    r = subprocess.run([sys.executable, os.path.join(HERE, "..", "experiments", "tables.py"), "--check"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
