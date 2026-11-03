import os, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")                             # single-threaded BLAS: results do not depend on
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")  # threads
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for d in ("experiments", "controller", "common"):
    sys.path.insert(0, os.path.join(ROOT, d))


def pytest_addoption(parser):
    parser.addoption("--runslow", action="store_true", help="also run the closed-loop MuJoCo tests (minutes)")


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: closed-loop MuJoCo runs; enabled with --runslow")


def pytest_collection_modifyitems(config, items):
    if not config.getoption("--runslow"):
        skip = pytest.mark.skip(reason="closed-loop MuJoCo test: use --runslow")
        for item in items:
            if "slow" in item.keywords:
                item.add_marker(skip)
