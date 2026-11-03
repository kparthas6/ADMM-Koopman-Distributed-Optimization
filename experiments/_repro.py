"""Imported first by the experiment scripts. Pins BLAS and XLA to one thread, so results do not depend on the
thread count (a multi-threaded matrix product sums in another order, and the closed loop can amplify a
1e-9 difference in the fitted operators); an explicit setting in the environment is kept. meta() records
what a result was produced with."""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")


def meta(**extra):
    """Versions, CPU and thread settings of this process, plus extra fields."""
    import sys, platform, importlib.metadata as md
    def ver(p):
        try:
            return md.version(p)
        except md.PackageNotFoundError:
            return None
    cpu = platform.processor() or platform.machine()
    try:
        with open("/proc/cpuinfo") as f:
            cpu = next(l.split(":", 1)[1].strip() for l in f if l.startswith("model name"))
    except (OSError, StopIteration):
        pass
    return dict(python=sys.version.split()[0], mujoco=ver("mujoco"), jax=ver("jax"), jaxlib=ver("jaxlib"),
                qpax=ver("qpax"), numpy=ver("numpy"), platform=platform.platform(), cpu=cpu,
                threads={k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "XLA_FLAGS")},
                **extra)
