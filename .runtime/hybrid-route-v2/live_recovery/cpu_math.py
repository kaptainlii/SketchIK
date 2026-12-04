"""Optional, scoped geometry BLAS control; never change a model/device policy."""
from contextlib import nullcontext
import os

try:
    from threadpoolctl import threadpool_limits
except ImportError:
    threadpool_limits = None


def blas_scope():
    return threadpool_limits(limits=1,user_api='blas') if threadpool_limits is not None else nullcontext()


def blas_control():
    return dict(requested_scope_threads=1,scoped_control_available=threadpool_limits is not None,
        environment={key:os.environ.get(key) for key in
            ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')},
        fallback='Existing process BLAS policy remains; no dependency install or model CPU fallback')
