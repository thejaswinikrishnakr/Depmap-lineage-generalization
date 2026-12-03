"Independent Elastic Net fits, batched over targets: CuPy on a CUDA GPU, NumPy otherwise."
from __future__ import annotations
import ctypes
import functools
import os
from pathlib import Path
import time
import warnings
import numpy as np
from scipy.linalg import eigh

_DLL_HANDLES = []


def cupy_module():
    # Load optional CUDA wheels and retain DLL handles.
    root = os.environ.get('ELASTIC_CUDA_WHEELS')
    if root and os.name == 'nt' and not _DLL_HANDLES:
        for path in (Path(root)/'nvidia').glob('*/bin'):
            _DLL_HANDLES.append(os.add_dll_directory(str(path)))
            os.environ['PATH'] = str(path) + os.pathsep + os.environ['PATH']
            for dll in path.glob('nvrtc-builtins*.dll'):
                _DLL_HANDLES.append(ctypes.WinDLL(str(dll)))
        os.environ.setdefault('CUDA_PATH', str(Path(root)/'nvidia/cuda_runtime'))
    elif os.name == 'posix':
        _preload_pip_cuda_libs()
    import cupy
    return cupy


def _preload_pip_cuda_libs():
    """Make pip-installed CUDA libraries (nvidia-*-cu12, e.g. from the PyTorch wheels) visible
    to CuPy, so no system CUDA toolkit or `module load cuda` is needed. Loading them globally
    lets CuPy's later dlopen by soname find the already-loaded copies."""
    if _DLL_HANDLES:
        return
    try:
        import nvidia
    except ImportError:
        return
    roots = [Path(p) for p in getattr(nvidia, '__path__', [])]
    for pattern in ['cuda_runtime/lib/libcudart.so.12', 'cuda_nvrtc/lib/libnvrtc-builtins.so.*',
                    'cuda_nvrtc/lib/libnvrtc.so.12', 'cublas/lib/libcublasLt.so.12',
                    'cublas/lib/libcublas.so.12']:
        for root in roots:
            for lib in sorted(root.glob(pattern)):
                try:
                    _DLL_HANDLES.append(ctypes.CDLL(str(lib), mode=ctypes.RTLD_GLOBAL))
                except OSError:
                    pass


class _NumpyBackend:
    """CPU stand-in for the few CuPy calls the solver uses; everything else is NumPy."""
    name = 'numpy'

    def __getattr__(self, attr):
        return getattr(np, attr)

    @staticmethod
    def asnumpy(a):
        return np.asarray(a)

    @staticmethod
    def get_default_memory_pool():
        class _Pool:
            def free_all_blocks(self):
                pass
        return _Pool()


def array_module():
    """CuPy on a working CUDA GPU, otherwise NumPy.

    ELASTIC_BACKEND=auto (default) | gpu (fail if no usable GPU) | cpu (always NumPy).
    The algorithm is identical; the CPU path is much slower on the full experiment.
    """
    backend = os.environ.get('ELASTIC_BACKEND', 'auto').lower()
    if backend not in {'auto', 'gpu', 'cpu'}:
        raise ValueError("ELASTIC_BACKEND must be auto, gpu or cpu")
    if backend == 'cpu':
        return _NumpyBackend()
    cp, reason = _probe_cupy()
    if cp is not None:
        return cp
    if backend == 'gpu':
        raise RuntimeError(f'ELASTIC_BACKEND=gpu but CuPy/CUDA is unusable ({reason})')
    if reason != 'CuPy not installed':
        warnings.warn(f'CuPy/CUDA unusable, Elastic Net runs on CPU (slow): {reason}')
    return _NumpyBackend()


@functools.lru_cache(maxsize=1)
def _probe_cupy():
    """(cupy, '') if a real computation works on the GPU, else (None, reason). Checks more than
    the device count: kernels need NVRTC and matrix products need cuBLAS."""
    try:
        cp = cupy_module()
    except ImportError:
        return None, 'CuPy not installed'
    except Exception as exc:
        return None, f'{type(exc).__name__}: {exc}'
    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            return None, 'no CUDA device'
        x = cp.maximum(cp.arange(8, dtype=cp.float32) - 2, 0)       # NVRTC-compiled kernel
        float((x @ x).item())                                         # cuBLAS
        return cp, ''
    except Exception as exc:          # no driver, AMD GPU, missing CUDA libraries, ...
        return None, f'{type(exc).__name__}: {exc}'.splitlines()[0]


def backend_name():
    m = array_module()
    return 'numpy' if isinstance(m, _NumpyBackend) else 'cupy'


class GPUProblem:
    def __init__(self, X, Y, M):
        self.cp = cp = array_module()
        self.backend = 'numpy' if isinstance(cp, _NumpyBackend) else 'cupy'
        if X.ndim != 2 or Y.ndim != 2 or M.shape != Y.shape or len(X) != len(Y):
            raise ValueError('invalid array shapes')
        if M.dtype != np.bool_ or not np.isfinite(X).all() or not np.isfinite(Y[M]).all():
            raise ValueError('invalid mask/features/observed labels')
        n = M.sum(axis=0)
        if (n < 3).any():
            raise ValueError('GPU solver requires >=3 observed training labels per target')
        self.offset = X.astype(float).mean(axis=0)
        xx = X.astype(float)-self.offset
        gram = xx @ xx.T
        spectral = float(eigh(gram, subset_by_index=[len(X)-1,len(X)-1],
                              check_finite=False, eigvals_only=True)[0])
        self.spectral = spectral*(1+1e-6)+1e-12
        self.X = cp.asarray(xx, dtype=cp.float32)
        self.X64 = cp.asarray(xx, dtype=cp.float64)
        self.Y = cp.asarray(np.where(M,Y,0), dtype=cp.float32)
        self.Y64 = cp.asarray(np.where(M,Y,0), dtype=cp.float64)
        self.M = cp.asarray(M, dtype=cp.float32)
        self.M64 = cp.asarray(M, dtype=cp.float64)
        self.n = cp.asarray(n, dtype=cp.float32)
        self.n64 = cp.asarray(n, dtype=cp.float64)
        self.ymean = self.Y64.sum(axis=0)/self.n64
        self.variance = (((self.Y64-self.ymean)*self.M64)**2).sum(axis=0)/self.n64
        self.p, self.m = X.shape[1], Y.shape[1]

    def certificate(self, W, indices, alpha, ratio):
        cp = self.cp
        w = W.astype(cp.float64)
        mask, y, n = self.M64[:,indices], self.Y64[:,indices], self.n64[indices]
        raw = (y-self.X64@w)*mask
        b = raw.sum(axis=0)/n
        residual = (raw-b)*mask
        theta = residual/n
        v = self.X64.T@theta
        l1, l2 = alpha*ratio, alpha*(1-ratio)
        primal = (residual**2).sum(axis=0)/(2*n)+l1*cp.abs(w).sum(axis=0)+l2*(w*w).sum(axis=0)/2
        soft = cp.maximum(cp.abs(v)-l1,0)
        dual = (y*theta).sum(axis=0)-n*(theta**2).sum(axis=0)/2-(soft**2).sum(axis=0)/(2*l2)
        return primal-dual, b, primal

    def solve(self, alpha, ratio, initial=None, tol=1e-4, max_iter=20000,
              check_every=100, progress=None):
        cp = self.cp
        if not np.isfinite(alpha) or alpha <= 0 or not 0 < ratio < 1:
            raise ValueError('positive alpha and 0 < ratio < 1 required')
        if tol <= 0 or max_iter < 1 or check_every < 1:
            raise ValueError('positive tolerance/iteration counts required')
        W = cp.zeros((self.p,self.m), dtype=cp.float32) if initial is None else cp.asarray(initial,dtype=cp.float32).copy()
        if W.shape != (self.p,self.m) or not bool(cp.isfinite(W).all()):
            raise ValueError('invalid initial coefficients')
        indices = cp.arange(self.m)
        completed = cp.zeros(self.m, dtype=cp.bool_)
        result = W.copy()
        gaps_out = cp.full(self.m, cp.inf, dtype=cp.float64)
        intercepts = cp.zeros(self.m,dtype=cp.float64)
        iterations = cp.zeros(self.m,dtype=cp.int32)
        Z = W.copy()
        l1, l2 = alpha*ratio, alpha*(1-ratio)
        bounds = tol*self.variance
        started = time.monotonic()
        def setup(idx):
            L = self.spectral/self.n[idx]+l2
            step = 1/L
            momentum = (cp.sqrt(L)-np.sqrt(l2))/(cp.sqrt(L)+np.sqrt(l2))
            return self.M[:,idx], self.Y[:,idx], self.n[idx], step, momentum
        mask, y, n, step, momentum = setup(indices)
        for it in range(max_iter+1):
            if it % check_every == 0 or it == max_iter:
                gaps,b,_ = self.certificate(W, indices, alpha, ratio)
                good = cp.isfinite(gaps) & (gaps >= -1e-9) & (gaps <= bounds[indices]*(1+1e-6)+1e-12)
                result[:,indices] = W
                gaps_out[indices],intercepts[indices],iterations[indices] = gaps,b,it
                completed[indices] = good
                n_good = int(cp.sum(good))
                if n_good:
                    keep = ~good
                    indices,W,Z = indices[keep],W[:,keep],Z[:,keep]
                    if not len(indices):
                        break
                    mask,y,n,step,momentum = setup(indices)
                if progress and (it % 1000 == 0 or it == max_iter):
                    progress(dict(alpha=alpha,l1_ratio=ratio,iteration=it,
                                  pending=len(indices),seconds=round(time.monotonic()-started,1)))
            if it == max_iter:
                break
            raw = (self.X@Z-y)*mask
            raw = (raw-raw.sum(axis=0)/n)*mask
            grad = self.X.T@(raw/n) + l2*Z
            candidate = Z-step*grad
            Wnext = cp.sign(candidate)*cp.maximum(cp.abs(candidate)-step*l1,0)
            Z = Wnext+momentum*(Wnext-W)
            W = Wnext
        raw_b = intercepts-cp.asarray(self.offset)@result.astype(cp.float64)
        return dict(coef=cp.asnumpy(result),intercept=cp.asnumpy(raw_b),
                    dual_gap=cp.asnumpy(gaps_out),gap_limit=cp.asnumpy(bounds),
                    converged=cp.asnumpy(completed),iterations=cp.asnumpy(iterations),
                    seconds=time.monotonic()-started)

    def close(self):
        for name in ['X','X64','Y','Y64','M','M64','n','n64','ymean','variance']:
            delattr(self,name)
        self.cp.get_default_memory_pool().free_all_blocks()
