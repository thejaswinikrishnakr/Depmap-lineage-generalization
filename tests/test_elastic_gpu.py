"""Check the GPU solver against sklearn."""
import numpy as np
import pytest
from sklearn.linear_model import ElasticNet

from src.models.elastic_gpu import GPUProblem, backend_name


def _gpu_available():
    try:
        import cupy
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


@pytest.fixture(autouse=True, params=['cpu', 'gpu'])
def backend(request, monkeypatch):
    """Run every test with the NumPy backend, and with CuPy when a CUDA GPU is usable."""
    if request.param == 'gpu' and not _gpu_available():
        pytest.skip('no usable CUDA GPU')
    monkeypatch.setenv('ELASTIC_BACKEND', request.param)
    return request.param


@pytest.mark.parametrize('alpha,ratio',[(.001,.1),(.01,.5),(.1,.9),(1,.5)])
def test_masked_gpu_matches_sklearn_objective_and_predictions(alpha,ratio):
    rng=np.random.default_rng(19)
    X=rng.normal(size=(90,32)).astype(np.float32)
    X[:,10:15]=(X[:,10:15]>.3).astype(float)
    X[:,7]=X[:,2]+rng.normal(scale=.03,size=90)
    W=rng.normal(size=(32,5));W[6:]=0
    Y=(X@W+np.arange(5)*.5+rng.normal(scale=.1,size=(90,5))).astype(np.float32)
    M=rng.random(Y.shape)>.14;M[:,0]=True
    Y[~M]=np.nan
    problem=GPUProblem(X,Y,M)
    got=problem.solve(alpha,ratio,tol=1e-7,max_iter=20000,check_every=50)
    assert got['converged'].all()
    assert np.all(got['dual_gap']<=got['gap_limit']*1.00001+1e-12)
    for j in range(5):
        xx=X[M[:,j]].astype(float); yy=Y[M[:,j],j].astype(float)
        ref=ElasticNet(alpha=alpha,l1_ratio=ratio,tol=1e-11,max_iter=200000).fit(xx,yy)
        w=got['coef'][:,j].astype(float); b=got['intercept'][j]
        prediction=xx@w+b
        def obj(coef,pred):
            return np.mean((yy-pred)**2)/2+alpha*ratio*np.abs(coef).sum()+alpha*(1-ratio)*(coef@coef)/2
        excess=obj(w,prediction)-obj(ref.coef_,ref.predict(xx))
        assert excess>=-1e-9
        assert excess<=got['gap_limit'][j]*1.001+1e-10
        np.testing.assert_allclose(prediction,ref.predict(xx),atol=.004,rtol=.002)
        assert abs(np.mean(yy-prediction))<1e-10
    problem.close()


def test_unobserved_values_and_initialization_do_not_change_objective():
    rng=np.random.default_rng(3)
    X=rng.normal(size=(60,15)).astype(np.float32)
    Y=rng.normal(size=(60,3)).astype(np.float32)
    M=rng.random(Y.shape)>.2
    a=GPUProblem(X,Y,M);r1=a.solve(.1,.5,tol=1e-7)
    a.close()
    Y[~M]=1e20
    b=GPUProblem(X,Y,M);r2=b.solve(.1,.5,tol=1e-7,initial=np.ones((15,3),dtype=np.float32))
    assert r1['converged'].all() and r2['converged'].all()
    np.testing.assert_allclose(X@r1['coef']+r1['intercept'],X@r2['coef']+r2['intercept'],atol=.001)
    b.close()


def test_nonconvergence_flagged_not_silently_accepted():
    rng=np.random.default_rng(4)
    X=rng.normal(size=(70,30)).astype(np.float32)
    Y=rng.normal(size=(70,4)).astype(np.float32)
    p=GPUProblem(X,Y,np.ones_like(Y,dtype=bool))
    r=p.solve(.001,.1,tol=1e-10,max_iter=1)
    assert not r['converged'].any()
    p.close()


def test_backend_selection(backend):
    assert backend_name() == ('numpy' if backend == 'cpu' else 'cupy')
    rng = np.random.default_rng(0)
    p = GPUProblem(rng.normal(size=(20, 4)).astype(np.float32),
                   rng.normal(size=(20, 2)).astype(np.float32), np.ones((20, 2), bool))
    assert p.backend == backend_name()
    p.close()


def test_gpu_backend_fails_loudly_without_gpu(monkeypatch):
    if _gpu_available():
        pytest.skip('a CUDA GPU is available here')
    monkeypatch.setenv('ELASTIC_BACKEND', 'gpu')
    with pytest.raises(RuntimeError, match='unusable'):
        backend_name()
