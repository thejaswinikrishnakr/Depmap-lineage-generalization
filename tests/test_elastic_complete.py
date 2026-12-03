from types import SimpleNamespace
import numpy as np
import pytest
from sklearn.linear_model import ElasticNet
from src import run_elastic_complete as full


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


def test_candidate_selection_and_resume_use_only_validation(tmp_path,monkeypatch):
    monkeypatch.setattr(full,'PARAMS',dict(alphas=[1.,.1],l1_ratios=[.5],tol=1e-7,max_iter=10000,check_every=50))
    rng=np.random.default_rng(23)
    X=rng.normal(size=(120,12)).astype(np.float32)
    Y=np.c_[X[:,0]*2,X[:,1]*.5+2,X[:,2]-X[:,3]].astype(np.float32)
    M=rng.random(Y.shape)>.1
    def data(sl):
        return SimpleNamespace(X=X[sl],Y=Y[sl],M=M[sl],feature_names=[f'x{i}' for i in range(12)],target_names=['a','b','c'])
    tr,va,te=data(slice(0,70)),data(slice(70,100)),data(slice(100,120))
    full.fit_grid(tr,va,te,tmp_path,'abc',lambda _:None)
    assert full.checked(tmp_path/'selected.npz','abc')
    with np.load(tmp_path/'selected.npz') as z:
        for j in range(3):
            reference=[]
            for alpha in [1.,.1]:
                fit=ElasticNet(alpha=alpha,l1_ratio=.5,tol=1e-10,max_iter=100000).fit(tr.X[tr.M[:,j]].astype(float),tr.Y[tr.M[:,j],j].astype(float))
                loss=np.mean((fit.predict(va.X[va.M[:,j]])-va.Y[va.M[:,j],j])**2)
                reference.append((loss,alpha,fit))
            best=min(reference,key=lambda t:t[0])
            assert z['candidate_alpha'][z['choice'][j]]==best[1]
            np.testing.assert_allclose(z['prediction'][:,j],best[2].predict(te.X),atol=.002)
        expected=z['prediction'].copy()
    # Resume from the saved checkpoint.
    te.Y[:]=1e20
    full.fit_grid(tr,va,te,tmp_path,'abc',lambda _:None)
    with np.load(tmp_path/'selected.npz') as z:
        np.testing.assert_array_equal(expected,z['prediction'])


def test_corruption_and_protocol_changes_are_rejected(tmp_path):
    p=tmp_path/'a.npz'
    full.save_checked(p,'first',a=np.arange(3))
    assert full.checked(p,'first')
    with pytest.raises(ValueError,match='incompatible'):
        full.checked(p,'second')
    p.write_bytes(b'bad')
    with pytest.raises(ValueError,match='corrupt'):
        full.checked(p,'first')
