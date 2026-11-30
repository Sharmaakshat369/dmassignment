import numpy as np
import torch

from eastkb import (Config, Detector, EASTKB, point_adjust, precision_recall_f1,
                    simulate_anomalies, sliding_windows)


def small(**kw):
    args = dict(n_vars=3, d_model=16, slots=8, batch=8, epochs=2, min_seg=5, n_dims=2)
    args.update(kw)
    return Config(**args)


def test_windows_cover_tail():
    x = np.arange(42).reshape(21, 2)
    w, starts = sliding_windows(x, 16, 4)
    assert w.shape == (3, 16, 2)
    assert list(starts) == [0, 4, 5]


def test_simulation_changes_only_masked_steps():
    x = torch.randn(8, 16, 3)
    original = x.clone()
    out, mask = simulate_anomalies(x, small(), torch.Generator().manual_seed(0))
    assert torch.equal(x, original)
    assert torch.equal(out[~mask], x[~mask])
    assert all(5 < int(m.sum()) < 16 for m in mask)
    assert not torch.equal(out, x)


def test_shapes():
    model = EASTKB(small())
    x = torch.randn(4, 16, 3)
    assert model.stfe(x).shape == (4, 16, 32)
    assert model.score(x).shape == (4, 16)


def test_univariate():
    model = EASTKB(small(n_vars=1))
    assert model.score(torch.randn(2, 16, 1)).shape == (2, 16)


def test_attention_depends_on_input():
    torch.manual_seed(0)
    model = EASTKB(small())
    weights = torch.softmax(model.sim(torch.randn(2, 32) * 3, model.normal), -1)
    assert not torch.allclose(weights[0], weights[1])


def test_all_knowledge_bases_get_gradients():
    model = EASTKB(small())
    loss = model.loss(torch.randn(4, 16, 3), torch.randn(4, 16, 3))
    assert torch.isfinite(loss)
    loss.backward()
    for memory in (model.normal, model.abnormal, model.general):
        assert memory.grad.abs().sum() > 0


def test_point_adjust():
    truth = [0, 1, 1, 1, 0, 1, 1]
    pred = [0, 0, 1, 0, 0, 0, 0]
    assert list(point_adjust(pred, truth)) == [0, 1, 1, 1, 0, 0, 0]
    p, r, f1 = precision_recall_f1(pred, truth, adjust=True)
    assert p == 1.0 and r == 0.6 and abs(f1 - 0.75) < 1e-9


def test_end_to_end():
    x = np.random.default_rng(0).normal(size=(300, 3))
    detector = Detector(small()).fit(x)
    scores = detector.score(x[:101])
    assert scores.shape == (101,) and np.isfinite(scores).all()
    assert set(detector.predict(x[:101])) <= {0, 1}
