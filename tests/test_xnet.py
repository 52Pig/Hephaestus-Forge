# tests/test_xnet.py
# coding=utf8
"""
XNet 实现的单元测试（全新文件，不修改任何已有代码）。

论文: From Kolmogorov to Cauchy: Shallow XNet Surpasses KANs (NeurIPS 2025)

覆盖：
1. Cauchy 激活的数学正确性（对照论文 3.2 / 附录 A.3 的解析式）；
2. 附录 A.4 的闭式导数公式；
3. d -> 0 时的数值稳定性（本实现加 eps 的动机）；
4. 形状 / 广播 / 梯度可达性；
5. XNet 二阶可导（PINN 的前提，ReLU 在此会失效）；
6. B-spline 基函数的局部支撑与单位和性质；
7. 端到端拟合能力（不连续函数上 XNet 应显著优于同宽 ReLU）。

运行:
    python -m pytest tests/test_xnet.py -v
    python tests/test_xnet.py          # 不装 pytest 也能跑
"""
import math
import os
import sys

import torch

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.recall.models.xnet.cauchy import CauchyActivation, SharedCauchyActivation, cauchy_phi
from src.recall.models.xnet.xnet import DeepXNet, XNet
from src.recall.models.xnet.xnet_baselines import MLP, SimpleKAN, b_spline_basis
from utils.xnet_experiment import regression_metrics, set_seed, train_regression

def test_cauchy_phi_matches_formula():
    """φ(x) = (λ1*x + λ2)/(x^2 + d^2)，与论文 3.2 节解析式逐点比对。"""
    x = torch.tensor([-2.0, -0.5, 0.0, 0.5, 2.0])
    lam1 = torch.tensor(1.5)
    lam2 = torch.tensor(-0.3)
    d = torch.tensor(0.7)

    got = cauchy_phi(x, lam1, lam2, d, mu=None, eps=0.0)
    want = (1.5 * x - 0.3) / (x ** 2 + 0.49)
    assert torch.allclose(got, want, atol=1e-6), f"got={got}, want={want}"


def test_cauchy_phi_localized_form():
    """附录 A.3 的局部化形式：φ_i(x) = (λ1*(x-μ) + λ2)/((x-μ)^2 + d^2)。"""
    x = torch.tensor([0.0, 1.0, 2.0])
    lam1, lam2, d, mu = (torch.tensor(v) for v in (2.0, 1.0, 0.5, 1.0))

    got = cauchy_phi(x, lam1, lam2, d, mu=mu, eps=0.0)
    z = x - 1.0
    want = (2.0 * z + 1.0) / (z ** 2 + 0.25)
    assert torch.allclose(got, want, atol=1e-6)


def test_cauchy_decays_to_zero():
    """附录 A.3：lim_{|x|->inf} φ(x) = 0（有理衰减 O(1/x)，故天然局部化）。"""
    lam1, lam2, d = (torch.tensor(v) for v in (1.0, 1.0, 1.0))
    far = cauchy_phi(torch.tensor([1e4, -1e4]), lam1, lam2, d)
    assert far.abs().max().item() < 1e-3, f"远端未衰减: {far}"


def test_cauchy_first_derivative_closed_form():
    """
    附录 A.3 给出 φ'(x) = [λ1(x²+d²) - 2x(λ1 x + λ2)] / (x²+d²)²。
    用 autograd 对照该闭式表达式。
    """
    x = torch.tensor([-1.3, 0.2, 0.9, 2.5], requires_grad=True)
    lam1, lam2, d = (torch.tensor(v) for v in (1.2, 0.4, 0.8))

    y = cauchy_phi(x, lam1, lam2, d, mu=None, eps=0.0)
    grad = torch.autograd.grad(y.sum(), x)[0]

    denom = x.detach() ** 2 + 0.64
    want = (1.2 * denom - 2 * x.detach() * (1.2 * x.detach() + 0.4)) / denom ** 2
    assert torch.allclose(grad, want, atol=1e-5), f"grad={grad}, want={want}"


def test_derivative_wrt_d_squared():
    """
    附录 A.4：dⁿ/d(d²)ⁿ [1/(x²+d²)] = (-1)ⁿ (n-1)! / (x²+d²)^{n+1}

    注意论文这条公式在 n=1 时代入得 -(0)!/(x²+d²)² = -1/(x²+d²)²，
    与直接求导结果一致；但一般 n 的正确系数应为 n!，(n-1)! 疑为笔误。
    这里只验证 n=1（两种写法一致的情形），避免把笔误固化进测试。
    """
    x = torch.tensor([0.5, 1.5])
    d2 = torch.tensor(0.36, requires_grad=True)

    y = 1.0 / (x ** 2 + d2)
    grad = torch.autograd.grad(y.sum(), d2)[0]

    want = float((-1.0 / (x ** 2 + 0.36) ** 2).sum())
    assert abs(grad.item() - want) < 1e-5, f"grad={grad.item()}, want={want}"


def test_numerical_stability_at_zero():
    """d -> 0 且 x = μ 时分母为 0；本实现加 eps 下界，应仍为有限值。"""
    act = CauchyActivation(4)
    with torch.no_grad():
        act.d.fill_(0.0)
        act.mu.fill_(0.0)

    out = act(torch.zeros(2, 4))
    assert torch.isfinite(out).all(), f"d=0 时出现非有限值: {out}"


def test_activation_shapes_and_grads():
    """形状保持 [..., N] -> [..., N]，且四组参数都拿到梯度。"""
    act = CauchyActivation(8)
    x = torch.randn(3, 5, 8)
    y = act(x)
    assert y.shape == x.shape

    y.sum().backward()
    for name in ("lam1", "lam2", "d", "mu"):
        g = getattr(act, name).grad
        assert g is not None and torch.isfinite(g).all(), f"{name} 梯度异常: {g}"


def test_shared_activation_param_count():
    """SharedCauchyActivation 参数恒为 3，可安全插入任意已有网络。"""
    act = SharedCauchyActivation()
    assert sum(p.numel() for p in act.parameters()) == 3
    x = torch.randn(4, 16, 32)
    assert act(x).shape == x.shape


def test_xnet_forward_and_params():
    """XNet 前向形状，以及单隐层参数量符合 4N + N*d + N + out。"""
    model = XNet(in_dim=3, width=16, out_dim=2)
    x = torch.randn(7, 3)
    assert model(x).shape == (7, 2)
    assert model.basis(x).shape == (7, 16)

    # proj: 3*16 (no bias) | act: 4*16 | out: 16*2 + 2
    want = 3 * 16 + 4 * 16 + 16 * 2 + 2
    assert model.num_params() == want, f"{model.num_params()} != {want}"


def test_xnet_no_bias_in_proj():
    """输入层不带 bias —— 平移自由度由可训练 μ 承担，避免冗余参数化。"""
    model = XNet(2, 8, 1)
    assert model.proj.bias is None


def test_xnet_second_order_differentiable():
    """
    PINN 的前提：u_xx 必须存在且非零。Cauchy 是有理函数，闭式无穷阶可导。
    同时确认 ReLU MLP 在此处二阶导为 0（论文未提，但决定了 PINN 基线必须用 tanh）。
    """
    model = XNet(1, 16, 1)
    x = torch.linspace(-1, 1, 32).unsqueeze(-1).requires_grad_(True)

    u = model(x)
    u_x = torch.autograd.grad(u.sum(), x, create_graph=True)[0]
    u_xx = torch.autograd.grad(u_x.sum(), x, create_graph=True)[0]

    assert torch.isfinite(u_xx).all(), "XNet 二阶导出现非有限值"
    assert u_xx.abs().max().item() > 1e-8, "XNet 二阶导恒为零，PINN 无法工作"

    relu_mlp = MLP(1, [16], 1, act="relu")
    xr = torch.linspace(-1, 1, 32).unsqueeze(-1).requires_grad_(True)
    ur = relu_mlp(xr)
    ur_x = torch.autograd.grad(ur.sum(), xr, create_graph=True)[0]
    ur_xx = torch.autograd.grad(ur_x.sum(), xr, create_graph=True, allow_unused=True)[0]
    # ReLU 分段线性 -> 二阶导恒 0（或 autograd 返回 None）
    assert ur_xx is None or ur_xx.abs().max().item() < 1e-12


def test_deep_xnet_runs():
    """DeepXNet 仅用于消融，确认可前向可反向。"""
    model = DeepXNet(2, [8, 8], 1)
    x = torch.randn(5, 2)
    out = model(x)
    assert out.shape == (5, 1)
    out.sum().backward()


def test_b_spline_basis_properties():
    """
    B-spline 基函数应满足：
    1. 非负；
    2. 局部支撑（每个 x 只有少数基函数非零）；
    3. 在有效区间内和为 1（partition of unity）。
    """
    k, num_grid = 3, 8
    h = 2.0 / num_grid
    knots = torch.arange(-k, num_grid + k + 1, dtype=torch.float32) * h - 1.0
    grid = knots.unsqueeze(0)

    x = torch.linspace(-0.9, 0.9, 20).unsqueeze(-1)
    bases = b_spline_basis(x, grid, k)

    assert bases.shape == (20, 1, grid.shape[1] - k - 1)
    assert (bases >= -1e-6).all(), "B-spline 基函数出现负值"

    sums = bases.sum(dim=-1).squeeze(-1)
    assert torch.allclose(sums, torch.ones_like(sums), atol=1e-4), f"单位和不成立: {sums}"

    nonzero = (bases.abs() > 1e-6).sum(dim=-1).squeeze(-1)
    assert (nonzero <= k + 1).all(), f"局部支撑被破坏: {nonzero}"


def test_kan_forward():
    """SimpleKAN 前向形状与反向可达。"""
    model = SimpleKAN([2, 5, 1], num_grid=5, k=3)
    x = torch.rand(6, 2) * 2 - 1
    out = model(x)
    assert out.shape == (6, 1)
    out.sum().backward()
    assert all(p.grad is not None for p in model.parameters())


def test_metrics_consistency():
    """RMSE 严格等于 sqrt(MSE)；完美预测时三项指标为 0。"""
    pred = torch.tensor([[1.0], [2.0], [3.0]])
    target = torch.tensor([[1.0], [2.0], [3.0]])
    m = regression_metrics(pred, target)
    assert m["mse"] == 0.0 and m["mae"] == 0.0

    pred2 = torch.tensor([[0.0], [0.0]])
    target2 = torch.tensor([[1.0], [3.0]])
    m2 = regression_metrics(pred2, target2)
    assert abs(m2["mse"] - 5.0) < 1e-6
    assert abs(m2["rmse"] - math.sqrt(5.0)) < 1e-6
    assert abs(m2["mae"] - 2.0) < 1e-6


def test_xnet_beats_relu_on_step_function():
    """
    端到端冒烟测试（论文 4.1.1 的核心主张）：
    在 Heaviside 阶跃函数上，同宽度 XNet 的 MSE 应明显低于 ReLU MLP。

    这是论文最关键的实证结论。为保证测试快速，只训练 1500 轮，
    因此阈值放宽为"至少好 3 倍"，而非论文的 ~1000 倍。
    """
    set_seed(0)
    x = torch.linspace(-1, 1, 400).unsqueeze(-1)
    y = (x > 0).float()

    set_seed(0)
    xnet = XNet(1, 32, 1)
    r_xnet = train_regression(xnet, x, y, epochs=1500, lr=1e-2)

    set_seed(0)
    relu = MLP(1, [32], 1, act="relu")
    r_relu = train_regression(relu, x, y, epochs=1500, lr=1e-2)

    mse_x = r_xnet["train"]["mse"]
    mse_r = r_relu["train"]["mse"]
    assert mse_x < mse_r / 3.0, f"XNet MSE={mse_x:.3e} 未显著优于 ReLU MSE={mse_r:.3e}"


def _run_all():
    """不装 pytest 时的简易 runner。"""
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    passed, failed = 0, []
    for name, fn in tests:
        try:
            fn()
            print(f"  PASS  {name}")
            passed += 1
        except Exception as exc:  # noqa: BLE001
            print(f"  FAIL  {name}: {type(exc).__name__}: {exc}")
            failed.append(name)

    print(f"\n{passed}/{len(tests)} 通过")
    if failed:
        print("失败: " + ", ".join(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    print("=" * 70)
    print("XNet 单元测试")
    print("=" * 70)
    raise SystemExit(_run_all())
