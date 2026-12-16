import jax
import jax.numpy as jnp
import pytest

from exercises.ex01_basics import sample_two_normals, update_index
from exercises.ex02_transforms import batched_dot, polynomial_grad, relu
from exercises.ex03_linear_reg import fit_line
from exercises.ex04_pytrees import count_params, l2_norm, sgd_step
from exercises.ex05_control_flow import cumulative_sum, safe_reciprocal
from exercises.ex06_mlp_xor import forward, train_xor
from exercises.ex07_custom_vjp import safe_log1pexp, straight_through_sign
from exercises.ex08_sharding import make_data_mesh, shard_batch, sharded_matmul


def test_ex01_immutability_and_prng():
    orig = jnp.array([1.0, 2.0, 3.0])
    updated = update_index(orig, 1, 99.0)
    assert float(orig[1]) == 2.0
    assert float(updated[1]) == 99.0

    a, b = sample_two_normals(seed=42, shape=(4,))
    assert a.shape == (4,) and b.shape == (4,)
    assert not jnp.allclose(a, b)


def test_ex02_transforms():
    out = relu(jnp.array([-2.0, 0.0, 3.5]))
    assert jnp.allclose(out, jnp.array([0.0, 0.0, 3.5]))

    # f'(x) = 6x + 2 -> at x = 4.0, f'(4) = 26.0
    assert polynomial_grad(4.0) == pytest.approx(26.0, abs=1e-5)

    a = jnp.array([[1.0, 2.0], [3.0, 4.0]])
    b = jnp.array([[10.0, 20.0], [30.0, 40.0]])
    assert jnp.allclose(batched_dot(a, b), jnp.array([50.0, 250.0]))


def test_ex03_linear_regression():
    x = jnp.linspace(-2.0, 2.0, 50)
    y = 3.5 * x - 1.2
    w, b = fit_line(x, y, lr=0.1, steps=300)
    assert w == pytest.approx(3.5, abs=1e-2)
    assert b == pytest.approx(-1.2, abs=1e-2)


def test_ex04_pytrees():
    params = {"w": jnp.array([3.0, 4.0]), "b": jnp.array([0.0])}
    grads = {"w": jnp.array([1.0, 2.0]), "b": jnp.array([0.5])}

    assert count_params(params) == 3
    assert l2_norm(params) == pytest.approx(5.0, abs=1e-5)

    updated = sgd_step(params, grads, lr=0.1)
    assert jnp.allclose(updated["w"], jnp.array([2.9, 3.8]))
    assert jnp.allclose(updated["b"], jnp.array([-0.05]))


def test_ex05_control_flow():
    assert float(safe_reciprocal(jnp.array(0.0))) == 0.0
    assert float(safe_reciprocal(jnp.array(4.0))) == pytest.approx(0.25, abs=1e-5)

    out = cumulative_sum(jnp.array([1.0, 2.0, 3.0, 4.0]))
    assert jnp.allclose(out, jnp.array([1.0, 3.0, 6.0, 10.0]))


def test_ex06_mlp_xor():
    params, losses = train_xor(steps=1000, lr=0.2, seed=0)
    assert float(losses[-1]) < 0.05

    xs = jnp.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    preds = (forward(params, xs) > 0.5).astype(jnp.int32).ravel()
    assert jnp.array_equal(preds, jnp.array([0, 1, 1, 0]))


def test_ex07_straight_through_sign():
    assert float(straight_through_sign(jnp.array(2.5))) == 1.0
    assert float(straight_through_sign(jnp.array(0.0))) == 1.0
    assert float(straight_through_sign(jnp.array(-3.0))) == -1.0

    grad_fn = jax.grad(straight_through_sign)
    assert float(grad_fn(jnp.array(2.5))) == pytest.approx(1.0)
    assert float(grad_fn(jnp.array(0.0))) == pytest.approx(1.0)
    assert float(grad_fn(jnp.array(-3.0))) == pytest.approx(1.0)

    xs = jnp.array([-4.0, -0.1, 0.0, 0.5, 10.0])
    assert jnp.array_equal(jax.jit(straight_through_sign)(xs), jnp.array([-1.0, -1.0, 1.0, 1.0, 1.0]))
    assert jnp.allclose(jax.vmap(grad_fn)(xs), jnp.ones_like(xs))


def test_ex07_safe_log1pexp():
    # Standard values
    assert float(safe_log1pexp(jnp.array(0.0))) == pytest.approx(0.693147, abs=1e-5)
    assert float(jax.grad(safe_log1pexp)(jnp.array(0.0))) == pytest.approx(0.5, abs=1e-5)

    x = jnp.array(2.0)
    assert float(safe_log1pexp(x)) == pytest.approx(float(jnp.logaddexp(0.0, x)), abs=1e-5)
    assert float(jax.grad(safe_log1pexp)(x)) == pytest.approx(float(jax.nn.sigmoid(x)), abs=1e-5)

    # Extreme stability (no NaN/inf)
    large_pos = jnp.array(100.0)
    assert float(safe_log1pexp(large_pos)) == pytest.approx(100.0, abs=1e-4)
    grad_pos = float(jax.grad(safe_log1pexp)(large_pos))
    assert not jnp.isnan(grad_pos)
    assert grad_pos == pytest.approx(1.0, abs=1e-5)

    large_neg = jnp.array(-100.0)
    assert float(safe_log1pexp(large_neg)) == pytest.approx(0.0, abs=1e-6)
    grad_neg = float(jax.grad(safe_log1pexp)(large_neg))
    assert not jnp.isnan(grad_neg)
    assert grad_neg == pytest.approx(0.0, abs=1e-6)

    # jit and vmap composition
    xs = jnp.array([-100.0, 0.0, 100.0])
    assert jnp.allclose(jax.jit(safe_log1pexp)(xs), jnp.array([0.0, jnp.log(2.0), 100.0]), atol=1e-4)
    assert jnp.allclose(jax.jit(jax.vmap(jax.grad(safe_log1pexp)))(xs), jnp.array([0.0, 0.5, 1.0]), atol=1e-5)


def test_ex08_sharding():
    assert jax.device_count() == 4
    mesh = make_data_mesh()

    x = jnp.arange(32, dtype=jnp.float32).reshape(8, 4)
    w = jnp.ones((4, 2), dtype=jnp.float32)

    sharded_x = shard_batch(x, mesh)
    assert len(sharded_x.addressable_shards) == 4
    assert all(shard.data.shape == (2, 4) for shard in sharded_x.addressable_shards)

    out = sharded_matmul(x, w, mesh)
    assert out.shape == (8, 2)
    assert len(out.addressable_shards) == 4
    assert jnp.allclose(out, x @ w)
