import jax
import jax.numpy as jnp
import pytest

from exercises.ex07_custom_vjp import safe_log1pexp, straight_through_sign


def test_straight_through_sign_forward_and_grad():
    assert float(straight_through_sign(jnp.array(2.5))) == 1.0
    assert float(straight_through_sign(jnp.array(0.0))) == 1.0
    assert float(straight_through_sign(jnp.array(-3.0))) == -1.0

    # Gradient passes straight through as 1.0 everywhere
    grad_fn = jax.grad(straight_through_sign)
    assert float(grad_fn(jnp.array(2.5))) == pytest.approx(1.0)
    assert float(grad_fn(jnp.array(0.0))) == pytest.approx(1.0)
    assert float(grad_fn(jnp.array(-3.0))) == pytest.approx(1.0)


def test_straight_through_sign_vector_jit_and_vmap():
    xs = jnp.array([-4.0, -0.1, 0.0, 0.5, 10.0])
    out = jax.jit(straight_through_sign)(xs)
    assert jnp.array_equal(out, jnp.array([-1.0, -1.0, 1.0, 1.0, 1.0]))

    grads = jax.vmap(jax.grad(straight_through_sign))(xs)
    assert jnp.allclose(grads, jnp.ones_like(xs))


def test_safe_log1pexp_standard_values():
    # At x = 0: log(2) ~= 0.693147, grad = sigmoid(0) = 0.5
    assert float(safe_log1pexp(jnp.array(0.0))) == pytest.approx(0.693147, abs=1e-5)
    assert float(jax.grad(safe_log1pexp)(jnp.array(0.0))) == pytest.approx(0.5, abs=1e-5)

    # At x = 2.0: compare against logaddexp and sigmoid
    x = jnp.array(2.0)
    assert float(safe_log1pexp(x)) == pytest.approx(float(jnp.logaddexp(0.0, x)), abs=1e-5)
    assert float(jax.grad(safe_log1pexp)(x)) == pytest.approx(float(jax.nn.sigmoid(x)), abs=1e-5)


def test_safe_log1pexp_extreme_stability():
    # Large positive x: forward ~= x, grad ~= 1.0 (no NaN/inf)
    large_pos = jnp.array(100.0)
    val_pos = float(safe_log1pexp(large_pos))
    grad_pos = float(jax.grad(safe_log1pexp)(large_pos))
    assert val_pos == pytest.approx(100.0, abs=1e-4)
    assert not jnp.isnan(grad_pos)
    assert grad_pos == pytest.approx(1.0, abs=1e-5)

    # Large negative x: forward ~= 0.0, grad ~= 0.0 (no NaN/inf)
    large_neg = jnp.array(-100.0)
    val_neg = float(safe_log1pexp(large_neg))
    grad_neg = float(jax.grad(safe_log1pexp)(large_neg))
    assert val_neg == pytest.approx(0.0, abs=1e-6)
    assert not jnp.isnan(grad_neg)
    assert grad_neg == pytest.approx(0.0, abs=1e-6)


def test_safe_log1pexp_jit_and_vmap():
    xs = jnp.array([-100.0, 0.0, 100.0])
    vals = jax.jit(safe_log1pexp)(xs)
    grads = jax.jit(jax.vmap(jax.grad(safe_log1pexp)))(xs)

    assert jnp.allclose(vals, jnp.array([0.0, jnp.log(2.0), 100.0]), atol=1e-4)
    assert jnp.allclose(grads, jnp.array([0.0, 0.5, 1.0]), atol=1e-5)
