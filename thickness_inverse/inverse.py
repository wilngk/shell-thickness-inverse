"""Inverse problem: find the thickness t(x, y) from the measured deflection w.

The unknowns are s = t / t0 at every node (order 1). The loss is the relative misfit of the
deflection, ||w(t) - w_meas|| / ||w_meas||; JAX differentiates through the linear solve.
"""
import jax
import jax.numpy as jnp
import jaxopt
import optax


def target_thickness(grid, t0, amplitude, centre, width):
    """Thickness to identify: uniform t0 plus a Gaussian thickening (amplitude x t0)."""
    r2 = (grid.X - centre[0]) ** 2 + (grid.Y - centre[1]) ** 2
    return t0 * (1.0 + amplitude * jnp.exp(-r2 / width))


def relative_error(a, b):
    return jnp.linalg.norm(a - b) / jnp.linalg.norm(b)


def add_noise(w, level, seed=0):
    """Gaussian noise of norm `level` x ||w|| (the same realisation for every level)."""
    noise = jax.random.normal(jax.random.PRNGKey(seed), w.shape)
    return w + level * jnp.linalg.norm(w) * noise / jnp.linalg.norm(noise)


def make_loss(shell, t0):
    """loss(s, w_meas) with s = t / t0 flattened (n^2,)."""
    n = shell.n

    @jax.jit
    def loss(s, w_meas):
        w = shell.solve(t0 * s.reshape(n, n))[2]
        return relative_error(w, w_meas)

    return loss


def run_adam(loss, s0, w_meas, steps, lr, s_true=None, print_every=50):
    """Adam from s0. Returns s and the history of the loss (and of the thickness error if
    s_true is given), recorded before each step. Prints the progress every `print_every` steps."""
    value_and_grad = jax.jit(jax.value_and_grad(loss))
    optimizer = optax.adam(lr)
    state = optimizer.init(s0)
    s, hist = s0, dict(loss=[], t_error=[])
    for step in range(steps):
        value, grads = value_and_grad(s, w_meas)
        hist["loss"].append(float(value))
        if s_true is not None:
            hist["t_error"].append(float(relative_error(s, s_true)))
        if print_every and step % print_every == 0:
            err = f" | error on t {hist['t_error'][-1]:.4f}" if s_true is not None else ""
            print(f"  Adam step {step:4d}/{steps} | loss {value:.3e}{err}", flush=True)
        updates, state = optimizer.update(grads, state)
        s = optax.apply_updates(s, updates)
    return s, hist


def run_lbfgsb(loss, s0, w_meas, bounds, maxiter, tol, maxls):
    """L-BFGS-B from s0 with box bounds (lower, upper) on s. Returns s and the iteration count."""
    lower = jnp.full_like(s0, bounds[0])
    upper = jnp.full_like(s0, bounds[1])
    solver = jaxopt.LBFGSB(fun=loss, maxiter=maxiter, tol=tol, maxls=maxls)
    res = solver.run(s0, (lower, upper), w_meas)
    return res.params, int(res.state.iter_num)
