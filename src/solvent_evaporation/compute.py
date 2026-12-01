import time
from dataclasses import dataclass

import numpy
import scipy


@dataclass
class Result:
    model: object
    t: numpy.ndarray
    delta: numpy.ndarray
    phi: numpy.ndarray
    phi_g: numpy.ndarray
    phi_interface: numpy.ndarray
    flux: numpy.ndarray

    @property
    def eta_liquid(self):
        return self.model.liquid_grid.faces

    @property
    def eta_gas(self):
        return self.model.gas_grid.faces


def compute(model, t_end, dt_store, rtol, atol, delta_end=None):
    delta_end = 0 if delta_end is None else delta_end
    pattern = scipy.sparse.diags([1, 1, 1], [-1, 0, 1], shape=(model.size, model.size), format="lil")
    pattern[:, :model.liquid_end] = 1
    pattern[:, model.liquid_end:model.delta_index:model.gas_grid.n - 1] = 1
    pattern[:, model.delta_index] = 1

    def thin(t, y):
        return y[model.delta_index] - delta_end

    thin.terminal = True
    started = time.perf_counter()

    def progress(t, y):
        print(f"\rt_hat {t:.4g} / {t_end:g}, delta_hat {y[model.delta_index]:.5f}, "
              f"{time.perf_counter() - started:.0f}s", end="", flush=True)
        return 1.0

    solution = scipy.integrate.solve_ivp(model.rhs, (0.0, t_end), model.initial_state(),
                                         method="BDF", dense_output=True,
                                         events=[thin, progress],
                                         rtol=rtol, atol=atol, jac_sparsity=pattern)
    print()
    if solution.status != 0:
        print(f"stopped at t_hat = {solution.t[-1]:.6g}, delta_hat = "
              f"{solution.y[model.delta_index, -1]:.6g}: {solution.message}")

    t_store = dt_store * numpy.arange(numpy.round(t_end / dt_store) + 1)
    t = numpy.append(t_store[t_store < solution.t[-1]], solution.t[-1])
    return post_process(model, t, solution.sol(t))


def post_process(model, t, states):
    num_components = 2
    n_times = t.size
    delta = numpy.empty(n_times)
    phi = numpy.empty((num_components, model.liquid_grid.n + 1, n_times))
    phi_g = numpy.empty((num_components, model.gas_grid.n + 1, n_times))
    phi_interface = numpy.empty((num_components, n_times))
    flux = numpy.empty((num_components, n_times))

    for k in range(n_times):
        phi[:, :, k], phi_g[:, :, k], delta[k] = model.fields(states[:, k])
        phi_interface[:, k], flux[:, k] = model.surface(states[:, k])

    return Result(model=model, t=t, delta=delta, phi=phi, phi_g=phi_g,
                  phi_interface=phi_interface, flux=flux)
