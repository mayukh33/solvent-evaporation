import numpy


class EvaporationModel:
    def __init__(self, mixture, x0, b_hat, liquid_grid, gas_grid,
                 phi_g_ambient=None, D_constant=None):
        num_components = 2
        x0 = numpy.asarray(x0, dtype=numpy.float64)

        self.mixture = mixture
        self.x0 = x0 / x0.sum()
        self.b_hat = numpy.float64(b_hat)
        self.phi_g_ambient = (numpy.zeros(num_components) if phi_g_ambient is None
                              else numpy.asarray(phi_g_ambient, dtype=numpy.float64))
        self.D_constant = D_constant
        self.liquid_grid = liquid_grid
        self.gas_grid = gas_grid

        self.liquid_end = (num_components - 1) * (self.liquid_grid.n + 1)
        self.delta_index = self.liquid_end + num_components * (self.gas_grid.n - 1)
        self.size = self.delta_index + 1

    def initial_state(self):
        m = self.mixture
        phi_cast = self.x0 * m.partial_volumes(self.x0) / m.molar_volume(self.x0)[0]
        return self.state(phi=numpy.full(self.liquid_grid.n + 1, phi_cast[0]),
                          phi_g=numpy.outer(self.phi_g_ambient,
                                            numpy.ones(self.gas_grid.n - 1)),
                          delta_hat=1.0)

    def state(self, y=None, phi=None, phi_g=None, delta_hat=None):
        num_components = 2
        if y is None:
            return numpy.concatenate((phi, phi_g.ravel(), [delta_hat]))
        delta_hat = y[self.delta_index]
        L_hat = self.b_hat - delta_hat
        phi = y[:self.liquid_end]
        phi_g = y[self.liquid_end:self.delta_index].reshape(num_components,
                                                            self.gas_grid.n - 1)
        return phi, phi_g, delta_hat, L_hat

    def fields(self, y):
        phi, phi_g, delta_hat, L_hat = self.state(y)
        x, V_bar, s = self.liquid_nodes(phi)
        D = self.diffusivity(x)
        phi_g_node, n = self.interface(
            x[:, -1], phi[-1], V_bar[:, -1], s[-1], D[-1], phi_g, delta_hat, L_hat)[:2]
        return numpy.array([phi, 1.0 - phi]), phi_g_node, delta_hat, n

    def liquid_nodes(self, phi):
        m = self.mixture
        x = m.mole_fractions_phi(phi)
        return x, m.partial_volumes(x), m.s_x(x)

    def diffusivity(self, x):
        if self.D_constant is None:
            return self.mixture.diffusivity_x(x)
        return numpy.full(x.shape[1], self.D_constant, dtype=numpy.float64)

    def liquid_faces(self, phi, D, delta_hat):
        m = self.mixture
        phi_face = 0.5 * (phi[:-1] + phi[1:])
        D_face = 0.5 * (D[:-1] + D[1:])
        x = m.mole_fractions_phi(phi_face)
        s = m.s_x(x)
        j_A = -D_face / delta_hat * (1.0 - s) * numpy.diff(phi) / self.liquid_grid.step
        return phi_face, s, j_A

    def liquid(self, phi, s, phi_face, s_face, j_face, delta_hat, r,
               F_s, j_s, dphi_s):
        grid = self.liquid_grid
        d_eta = grid.step
        increment = numpy.divide(s_face * j_face, phi_face * (1.0 - phi_face), out=numpy.zeros_like(j_face), where=s_face != 0.0) * numpy.diff(phi)
        v_star = numpy.append(0.0, numpy.cumsum(increment))
        v_star_face = 0.5 * (v_star[:-1] + v_star[1:])
        ddelta_dt = v_star[-1] - r

        F = numpy.concatenate(([0.0],
                               j_face + (v_star_face - grid.centers * ddelta_dt) * phi_face,
                               [F_s]))
        j_node = numpy.concatenate(([0.0], 0.5 * (j_face[:-1] + j_face[1:]), [j_s]))
        dphi = numpy.concatenate(([0.0], (phi[2:] - phi[:-2]) / (2.0 * d_eta), [dphi_s]))
        u_A = v_star + j_node / phi
        width = numpy.full(grid.n + 1, d_eta)
        width[[0, -1]] = 0.5 * d_eta

        dphi_dt = ((-ddelta_dt * phi - numpy.diff(F) / width
                    + s * (u_A - grid.faces * ddelta_dt) * dphi)
                   / ((1.0 - s) * delta_hat))
        return dphi_dt, ddelta_dt

    def gas_faces(self, phi_g_node, L_hat, d, ddelta_dt):
        num_components = 2
        alpha = self.mixture.alpha.reshape(num_components, 1)
        gas = self.gas_grid
        dL_dt = -ddelta_dt

        phi_g_face = 0.5 * (phi_g_node[:, :-1] + phi_g_node[:, 1:])
        gradient = numpy.diff(phi_g_node) / (L_hat * gas.step)
        drift = (d - (gas.centers - gas.start) * dL_dt) * phi_g_face
        return drift - gradient / alpha

    def gas(self, phi_g_node, L_hat, d, ddelta_dt):
        N_g = self.gas_faces(phi_g_node, L_hat, d, ddelta_dt)
        return (ddelta_dt * phi_g_node[:, 1:-1]
                - numpy.diff(N_g) / self.gas_grid.step) / L_hat

    def gas_interface(self, phi_g_node, L_hat):
        m = self.mixture
        h_g = L_hat * self.gas_grid.step
        phi_g_s = phi_g_node[:, 0]
        j_gas = ((3.0 * phi_g_s - 4.0 * phi_g_node[:, 1] + phi_g_node[:, 2])
                 / (2.0 * m.alpha * h_g))
        vapour = phi_g_s.sum()
        if vapour >= 1.0:
            raise RuntimeError(
                f"Total gas phase volume fraction greater than 1")
        d = j_gas.sum() / (1.0 - vapour)
        return m.theta * (j_gas + phi_g_s * d), d

    def interface(self, x_s, phi_s, V_bar_s, s_s, D_s, phi_g, delta_hat, L_hat):
        m = self.mixture
        phi_g_node = numpy.column_stack((m.vapour_fraction_x(x_s), phi_g,
                                         self.phi_g_ambient))
        n, d = self.gas_interface(phi_g_node, L_hat)
        r = numpy.sum(V_bar_s / m.v_i * n)
        F_s = V_bar_s[0] / m.v_i[0] * n[0]
        j_s = F_s - phi_s * r
        dphi_s = -delta_hat * j_s / (D_s * (1.0 - s_s))
        return phi_g_node, n, d, r, F_s, j_s, dphi_s

    def rhs(self, t, y):
        phi, phi_g, delta_hat, L_hat = self.state(y)
        x, V_bar, s = self.liquid_nodes(phi)
        D = self.diffusivity(x)
        phi_face, s_face, j_face = self.liquid_faces(phi, D, delta_hat)
        phi_g_node, _, d, r, F_s, j_s, dphi_s = self.interface(
            x[:, -1], phi[-1], V_bar[:, -1], s[-1], D[-1], phi_g, delta_hat, L_hat)
        dphi_dt, ddelta_dt = self.liquid(phi, s, phi_face, s_face, j_face, delta_hat,
                                         r, F_s, j_s, dphi_s)
        dphi_g_dt = self.gas(phi_g_node, L_hat, d, ddelta_dt)
        return numpy.concatenate((dphi_dt, dphi_g_dt.ravel(), [ddelta_dt]))
