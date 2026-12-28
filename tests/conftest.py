import numpy
import pytest


@pytest.fixture
def binary():
    v = numpy.array([5.0e-5, 2.0e-5])
    D0 = numpy.array([1.0, 2.0])
    v_i = v / v[0]
    return v, D0, v_i


@pytest.fixture
def single_component():
    v = numpy.array([5.0e-5, 0.0])
    D0 = numpy.array([1.0, 0.0])
    v_i = v / v[0]
    return v, D0, v_i


@pytest.fixture
def srk_constants():
    T_c = numpy.array([500.0, 500.0])
    P_c = numpy.array([50.0e5, 200.0e5])
    omega = numpy.array([0.5, 0.3])
    l_AB, l_b_AB = -0.05, 0.05
    v_i = numpy.array([1.0, 2.0])
    return T_c, P_c, omega, l_AB, l_b_AB, v_i


@pytest.fixture
def sine_liquid():
    n, delta_hat = 500, 1.0
    intercept, coefficient = 0.5, 0.2
    eta_nodes = numpy.linspace(0.0, 1.0, n + 1)
    eta_face = 0.5 * (eta_nodes[:-1] + eta_nodes[1:])
    phi = intercept + coefficient * numpy.sin(2 * numpy.pi * eta_nodes)
    phi_face_calc = intercept + coefficient * numpy.sin(2 * numpy.pi * eta_face)
    phi_eta_calc = 2 * numpy.pi * coefficient * numpy.cos(2 * numpy.pi * eta_face)
    return (n, delta_hat, intercept, coefficient, phi, eta_face, phi_face_calc,
            phi_eta_calc)


@pytest.fixture
def linear_liquid():
    n, delta_hat = 500, 1.0
    intercept, slope = 0.3, 0.4
    eta_nodes = numpy.linspace(0.0, 1.0, n + 1)
    eta_face = 0.5 * (eta_nodes[:-1] + eta_nodes[1:])
    phi = intercept + slope * eta_nodes
    phi_face_calc = intercept + slope * eta_face
    phi_eta_calc = numpy.full(n, slope)
    return n, delta_hat, intercept, slope, phi, eta_face, phi_face_calc, phi_eta_calc
