import numpy
import pytest
from pytest_lazy_fixtures import lf as lazy_fixture

from solvent_evaporation import EvaporationModel, Grid, Margules, Mixture, SoaveRedlichKwong


def test_inputs(binary, sine_liquid):
    R, T, P = 8.314462618, 300.0, 1.0e5
    v, D0, v_i = binary
    theta = v * P / (R * T)
    n = sine_liquid[0]
    phi_g_sat = numpy.array([1.0e4, 5.0e3]) / P
    alpha = 1.0 / numpy.array([2.0, 4.0])
    x0, b_hat = [0.3, 0.7], 2.0

    mixture = Mixture(phi_g_sat=phi_g_sat, alpha=alpha, theta=theta, v_i=v_i, D0=D0,
                      activity=None, excess_volume=None)
    model = EvaporationModel(mixture, x0, b_hat=b_hat, liquid_grid=Grid(n=n),
                             gas_grid=Grid(n=n, start=1.0))

    assert numpy.allclose(model.mixture.phi_g_sat, phi_g_sat)
    assert numpy.allclose(model.mixture.alpha, alpha)
    assert numpy.allclose(model.mixture.theta, theta)
    assert numpy.allclose(model.mixture.v_i, v_i)
    assert numpy.allclose(model.mixture.D0, D0)
    assert numpy.allclose(model.x0, x0)
    assert numpy.allclose(model.b_hat, b_hat)
    assert numpy.allclose([model.liquid_grid.n, model.gas_grid.n], n)


@pytest.mark.parametrize("field", [lazy_fixture("sine_liquid"),
                                   lazy_fixture("linear_liquid")],
                         ids=["sine_liquid", "linear_liquid"])
@pytest.mark.parametrize("liquid", [lazy_fixture("binary"),
                                    lazy_fixture("single_component")],
                         ids=["binary", "single_component"])
def test_flux_ideal_constant(liquid, field):
    R, T, P = 8.314462618, 300.0, 1.0e5
    v, D0, v_i = liquid
    theta = v * P / (R * T)
    n, delta_hat, _, _, phi, _, _, phi_eta_calc = field
    D_constant = 1.0

    mixture = Mixture(phi_g_sat=numpy.array([1.0e4, 5.0e3]) / P,
                      alpha=1.0 / numpy.array([2.0, 4.0]),
                      theta=theta, v_i=v_i, D0=D0,
                      activity=None, excess_volume=None)
    model = EvaporationModel(mixture, [0.5, 0.5], b_hat=2.0, liquid_grid=Grid(n=n),
                             gas_grid=Grid(n=n, start=1.0), D_constant=D_constant)

    x, _, _ = model.liquid_nodes(phi)
    D = model.diffusivity(x)
    _, _, j_A = model.liquid_faces(phi, D, delta_hat)
    j_A_calc = -(D_constant / delta_hat) * phi_eta_calc
    assert numpy.allclose(D, D_constant)
    assert numpy.allclose(j_A, j_A_calc)

@pytest.mark.parametrize(
    "field, phi_calc, x_A_calc, D_AB_calc, j_A_calc, j_A_surface_calc",
    [(lazy_fixture("sine_liquid"),
      numpy.array([0.50125663, 0.61857136, 0.69059587, 0.68981923, 0.6165381,
                   0.49874337, 0.38142864, 0.30940413, 0.31018077, 0.3834619]),
      numpy.array([0.28674121, 0.39345745, 0.47168427, 0.47077923, 0.39140483,
                   0.28468957, 0.1978511, 0.15197459, 0.1524433, 0.19922095]),
      numpy.array([1.21988167, 1.31353756, 1.38672746, 1.3858578, 1.31167003,
                   1.21814812, 1.14698864, 1.11108916, 1.11145019, 1.14807823]),
      numpy.array([-1.53291826, -1.32927339, -0.52807324, 0.54855541, 1.33955824,
                   1.53073986, 1.16072926, 0.4231087, -0.43993837, -1.17248822]),
      numpy.array([-1.50099793, -1.50518736, -1.50915884, -1.51291094, -1.51644229,
                   -1.51975149, -1.52283718, -1.52569802, -1.52833269, -1.53073986])),
     (lazy_fixture("linear_liquid"),
      numpy.array([0.3004, 0.3404, 0.3804, 0.4204, 0.4604,
                   0.5004, 0.5404, 0.5804, 0.6204, 0.6604]),
      numpy.array([0.14657949, 0.17110687, 0.19715974, 0.22488499, 0.25444899,
                   0.28604093, 0.31987688, 0.35620474, 0.39531031, 0.43752484]),
      numpy.array([1.10694189, 1.12592198, 1.14643912, 1.16868408, 1.19288006,
                   1.21928968, 1.24822402, 1.28005406, 1.31522562, 1.35427887]),
      numpy.array([-0.44277676, -0.45036879, -0.45857565, -0.46747363, -0.47715202,
                   -0.48771587, -0.49928961, -0.51202162, -0.52609025, -0.54171155]),
      numpy.array([-0.55550206, -0.55586305, -0.55622488, -0.55658753, -0.55695102,
                   -0.55731535, -0.55768052, -0.55804653, -0.55841338, -0.55878109]))],
    ids=["sine_liquid", "linear_liquid"])
def test_flux_ideal(binary, field, phi_calc, x_A_calc, D_AB_calc, j_A_calc,
                    j_A_surface_calc):

    R, T, P = 8.314462618, 300.0, 1.0e5
    store_period = 50
    v, D0, v_i = binary
    theta = v * P / (R * T)
    n, delta_hat, _, _, phi, _, phi_face_calc, _ = field

    mixture = Mixture(phi_g_sat=numpy.array([1.0e4, 5.0e3]) / P,
                      alpha=1.0 / numpy.array([2.0, 4.0]),
                      theta=theta, v_i=v_i, D0=D0,
                      activity=None, excess_volume=None)
    model = EvaporationModel(mixture, [0.5, 0.5], b_hat=2.0, liquid_grid=Grid(n=n),
                             gas_grid=Grid(n=n, start=1.0))

    x, _, _ = model.liquid_nodes(phi)
    D = model.diffusivity(x)
    _, _, j_A = model.liquid_faces(phi, D, delta_hat)
    x_face, _, _ = model.liquid_nodes(phi_face_calc)
    D_face = model.diffusivity(x_face)

    phi = phi_face_calc[::store_period]
    x_A = x_face[0, ::store_period]
    D_AB = D_face[::store_period]
    assert numpy.allclose(phi, phi_calc)
    assert numpy.allclose(x_A, x_A_calc)
    assert numpy.allclose(D_AB, D_AB_calc)
    assert numpy.allclose(j_A[::store_period], j_A_calc)
    assert numpy.allclose(j_A[-10:], j_A_surface_calc)


@pytest.mark.parametrize("field", [lazy_fixture("sine_liquid"),
                                   lazy_fixture("linear_liquid")],
                         ids=["sine_liquid", "linear_liquid"])
@pytest.mark.parametrize("liquid", [lazy_fixture("binary"),
                                    lazy_fixture("single_component")],
                         ids=["binary", "single_component"])
def test_flux_non_ideal_constant(liquid, srk_constants, field):
    R, T, P = 8.314462618, 300.0, 1.0e5
    v, D0, v_i = liquid
    theta = v * P / (R * T)
    T_c, P_c, _, _, _, _ = srk_constants
    n, delta_hat, _, _, phi, _, phi_face_calc, phi_eta_calc = field
    A_12, A_21 = 0.5, 0.3
    P_srk, omega, l_AB, l_b_AB = 1.0, numpy.array([0.5, 0.5]), 0.0, 0.2
    D_constant = 1.0
    s_calc = 0.5 - 1.5 * numpy.sqrt((1 - phi_face_calc) / (9 - phi_face_calc))
    if v[1] == 0.0:
        A_12, A_21, l_b_AB, s_calc = 0.0, 0.0, 0.0, 0.0
        P_c = P_c[[0, 0]]

    srk = SoaveRedlichKwong(R, T, P_srk, v[0], T_c, P_c, omega, l=l_AB, l_b=l_b_AB)
    mixture = Mixture(phi_g_sat=numpy.array([1.0e4, 5.0e3]) / P,
                      alpha=1.0 / numpy.array([2.0, 4.0]),
                      theta=theta, v_i=v_i, D0=D0,
                      activity=Margules(A_12, A_21), excess_volume=srk)
    model = EvaporationModel(mixture, [0.5, 0.5], b_hat=2.0, liquid_grid=Grid(n=n),
                             gas_grid=Grid(n=n, start=1.0), D_constant=D_constant)

    x, _, _ = model.liquid_nodes(phi)
    D = model.diffusivity(x)
    _, _, j_A = model.liquid_faces(phi, D, delta_hat)
    j_A_calc = -(D_constant / delta_hat) * (1 - s_calc) * phi_eta_calc
    assert numpy.allclose(D, D_constant)
    assert numpy.allclose(j_A, j_A_calc)


@pytest.mark.parametrize(
    "field, phi_calc, x_A_calc, D_AB_calc, s_calc, j_A_calc, j_A_surface_calc",
    [(lazy_fixture("sine_liquid"),
      numpy.array([0.50125663, 0.61857136, 0.69059587, 0.68981923, 0.6165381,
                   0.49874337, 0.38142864, 0.30940413, 0.31018077, 0.3834619]),
      numpy.array([0.20655906, 0.29508802, 0.36465742, 0.36382849, 0.29331762,
                   0.20492501, 0.13797199, 0.10426823, 0.10460701, 0.13899557]),
      numpy.array([0.93604108, 0.96002537, 1.0004803, 0.99988808, 0.95924231,
                   0.93589031, 0.93880472, 0.94695592, 0.94685188, 0.93862692]),
      numpy.array([0.00534462, 0.00969098, 0.01451091, 0.01444785, 0.00958286,
                   0.00528518, 0.00341433, 0.00276889, 0.00277496, 0.00343599]),
      numpy.array([-1.16995414, -0.96211118, -0.37545976, 0.39006127, 0.97024961,
                   1.16983559, 0.94680756, 0.35960741, -0.37374643, -0.95528995]),
      numpy.array([-1.16102659, -1.16269449, -1.16419001, -1.16551315, -1.16666396,
                   -1.1676425, -1.16844883, -1.16908306, -1.16954527, -1.16983559])),
     (lazy_fixture("linear_liquid"),
      numpy.array([0.3004, 0.3404, 0.3804, 0.4204, 0.4604,
                   0.5004, 0.5404, 0.5804, 0.6204, 0.6604]),
      numpy.array([0.10037675, 0.11818939, 0.13745578, 0.15836149, 0.18112425,
                   0.20600103, 0.23329727, 0.26337889, 0.29668847, 0.33376739]),
      numpy.array([0.94818321, 0.94304965, 0.93889595, 0.93604069, 0.93489443,
                   0.9359884, 0.94001308, 0.94787024, 0.96074387, 0.98019733]),
      numpy.array([0.00269938, 0.00302286, 0.00340346, 0.00387975, 0.00450015,
                   0.00532424, 0.00642352, 0.00788113, 0.00978942, 0.01224371]),
      numpy.array([-0.37824948, -0.37607958, -0.37428018, -0.37296363, -0.3722749,
                   -0.37240199, -0.37358995, -0.37615998, -0.3805355, -0.38727843]),
      numpy.array([-0.39487425, -0.39509374, -0.39531478, -0.39553739, -0.39576157,
                   -0.39598735, -0.39621471, -0.39644369, -0.39667428, -0.39690648]))],
    ids=["sine_liquid", "linear_liquid"])
def test_flux_non_ideal(binary, srk_constants, field, phi_calc, x_A_calc, D_AB_calc,
                        s_calc, j_A_calc, j_A_surface_calc):
    R, T, P = 8.314462618, 300.0, 1.0e5
    store_period = 50
    v, D0, v_i = binary
    theta = v * P / (R * T)
    T_c, P_c, omega, l_AB, l_b_AB, _ = srk_constants
    n, delta_hat, _, _, phi, _, phi_face_calc, _ = field
    A_12, A_21 = 0.5, 0.3

    srk = SoaveRedlichKwong(R, T, P, v[0], T_c, P_c, omega, l=l_AB, l_b=l_b_AB)
    mixture = Mixture(phi_g_sat=numpy.array([1.0e4, 5.0e3]) / P,
                      alpha=1.0 / numpy.array([2.0, 4.0]),
                      theta=theta, v_i=v_i, D0=D0,
                      activity=Margules(A_12, A_21), excess_volume=srk)
    model = EvaporationModel(mixture, [0.5, 0.5], b_hat=2.0, liquid_grid=Grid(n=n),
                             gas_grid=Grid(n=n, start=1.0)) 
    
    x, _, _ = model.liquid_nodes(phi)
    D = model.diffusivity(x)
    _, _, j_A = model.liquid_faces(phi, D, delta_hat)
    x_face, _, s_face = model.liquid_nodes(phi_face_calc)
    D_face = model.diffusivity(x_face)

    phi = phi_face_calc[::store_period]
    x_A = x_face[0, ::store_period]
    D_AB = D_face[::store_period]
    s = s_face[::store_period]
    assert numpy.allclose(phi, phi_calc)
    assert numpy.allclose(x_A, x_A_calc)
    assert numpy.allclose(D_AB, D_AB_calc)
    assert numpy.allclose(s, s_calc)
    assert numpy.allclose(j_A[::store_period], j_A_calc)
    assert numpy.allclose(j_A[-10:], j_A_surface_calc)
