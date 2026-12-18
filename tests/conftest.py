import collections
import contextlib
import functools
import itertools
import math
import os
import warnings

import array_api_compat
import numpy as np
import pytest
import splinebox.basis_functions
import splinebox.spline_curves

# Optionally restrict the tests to a subset of the array backends when running pytest,
# e.g. `SPLINEBOX_TEST_BACKENDS=numpy,jax pytest -v`.
# If the variable is not set, all installed backends are used.
_selected_backends = {
    backend.strip().lower()
    for backend in os.environ.get("SPLINEBOX_TEST_BACKENDS", "numpy,torch,jax").split(",")
}

unknown_backends = _selected_backends - {"numpy", "torch", "jax"}
if unknown_backends:
    raise ValueError(f"Unknown array backends: {unknown_backends}")

    # Use all installed backends
    _selected_backends = []
    with contextlib.suppress(ImportError):
        import array_api_compat.numpy as np
        _selected_backends.append("numpy")
    with contextlib.suppress(ImportError):
        import array_api_compat.torch as torch
        _selected_backends.append("torch")
    with contextlib.suppress(ImportError):
        import jax
        _selected_backends.append("jax")

ARRAY_BACKENDS_AND_DEVICES = []

if "numpy" in _selected_backends:
    try:
        import array_api_compat.numpy as np
        ARRAY_BACKENDS_AND_DEVICES.append(pytest.param((np, "cpu"), id="numpy-cpu"))
    except ModuleNotFoundError:
        warnings.warn("NumPy not installed.", stacklevel=1)


if "torch" in _selected_backends:
    try:
        import array_api_compat.torch as torch
        import torch as _torch

        ARRAY_BACKENDS_AND_DEVICES.append(pytest.param((torch, torch.device("cpu")), id="torch-cpu"))

        if _torch.cuda.is_available():
            ARRAY_BACKENDS_AND_DEVICES.append(pytest.param((torch, torch.device("cuda", index=0)), id="torch-cuda"))
    except ModuleNotFoundError:
        warnings.warn("torch not installed.", stacklevel=1)

if "jax" in _selected_backends:
    try:
        import jax
        import jax.numpy

        # Enable 64-bit floats so that jax matches the float64 semantics of the
        # other array backends (jax silently truncates float64 data otherwise).
        jax.config.update("jax_enable_x64", True)

        jax.config.update("jax_default_matmul_precision", "highest")

        ARRAY_BACKENDS_AND_DEVICES.append(pytest.param((jax.numpy, jax.devices("cpu")[0]), id="jax-cpu"))

        if any(device.platform == "gpu" for device in jax.devices()):
            gpus = jax.devices("gpu")
            ARRAY_BACKENDS_AND_DEVICES.append(pytest.param((jax.numpy, gpus[0]), id="jax-gpu"))
    except ModuleNotFoundError:
        warnings.warn("jax not installed.", stacklevel=1)

if len(ARRAY_BACKENDS_AND_DEVICES) == 0:
    raise RuntimeError(f"None of the selected array backends ({_selected_backends}) are installed.")

NON_HERMITE_BASIS_FUNCTIONS = [
    pytest.param((splinebox.basis_functions.B1, {}), id="B1"),
    pytest.param((splinebox.basis_functions.B2, {}), id="B2"),
    pytest.param((splinebox.basis_functions.B3, {}), id="B3"),
    pytest.param((splinebox.basis_functions.Exponential, {"M": 5}), id="Exponential-M5"),
    pytest.param((splinebox.basis_functions.CatmullRom, {}), id="CatmullRom"),
]

HERMITE_BASIS_FUNCTIONS = [
    pytest.param((splinebox.basis_functions.CubicHermite, {}), id="CubicHermite"),
    pytest.param((splinebox.basis_functions.ExponentialHermite, {"M": 5}), id="ExponentialHermite-M5"),
]


@pytest.fixture(params=ARRAY_BACKENDS_AND_DEVICES)
def xp_device(request):
    return request.param


@pytest.fixture
def xp(xp_device):
    return xp_device[0]


@pytest.fixture
def device(xp_device):
    return xp_device[1]


@pytest.fixture(params=["int", "float32", "float64"])
def dtype(request, xp):
    """
    The dtype of the input array.

    The output is expected to be of dtype float32 or
    float64 if the input is of dtype float32 or float64 respectively and the
    default floating point dtype of the array namespace if the input is of an
    integer dtype.
    """
    return int if request.param == "int" else getattr(xp, request.param)


@pytest.fixture
def as_xp_array(xp, device):
    def _as_xp_array(obj, **kwargs):
        return xp.asarray(obj, device=device, **kwargs)

    return _as_xp_array


@pytest.fixture(
    params=[
        # pytest.param(True, id="jit"),
        pytest.param(False, id="no-jit"),
    ]
)
def jit(request):
    return request.param


@pytest.fixture(
    params=[
        splinebox.basis_functions.B1,
        splinebox.basis_functions.B2,
        splinebox.basis_functions.B3,
        splinebox.basis_functions.Exponential,
        splinebox.basis_functions.CatmullRom,
        splinebox.basis_functions.CubicHermite,
        splinebox.basis_functions.ExponentialHermite,
    ]
)
def basis_function(request, M):
    basis_function = request.param
    params = {}
    if basis_function in [splinebox.basis_functions.Exponential, splinebox.basis_functions.ExponentialHermite]:
        params["M"] = M
    return basis_function(**params)


@pytest.fixture
def is_hermite_basis_function():
    def _is_hermite_basis_function(basis_function):
        return isinstance(
            basis_function,
            (
                splinebox.basis_functions.CubicHermite,
                splinebox.basis_functions.ExponentialHermite,
            ),
        )

    return _is_hermite_basis_function


@pytest.fixture(params=NON_HERMITE_BASIS_FUNCTIONS)
def non_hermite_basis_function(request):
    basis_function, params = request.param
    return basis_function(**params)


@pytest.fixture(params=HERMITE_BASIS_FUNCTIONS)
def hermite_basis_function(request):
    basis_function, params = request.param
    return basis_function(**params)


@pytest.fixture(
    params=[
        pytest.param((a.values[0], b.values[0]), id=f"{a.id}-{b.id}")
        for a, b in itertools.combinations_with_replacement(NON_HERMITE_BASIS_FUNCTIONS, r=2)
    ]
)
def non_hermite_basis_function_combinations(request):
    basis_function1, params1 = request.param[0]
    basis_function2, params2 = request.param[1]
    return basis_function1(**params1), basis_function2(**params2)


@pytest.fixture(
    params=[
        pytest.param((a.values[0], b.values[0]), id=f"{a.id}-{b.id}")
        for a, b in itertools.combinations_with_replacement(HERMITE_BASIS_FUNCTIONS, r=2)
    ]
)
def hermite_basis_function_combinations(request):
    basis_function1, params1 = request.param[0]
    basis_function2, params2 = request.param[1]
    return basis_function1(**params1), basis_function2(**params2)


@pytest.fixture(
    params=[
        (splinebox.basis_functions.B3, {}),
    ],
    ids=[
        "B3",
    ],
)
def twice_differentiable_basis_function(request):
    basis_function, params = request.param
    return basis_function(**params)


@pytest.fixture
def is_locally_refinable():
    def _is_locally_refinable(basis_function):
        return not isinstance(
            basis_function,
            (
                splinebox.basis_functions.CubicHermite,
                splinebox.basis_functions.ExponentialHermite,
                splinebox.basis_functions.CatmullRom,
            ),
        )

    return _is_locally_refinable


@pytest.fixture(params=[4, 5, 8], ids=["M=4", "M=5", "M=8"])
def M(request):
    return request.param


@pytest.fixture(params=[
    pytest.param((True, None), id="closed"),
    pytest.param((False, None), id="open-default padding"),
    pytest.param((False, splinebox.spline_curves.padding_function), id="open-padding function"),
])
def closed_and_padding(request):
    return request.param

@pytest.fixture
def closed(closed_and_padding):
    return closed_and_padding[0]

@pytest.fixture
def padding_function(closed_and_padding):
    return closed_and_padding[1]


@pytest.fixture
def spline_curve(basis_function, M, closed, padding_function):
    if isinstance(
        basis_function, (splinebox.basis_functions.CubicHermite, splinebox.basis_functions.ExponentialHermite)
    ):
        spline = splinebox.spline_curves.HermiteSpline(
            M, basis_function, closed=closed, padding_function=padding_function
        )
    else:
        spline = splinebox.spline_curves.Spline(M, basis_function, closed=closed, padding_function=padding_function)
    return spline


@pytest.fixture
def non_hermite_spline_curve(non_hermite_basis_function, M, closed):
    return splinebox.spline_curves.Spline(M, non_hermite_basis_function, closed=closed)


@pytest.fixture
def hermite_spline_curve(hermite_basis_function, M, closed):
    return splinebox.spline_curves.HermiteSpline(M, hermite_basis_function, closed=closed)


@pytest.fixture
def closed_spline_curve(basis_function, M, is_hermite_basis_function):
    if hasattr(basis_function, "M"):
        M = basis_function.M
    if is_hermite_basis_function(basis_function):
        return splinebox.spline_curves.HermiteSpline(M, basis_function, closed=True)
    return splinebox.spline_curves.Spline(M, basis_function, closed=True)


@pytest.fixture
def open_spline_curve(basis_function, M, is_hermite_basis_function):
    if hasattr(basis_function, "M"):
        M = basis_function.M
    if is_hermite_basis_function(basis_function):
        return splinebox.spline_curves.HermiteSpline(M, basis_function, closed=False)
    return splinebox.spline_curves.Spline(M, basis_function, closed=False)


@pytest.fixture
def twice_differentiable_spline_curve(twice_differentiable_basis_function, M, closed, is_hermite_basis_function):
    if is_hermite_basis_function(twice_differentiable_basis_function):
        return splinebox.spline_curves.HermiteSpline(M, twice_differentiable_basis_function, closed=closed)
    return splinebox.spline_curves.Spline(M, twice_differentiable_basis_function, closed=closed)


@pytest.fixture
def reparametrization_energy_compatible_spline_curve(reparametrization_energy_compatible_basis_function, M):
    return splinebox.spline_curves.Spline(M, reparametrization_energy_compatible_basis_function, closed=False)


@pytest.fixture
def curvature_energy_compatible_spline_curve(curvature_energy_compatible_basis_function, M):
    return splinebox.spline_curves.Spline(M, curvature_energy_compatible_basis_function, closed=False)


@pytest.fixture(params=[0, 1, 2], ids=["derivative=0", "derivative=1", "derivative=2"])
def derivative(request):
    return request.param


@pytest.fixture(params=[1.5, np.array(0.0), np.linspace(0, 10, 1000)])
def call_positions(request, as_xp_array, dtype):
    if isinstance(request.param, collections.abc.Iterable):
        return as_xp_array(request.param, dtype=dtype)
    return request.param


@pytest.fixture(
    params=[
        0.5,
        1,
        4,
        [0.5],
        [0, 1, 4],
        [-0.5, 0.0, 0.5, 4.1],
        [[-0.7, -0.2, 0.3], [-0.6, -0.1, 0.4], [-0.5, 0.0, 0.5], [-0.4, 0.1, 0.6]],
    ]
)
def basis_function_call_positions(request, as_xp_array, dtype):
    if isinstance(request.param, collections.abc.Iterable):
        return as_xp_array(request.param, dtype=dtype)
    return request.param


@pytest.fixture
def partial_derivative_positions(M, closed, xp, dtype, device):
    """
    Parameter values at which the partial derivatives are tested.
    """
    dtype = None if dtype == int else dtype
    return (
        xp.linspace(0, M, 20, endpoint=False, dtype=dtype, device=device)
        if closed
        else xp.linspace(0, M - 1, 20, dtype=dtype, device=device)
    )


@pytest.fixture(params=[1, 2, 3, 5], ids=["ndim=1", "ndim=2", "ndim=3", "ndim=5"])
def codomain_dimensionality(request):
    """
    The number of dimensions the spline output
    has. If the dimension is 2, a curve spline
    describes a line in 2D space parameterized by
    a single parameter.
    """
    return request.param


def _control_point_gen(_M, _support, _closed, _ndim, _as_xp_array, _dtype, _rng=None):
    if _rng is None:
        _rng = np.random.default_rng(seed=42)
    points = (
        _rng.random((_M, _ndim)) * 100
        if _closed
        else _rng.random((_M + 2 * (math.ceil(_support / 2) - 1), _ndim)) * 100
    )
    return _as_xp_array(points, dtype=_dtype)


@pytest.fixture
def coeff_gen(codomain_dimensionality, as_xp_array, dtype):
    rng = np.random.default_rng(seed=1492)
    return functools.partial(
        _control_point_gen, _ndim=codomain_dimensionality, _as_xp_array=as_xp_array, _dtype=dtype, _rng=rng
    )


@pytest.fixture
def control_point_gen_2D(as_xp_array, dtype):
    rng = np.random.default_rng(seed=9052)
    return functools.partial(_control_point_gen, _ndim=2, _as_xp_array=as_xp_array, _dtype=dtype, _rng=rng)


@pytest.fixture
def control_point_gen_3D(as_xp_array, dtype):
    rng = np.random.default_rng(seed=7755)
    return functools.partial(_control_point_gen, _ndim=3, _as_xp_array=as_xp_array, _dtype=dtype, _rng=rng)


@pytest.fixture
def control_point_gen_3D_float64(as_xp_array, xp):
    rng = np.random.default_rng(seed=7755)
    return functools.partial(_control_point_gen, _ndim=3, _as_xp_array=as_xp_array, _dtype=xp.float64, _rng=rng)


@pytest.fixture
def knot_gen(codomain_dimensionality, as_xp_array, dtype):
    rng = np.random.default_rng(seed=2657)

    def _knot_gen(M=100):
        return as_xp_array(rng.random((M, codomain_dimensionality)), dtype=dtype)

    return _knot_gen


@pytest.fixture
def is_spline():
    def _is_spline(obj):
        return isinstance(obj, (splinebox.spline_curves.Spline, splinebox.spline_curves.HermiteSpline))

    return _is_spline


@pytest.fixture
def is_interpolating(is_spline):
    def _is_interpolating(obj):
        basis_function = obj.basis_function if is_spline(obj) else obj
        return np.allclose(basis_function(0), 1)

    return _is_interpolating


def _is_hermite_spline(spline_curve):
    return isinstance(
        spline_curve,
        splinebox.spline_curves.HermiteSpline,
    )


@pytest.fixture
def is_hermite_spline():
    return _is_hermite_spline


@pytest.fixture
def translation_vector(codomain_dimensionality, as_xp_array, dtype):
    return as_xp_array(np.random.rand(codomain_dimensionality) * 10 - 5, dtype=dtype)


def _initialise_spline_curve(spline, control_point_gen):
    support = spline.basis_function.support
    closed = spline.closed
    M = spline.M

    spline.control_points = control_point_gen(M, support, closed)
    if _is_hermite_spline(spline):
        spline.tangents = control_point_gen(M, support, closed)

    return spline


@pytest.fixture
def initialise_spline_curve(is_hermite_spline, coeff_gen):
    return functools.partial(_initialise_spline_curve, control_point_gen=coeff_gen)


@pytest.fixture
def initialise_2D_spline_curve(is_hermite_spline, control_point_gen_2D):
    return functools.partial(_initialise_spline_curve, control_point_gen=control_point_gen_2D)


@pytest.fixture
def initialise_3D_spline_curve(is_hermite_spline, control_point_gen_3D):
    return functools.partial(_initialise_spline_curve, control_point_gen=control_point_gen_3D)


@pytest.fixture
def initialise_3D_float64_spline_curve(is_hermite_spline, control_point_gen_3D_float64):
    return functools.partial(_initialise_spline_curve, control_point_gen=control_point_gen_3D_float64)


@pytest.fixture
def initialised_spline_curve(spline_curve, initialise_spline_curve):
    return initialise_spline_curve(spline_curve)


@pytest.fixture
def initialised_twice_differentiable_spline_curve(twice_differentiable_spline_curve, initialise_spline_curve):
    return initialise_spline_curve(twice_differentiable_spline_curve)


@pytest.fixture
def initialised_2D_spline_curve(spline_curve, initialise_2D_spline_curve):
    return initialise_2D_spline_curve(spline_curve)


@pytest.fixture
def initialised_3D_spline_curve(spline_curve, initialise_3D_spline_curve):
    return initialise_3D_spline_curve(spline_curve)


@pytest.fixture
def initialised_3D_float64_spline_curve(spline_curve, initialise_3D_float64_spline_curve):
    return initialise_3D_float64_spline_curve(spline_curve)


@pytest.fixture
def initialised_twice_differentiable_2D_spline_curve(twice_differentiable_spline_curve, initialise_2D_spline_curve):
    return initialise_2D_spline_curve(twice_differentiable_spline_curve)


@pytest.fixture
def initialised_twice_differentiable_3D_spline_curve(twice_differentiable_spline_curve, initialise_3D_spline_curve):
    return initialise_3D_spline_curve(twice_differentiable_spline_curve)


@pytest.fixture
def initialised_non_hermite_spline_curve(non_hermite_spline_curve, initialise_spline_curve):
    return initialise_spline_curve(non_hermite_spline_curve)


@pytest.fixture
def initialised_hermite_spline_curve(hermite_spline_curve, initialise_spline_curve):
    return initialise_spline_curve(hermite_spline_curve)


@pytest.fixture
def initialised_closed_spline_curve(closed_spline_curve, initialise_spline_curve):
    return initialise_spline_curve(closed_spline_curve)


@pytest.fixture
def rotation_matrix(codomain_dimensionality, as_xp_array, xp, device, dtype):
    rng = np.random.default_rng(seed=9577)

    dtype = xp.asarray(1.0).dtype if dtype == int else dtype

    R = xp.eye(codomain_dimensionality, dtype=dtype, device=device)
    if codomain_dimensionality == 1:
        return R
    # Get the axis of all possible rotation planes aligned with the axis
    plane_indices = list(itertools.combinations(xp.arange(codomain_dimensionality, device=device), 2))
    # randomly choose an angle between -pi and pi for each rotation plane
    thetas = as_xp_array(rng.random(len(plane_indices)), dtype=dtype) * 2 * xp.pi - xp.pi
    for (i, j), theta in zip(plane_indices, thetas):
        R_theta = xp.eye(codomain_dimensionality, dtype=dtype, device=device)
        if array_api_compat.is_jax_namespace(xp):
            R_theta = R_theta.at[i, i].set(xp.cos(theta))
            R_theta = R_theta.at[i, j].set(xp.sin(theta))
            R_theta = R_theta.at[j, i].set(-xp.sin(theta))
            R_theta = R_theta.at[j, j].set(xp.cos(theta))
        else:
            R_theta[i, i] = xp.cos(theta)
            R_theta[i, j] = xp.sin(theta)
            R_theta[j, i] = -xp.sin(theta)
            R_theta[j, j] = xp.cos(theta)

        R = R @ R_theta
    return R


@pytest.fixture(params=["free", "clamped", "natural"])
def boundary_condition(request):
    return request.param


@pytest.fixture(
    params=[2, 5, 20, 50],
    ids=["2 data points", "5 data points", "20 data points", "50 data points"],
)
def n_points(request):
    return request.param


@pytest.fixture
def points(codomain_dimensionality, n_points, as_xp_array):
    rng = np.random.default_rng(seed=5544)
    return as_xp_array(rng.random((n_points, codomain_dimensionality)))


@pytest.fixture(params=[False, True])
def multigenerator(request):
    return request.param


@pytest.fixture(params=[2, 3, 4])
def support(request):
    return request.param


def radius_func(t, phi):
    a = 0.1 + 0.03 * np.sin(t * 4 * np.pi)
    b = 0.05
    phi = np.deg2rad(phi)
    r = (a * b) / np.sqrt((b * np.cos(phi)) ** 2 + (a * np.sin(phi)) ** 2)
    return r


@pytest.fixture(params=[None, 1, 1.5, radius_func])
def radius(request):
    return request.param


@pytest.fixture(params=[0.1, 1])
def step_t(request):
    return request.param


@pytest.fixture(params=[5, 25])
def step_angle(request):
    return request.param


@pytest.fixture(params=["surface", "volume"])
def mesh_type(request):
    return request.param


@pytest.fixture(params=[None, "flat", "sphere"])
def cap_ends(request):
    return request.param


@pytest.fixture(params=["frenet", "bishop"])
def frame(request):
    return request.param


@pytest.fixture(params=[0.5, 1])
def single_value_t(request):
    return request.param


@pytest.fixture(
    params=[
        np.array([1.0]),
        np.array([1.0, 1.5, 2.0, 2.5]),
        np.array([1, 2, 3], dtype=int),
    ]
)
def array_t(request, as_xp_array, dtype):
    return as_xp_array(request.param, dtype=dtype)
