"""
This module provides the classes necessary for constructing splines, along with all the methods required for spline fitting and inference.

Spline operations are array API compatible and work with NumPy, PyTorch, and JAX arrays.
The backend and device are inferred from the arrays passed in (for example the control points or knots), and results are returned in the same namespace and on the same device.
On PyTorch and JAX, spline evaluation and geometric quantities are differentiable, so splines can be optimized with automatic differentiation or used inside a neural-network loss function.
"""

import collections
import copy
import itertools
import json
import math
import numbers
import re
import warnings

import array_api_compat
import numba
import numpy as np
import scipy

import splinebox.basis_functions
from splinebox.basis_functions import _item_set

GAUSS_LEGENDRE_QUADRATURE_POINTS, GAUSS_LEGENDRE_QUADRATURE_WEIGHTS = np.polynomial.legendre.leggauss(5)


def padding_function(knots, pad_length):
    """
    This is the default padding function of splinebox.
    It applies constant padding to the ends of the knots.

    Parameters
    ----------
    knots : array API compatible array
        The knots to be padded.
    pad_length : int
        The amount of padding at each end.

    Returns
    -------
    padded_knots : array API compatible array
        Array of padded knots.

    Notes
    -----
    - Padding is required if the basis function has support > 1.
    - Not padding a spline, is equivalent to setting the padded
      control points to zero.
    - Edge padding is only used for the knots.

    Examples
    --------
    >>> import splinebox
    >>> import numpy as np

    >>> knots = np.array([[1, 1], [2, 2], [3, 3]])

    >>> splinebox.padding_function(knots, pad_length=1)
    array([[1, 1],
           [1, 1],
           [2, 2],
           [3, 3],
           [3, 3]])

    >>> splinebox.padding_function(knots, pad_length=2)
    array([[1, 1],
           [1, 1],
           [1, 1],
           [2, 2],
           [3, 3],
           [3, 3],
           [3, 3]])
    """
    xp = array_api_compat.array_namespace(knots)

    # Add constant padding to the ends
    before = xp.tile(knots[0], (pad_length, 1))
    after = xp.tile(knots[-1], (pad_length, 1))
    return xp.concat((before, knots, after), axis=0)


class Spline:
    """
    Base class for the construction of a spline.

    Parameters
    ----------
    M : int
        Number of knots.
    basis_function : :class:`splinebox.basis_functions.BasisFunction`
        The basis function used to construct the spline.
    closed : boolean
        Whether or not the spline is closed, i.e. the two ends are connected.
    control_points : array API compatible array
        The control points of the spline. Optional, can be provided later.
    padding_function : callable
        A function that accepts an array of knots as the first argument and
        the padding size as the second argument. It should return a padded array.
        If `None`, a padded array has to be supplied when setting the `knots`.
        The default is constant padding with the edge values (see :func:`splinebox.spline_curves.padding_function`).
    integration_segment_size : float
        A positive float number in (0, 1]. Default is 0.1.
        For details see :meth:`splinebox.spline_curves.Spline.arc_length`.

    Raises
    ------
    RuntimeError
        If M is too small for the specified basis function.
        M must be at least as large as the support of the basis function.

    Notes
    -----
    SplineBox supports array API compatible arrays, including NumPy, PyTorch, and JAX.
    The array namespace and device are inferred from ``control_points`` or ``knots``.
    All inputs (for example the parameter array ``t``) must belong to the same array
    namespace as the control points.

    With PyTorch tensors or JAX arrays, spline evaluation and derived quantities such as
    derivatives, arc length, curvature, and active-contour energies are differentiable.
    Gradients with respect to the control points (or any upstream parameters) can be
    computed with ``torch.autograd`` or ``jax.grad``, and splines can be used as part of
    a loss function of a neural network. When tracing a function with ``jax.jit`` or
    ``torch.compile``, pass ``validate_input=False`` to :meth:`__call__` and
    :meth:`basis_matrix`.

    See :doc:`/getting_started/backends` for a complete guide and examples.

    Examples
    --------
    Create a new spline object...

    >>> spline = splinebox.Spline(M=5, basis_function=splinebox.B3(), closed=False)

    Set the control points of the spline. Note that the control points have to be padded
    for open splines. Here we need to specify 7 3D points instead of 5.

    >>> spline.control_points = np.random.rand(7, 3)

    Alternatively, we can specify knots instead of control points.

    >>> spline.knots = np.array([[1, 1], [2, 2], [3, 3], [4, 4], [5, 5]])

    Define a set of parameter values where we want to evaluate the spline

    >>> t = np.linspace(0, 5, 11)
    >>> t
    array([0. , 0.5, 1. , 1.5, 2. , 2.5, 3. , 3.5, 4. , 4.5, 5. ])

    Evaluate the spline.

    >>> spline(t)
    array([[1.   , 1.   ],
           [1.413, 1.413],
           [2.   , 2.   ],
           [2.529, 2.529],
           [3.   , 3.   ],
           [3.471, 3.471],
           [4.   , 4.   ],
           [4.587, 4.587],
           [5.   , 5.   ],
           [4.947, 4.947],
           [4.115, 4.115]])
    """

    _wrong_dimension_msg = "It looks like control_points is a 2D array with second dimension different than two. I don't know how to handle this yet."
    _wrong_array_size_msg = (
        "It looks like control_points is neither a 1 nor a 2D array. I don't know how to handle this yet."
    )
    _unimplemented_msg = "This function is not implemented."

    def __init__(
        self,
        M,
        basis_function,
        closed=False,
        control_points=None,
        padding_function=padding_function,
        integration_segment_size=0.1,
    ):

        self.M = M
        self.basis_function = basis_function
        self.closed = closed
        self.control_points = control_points
        self.padding_function = padding_function

        self.integration_segment_size = integration_segment_size
        self._cached_segments = None
        self._cached_segment_lengths = None

        self._cached_h1 = None
        self._cached_h2 = None
        self._cached_h3 = None

    def _get_control_points_xp_and_device(self):
        """
        Most methods require control points to be set before they
        can be used. This helper function checks if the control points have been
        set and return the their array namespace.
        """
        if self.control_points is None:
            raise RuntimeError("This spline object doesn't have any control points yet.")
        else:
            return array_api_compat.array_namespace(self.control_points), array_api_compat.device(self.control_points)

    def __str__(self):
        closed_str = "closed" if self.closed else "open"
        if self.control_points is None:
            return f"uninitialised {closed_str} {self.basis_function} spline with {self.M} knots"
        else:
            return f"{closed_str} {self.ndim}D {self.basis_function} spline with {self.M} knots"

    def _control_points_repr(self):
        if self.control_points is not None:
            xp, device = self._get_control_points_xp_and_device()
            control_points_repr = repr(self.control_points)
            control_points_repr = (
                re.split(r",\s*dtype\b", control_points_repr)[0]
                if "dtype" in control_points_repr
                else control_points_repr[:-1]
            )
            control_points_repr = (
                re.split(r",\s*device\b", control_points_repr)[0]
                if "device" in control_points_repr
                else control_points_repr
            )
            dtype_repr = f"{xp.__name__}.{repr(self.control_points.dtype)}"
            if array_api_compat.is_numpy_namespace(xp):
                control_points_repr = f"np.{control_points_repr}, dtype={dtype_repr})"
            elif array_api_compat.is_jax_namespace(xp):
                device_repr = f"jax.devices('{device.platform}')[{device.id}]"
                control_points_repr = control_points_repr.replace("Array", "array")
                control_points_repr = f"{xp.__name__}.{control_points_repr}, dtype={dtype_repr}, device={device_repr})"
            else:
                device_repr = f"{xp.__name__}.{repr(device)}"
                control_points_repr = f"{xp.__name__}.{control_points_repr}, dtype={dtype_repr}, device={device_repr})"
            return control_points_repr
        else:
            return "None"

    def __repr__(self):
        control_points_repr = self._control_points_repr()

        return f"splinebox.spline_curves.Spline(M={repr(self.M)}, basis_function={repr(self.basis_function)}, closed={repr(self.closed)}, control_points={control_points_repr})"

    def __eq__(self, other):
        if self.control_points is not None and other.control_points is not None:
            # Both splines have control points
            xp, device = self._get_control_points_xp_and_device()
            if not xp.all(self.control_points == other.control_points):
                return False
        elif (self.control_points is None) != (other.control_points is None):
            # Only one spline has control points
            return False
        # The control points match check the remaining attributes
        return self.M == other.M and self.basis_function == other.basis_function and self.closed == other.closed

    @property
    def control_points(self):
        """
        The control points :math:`c[k]` as defined
        in equation :ref:`(1) <theory:eq:1>`.

        Raises
        ------
        ValueError
            If the number of control points doesn't match :attr:`~splinebox.spline_curves.Spline.M` + 2 * :attr:`~splinebox.spline_curves.Spline.pad`.
        """
        return self._control_points

    @control_points.setter
    def control_points(self, values):
        if values is not None:
            if not array_api_compat.is_array_api_obj(values):
                values = np.array(values)
            if values.ndim != 2:
                raise ValueError(
                    "The control point array has to be 2D. The first dimension encodes the control points and the second corresponds to the dimensionality of the codomain of the spline."
                )
            n = len(values)
            if self.closed and n != self.M:
                raise ValueError(
                    f"The number of control points must match M for a closed spline. You provided {n} control points for a spline with M={self.M}."
                )
            padded_M = self.M + 2 * self.pad
            if not self.closed and n != padded_M:
                raise ValueError(
                    f"Non-closed splines are padded at the ends, i.e. the effective number of control points is M + 2 * (ceil(support/2) - 1). You provided {n} control points for a spline with M={self.M} and a basis function with support={self.basis_function.support}, expected {padded_M}."
                )
        # Invalidate cached lengths
        self._invalidate_length_cache()
        self._control_points = values

    @property
    def knots(self):
        """
        The knots :math:`n[k]` of this spline as defined
        in equation :ref:`(3) <basis:eq:3>`.

        Raises
        ------
        ValueError
            If the number of knots doesn't match :attr:`~splinebox.spline_curves.Spline.M`.
        """
        xp, device = self._get_control_points_xp_and_device()
        if self.padding_function is None and not self.closed:
            t = xp.arange(-self.pad, self.M + self.pad, device=device)
        else:
            t = xp.arange(self.M, device=device)
        return self(t)

    @knots.setter
    def knots(self, values):
        if not array_api_compat.is_array_api_obj(values):
            raise ValueError(
                "The knots have to be provided as an array API compatible array, e.g. numpy array, torch tensor, ..."
            )
        knots = values
        if knots.ndim != 2:
            raise ValueError(
                "The knots array has to be 2D. The first dimension encodes the knots and the second corresponds to the dimensionality of the codomain of the spline."
            )
        n = len(knots)
        if self.closed:
            if n != self.M:
                raise ValueError(
                    f"You provided {n} knots for a closed spline with M={self.M}. Expected {self.M} knots."
                )
            self.control_points = self.basis_function.filter_periodic(knots)
        else:
            padded_M = self.M + 2 * self.pad
            if self.padding_function is None:
                if n != padded_M:
                    raise ValueError(
                        f"If you do not provide a padding function, i.e. `padding_function=None`, you have to pad the knots at the end to have length M + 2 * (ceil(support/2) - 1) before setting them. You provided {n} knots for a spline with M={self.M} and a basis function with support={self.basis_function.support}, expected {padded_M}."
                    )
            else:
                if n != self.M:
                    raise ValueError(f"You provided {n} knots for a spline with M={self.M}. Expected {self.M} knots.")
                knots = self.padding_function(knots, self.pad)
                if len(knots) != padded_M:
                    raise ValueError(
                        f"Incorrect padding. Expected padded to have length {padded_M} instead of {len(knots)}."
                    )

            self.control_points = self.basis_function.filter_symmetric(knots)

    def _invalidate_geometry_caches(self):
        """Invalidate caches that depend on the spline's parameterisation."""
        self._cached_h1 = None
        self._cached_h2 = None
        self._cached_h3 = None
        self._cached_segments = None
        self._cached_segment_lengths = None

    def _invalidate_length_cache(self):
        """Invalidate cached values that depend on the spline's geometry."""
        self._cached_segment_lengths = None

    def _set_basis_function(self, value):
        """Validate and apply a basis function, updating its derived parameters."""
        if value.support > self.M:
            raise RuntimeError("M must be greater than or equal to the basis function support size.")

        control_points = getattr(self, "_control_points", None)
        if control_points is not None:
            if self.closed:
                expected = self.M
            else:
                pad = math.ceil(value.support / 2) - 1
                expected = self.M + 2 * pad
            if len(control_points) != expected:
                raise RuntimeError(
                    f"The new basis function with support={value.support} requires {expected} control points, "
                    f"but the spline currently has {len(control_points)}. Create a new spline or set the "
                    "control_points to None first."
                )

        self._basis_function = value
        self._half_support = value.support / 2
        # Number of additional knots used for padding the ends
        # of an open spline
        self._pad = math.ceil(self._half_support) - 1
        self._invalidate_geometry_caches()

    @property
    def basis_function(self):
        r"""
        The basis function :math:`\Phi` of the spline :ref:`(1) <theory:eq:1>`.
        Should be an object of a specific implementation of the
        abstract base class :class:`splinebox.basis_functions.BasisFunction`.

        Raises
        ------
        ValueError
            If the basis_function is meant for a Hermite spline.
        """
        return self._basis_function

    @basis_function.setter
    def basis_function(self, value):
        if value.multigenerator:
            raise ValueError(
                "You are trying to construct a Hermite spline using the ordinary `Spline` class. Use the `HermiteSpline` class instead."
            )

        self._set_basis_function(value)

    @property
    def M(self):
        return self._M

    @M.setter
    def M(self, M):
        if hasattr(self, "control_points") and self.control_points is not None and M != self.M:
            # The has attribute is necessary because M is assigned before control_points in the constructor
            raise RuntimeError(
                "M cannot be changed after the control points were set. Create a new spline or set the control_points to None first."
            )
        if hasattr(self, "_basis_function") and self._basis_function.support > M:
            raise RuntimeError("M must be greater than or equal to the basis function support size.")

        self._M = M
        self._invalidate_geometry_caches()

    @property
    def closed(self):
        return self._closed

    @closed.setter
    def closed(self, closed):
        if hasattr(self, "control_points") and self.control_points is not None and closed != self.closed:
            # The has attribute is necessary because closed is assigned before control_points in the constructor
            raise RuntimeError(
                "closed cannot be changed after the control points were set. Create a new spline or set the control_points to None first."
            )

        self._closed = bool(closed)
        self._invalidate_geometry_caches()

    @property
    def half_support(self):
        return self._half_support

    @half_support.setter
    def half_support(self, _):
        raise RuntimeError("The half support is determined by the basis function and cannot be set by the user.")

    @property
    def pad(self):
        return self._pad

    @pad.setter
    def pad(self, _):
        raise RuntimeError(
            "The amount of necessary padding is automatically calculated based on the support of the basis function and cannot be changed."
        )

    @property
    def ndim(self):
        """
        The dimensionality of the space the spline lives in, i.e. the codomain dimensionality.
        """
        if self.control_points is None:
            raise RuntimeError(
                "The spline does not have a dimensionality yet because it has not been initialised. Set the control_points or knots or use the fit method."
            )
        return self.control_points.shape[-1]

    @property
    def integration_segment_size(self):
        """
        Size of the segments for the Gauss-Legendre quadrature.
        For details see :meth:`splinebox.spline_curves.Spline.arc_length`.
        """
        return self._integration_segment_size

    @integration_segment_size.setter
    def integration_segment_size(self, value):
        if value <= 0:
            raise ValueError("integration_segment_size has to be larger than 0.")
        if value > 1:
            raise ValueError(
                "The integration_segment_size  has to be <= 1 to guarantee the smoothness of the spline in the integration window."
            )
        self._integration_segment_size = value
        self._cached_segments = None
        self._invalidate_length_cache()

    @property
    def _segments(self):
        if self._cached_segments is None:
            xp, device = self._get_control_points_xp_and_device()
            dtype = (
                self.control_points.dtype
                if xp.isdtype(self.control_points.dtype, kind="real floating")
                else xp.asarray(1.0).dtype
            )
            if self.closed:
                self._cached_segments = xp.arange(
                    0,
                    self.M + self.integration_segment_size / 10,
                    self.integration_segment_size,
                    device=device,
                    dtype=dtype,
                )
            else:
                self._cached_segments = (
                    xp.arange(
                        0,
                        self.M - 1 + 2 * (self.pad + self.half_support) + self.integration_segment_size / 10,
                        self.integration_segment_size,
                        device=device,
                        dtype=dtype,
                    )
                    - self.pad
                    - self.half_support
                )
        return self._cached_segments

    @property
    def _segment_lengths(self):
        if self._cached_segment_lengths is None:
            xp, device = self._get_control_points_xp_and_device()
            dtype = (
                self._segments.dtype
                if xp.isdtype(self._segments.dtype, kind="real floating")
                else xp.asarray(1.0).dtype
            )
            tvals = xp.expand_dims((self._segments[:-1] + self._segments[1:]) / 2, axis=1) + xp.expand_dims(
                xp.asarray(GAUSS_LEGENDRE_QUADRATURE_POINTS, dtype=dtype, device=device)
                / (2 / self.integration_segment_size),
                axis=0,
            )
            function_values = self(tvals.flatten(), derivative=1).reshape(*tvals.shape, -1)
            function_values = xp.linalg.vector_norm(function_values, axis=-1)
            self._cached_segment_lengths = (
                function_values
                @ xp.asarray(GAUSS_LEGENDRE_QUADRATURE_WEIGHTS, dtype=dtype, device=device)
                / (2 / self.integration_segment_size)
            )
        return self._cached_segment_lengths

    def _circular_span(self, a, b):
        """Return the smallest circular distance between two integer indices in [0, M)."""
        diff = abs(a - b)
        return min(diff, self.M - diff)

    def _gauss_legendre_quadrature_for_h123(self, func, kwargs):
        tvals, weights = self._quadrature_tvals_and_weights(array_api_compat.numpy, None)
        function_values = func(tvals, **kwargs)
        res = math.fsum(np.sum(function_values * weights, axis=-1))
        return res

    def _quadrature_tvals_and_weights(self, xp, device):
        """Gauss-Legendre quadrature nodes and weights over the spline's parameter range."""
        dtype = xp.result_type(self.control_points, xp.float32)
        upper_bound = self.M if self.closed else self.M - 1
        ratio = upper_bound / self.integration_segment_size
        nearest = round(ratio)
        n_segments = int(nearest) if math.isclose(ratio, nearest, rel_tol=1e-12) else math.ceil(ratio)
        segments = xp.arange(n_segments + 1, device=device, dtype=dtype) * self.integration_segment_size
        segments = xp.minimum(
            segments,
            xp.asarray(upper_bound, device=device, dtype=dtype),
        )
        half_widths = xp.expand_dims((segments[1:] - segments[:-1]) / 2, axis=1)
        centers = xp.expand_dims((segments[:-1] + segments[1:]) / 2, axis=1)
        tvals = centers + half_widths * xp.expand_dims(
            xp.asarray(GAUSS_LEGENDRE_QUADRATURE_POINTS, device=device, dtype=dtype), axis=0
        )
        weights = half_widths * xp.expand_dims(
            xp.asarray(GAUSS_LEGENDRE_QUADRATURE_WEIGHTS, device=device, dtype=dtype), axis=0
        )
        return tvals, weights

    def _periodicity(self, t):
        t[t > self.M - self.half_support] -= self.M
        t[t < -self.M + self.half_support] += self.M
        return t

    @property
    def _h1(self):
        """
        See :ref:`theory/active_contours:Active contour model`.
        """
        if self._cached_h1 is None:
            n_control_points = len(self.control_points)
            self._cached_h1 = np.zeros((n_control_points, n_control_points, n_control_points, n_control_points))
            arange = np.arange(self.M) if self.closed else np.arange(-self.pad, self.M + self.pad)
            support = self.basis_function.support

            if self.closed:

                def func(t, l, k, m, n):
                    return (
                        self.basis_function(self._periodicity(t - l), derivative=1)
                        * self.basis_function(self._periodicity(t - k), derivative=1)
                        * self.basis_function(self._periodicity(t - m), derivative=1)
                        * self.basis_function(self._periodicity(t - n), derivative=1)
                    )

            else:

                def func(t, l, k, m, n):
                    return (
                        self.basis_function(t - l, derivative=1)
                        * self.basis_function(t - k, derivative=1)
                        * self.basis_function(t - m, derivative=1)
                        * self.basis_function(t - n, derivative=1)
                    )

            for i0, l in enumerate(arange):
                for i1, k in enumerate(arange[i0:], start=i0):
                    span_lk = self._circular_span(l, k) if self.closed else k - l
                    if span_lk >= support:
                        continue
                    for i2, m in enumerate(arange[i1:], start=i1):
                        span_lm = self._circular_span(l, m) if self.closed else m - l
                        if span_lm >= support:
                            continue
                        for i3, n in enumerate(arange[i2:], start=i2):
                            span_ln = self._circular_span(l, n) if self.closed else n - l
                            if span_ln >= support:
                                continue

                            res = self._gauss_legendre_quadrature_for_h123(func, {"l": l, "k": k, "m": m, "n": n})
                            for idx in set(itertools.permutations((i0, i1, i2, i3))):
                                self._cached_h1[idx] = res
        return self._cached_h1

    @property
    def _h2(self):
        """
        See :ref:`theory/active_contours:Active contour model`.
        """
        if self._cached_h2 is None:
            n_control_points = len(self.control_points)
            self._cached_h2 = np.zeros((n_control_points, n_control_points))
            arange = np.arange(self.M) if self.closed else np.arange(-self.pad, self.M + self.pad)
            support = self.basis_function.support

            if self.closed:

                def func(t, l, k):
                    return self.basis_function(self._periodicity(t - l), derivative=1) * self.basis_function(
                        self._periodicity(t - k), derivative=1
                    )

            else:

                def func(t, l, k):
                    return self.basis_function(t - l, derivative=1) * self.basis_function(t - k, derivative=1)

            for i, l in enumerate(arange):
                for j, k in enumerate(arange[i:], start=i):
                    span = self._circular_span(l, k) if self.closed else k - l
                    if span >= support:
                        continue

                    res = self._gauss_legendre_quadrature_for_h123(func, {"l": l, "k": k})
                    self._cached_h2[i, j] = res
                    self._cached_h2[j, i] = res
        return self._cached_h2

    @property
    def _h3(self):
        """
        See :ref:`theory/active_contours:Active contour model`.
        """
        if self._cached_h3 is None:
            n_control_points = len(self.control_points)
            self._cached_h3 = np.zeros((n_control_points, n_control_points))
            arange = np.arange(self.M) if self.closed else np.arange(-self.pad, self.M + self.pad)
            support = self.basis_function.support

            if self.closed:

                def func(t, l, k):
                    return self.basis_function(self._periodicity(t - l), derivative=2) * self.basis_function(
                        self._periodicity(t - k), derivative=2
                    )

            else:

                def func(t, l, k):
                    return self.basis_function(t - l, derivative=2) * self.basis_function(t - k, derivative=2)

            for i, l in enumerate(arange):
                for j, k in enumerate(arange[i:], start=i):
                    span = self._circular_span(l, k) if self.closed else k - l
                    if span >= support:
                        continue

                    res = self._gauss_legendre_quadrature_for_h123(func, {"l": l, "k": k})
                    self._cached_h3[i, j] = res
                    self._cached_h3[j, i] = res
        return self._cached_h3

    def copy(self):
        """
        Returns a deep copy of this spline.
        """
        return copy.deepcopy(self)

    def _to_dict(self, version):
        """
        Helper function that creates a dictionary
        representing the spline that can be saved as a json.
        This is implemented separately from :meth:`splinebox.spline_curves.Spline.to_json`
        to allow the :class:`splinebox.spline_curves.HermiteSpline` to inherit this
        conversion only adding the additional tangents.

        Parameters
        ---------
        version : int
            The version of the conversion for future compatibility.

        Returns
        -------
        dictionary_representation : dictionary
            A dictionary representation of the spline.
        """
        dictionary_representation = {
            "version": version,
            "M": self.M,
            "basis_function": str(self.basis_function),
            "closed": self.closed,
            "control_points": self.control_points.tolist(),
        }
        return dictionary_representation

    def to_json(self, path, version=1):
        r"""
        Saves the spline as a json file.

        Parameters
        ----------
        path : str or pathlib.Path
            The path where the json file should be saved.
        version : int
            The version of the json file. Default is latest version.

        Examples
        --------

        >>> spline = splinebox.Spline(M=3, basis_function=splinebox.B1(), closed=True)
        >>> spline.knots = np.array([[0.8, 1.2], [0.7, 1.5], [1.1, 0.3]])

        Save the spline to file...

        >>> path = path_to_some_directory / "spline.json"
        >>> spline.to_json(path)

        Let's take a look at the file...

        >>> print(open(path, "r").read())
        {
          "version": 1,
          "M": 3,
          "basis_function": "B1",
          "closed": true,
          "control_points": [
            [
              0.8,
              1.2
            ],
            [
              0.7,
              1.5
            ],
            [
              1.1,
              0.3
            ]
          ]
        }
        """
        with open(path, "w") as f:
            json.dump(self._to_dict(version), f, indent=2)

    @classmethod
    def from_json(cls, path, xp=array_api_compat.numpy, dtype=None, device=None):
        """
        Constructs a spline from a json file that was saved using
        :meth:`splinebox.spline_curves.Spline.to_json`.

        Parameters
        ----------
        path : str or pathlib.Path
            Path to the json file.
        xp : array_api_compat namespace, Optional
            The array library for the control points and tangents.
            Default is NumPy.
        dtype : xp.dtype, Optional
            The data type for the control points and tangents.
            Default is ``None``.
        device : xp.device, Optional
            The device on which the array is created.
            Default is ``None``.

        Examples
        --------

        >>> splinebox.Spline.from_json(path_to_single_spline_json)
        splinebox.spline_curves.Spline(M=3, basis_function=splinebox.basis_functions.B1(), closed=True, control_points=np.array([[0.8, 1.2],
               [0.7, 1.5],
               [1.1, 0.3]], dtype=array_api_compat.numpy.dtype('float64')))

        """
        with open(path) as f:
            data = json.load(f)
        data = _prepared_dict_for_constructor(data, xp, dtype, device)
        return cls(**data)

    def draw(self, x, y):
        """
        Computes whether a point is inside or outside a closed
        spline on a regular grid of points.

        Parameters
        ----------
        x : array API compatible array
            A 1D array containing the x values of the grid of points.
        y : array API compatible array
            A 1D array containing the y values of the grid of points.

        Returns
        -------
        drawing : array API compatible array
            A 2D array of float values.
            The values indicate the following:
            0.0 -> pixel centre lies outside the closed spline.
            0.5 -> pixel centre lies on the spline.
            1.0 -> pixel centre lies inside the spline.

        Examples
        --------

        >>> import splinebox
        >>> import numpy as np
        >>> import matplotlib.pyplot as plt

        Construct a spline

        >>> spline = splinebox.Spline(M=3, basis_function=splinebox.B1(), closed=True)
        >>> spline.knots = np.array([[1, 1], [1, 3], [3, 2]])

        Compute the points along the spline to plot it as a line.

        >>> t = np.linspace(0, 3, 200)
        >>> vals = spline(t)

        Draw the spline as an image.

        >>> pixel_size = 0.1
        >>> pixel_centres_x = np.arange(0.5, 3.5 + pixel_size, pixel_size)
        >>> pixel_centres_y = np.arange(0.5, 3.5 + pixel_size, pixel_size)
        >>> drawing = spline.draw(pixel_centres_x, pixel_centres_y)
        >>> print(drawing.shape, drawing.dtype, np.unique(drawing))
        (31, 31) float64 [0.  0.5 1. ]

        Plot the line and the drawing.

        >>> extent = (pixel_centres_x.min() - pixel_size / 2,
        ...           pixel_centres_x.max() + pixel_size / 2,
        ...           pixel_centres_y.min() - pixel_size / 2,
        ...           pixel_centres_y.max() + pixel_size / 2,)
        >>> plt.imshow(drawing, cmap="Greys_r", extent=extent)  # doctest: +SKIP
        >>> plt.plot(vals[:, 0], vals[:, 1])  # doctest: +SKIP
        >>> plt.show()  # doctest: +SKIP
        """
        xp, device = self._get_control_points_xp_and_device()

        if self.ndim != 2:
            raise RuntimeError("draw() can only be used with 2D curves")

        if not self.closed:
            raise RuntimeError("draw() can only be used with closed curves.")

        xx, yy = xp.meshgrid(x, y)
        result = self.is_inside(xx.flatten(), yy.flatten())
        return result.reshape(xx.shape)

    def dtheta(self, t):
        r"""
        Helper function for calculating the winding number.

        `dtheta` is the derivative of the polar coordinate :math:`\theta(t)`

        .. math::
            \theta(t) = arctan \left( \frac{y(t)}{x(t)} \right)

        Differentiation yields:

        .. math::
            \frac{d \theta}{dt} = \frac{1}{r^2} \left( x\frac{dy}{dt} - y\frac{dx}{dt} \right) \text{, where } r^2 = x^2 + y^2
        """
        xp, device = self._get_control_points_xp_and_device()
        if self.ndim != 2:
            raise RuntimeError("dtheta() is only defined for 2D curves.")
        t, single_value = self._convert_to_array(t, xp, device)
        r = self(t)
        dr = self(t, derivative=1)
        if r.ndim == 1:
            r = r[xp.newaxis, :]
            dr = dr[np.newaxis, :]
        r2 = xp.linalg.norm(r, axis=1) ** 2
        val = (1.0 / r2) * (r[:, 0] * dr[:, 1] - r[:, 1] * dr[:, 0])
        # Happens if the spline is not differentiable in this location
        # or when the point is at the origin
        # The solution to return 0 is a bit of a hack but works in practice with
        # the numerical integration
        val = xp.nan_to_num(val)
        if single_value:
            val = val[0]
        return val

    def is_inside(self, x, y):
        r"""
        Determines if a point with coordinates `x`, `y` is inside the spline.
        Only works for closed 2D curves.

        To determine whether a point is inside or outside the spline, the winding number
        is used:

        .. math::
            wind(\gamma, 0) = \frac{1}{2\pi} \oint_\gamma d\theta = \frac{1}{2\pi} \oint_\gamma \left( \frac{x}{r^2}dy - \frac{y}{r^2}dx \right).

        For a description of :math:`d\theta` check :meth:`splinebox.spline_curves.Spline.dtheta`.

        Parameters
        ----------
        x : array API compatible array or float
            x coordinate(s) of point(s)
        y : array API compatible array or float
            y coordinate(s) of point(s)

        Returns
        -------
        val : float or array API compatible array
            1 if the point is inside, 0.5 if its on the curve and 0 if it is outside the curve.

        Examples
        --------

        >>> import splinebox
        >>> import numpy as np
        >>> import matplotlib.pyplot as plt

        Construct a spline

        >>> spline = splinebox.Spline(M=3, basis_function=splinebox.B1(), closed=True)
        >>> spline.knots = np.array([[1, 1], [1, 3], [3, 2]])

        >>> points = np.array([[2.5, 1.0], [1.0, 2.0], [2.0, 2.0]])
        >>> spline.is_inside(points[:, 0], points[:, 1])
        array([0. , 0.5, 1. ])

        >>> t = np.linspace(0, 3, 200)
        >>> vals = spline(t)
        >>> plt.plot(vals[:, 0], vals[:, 1])  # doctest: +SKIP
        >>> plt.scatter(points[:, 0], points[:, 1], marker="x")  # doctest: +SKIP
        >>> plt.show()  # doctest: +SKIP
        """
        if not self.closed:
            raise RuntimeError("isInside() can only be used with closed curves.")

        xp, device = self._get_control_points_xp_and_device()

        if self.ndim != 2:
            raise RuntimeError("isInside() can only be used with 2D curves.")

        if isinstance(x, numbers.Number):
            x = xp.asarray([x], device=device)
        if isinstance(y, numbers.Number):
            y = xp.asarray([y], device=device)

        if array_api_compat.array_namespace(x) is not xp or array_api_compat.array_namespace(y) is not xp:
            raise TypeError(
                f"The control points are a {xp.__name__.split('.')[-1]} array but "
                f"x is a {array_api_compat.array_namespace(x).__name__.split('.')[-1]} array "
                f"and y is a {array_api_compat.array_namespace(y).__name__.split('.')[-1]} array."
            )

        if not np.allclose(x.shape, y.shape):
            raise ValueError("x and y need to have the same shape")

        results = xp.zeros(x.shape, device=device)
        tvals, weights = self._quadrature_tvals_and_weights(xp, device)
        for coord, point in enumerate(xp.stack([x, y], axis=-1)):
            spline_copy = self.copy()
            spline_copy.translate(-point)
            theta = spline_copy.dtheta(tvals.flatten()).reshape(tvals.shape)
            winding_number = xp.sum(theta * weights)
            if xp.abs(xp.abs(winding_number) - 2 * xp.pi) < 1e-6:
                results = _item_set(results, coord, 1, xp)
            elif xp.abs(winding_number) > 1e-6:
                results = _item_set(results, coord, 0.5, xp)
            else:
                results = _item_set(results, coord, 0, xp)

        # Squeeze out all dimension that are 1
        axes = tuple(i for i, size in enumerate(results.shape) if size == 1)
        if axes:
            results = xp.squeeze(
                results,
            )

        if results.ndim == 0:
            return float(results)
        return results

    def fit(self, points, boundary_condition="free"):
        """
        Fit the provided points with the spline using least squares.
        For details refer to :ref:`theory/data_approximation:Data approximation`.

        Parameters
        ----------
        points : array API compatible array
            The data points that should be fit.
        boundary_condition : str
            Specifies how to handle the ends of open splines.
            Can be one of the following:
            'free' (default): No restrictions.
            'clamped': First derivative is zero at the ends.
            'natural': Second derivative is zero at the ends.

        Notes
        -----
        The fit is computed with SciPy's sparse least-squares solver on the CPU and the
        resulting control points are converted back to the namespace and device of
        ``points``. The solver is not differentiable and cannot be compiled with
        ``jax.jit`` or ``torch.compile``. To use a spline inside a differentiable or
        JIT-compiled function, set its control points directly and evaluate the spline.

        Examples
        --------

        >>> spline = splinebox.Spline(M=4, basis_function=splinebox.B3(), closed=False)
        >>> print(spline.control_points)
        None

        The spline is not initialised yet, i.e. the control points haven't been set yet.
        We fit the spline to some data to set them.

        >>> x = np.linspace(1, 8, 70)
        >>> y = np.sin(x)
        >>> data = np.stack([x, y], axis=-1)
        >>> spline.fit(data)
        >>> spline.control_points
        array([[-1.333, -5.712],
               [ 1.   ,  2.726],
               [ 3.333, -0.666],
               [ 5.667, -1.477],
               [ 8.   ,  2.811],
               [10.333, -4.283]])
        """
        if not array_api_compat.is_array_api_obj(points):
            raise TypeError("points has to be an array api compatible object, e.g. numpy array, torch tensor, ...")
        xp = array_api_compat.array_namespace(points)
        device = array_api_compat.device(points)

        n_points = len(points)
        if n_points < self.M + 2 * self.pad:
            raise RuntimeError(
                f"You provided too few points. For the fit to have a unique solution you need to provide at least as many points as your spline has control points (including padding). This spline has {self.M}+{2 * self.pad}(padding) control points but you provided {len(points)} points. Consider providing more points or reducing the number of knots M. If the number of points is equal to M, consider using `spline.knots = points` instead of fitting."
            )
        if points.ndim != 2:
            raise ValueError(
                "The points should be provided as a 2D array, with the first dimension encoding the different data points and the second dimension encoding the dimensionality of the data points."
            )

        # We do the fit in numpy to be able to exploit scipy's sparse arrays
        if array_api_compat.is_jax_namespace(xp):
            import jax

            cpu_device = jax.devices("cpu")[0]
        else:
            cpu_device = "cpu"
        points = np.array(array_api_compat.to_device(points, cpu_device))
        n_control_points = self.M if self.closed else self.M + 2 * self.pad

        t = np.linspace(0, self.M, n_points + 1)[:-1] if self.closed else np.linspace(0, self.M - 1, n_points)

        bound = math.ceil(self.half_support)
        shift = np.arange(-bound + 1, bound + 1)
        tval = np.empty((len(t), len(shift)), dtype=float)
        indices = np.empty((len(t), len(shift)), dtype=int)
        self._compute_tval_and_indices_numba(t, shift, self.closed, self.M, self.pad, tval, indices)

        row = np.repeat(np.arange(indices.shape[0]), indices.shape[1])
        col = indices.flatten()
        tval = tval.flatten()

        if self.closed or boundary_condition == "free":
            data = self.basis_function(tval)
            if not self.closed:
                mask = (col >= 0) & (col < n_control_points)
                row = row[mask]
                col = col[mask]
                data = data[mask]
            basis_function_values = scipy.sparse.csr_array((data, (row, col)), shape=(n_points, n_control_points))

            self.control_points = np.empty((n_control_points, points.shape[1]))
            for i in range(self.ndim):
                self.control_points[:, i] = scipy.sparse.linalg.lsqr(basis_function_values, points[:, i])[0]
        elif boundary_condition in ("clamped", "natural"):

            deriv = 1 if boundary_condition == "clamped" else 2

            if np.any(np.isnan(self.basis_function(np.arange(-self.pad, self.pad + 1), derivative=deriv))):
                raise RuntimeError(
                    f"For boundary condition '{boundary_condition}' the spline has to be C{deriv} at the knots. The {self.basis_function} basis function is not C{deriv}. Consider choosing a different basis function or a different boundary condition."
                )

            mask = (col >= 1) & (col < n_control_points - 1)
            row = row[mask]
            col = col[mask] - 1
            tval = tval[mask]

            data = (
                self.basis_function(tval)
                - self.basis_function(-col, deriv)
                / self.basis_function(self.pad, deriv)
                * self.basis_function(t[row] + self.pad)
                - self.basis_function(self.M - 1 - col, deriv)
                / self.basis_function(-self.pad, deriv)
                * self.basis_function(t[row] - self.M + 1 - self.pad)
            )
            basis_function_values = scipy.sparse.csr_array((data, (row, col)), shape=(n_points, n_control_points - 2))

            if points.ndim == 1:
                points = points[:, np.newaxis]
            self.control_points = np.empty((n_control_points, points.shape[1]))
            for i in range(self.ndim):

                self.control_points[1:-1, i] = scipy.sparse.linalg.lsqr(basis_function_values, points[:, i])[0]
                self.control_points[0, i] = (
                    -self.control_points[1 : 2 * self.pad + 1, i]
                    @ self.basis_function(np.arange(self.pad - 1, -self.pad - 1, -1), derivative=deriv)
                    / self.basis_function(self.pad, derivative=deriv)
                )
                self.control_points[-1, i] = (
                    -self.control_points[-2 * self.pad - 1 : -1, i]
                    @ self.basis_function(np.arange(self.pad, -self.pad, -1), derivative=deriv)
                    / self.basis_function(-self.pad, derivative=deriv)
                )
        else:
            raise ValueError(f"Unknown boundary_conditions {boundary_condition}")

        # Convert to the correct array type
        if not array_api_compat.is_numpy_namespace(xp):
            self.control_points = xp.asarray(self.control_points, device=device)

    def _gauss_legendre_quadrature(self, a, b):
        xp, device = self._get_control_points_xp_and_device()
        dtype = xp.result_type(self.control_points, a, b)
        if not xp.isdtype(dtype, kind="real floating"):
            dtype = xp.asarray(1.0).dtype
        tvals = (
            xp.outer((b - a) / 2, xp.asarray(GAUSS_LEGENDRE_QUADRATURE_POINTS, dtype=dtype, device=device))
            + (a + b)[:, np.newaxis] / 2
        )
        function_values = self(tvals.flatten(), derivative=1)
        function_values = function_values.reshape(*tvals.shape, -1)
        function_values = xp.linalg.vector_norm(function_values, axis=-1)
        result = (
            function_values @ xp.asarray(GAUSS_LEGENDRE_QUADRATURE_WEIGHTS, dtype=dtype, device=device) * (b - a) / 2
        )
        result = xp.where(a == b, 0, result)
        return result

    def arc_length(self, stop=None, start=0):
        """
        Compute the arc length of the spline between
        the two parameter values specified. If no value for start is given,
        start from the beginning of the spline.
        If no value for stop is given, go until the end of the spline.
        When arrays with multiple values are given for start and/or stop,
        an array with all of the arc lengths is returned.

        Parameters
        ----------
        stop : array API compatible array or float (optional)
            Stop point(s) in parameter space.
        start : array API compatible array or float (optional)
            Start point(s) in parameter space.

        Returns
        -------
        arc_length : float or array API compatible array of floats
            The arc length(s) between start and stop.

        Examples
        --------

        >>> M = 5
        >>> spline = splinebox.Spline(M=M, basis_function=splinebox.Exponential(M), closed=False)
        >>> spline.control_points = np.array([[4.6, 9.1], [8.7, 1.8], [0.3, 1.8], [8.2, 6.5], [5.7, 3.0], [0.3, 4.0], [8.3, 6.6]])

        Arc length of the entire spline:

        >>> spline.arc_length(M-1)  # doctest: +NUMBER
        17.03

        Arc length between the third and fourth knot:

        >>> spline.arc_length(2, 3)  # doctest: +NUMBER
        3.08

        Arc length steps between knots:

        >>> spline.arc_length(np.arange(M - 1), np.arange(1, M))
        array([4.982, 5.288, 3.09 , 3.675])
        """
        xp, device = self._get_control_points_xp_and_device()

        if stop is None:
            stop = self.M if self.closed else self.M - 1

        start, start_single_value = self._convert_to_array(start, xp, device)
        stop, stop_single_value = self._convert_to_array(stop, xp, device)

        single_value = start_single_value and stop_single_value

        if not single_value:
            if start_single_value:
                start = xp.repeat(start, len(stop))
            elif stop_single_value:
                stop = xp.repeat(stop, len(start))
            else:
                if len(stop) != len(start):
                    raise ValueError(
                        "If you provide array like objects for start and stop, they need to have the same length."
                    )
        bounds = xp.stack([start, stop], axis=-1)
        bounds = xp.sort(bounds, axis=-1)

        dtype = xp.result_type(self.control_points, bounds)
        if not xp.isdtype(dtype, kind="real floating"):
            dtype = xp.asarray(1.0).dtype

        # The spline caches the arc lengths of segments of the spline
        # use them to compute the majority of the lengths and then add
        # the initial and final bits.
        start_segment_idx = xp.searchsorted(self._segments, bounds[:, 0], side="left")
        stop_segment_idx = xp.searchsorted(self._segments, bounds[:, 1], side="right") - 1
        initial_segment_lens = self._gauss_legendre_quadrature(bounds[:, 0], self._segments[start_segment_idx])
        final_segment_lens = self._gauss_legendre_quadrature(self._segments[stop_segment_idx], bounds[:, 1])

        cumulative = xp.concat(
            (
                xp.zeros((1,), dtype=self._segment_lengths.dtype, device=device),
                xp.cumsum(self._segment_lengths, axis=0),
            ),
            axis=0,
        )

        within_one_segment = start_segment_idx > stop_segment_idx
        safe_stop = xp.where(within_one_segment, start_segment_idx, stop_segment_idx)
        middle = cumulative[safe_stop] - cumulative[start_segment_idx]
        middle = xp.where(within_one_segment, xp.zeros_like(middle), middle)
        arc_lens = initial_segment_lens + middle + final_segment_lens

        # Compute the length using Gauss Legendre quadrature when
        # start and stop are contained in a single segment.
        if bool(xp.any(within_one_segment)):
            idx = xp.nonzero(within_one_segment)[0]
            integral = self._gauss_legendre_quadrature(bounds[idx, 0], bounds[idx, 1])
            arc_lens = _item_set(arc_lens, idx, integral, xp)

        return arc_lens[0] if single_value else arc_lens

    def arc_length_to_parameter(self, s, atol=None):
        """
        Convert the arc length `s` to the corresponding value in parameter space.

        Parameters
        ----------
        s : float or array API compatible array
            Length on curve.
        atol : float
            The absolute error tolerance.

        Returns
        -------
        parameter : float or array API compatible array of floats
            The parameter value whose arc length distance is :code:`s` from the
            start of the spline.

        Notes
        -----
        If the spline has zero length, only :code:`s = 0` is valid and maps to
        parameter :code:`0`. Positive values of :code:`s` raise a
        :class:`ValueError`.

        Examples
        --------
        >>> spline = splinebox.Spline(M=4, basis_function=splinebox.B3(), closed=False)
        >>> spline.control_points=np.array([[2], [3], [2], [6], [1], [2]])

        >>> spline.arc_length_to_parameter(2.2)  # doctest: +NUMBER
        2.12

        >>> spline.arc_length(0, 2.12)  # doctest: +NUMBER
        2.2
        """
        if atol is not None:
            warnings.warn(
                "atol is deprecated and will be removed in a future release.", DeprecationWarning, stacklevel=1
            )

        xp, device = self._get_control_points_xp_and_device()
        s, single_value = self._convert_to_array(s, xp, device)

        dtype = xp.result_type(self.control_points, s)
        if not xp.isdtype(dtype, kind="real floating"):
            dtype = xp.asarray(1.0).dtype
        s = xp.astype(s, dtype)

        total_length = self.arc_length()
        t_max = self.M if self.closed else self.M - 1
        segs = self._segments
        seg_lens = self._segment_lengths

        if bool(xp.any(s < 0)):
            raise ValueError("The arc length s cannot be negative.")

        if bool(total_length == 0):
            if bool(xp.any(s > 0)):
                raise ValueError("The spline has zero length; only s=0 can be converted to a parameter.")
            zeros = xp.zeros_like(s)
            return zeros[0] if single_value else zeros

        margin = len(seg_lens) * xp.finfo(dtype).eps * total_length
        if bool(xp.any(s > total_length + margin)):
            raise ValueError("The arc length s cannot be larger than the length of the spline.")

        # Match the boundary handling of arc_length: the first and last
        # intervals are partial segments that are integrated explicitly.
        start_segment_idx = xp.searchsorted(segs, 0, side="left")  # first node >= 0
        stop_segment_idx = xp.searchsorted(segs, t_max, side="right") - 1  # last node <= t_max

        zero = xp.zeros((1,), dtype=dtype, device=device)
        t_max_arr = xp.asarray([t_max], dtype=dtype, device=device)
        initial_segment_len = self._gauss_legendre_quadrature(
            zero, xp.astype(segs[start_segment_idx : start_segment_idx + 1], dtype)
        )
        final_segment_len = self._gauss_legendre_quadrature(
            xp.astype(segs[stop_segment_idx : stop_segment_idx + 1], dtype), t_max_arr
        )

        knots = xp.concat(
            (
                zero,
                xp.astype(segs[start_segment_idx : stop_segment_idx + 1], dtype),
                t_max_arr,
            ),
            axis=0,
        )
        piece_lengths = xp.concat(
            (
                initial_segment_len,
                xp.astype(seg_lens[start_segment_idx:stop_segment_idx], dtype),
                final_segment_len,
            ),
            axis=0,
        )
        cumulative = xp.concat((zero, xp.cumsum(piece_lengths, axis=0)), axis=0)

        # Find the bounds for each s based on the segments
        idx = xp.searchsorted(cumulative, s, side="right") - 1
        idx = xp.clip(idx, 0, len(knots) - 2)
        lo = knots[idx]
        hi = knots[idx + 1]
        target = s - cumulative[idx]
        base = lo

        n_iter = max(1, int(math.ceil(math.log2(self.integration_segment_size / margin))))
        for _ in range(n_iter):
            mid = (lo + hi) / 2
            mid_len = self._gauss_legendre_quadrature(base, mid)
            below = mid_len < target
            lo = xp.where(below, mid, lo)
            hi = xp.where(below, hi, mid)

        result = (lo + hi) / 2

        return result[0] if single_value else result

    def curvilinear_reparametrisation_energy(self, atol=None, rtol=None, c=None):
        """
        This energy can be used to enforce equal spacing of the knots.

        Implements equation 25 from [Jacob2004]_.
        If no value for ``c`` is provided, it is derived from the arc length as
        ``(arc length / M)**2`` and, in order to make the energy scale invariant,
        a factor of (arc length)^-4 is added to the integral.
        If a value for ``c`` is provided, the unnormalised integral
        (equation 25) is returned.
        The gradient of this energy with respect to the control points is
        available from ``derivative_of_curvilinear_reparametrisation_energy_wrt_control_points``.

        Parameters
        ----------
        atol : float
            Deprecated and ignored. The integral is computed with a fixed
            composite Gauss-Legendre rule.
        rtol : float
            Deprecated and ignored. The integral is computed with a fixed
            composite Gauss-Legendre rule.
        c : float
            The desired squared speed of the spline.
            If not provided, it is derived from the arc length as
            ``(arc length / M)**2`` and the energy is normalised by
            (arc length)^-4 to make it scale invariant.

        Returns
        -------
        energy : float
            The curvilinear reparametrisation energy of the spline.
        """
        if atol is not None or rtol is not None:
            warnings.warn(
                "atol and rtol are deprecated and will be removed in the next release",
                category=DeprecationWarning,
                stacklevel=1,
            )
        xp, device = self._get_control_points_xp_and_device()
        scale_invariant = c is None
        if scale_invariant:
            arc_length = self.arc_length()
            c = (arc_length / self.M) ** 2
        tvals, weights = self._quadrature_tvals_and_weights(xp, device)
        r_prime = self(tvals.flatten(), derivative=1).reshape(*tvals.shape, -1)
        squared_speeds = xp.sum(xp.nan_to_num(r_prime) ** 2, axis=-1)
        integral = xp.sum((squared_speeds - c) ** 2 * weights)
        if scale_invariant:
            return integral / arc_length**4
        return integral

    def curvilinear_reparametrization_energy(self, atol=1e-6, rtol=1e-6, c=None):
        """
        Deprecated alias for :meth:`curvilinear_reparametrisation_energy`.

        .. deprecated::
            Use :meth:`curvilinear_reparametrisation_energy` instead.
        """
        warnings.warn(
            "`curvilinear_reparametrization_energy` is deprecated, use `curvilinear_reparametrisation_energy` instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.curvilinear_reparametrisation_energy(atol=atol, rtol=rtol, c=c)

    def curvature(self, t):
        """
        Compute the curvature of the spline at position(s) t.
        For splines in 1 and 2 dimensions, the signed curvature
        is returned. Otherwise the unsigned curvature is returned.

        Parameters
        ----------
        t : float or array API compatible array
            The parameter value(s) at which the curvature
            should be calculated.

        Returns
        -------
        k : float or array API compatible array
            The curvature value.

        Examples
        --------
        >>> M = 5
        >>> spline = splinebox.Spline(M=M, basis_function=splinebox.Exponential(M), closed=False)
        >>> spline.knots = np.array([[0, 0], [1, 1], [2, 0], [2.5, -0.5], [3, 0]])
        >>> spline.curvature([1, 3])
        array([ 2.035, -3.616])
        """
        xp, device = self._get_control_points_xp_and_device()
        t, single_value = self._convert_to_array(t, xp, device)
        first_deriv = self(t, derivative=1)
        second_deriv = self(t, derivative=2)
        if first_deriv.shape[1] == 1:
            # This assumes a uniform spline, i.e. the derivative of t is constant.
            first_deriv = xp.stack(
                [first_deriv[:, 0], xp.ones(len(t), dtype=first_deriv.dtype, device=device)], axis=-1
            )
            second_deriv = xp.stack(
                [second_deriv[:, 0], xp.zeros(len(t), dtype=second_deriv.dtype, device=device)], axis=-1
            )
        norm_first_deriv = xp.linalg.vector_norm(first_deriv, axis=1)
        norm_second_deriv = xp.linalg.vector_norm(second_deriv, axis=1)
        if first_deriv.shape[1] == 2:
            # We use a different formula for the 2D case to get the signed curvature instead of
            # the unsigned curvature. This is useful when plotting curvature combs.
            nominator = first_deriv[:, 1] * second_deriv[:, 0] - first_deriv[:, 0] * second_deriv[:, 1]
        else:
            nominator = xp.sqrt(
                norm_first_deriv**2 * norm_second_deriv**2 - xp.sum(first_deriv * second_deriv, axis=1) ** 2
            )
        k = nominator / norm_first_deriv**3
        if single_value:
            k = k[0]
        return k

    def normal(self, t, frame="bishop", initial_vector=None, shift=None):
        """
        Returns the normal vector(s) for 2D and 3D splines.
        For 3D splines this is equivalent to :meth:`splinebox.spline_curves.Spline.moving_frame`.

        Parameters
        ----------
        t : float or array API compatible array
            The parameter value(s) for which the normal
            vector(s) are computed.
        frame : "bishop" | "frenet"
            The type of frame used for 3D curves.
        initial_vector : array API compatible array
            Fixes the initial orientation of the normals at
            position t[0].
        shift : float or None
            Not all splines are C2 or C1. If any of the t values are at non-differentiable
            locations, the shift will be applied to them. If shift is None an error will be raised.
            Usually, a very small shift is sufficient.

        Returns
        -------
        normals : array API compatible array
            The normal vectors.

        Examples
        --------

        >>> import splinebox
        >>> import numpy as np
        >>> import matplotlib.pyplot as plt

        We start by creating a spline.

        >>> spline = splinebox.Spline(M=4, basis_function=splinebox.B3(), closed=False)
        >>> spline.knots = np.array([[0, 0], [1, 1], [2, 0], [3, -1]])

        Next, we compute one of the normals

        >>> normal = spline.normal(0.5)

        Let's plot the spline and our normal.

        >>> t = np.linspace(0, spline.M - 1, 1000)
        >>> vals = spline(t)
        >>> plt.plot(vals[:, 0], vals[:, 1])  # doctest: +SKIP
        >>> point = spline(0.5)
        >>> plt.arrow(point[0], point[1], normal[0], normal[1])  # doctest: +SKIP
        >>> plt.show()  # doctest: +SKIP
        """
        xp, device = self._get_control_points_xp_and_device()
        t, single_value = self._convert_to_array(t, xp, device)
        if self.ndim not in (2, 3):
            raise NotImplementedError(
                f"The normal vector is only implemented for curves in 2D and 3D. Your spline's codomain is {self.ndim} dimensional."
            )
        if self.ndim == 2:
            first_deriv = self(t, derivative=1)

            nan_mask = xp.isnan(first_deriv)
            if xp.any(nan_mask) and shift is not None:
                t_mask = xp.any(nan_mask, axis=-1)
                first_deriv = _item_set(
                    first_deriv,
                    t_mask,
                    self(t[t_mask] + shift, derivative=1),
                    xp,
                )
            nan_mask = xp.isnan(first_deriv)
            if xp.any(nan_mask):
                raise RuntimeError(
                    f"The normals cannot be computed for t={t[xp.any(nan_mask, axis=-1)]} because the spline is not differentiable at those positions. Consider using the `shift` to avoid this problem."
                )

            normals = (
                xp.asarray([[0, -1], [1, 0]], dtype=first_deriv.dtype, device=first_deriv.device) @ first_deriv.T
            ).T
            normals /= xp.linalg.vector_norm(normals, axis=1)[:, np.newaxis]
        elif self.ndim == 3:
            frame = self.moving_frame(t, method=frame, initial_vector=initial_vector, shift=shift)
            normals = frame[:, 1:]
        else:
            raise RuntimeError(
                f"The normal vector is only defined for curves in 2D and 3D. Your spline's codomain is {self.control_points.shape[1]} dimensional."
            )
        if single_value:
            normals = normals[0]
        return normals

    def moving_frame(self, t, method="frenet", initial_vector=None, shift=None):
        """
        Compute a moving frame (local orthonormal coordinate system) along the spline.

        This method computes either the Frenet-Serret frame or the Bishop frame [#bishop]_ for
        the spline. A moving frame [#movingframe]_ consists of three orthonormal basis vectors at
        each point on the curve. The Frenet-Serret frame is derived from the curve's
        derivatives but may twist around the curve. The Bishop frame eliminates
        this twist, providing a zero-torsion alternative.

        Parameters
        ----------
        t : array API compatible array or float
            A 1D array of parameter values or a single parameter value at which to evaluate the frame.
        method : str, optional
            The type of moving frame to compute. Options are:

            - "frenet": The classical Frenet-Serret frame, based on tangent, normal, and binormal vectors.
            - "bishop": A twist-free frame that requires an initial orientation.

            Default is "frenet".
        initial_vector : array API compatible array or None, optional
            For the Bishop frame, an initial vector that is orthogonal to the tangent
            vector at `t[0]`. This vector determines the initial orientation of the
            basis, which is propagated along the curve without twisting. If None,
            the method computes a suitable initial vector automatically. This
            parameter is ignored when :code:`method="frenet"`.
        shift : float or None
            Not all splines are C2 or C1. If any of the t values are at non-differentiable
            locations, the shift will be applied to them. If shift is None an error will be raised.
            Usually, a very small shift is sufficient.

        Returns
        -------
        frame : array API compatible array
            A 3D array with shape `(len(t), 3, 3)`. The dimensions are:

            - The first axis corresponds to the parameter values in `t`.
            - The second axis contains the three basis vectors at each `t`:
              [tangent, normal, binormal] for "frenet" or equivalent vectors for "bishop".
            - The third axis contains the components of each basis vector in 3D space.

        Raises
        ------
        RuntimeError
            If the spline is not defined in 3D or if the Frenet frame cannot be
            computed due to inflection points, straight segments, or undefined
            tangent/normal vectors.
        ValueError
            If the initial vector for the Bishop frame is not orthogonal to the
            tangent at `t[0]`, or if an invalid `method` is specified.

        Notes
        -----
        - The Frenet frame is not defined at points where the curve has zero curvature,
          such as straight segments or inflection points. In these cases, the Bishop
          frame is recommended.
        - For closed curves, check for discontinuities of the Bishop frame.

        References
        ----------
        .. [#movingframe] `Moving frame <https://en.wikipedia.org/wiki/Moving_frame>`_ on Wikipedia.
        .. [#bishop] Bishop, R. L. (1975). "There is More than One Way to Frame a Curve."
               American Mathematical Monthly, 82(3), 246-251.

        Examples
        --------

        We start by creating a 3D spline.

        >>> spline = splinebox.Spline(4, basis_function=splinebox.B3(), closed=True)
        >>> spline.knots = np.array([[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]])

        >>> spline.moving_frame(0)
        array([[ 0.,  1.,  0.],
               [-1.,  0.,  0.],
               [ 0., -0.,  1.]])

        >>> spline.moving_frame([0, 2, spline.M])
        array([[[ 0.,  1.,  0.],
                [-1.,  0.,  0.],
                [ 0., -0.,  1.]],
        <BLANKLINE>
               [[ 0., -1.,  0.],
                [ 1.,  0.,  0.],
                [-0.,  0.,  1.]],
        <BLANKLINE>
               [[ 0.,  1.,  0.],
                [-1.,  0.,  0.],
                [ 0., -0.,  1.]]])
        """
        xp, device = self._get_control_points_xp_and_device()

        if self.ndim != 3:
            raise RuntimeError("A frame can only be computed for splines in 3D.")

        t, single_value = self._convert_to_array(t, xp, device)

        # Sort t and keep the indices so the original order can be restored
        sort_indices = xp.argsort(t)
        t = t[sort_indices]

        first_derivative = self(t, derivative=1)

        nan_mask = xp.isnan(first_derivative)
        if xp.any(nan_mask) and shift is not None:
            t_mask = xp.any(nan_mask, axis=-1)
            first_derivative = _item_set(
                first_derivative,
                t_mask,
                self(t[t_mask] + shift, derivative=1),
                xp,
            )
        nan_mask = xp.isnan(first_derivative)
        if xp.any(nan_mask):
            raise RuntimeError(
                f"The frame cannot be computed for t={t[xp.any(nan_mask, axis=-1)]} because the spline is not differentiable at those positions. Consider using the `shift` to avoid this problem."
            )

        dtype = (
            xp.asarray(1.0).dtype
            if xp.isdtype(self.control_points.dtype, kind="integral") and xp.isdtype(t.dtype, kind="integral")
            else xp.result_type(self.control_points.dtype, t.dtype)
        )

        atol = 1e-4 if dtype == xp.float32 else 1e-8

        # Zero value for comparison. pytorch requires a tensor for comparison.
        zero = xp.asarray(0.0, dtype=dtype, device=device)

        frame = xp.zeros((len(t), 3, 3), dtype=dtype, device=device)
        frame = _item_set(
            frame,
            (slice(len(t)), 0),
            first_derivative / xp.linalg.vector_norm(first_derivative, axis=-1)[:, xp.newaxis],
            xp,
        )

        if method == "frenet":
            second_derivative = self(t, derivative=2)

            nan_mask = xp.isnan(second_derivative)
            if xp.any(nan_mask) and shift is not None:
                t_mask = xp.any(nan_mask, axis=-1)
                second_derivative = _item_set(
                    second_derivative,
                    t_mask,
                    self(t[t_mask] + shift, derivative=2),
                    xp,
                )
            nan_mask = xp.isnan(second_derivative)
            if xp.any(nan_mask):
                raise RuntimeError(
                    f"The Frenet frame cannot be computed for t={t[xp.any(nan_mask, axis=-1)]} because the spline is not twice differentiable at those positions. Consider using `shift` or the Bishop frame."
                )

            frame = _item_set(
                frame,
                (slice(len(t)), 2),
                xp.cross(first_derivative, second_derivative),
                xp,
            )
            norm_binormal = xp.linalg.vector_norm(frame[:, 2], axis=-1)[:, xp.newaxis]

            if xp.isclose(norm_binormal[0], zero, atol=atol) or xp.isclose(norm_binormal[-1], zero, atol=atol):
                raise RuntimeError(
                    "The Frenet frame cannot be computed at one or both ends of the spline. This is often due to edge padding of the knots. Try to skip t=0 and t=M-1 or change the padding."
                )
            if xp.any(xp.isclose(norm_binormal, zero, atol=atol)):
                raise RuntimeError(
                    "The Frenet frame is not defined for splines with inflection points or straight segments, try the Bishop frame instead."
                )

            frame = _item_set(
                frame,
                (slice(len(t)), 2),
                frame[:, 2] / norm_binormal,
                xp,
            )
            frame = _item_set(
                frame,
                (slice(len(t)), 1),
                xp.cross(frame[:, 2], frame[:, 0]),
                xp,
            )

        elif method == "bishop":
            if initial_vector is None:
                tangent = frame[0, 0]
                # Try to do the same as for the Frenet frame
                initial_vector = xp.cross(xp.cross(tangent, self(t[:1], derivative=2)[0]), tangent)
                if xp.isclose(xp.linalg.vector_norm(initial_vector), zero, atol=atol) or xp.any(
                    xp.isnan(initial_vector)
                ):
                    initial_vector = xp.zeros(3, dtype=dtype, device=device)
                    max_axis = xp.argmax(xp.abs(tangent))
                    other_axis = (max_axis + 1) % 3
                    initial_vector = _item_set(initial_vector, max_axis, tangent[other_axis], xp)
                    initial_vector = _item_set(initial_vector, other_axis, -tangent[max_axis], xp)
            elif initial_vector.ndim != 1:
                raise ValueError("initial_vector should be a 1D array")
            elif t[0] != t[xp.argmin(sort_indices)]:
                warnings.warn(
                    "You provided an unsorted array. The initial vector will be applied to the smallest t instead of the t[0].",
                    UserWarning,
                    stacklevel=2,
                )
            initial_vector = xp.astype(initial_vector, dtype)
            initial_vector = initial_vector / xp.linalg.vector_norm(initial_vector)
            if not xp.isclose(xp.dot(frame[0, 0], initial_vector), zero, atol=atol):
                raise ValueError("The initial vector has to be orthogonal to the tangent at t[0].")
            frame = _item_set(
                frame,
                (0, 1),
                initial_vector,
                xp,
            )
            frame = _item_set(
                frame,
                (0, 2),
                xp.cross(frame[0, 0], initial_vector),
                xp,
            )
            for i in range(1, len(t)):
                n = xp.cross(frame[i - 1, 0], frame[i, 0])
                norm_n = xp.linalg.vector_norm(n)
                if xp.isclose(norm_n, zero, atol=atol):
                    frame = _item_set(frame, (i, 1), frame[i - 1, 1], xp)
                    frame = _item_set(frame, (i, 2), frame[i - 1, 2], xp)
                else:
                    n /= norm_n
                    phi = xp.arccos(xp.dot(frame[i - 1, 0], frame[i, 0]))
                    v1 = (
                        frame[i - 1, 1] * xp.cos(phi)
                        + xp.cross(n, frame[i - 1, 1]) * xp.sin(phi)
                        + n * xp.dot(n, frame[i - 1, 1]) * (1 - xp.cos(phi))
                    )
                    v2 = (
                        frame[i - 1, 2] * xp.cos(phi)
                        + xp.cross(n, frame[i - 1, 2]) * xp.sin(phi)
                        + n * xp.dot(n, frame[i - 1, 2]) * (1 - xp.cos(phi))
                    )
                    frame = _item_set(frame, (i, 1), v1, xp)
                    frame = _item_set(frame, (i, 2), v2, xp)
        else:
            raise ValueError(f"Unknown method '{method}' for moving frame.")

        # Restore to the original order of t
        frame = frame[0] if single_value else frame[xp.argsort(sort_indices)]
        return frame

    @staticmethod
    @numba.guvectorize(
        [
            (
                numba.float64[:],
                numba.int64[:],
                numba.boolean,
                numba.int64,
                numba.int64,
                numba.float64[:, :],
                numba.int64[:, :],
            )
        ],
        "(n),(m),(),(),()->(n, m),(n, m)",
        nopython=True,
        cache=True,
    )
    def _compute_tval_and_indices_numba(t, shift, closed, M, pad, tval, indices):
        """
        Helper function for creating a csr sparse matrix.

        Parameters
        ----------
        t : np.array
            The t value at which the spline should be evaluated.
        shift : np.array
            The integer displacements that for the control points that affect
            a given t value. This depends on the half support of the basis function.
        closed : boolean
            Whether the spline is closed or not.
        M : int
            The number of knots.
        pad : int
            The amount of padding the spline has.
        tval : np.array
            An empty array in which the t values are stored at which the basis
            function have to be evaluated.
        indices : np.array
            An empty array in which the index of the control point is stored.
        """
        t_mod_1 = t % 1
        tval[:] = t_mod_1[:, np.newaxis] - shift[np.newaxis, :]
        if closed:
            indices[:] = ((t - t_mod_1)[:, np.newaxis] + shift[np.newaxis, :]) % M
        else:
            indices[:] = (t - t_mod_1)[:, np.newaxis] + shift[np.newaxis, :] + pad

    @staticmethod
    def _compute_tval_and_indices_xp(t, shift, closed, M, pad, xp, device):
        """
        Helper function for computing the t values and indices for
        non-numpy array backends, mirroring
        :meth:`splinebox.spline_curves.Spline._compute_tval_and_indices_numba`.

        Parameters
        ----------
        t : array
            The t values at which the spline should be evaluated.
        shift : array
            The integer displacements that for the control points that affect
            a given t value. This depends on the half support of the basis function.
        closed : boolean
            Whether the spline is closed or not.
        M : int
            The number of knots.
        pad : int
            The amount of padding the spline has.
        xp : module
            The array namespace of the control points.
        device : str or device object
            The device on which the output arrays should be allocated. This is
            passed explicitly so that the helper can be traced by jax.jit,
            where ``t`` does not expose a device attribute.

        Returns
        -------
        tval : array
            The t values at which the basis functions have to be evaluated.
        indices : array
            The indices of the control points contributing to each t value.
        """
        t_mod_1 = t % 1
        tval = t_mod_1[:, xp.newaxis] - shift[xp.newaxis, :]
        indices = xp.asarray(t - t_mod_1, dtype=int, device=device)[:, xp.newaxis] + shift[xp.newaxis, :]
        indices = indices % M if closed else indices + pad
        return tval, indices

    def basis_matrix(self, t, derivative=0, validate_input=True):
        r"""
        Computes the basis matrix :math:`\mathbf{\Phi}` as defined in :ref:`theory/data_approximation:Data approximation`.
        In some contexts this matrix is referred to as a collocation matrix.

        Parameters
        ----------
        t : array API compatible array
            The t values where the spline should be evaluated.
        derivative : int
            The degree of the derivative to compute.
        validate_input : bool
            If set to True, checks if `t` contains NaN values and raises
            a ValueError if it does. NaN input produces invalid results.
            However, running without validation is provided for JIT compatibilty.
            Default value is True.

        Returns
        -------
        bm : scipy.sparse.csr_array
            The basis matrix. If the control points are not numpy arrays, a
            dense array in the same namespace as the control points is
            returned instead, since scipy.sparse only supports numpy.

        Raises
        ------
        ValueError
            If `t` contains NaN values and `validate_input` is True.
        """
        xp, device = self._get_control_points_xp_and_device()
        t, single_value = self._convert_to_array(t, xp, device)

        dtype = (
            xp.asarray(1.0).dtype
            if xp.isdtype(t.dtype, kind="integral") and xp.isdtype(self.control_points.dtype, kind="integral")
            else xp.result_type(t.dtype, self.control_points.dtype)
        )

        bound = math.ceil(self.half_support)
        shift = xp.arange(-bound + 1, bound + 1, device=device)
        n_control_points = self.M if self.closed else self.M + 2 * self.pad

        if array_api_compat.is_numpy_namespace(xp):
            minimum = xp.min(t)
            maximum = xp.max(t)
            if validate_input and bool(xp.isnan(maximum)):
                raise ValueError("t should not contain any NaN values.")

            tval = xp.empty((len(t), len(shift)), dtype=dtype, device=device)
            indices = xp.empty((len(t), len(shift)), dtype=int, device=device)
            self._compute_tval_and_indices_numba(t, shift, self.closed, self.M, self.pad, tval, indices)

            data = self.basis_function(tval, derivative=derivative)

            if not self.closed and (minimum < 0 or maximum > self.M - 1):
                mask = (indices >= 0) & (indices <= (self.M - 1 + 2 * self.pad))

                # Mask rows that are completely empty
                row_mask = np.any(mask, axis=1)
                data = data[row_mask]
                indices = indices[row_mask]

                mask = mask[row_mask]
                data[~mask] = 0

                data = data.flatten()
                indices = indices.flatten()

                indptr = np.full(len(t) + 1, len(indices))
                indptr[: len(indices) // len(shift) + 1] = np.arange(0, len(indices) + 1, len(shift))

            else:
                data = data.flatten()
                indices = indices.flatten()
                indptr = np.arange(0, len(indices) + 1, len(shift))

            # This is necessary because there is not enough padding of the control points.
            # When t=M-1 shift reaches past the last padded control point.
            # The seems to be the limiting factor. An alternative solution should be found.
            bm = scipy.sparse.csr_array((data, indices, indptr), shape=(len(t), n_control_points + 1), copy=False)
            bm = bm[:, :n_control_points]
        else:
            nan_mask = xp.isnan(t)
            if validate_input and bool(xp.any(nan_mask)):
                raise ValueError("t should not contain any NaN values.")

            # Get the values for the basis matrix
            tval, indices = self._compute_tval_and_indices_xp(t, shift, self.closed, self.M, self.pad, xp, device)
            data = self.basis_function(xp.astype(tval, dtype), derivative=derivative)

            # Populate the basis matrix
            columns = xp.arange(n_control_points, device=device)
            match = indices[:, :, xp.newaxis] == columns[xp.newaxis, xp.newaxis, :]
            zero = xp.zeros((), dtype=data.dtype, device=device)
            bm = xp.sum(xp.where(match, data[:, :, xp.newaxis], zero), axis=1)

            # A NaN in t gives meaningless indices and weights for its row
            # Overwrite the whole row with NaN.
            bm = xp.where(nan_mask[:, xp.newaxis], xp.asarray(xp.nan, dtype=bm.dtype, device=device), bm)

        return bm

    def __call__(self, t, derivative=0, validate_input=True):
        """
        Evaluate the spline or one of its derivatives at
        parameter value(s) `t`.

        Parameters
        ----------
        t : array API compatible array or float
            A 1D array or a single float value.
        derivative : int
            Can be 0, 1, 2 for the spline, and its
            first and second derivative respectively.
        validate_input : bool
            If set to True, checks if `t` contains NaN values and raises
            a ValueError if it does. NaN input produces invalid results.
            However, running without validation is provided for JIT compatibilty.
            Default value is True.

        Raises
        ------
        ValueError
            If `t` contains NaN values and `validate_input` is True.

        Examples
        --------
        We start by creating a spline.

        >>> spline = splinebox.Spline(M=4, basis_function=splinebox.B3(), closed=False)
        >>> spline.knots = np.array([[0, 0], [1, 1], [2, 0], [3, 1]])

        We can use __call__ to evaluate the spline at a parameter position

        >>> spline(2.3)
        array([2.349, 0.143])

        Or we can evaluate it at multiple positions at once:
        >>> t = np.linspace(0, spline.M - 1, 3)
        >>> spline(t)
        array([[-0. , -0. ],
               [ 1.5,  0.5],
               [ 3. ,  1. ]])
        """
        xp, device = self._get_control_points_xp_and_device()
        t, single_value = self._convert_to_array(t, xp, device)

        bm = self.basis_matrix(t, derivative=derivative, validate_input=validate_input)

        if array_api_compat.is_torch_namespace(xp) and bm.dtype != self.control_points.dtype:
            # Torch doesn't allow matrix multiplication with mixed dtypes
            # So we do explicit type-promotion
            dtype = xp.result_type(bm.dtype, self.control_points.dtype)
            values = xp.astype(bm, dtype) @ xp.astype(self.control_points, dtype)
        else:
            values = bm @ self.control_points

        if single_value:
            values = values[0]

        return values

    def derivative_wrt_control_points(self, t, derivative=0):
        r"""
        Computes the partial derivatives of the spline or one of its derivatives with respect to the control points.

        This is just a wrapper around the :meth:`splinebox.spline_curves.Spline.basis_matrix` since it can analytically be shown that
        the derivatives with respect to the control points are equal to the basis matrix.
        For details see :ref:`theory/active_contours:Active contour model`.
        """
        return self.basis_matrix(t, derivative=derivative)

    def derivative_of_norm_squared_wrt_control_points(self, t, derivative=0):
        r"""
        Computes the partial derivatives of the squared norm with respect to the control points.
        For an analytical derivation see :ref:`theory/active_contours:Active contour model`.

        Returns the following matrix: :math:`A_{tly}=\frac{\partial |r(t)|^2}{\partial c[l]_y}`.
        """
        bm = self.basis_matrix(t, derivative=derivative)
        if isinstance(bm, scipy.sparse.csr_array):
            bm = bm.todense()
        return 2 * bm[:, :, np.newaxis] * self(t, derivative=derivative)[:, np.newaxis, :]

    def derivative_of_curvilinear_reparametrisation_energy_wrt_control_points(self, c=None):
        r"""
        Gradient of the curvilinear reparametrisation energy with respect to the
        control points.

        The energy is defined in equation 25 of [Jacob2004]_ as

        .. math::

            E_{\text{reparam}} = \int_0^{M-1} \left(|\mathbf{r}'(t)|^2 - c\right)^2 dt
                                = \int_0^{M-1} |\mathbf{r}'(t)|^4 - 2c|\mathbf{r}'(t)|^2 + c^2 dt.

        The parameter :math:`c` represents the desired squared speed of the spline.
        Minimising this energy encourages a uniform spacing of control points along
        the curve.

        Parameters
        ----------
        c : float
            Desired squared speed. If not provided, it is derived from the arc
            length as :math:`\left(\frac{\text{arc length}}{M}\right)^2`, matching
            :meth:`splinebox.spline_curves.Spline.curvilinear_reparametrisation_energy`.

        Returns
        -------
        numpy.ndarray
            Array of shape ``(n_control_points, ndim)`` containing the gradient
            :math:`\frac{\partial E_{\text{reparam}}}{\partial c[l]_x}`.

        When ``c`` is provided, the gradient of the unnormalised integral with
        that fixed ``c`` is returned, which is the exact gradient of
        :meth:`splinebox.spline_curves.Spline.curvilinear_reparametrisation_energy`
        for the same ``c``. When ``c`` is not provided, the returned gradient is
        the exact gradient of the scale invariant energy, accounting for the
        dependence of ``c`` and the normalisation by the arc length to the fourth
        power on the control points via the chain rule.

        For an analytical derivation see :ref:`theory/active_contours:Active contour model`.
        """
        xp, device = self._get_control_points_xp_and_device()
        if not array_api_compat.is_numpy_namespace(xp):
            raise NotImplementedError(
                "`derivative_of_curvilinear_reparametrisation_energy_wrt_control_points` is only implemented for numpy. For torch and jax use their autodiff instead."
            )
        scale_invariant = c is None
        if scale_invariant:
            arc_length = self.arc_length()
            c = (arc_length / self.M) ** 2

        gradient = 4 * np.einsum(
            "ky,my,nx,lkmn->lx", self.control_points, self.control_points, self.control_points, self._h1
        ) - 4 * c * np.einsum("mx,lm->lx", self.control_points, self._h2)

        if scale_invariant:
            tvals, weights = self._quadrature_tvals_and_weights(xp, device)
            t = tvals.flatten()
            r_prime = self(t, derivative=1).reshape(*tvals.shape, -1)
            unit_tangents = np.nan_to_num(r_prime / np.linalg.norm(r_prime, axis=-1)[..., np.newaxis])
            basis_derivatives = self.basis_matrix(t, derivative=1).todense().reshape(*tvals.shape, -1)
            squared_speeds = np.sum(r_prime**2, axis=-1)

            # The raw integral int (|r'|**2 - c)**2 dt.
            integral = math.fsum(np.sum((squared_speeds - c) ** 2 * weights, axis=-1))
            # The integral int (|r'|**2 - c) dt.
            linear_term = math.fsum(np.sum((squared_speeds - c) * weights, axis=-1))
            # The gradient of the arc length with respect to the control points.
            arc_length_gradient = np.einsum("snl,snx->lx", basis_derivatives, unit_tangents * weights[..., np.newaxis])

            # The arc length enters through c = (arc length / M)**2 and the
            # normalisation by (arc length)**-4. The chain rule adds two correction
            # terms proportional to the gradient of the arc length.
            gradient -= (4 * arc_length * linear_term / self.M**2 + 4 * integral / arc_length) * arc_length_gradient
            gradient /= arc_length**4

        return gradient

    def derivative_of_curvature_energy_wrt_control_points(self):
        r"""
        Gradient of the curvature energy with respect to the control points.

        The curvature energy penalises the squared magnitude of the second
        derivative:

        .. math::

            E_{\text{curvature}} = \int_0^{M-1} |\mathbf{r}''(t)|^2 dt.

        For curves with small slopes this is a good approximation of the
        integral over the squared curvature.

        Returns
        -------
        numpy.ndarray
            Array of shape ``(n_control_points, ndim)`` containing the gradient
            :math:`\frac{\partial E_{\text{curvature}}}{\partial c[l]_x}`.

        For an analytical derivation see :ref:`theory/active_contours:Active contour model`.
        """
        xp, device = self._get_control_points_xp_and_device()
        if not array_api_compat.is_numpy_namespace(xp):
            raise NotImplementedError(
                "`derivative_of_curvature_energy_wrt_control_points` is only implemented for numpy. For torch and jax use their autodiff instead."
            )
        return 2 * np.einsum("mx,lm->lx", self.control_points, self._h3)

    def _convert_to_array(self, t, xp, device):
        """
        Helper function that converts a function input
        to an array. This allows functions to accept int and float
        values in addition to arrays.

        single_value is used to tell the calling function if the
        final result should be converted back into a single value.
        """
        single_value = False
        dtype = (
            self.control_points.dtype
            if self.control_points is not None and xp.isdtype(self.control_points.dtype, kind="real floating")
            else xp.asarray(1.0).dtype
        )
        if not isinstance(t, collections.abc.Iterable):
            t = xp.asarray([t], device=device, dtype=dtype)
            single_value = True
        elif not array_api_compat.is_array_api_obj(t):
            t = xp.asarray(t, device=device, dtype=dtype)
        elif array_api_compat.array_namespace(t) is not xp:
            raise TypeError(
                f"The control points are a {xp.__name__.split('.')[-1]} array but "
                "the parameter values you provided are a "
                f"{array_api_compat.array_namespace(t).__name__.split('.')[-1]} array."
            )
        elif t.shape == ():
            # Array with only one element, e.g. np.array(0.)
            t = xp.asarray([t.item()], device=device, dtype=t.dtype)
        if t.ndim > 1:
            raise ValueError("The parameter array has to be 1D.")
        return t, single_value

    def _control_points_centroid(self):
        """
        Helper method for :meth:`splinebox.spline_curves.Spline.scale`
        and :meth:`splinebox.spline_curves.Spline.rotate`.
        Computes the centroid of the coefficients.
        """
        xp, device = self._get_control_points_xp_and_device()
        return xp.mean(
            self.control_points, axis=0, dtype=xp.result_type(self.control_points.dtype, xp.asarray(1.0).dtype)
        )

    def translate(self, vector):
        """
        Translates the spline by a `vector`.

        Parameters
        ----------
        vector : array API compatible array
            Displacement vector added to the coefficients.

        Examples
        --------

        >>> import splinebox
        >>> import numpy as np
        >>> import matplotlib.pyplot as plt

        We start by creating a spline

        >>> spline = splinebox.Spline(M=4, basis_function=splinebox.B3(), closed=True)
        >>> spline.control_points = np.array([[3, 0], [1, 1], [-1, 0], [-1, -1]])

        Let's plot the spline:

        >>> t = np.linspace(0, spline.M, 1000)
        >>> vals = spline(t)
        >>> plt.plot(vals[:, 0], vals[:, 1], label="orig")  # doctest: +SKIP

        Next, we translate the spline and plot it again:

        >>> spline.translate(np.array([1, 1]))
        >>> vals = spline(t)
        >>> plt.plot(vals[:, 0], vals[:, 1], linestyle="--", label="transl")  # doctest: +SKIP
        >>> plt.legend()  # doctest: +SKIP
        >>> plt.show()  # doctest: +SKIP
        """
        self._get_control_points_xp_and_device()
        self.control_points = self.control_points + vector

    def scale(self, scaling_factor):
        """
        Enlarge or shrink the spline by the provided factor.

        Parameters
        ----------
        scaling_factor : float
            The factor by which the spline should be scaled.

        Examples
        --------

        >>> import splinebox
        >>> import numpy as np
        >>> import matplotlib.pyplot as plt

        We start by creating a spline

        >>> spline = splinebox.Spline(M=4, basis_function=splinebox.B3(), closed=True)
        >>> spline.control_points = np.array([[3, 0], [1, 1], [-1, 0], [-1, -1]])

        Let's plot the spline:

        >>> t = np.linspace(0, spline.M, 1000)
        >>> vals = spline(t)
        >>> plt.plot(vals[:, 0], vals[:, 1], label="orig")  # doctest: +SKIP

        Next, we scale the spline and plot it again:

        >>> spline.scale(0.5)
        >>> vals = spline(t)
        >>> plt.plot(vals[:, 0], vals[:, 1], linestyle="--", label="scaled")  # doctest: +SKIP
        >>> plt.legend()  # doctest: +SKIP
        >>> plt.show()  # doctest: +SKIP
        """
        self._get_control_points_xp_and_device()
        centroid = self._control_points_centroid()
        self.translate(-centroid)
        self.control_points = self.control_points * scaling_factor
        self.translate(centroid)

    def rotate(self, rotation_matrix, centred=True):
        """
        Rotate the spline with the provided rotation matrix.

        Parameters
        ----------
        rotation_matrix : array API compatible array
            The rotation matrix applied to the spline.

        Examples
        --------

        >>> import splinebox
        >>> import numpy as np
        >>> import matplotlib.pyplot as plt

        We start by creating a spline

        >>> spline = splinebox.Spline(M=4, basis_function=splinebox.B3(), closed=True)
        >>> spline.control_points = np.array([[3, 0], [1, 1], [-1, 0], [-1, -1]])

        Let's plot the spline:

        >>> t = np.linspace(0, spline.M, 1000)
        >>> vals = spline(t)
        >>> plt.plot(vals[:, 0], vals[:, 1], label="orig")  # doctest: +SKIP

        Next, we rotate the spline and plot it again:

        >>> theta = np.deg2rad(45)
        >>> rotation_matrix = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta),  np.cos(theta)]])
        >>> spline.rotate(rotation_matrix)
        >>> vals = spline(t)
        >>> plt.plot(vals[:, 0], vals[:, 1], linestyle="--", label="rotated")  # doctest: +SKIP
        >>> plt.legend()  # doctest: +SKIP
        >>> plt.show()  # doctest: +SKIP
        """
        xp, device = self._get_control_points_xp_and_device()
        if self.ndim == 1:
            raise RuntimeError("1D splines can not be rotated.")

        if centred:
            centroid = self._control_points_centroid()
            self.translate(-centroid)

        if array_api_compat.is_torch_namespace(xp) and rotation_matrix.dtype != self.control_points.dtype:
            dtype = xp.result_type(rotation_matrix.dtype, self.control_points.dtype)
            rotation_matrix = xp.asarray(rotation_matrix, dtype=dtype, device=device)
            self.control_points = xp.asarray(self.control_points, dtype=dtype, device=device)
        self.control_points = xp.einsum("ij,kj->ki", rotation_matrix, self.control_points)

        if centred:
            self.translate(centroid)

    def distance(self, points, return_t=False):
        """
        Computes the distance of point from the spline.

        Parameters
        ----------
        points : numpy.array
            Array with the coordinates of one or multiple point(s).
        return_t : bool
            Whether to return the parameter t of the spline.
            `spline(t)` gives the location on the spline
            closest to the point.

        Returns
        -------
        distance : float
            The distance between the point and the spline.
        t : float
            Only returned if `return_t=True`. This is the parameter
            corresponding to the location on the spline closest
            to the point.

        Examples
        --------

        >>> import splinebox
        >>> import numpy as np
        >>> import matplotlib.pyplot as plt

        We start by creating a spline

        >>> spline = splinebox.Spline(M=4, basis_function=splinebox.B3(), closed=False)
        >>> spline.control_points = np.array([[0, 0], [1, 1], [2, 0], [3, 1], [4, 0], [5, 1]])

        We can compute the distance to a point as follows:

        >>> point = np.array([2.1, 0.8])
        >>> distance, closest_t = spline.distance(point, return_t=True)

        To find the closest point on the spline we simply evaluate the spline
        at the closest_t

        >>> closest_point = spline(closest_t)

        The result can be checked in a plot:

        >>> plt.plot(vals[:, 0], vals[:, 1])  # doctest: +SKIP
        >>> plt.scatter(point[0], point[1])  # doctest: +SKIP
        >>> plt.plot([closest_point[0], point[0]], [closest_point[1], point[1]], linestyle="--")  # doctest: +SKIP
        >>> plt.gca().set_aspect("equal")  # doctest: +SKIP
        >>> plt.show()  # doctest: +SKIP
        """
        xp, device = self._get_control_points_xp_and_device()

        if not array_api_compat.is_numpy_namespace(xp):
            raise NotImplementedError("The distance method is only implemented for numpy based splines.")

        if self.ndim == 1:
            raise RuntimeError("Cannot compute distance for 1D splines.")

        single_point = False
        if points.ndim == 1:
            points = points[np.newaxis, :]
            single_point = True

        max_t = self.M if self.closed else self.M - 1
        t = xp.linspace(0, max_t, self.M * 10)
        points_on_spline = self(t)
        distances = xp.linalg.vector_norm(points_on_spline[:, np.newaxis] - points[np.newaxis], axis=-1)
        t_initial = t[xp.argmin(distances, axis=0)]

        def _distance(t, point):
            return xp.linalg.vector_norm(self(t) - point)

        def _jac_distance(t, point):
            spline_point = self(t)
            tangent = self(t, derivative=1)
            tangent = xp.nan_to_num(tangent)
            norm = xp.linalg.vector_norm(spline_point - point)
            dot_product = xp.sum((spline_point - point) * tangent)
            return 2 / norm * dot_product

        min_distances = xp.zeros(points.shape[0], device=device)
        min_t = xp.zeros(points.shape[0], device=device)
        for i, point in enumerate(points):
            result = scipy.optimize.minimize(_distance, t_initial[i], (point,), jac=_jac_distance, bounds=((0, max_t),))
            min_distances[i] = xp.linalg.vector_norm(self(result.x) - point)
            min_t[i] = result.x[0]

        if single_point:
            min_distances = min_distances[0]
            min_t = min_t[0]

        if return_t:
            return (min_distances, min_t)

        return min_distances

    def mesh(
        self,
        radius=None,
        step_t=0.1,
        step_angle=5,
        mesh_type="surface",
        cap_ends=None,
        frame="bishop",
        initial_vector=None,
        shift=1e-10,
    ):
        """
        Create a 3D mesh around the spline curve.

        This method generates a mesh surrounding the spline, with the distance from
        the spline controlled by the `radius` parameter. The mesh can be either a
        surface mesh with triangular cells or a volume mesh with tetrahedral cells.
        The orientation of the mesh is determined using either the Frenet-Serret or
        Bishop frame.

        Parameters
        ----------
        radius : float or callable, optional
            Defines the distance from the spline to the mesh surface. Can be:

            - A float for a constant radius.
            - A callable function that takes the spline parameter `t` and the polar
              angle in the normal plane as arguments and returns a float.

            If None, the mesh will follow the spline without an offset. Default is None.
        step_t : float, optional
            Step size for the spline parameter `t`, controlling the resolution along
            the curve. Smaller values increase mesh resolution. Closed splines are
            sampled over `[0, M)` without repeating the periodic endpoint. Default is 0.1.
        step_angle : float, optional
            Step size for the polar angle (in degrees), controlling the resolution
            around the spline. Smaller values increase mesh resolution. Default is 5.
        mesh_type : str, optional
            Specifies the type of mesh to create:

            - "surface": A surface mesh with triangular cells.
            - "volume": A volume mesh with tetrahedral cells.

            Default is "surface".
        cap_ends : {None, "flat", "sphere"}, optional
            Controls how the ends of an open surface mesh are capped:

            - None leaves the ends open.
            - "flat" creates orthogonal planar caps.
            - "sphere" creates hemispherical caps.

            Closed splines and volume meshes ignore this parameter. `False` is
            accepted as a deprecated alias for `None`.
        frame : str, optional
            The frame to use for orientation of the mesh:
            - "frenet": Uses the Frenet-Serret frame.
            - "bishop": Uses the Bishop frame, requiring an `initial_vector`.
            See :meth:`splinebox.spline_curves.Spline.moving_frame`. Default is "bishop".
        initial_vector : numpy array or None, optional
            For the Bishop frame, an initial vector that defines the orientation of
            the frame at the start of the spline (`t[0]`). This vector must be
            orthogonal to the tangent at `t[0]`. Ignored for the Frenet frame. If
            None, a suitable initial vector is computed automatically. Default is None.
        shift : float or None
            The shift applied to any t value that falls on non-differentiable positions.
            Default is 1e-10.

        Returns
        -------
        points : numpy array
            A 2D array of shape `(N, 3)`, where `N` is the number of mesh points.
            Each row represents the (x, y, z) coordinates of a point in the mesh.
        connectivity : numpy array
            A 2D array of shape `(M, K)`, where `M` is the number of elements in the
            mesh and `K` is the number of vertices per element (3 for surface meshes
            and 4 for volume meshes). Each row contains the indices of `points` that
            form an element.

        Raises
        ------
        NotImplementedError
            If the spline is not defined in 3D, as meshes are only supported for 3D splines.
        RuntimeError
            If the control points of the spline are not set.

        Notes
        -----
        - Surface meshes are useful for visualization, while volume meshes are
          typically used in simulations and finite element analysis.
        - For open splines, capping the ends (`cap_ends="flat"` or
          `cap_ends="sphere"`) creates closed surfaces, which may be useful for
          some applications.
        - The Bishop frame is recommended for curves with inflection points or
          straight segments where the Frenet frame is undefined.
        - When radius is callable, the Bishop frame is recommend to avoid "drift" of the
          polar angle around the curve.

        Examples
        --------
        >>> import splinebox
        >>> import numpy as np

        Create spline:

        >>> spline = splinebox.Spline(M=4, basis_function=splinebox.B3(), closed=False)

        Set the control points with points in 3D space.

        >>> spline.control_points = np.array([[1.0, 1.0, 1.0],
        ...                                   [2.0, 2.0, 2.0],
        ...                                   [3.0, 3.0, 3.0],
        ...                                   [4.0, 4.0, 4.0],
        ...                                   [5.0, 5.0, 5.0],
        ...                                   [6.0, 6.0, 6.0]])

        Create a surface mesh with constant radius:

        >>> points, connectivity = spline.mesh(radius=0.5, step_t=0.1, step_angle=10, mesh_type="surface")

        The number of 3D points in the mesh depends on the steps in t and angle.

        >>> points.shape
        (1116, 3)

        The mesh consists of triangles all defined by three points.

        >>> connectivity.shape
        (2160, 3)

        The indices of the first triangle are:

        >>> connectivity[0]
        array([ 0, 36, 37])

        The corners of the first triangle are:

        >>> points[connectivity[0]]
        array([[2.204, 2.204, 1.592],
               [2.304, 2.304, 1.692],
               [2.362, 2.24 , 1.698]])

        Create a volume mesh with variable radius:

        >>> def radius_function(t, angle):
        ...     return 0.5 + 0.2 * np.sin(np.radians(angle))
        >>> points, connectivity = spline.mesh(radius=radius_function, mesh_type="volume")

        The points are still in 3D.

        >>> points.shape
        (2263, 3)

        The connectivity now defines tetrahedra with four points each.

        >>> connectivity.shape
        (6480, 4)
        """
        xp, device = self._get_control_points_xp_and_device()
        if not array_api_compat.is_numpy_namespace(xp):
            raise NotImplementedError("Meshes are only implemented for numpy.")
        if self.ndim != 3:
            raise NotImplementedError("Meshes are only implemented for splines in 3D.")
        cap_ends = self._normalize_cap_ends(cap_ends) if mesh_type == "surface" and not self.closed else None
        end_t = self.M if self.closed else self.M - 1
        t = np.arange(0, end_t, step_t)
        if self.closed:
            # t=M is the same periodic point as t=0, so omit it to avoid a duplicate seam
            t = t[~np.isclose(t, end_t)]
        elif len(t) == 0 or not np.isclose(t[-1], end_t):
            t = np.append(t, end_t)
        if radius is None or radius == 0:
            points = self(t)
            connectivity = np.stack((np.arange(len(points)), np.arange(len(points)) + 1), axis=-1)
            if self.closed:
                # Connect end to the beginning
                connectivity[-1, -1] = 0
            else:
                connectivity = connectivity[:-1]
        else:
            _radius = (lambda t, phi: np.full(t.shape, radius)) if not callable(radius) else radius

            phi = np.arange(0, 360, step_angle)

            if mesh_type == "surface":
                phiphi, tt = np.meshgrid(phi, t)
                tt = tt.flatten()
                phiphi = phiphi.flatten()
                centers = self(tt.flatten())
                rr = _radius(tt, phiphi)

                frame_vectors = self.moving_frame(t, method=frame, initial_vector=initial_vector, shift=shift)
                tangents = frame_vectors[:, 0]
                normals = frame_vectors[:, 1:]

                n_angles = len(phi)
                n_t = len(t)
                normal_vectors = (
                    np.repeat(normals[:, 0], n_angles, axis=0) * np.sin(np.deg2rad(phiphi))[:, np.newaxis]
                    + np.repeat(normals[:, 1], n_angles, axis=0) * np.cos(np.deg2rad(phiphi))[:, np.newaxis]
                )

                points = centers + rr[:, np.newaxis] * normal_vectors
                n_points = len(points)
                connectivity = self._surface_mesh_connectivity(self.closed, n_angles, n_t, n_points)
                if cap_ends is not None and not self.closed:
                    body_points = points
                    start_ring = np.arange(n_angles)
                    end_ring = np.arange(n_points - n_angles, n_points)

                    if cap_ends == "flat":
                        start_center_index = n_points
                        end_center_index = n_points + 1
                        cap_points = np.stack((centers[0], centers[-1]), axis=0)
                        start_connectivity = self._surface_cap_pole_connectivity(
                            start_ring, start_center_index, reverse=False
                        )
                        end_connectivity = self._surface_cap_pole_connectivity(end_ring, end_center_index, reverse=True)
                        points = np.concatenate((points, cap_points), axis=0)
                        connectivity = np.concatenate((connectivity, start_connectivity, end_connectivity), axis=0)
                    elif cap_ends == "sphere":
                        start_points, start_connectivity = self._surface_cap_sphere(
                            center=centers[0],
                            axis=-tangents[0],
                            equator_points=body_points[start_ring],
                            equator_indices=start_ring,
                            step_angle=step_angle,
                            start_index=n_points,
                            reverse=False,
                        )
                        end_points, end_connectivity = self._surface_cap_sphere(
                            center=centers[-1],
                            axis=tangents[-1],
                            equator_points=body_points[end_ring],
                            equator_indices=end_ring,
                            step_angle=step_angle,
                            start_index=n_points + len(start_points),
                            reverse=True,
                        )
                        points = np.concatenate((points, start_points, end_points), axis=0)
                        connectivity = np.concatenate((connectivity, start_connectivity, end_connectivity), axis=0)

            elif mesh_type == "volume":
                phiphi, tt = np.meshgrid(phi, t)
                rr = _radius(tt, phiphi)
                # Add columns for the centre points
                rr = np.hstack((np.zeros((rr.shape[0], 1)), rr))
                tt = np.hstack((tt[:, 0][:, np.newaxis], tt))
                phiphi = np.hstack((phiphi[:, 0][:, np.newaxis], phiphi))

                tt = tt.flatten()
                phiphi = phiphi.flatten()
                rr = rr.flatten()

                centers = self(tt.flatten())
                normals = self.normal(t, frame=frame, initial_vector=initial_vector, shift=shift)

                n_angles = len(phi)
                n_t = len(t)
                normals = (
                    np.repeat(normals[:, 0], n_angles + 1, axis=0) * np.sin(np.deg2rad(phiphi))[:, np.newaxis]
                    + np.repeat(normals[:, 1], n_angles + 1, axis=0) * np.cos(np.deg2rad(phiphi))[:, np.newaxis]
                )
                points = centers + rr[:, np.newaxis] * normals
                n_points = len(points)

                connectivity = self._volume_mesh_connectivity(self.closed, n_angles, n_t, n_points)

        return points, connectivity

    @staticmethod
    def _normalize_cap_ends(cap_ends):
        if cap_ends is None:
            return None
        if isinstance(cap_ends, bool | np.bool_):
            if not cap_ends:
                warnings.warn(
                    "`cap_ends=False` is deprecated, use `cap_ends=None` instead.",
                    DeprecationWarning,
                    stacklevel=3,
                )
                return None
            raise ValueError("`cap_ends=True` is no longer supported, use `cap_ends='flat'` instead.")
        if cap_ends in ("flat", "sphere"):
            return cap_ends
        raise ValueError("cap_ends must be None, 'flat', or 'sphere'.")

    @staticmethod
    def _surface_cap_ring_connectivity(ring_a, ring_b, reverse=False):
        connectivity = np.zeros((2 * len(ring_a), 3), dtype=int)
        face = 0
        for j in range(len(ring_a)):
            next_j = (j + 1) % len(ring_a)
            if reverse:
                connectivity[face] = [ring_a[j], ring_b[next_j], ring_b[j]]
                face += 1
                connectivity[face] = [ring_a[j], ring_a[next_j], ring_b[next_j]]
            else:
                connectivity[face] = [ring_a[j], ring_b[j], ring_b[next_j]]
                face += 1
                connectivity[face] = [ring_a[j], ring_b[next_j], ring_a[next_j]]
            face += 1
        return connectivity

    @staticmethod
    def _surface_cap_pole_connectivity(ring, pole_index, reverse=False):
        connectivity = np.zeros((len(ring), 3), dtype=int)
        connectivity[:, 0] = pole_index
        if reverse:
            connectivity[:, 1] = np.roll(ring, -1)
            connectivity[:, 2] = ring
        else:
            connectivity[:, 1] = ring
            connectivity[:, 2] = np.roll(ring, -1)
        return connectivity

    @classmethod
    def _surface_cap_sphere(cls, center, axis, equator_points, equator_indices, step_angle, start_index, reverse=False):
        equator_vectors = equator_points - center[np.newaxis, :]
        radius = np.mean(np.linalg.norm(equator_vectors, axis=1))
        latitude_angles = np.arange(step_angle, 90, step_angle)

        points = []
        connectivity = []
        previous_ring = equator_indices
        next_index = start_index

        for angle in latitude_angles:
            angle = np.deg2rad(angle)
            ring_points = center + np.cos(angle) * equator_vectors + np.sin(angle) * radius * axis[np.newaxis, :]
            ring_indices = np.arange(next_index, next_index + len(equator_indices))
            points.append(ring_points)
            connectivity.append(cls._surface_cap_ring_connectivity(previous_ring, ring_indices, reverse=reverse))
            previous_ring = ring_indices
            next_index += len(equator_indices)

        pole_index = next_index
        pole_point = center + radius * axis
        points.append(pole_point[np.newaxis, :])
        connectivity.append(cls._surface_cap_pole_connectivity(previous_ring, pole_index, reverse=reverse))

        return np.concatenate(points, axis=0), np.concatenate(connectivity, axis=0)

    @staticmethod
    @numba.jit(nopython=True, nogil=True, cache=True)
    def _surface_mesh_connectivity(closed, n_angles, n_t, n_points):  # pragma: no cover
        if closed:
            connectivity = np.zeros((2 * n_angles * n_t, 3), dtype=numba.int64)
        else:
            connectivity = np.zeros((2 * n_angles * (n_t - 1), 3), dtype=numba.int64)
        face = 0
        for i in range(n_t if closed else n_t - 1):
            for j in range(n_angles):
                connectivity[face] = [
                    i * n_angles + j,
                    ((i + 1) * n_angles + j) % n_points,
                    ((i + 1) * n_angles + (j + 1) % n_angles) % n_points,
                ]
                face += 1
                connectivity[face] = [
                    i * n_angles + j,
                    ((i + 1) * n_angles + (j + 1) % n_angles) % n_points,
                    (i * n_angles + (j + 1) % n_angles) % n_points,
                ]
                face += 1
        return connectivity

    @staticmethod
    @numba.jit(nopython=True, nogil=True, cache=True)
    def _volume_mesh_connectivity(closed, n_angles, n_t, n_points):  # pragma: no cover
        if closed:
            connectivity = np.zeros((3 * n_angles * n_t, 4), dtype=numba.int64)
        else:
            connectivity = np.zeros((3 * n_angles * (n_t - 1), 4), dtype=numba.int64)
        vol = 0
        for i in range(n_t if closed else n_t - 1):
            for j in range(1, n_angles + 1):
                connectivity[vol] = [
                    i * (n_angles + 1) + j,
                    ((i + 1) * (n_angles + 1) + j) % n_points,
                    ((i + 1) * (n_angles + 1) + 1 + j % n_angles) % n_points,
                    (i + 1) * (n_angles + 1) % n_points,
                ]
                vol += 1
                connectivity[vol] = [
                    i * (n_angles + 1) + j,
                    ((i + 1) * (n_angles + 1) + 1 + j % n_angles) % n_points,
                    (i * (n_angles + 1) + 1 + j % n_angles) % n_points,
                    i * (n_angles + 1),
                ]
                vol += 1
                connectivity[vol] = [
                    i * (n_angles + 1) + j,
                    ((i + 1) * (n_angles + 1) + 1 + j % n_angles) % n_points,
                    (i + 1) * (n_angles + 1) % n_points,
                    i * (n_angles + 1),
                ]
                vol += 1
        return connectivity


class HermiteSpline(Spline):
    """
    Class for the construction of a Hermite spline.
    It inherits from :class:`splinebox.spline_curves.Spline`.
    Here, we only document the additional methods and attributes.
    For information on the inherited methods and attributes refer to the
    documentation of :class:`splinebox.spline_curves.Spline`.

    Parameters
    ----------
    M : int
        Number of control points.
    basis_function : :class:`splinebox.basis_functions.BasisFunction`
        The basis function used to construct the spline. The :class:`multigenerator <splinebox.basis_functions.BasisFunction>`
        attribute has to be true and the :func:`__call__ <splinebox.basis_functions.BasisFunction.__call__>` method has to return two values
        instead of one.
    closed : boolean
        Whether or not the spline is closed, i.e. the two ends are connected.
    """

    _coef_tangent_mismatch_msg = "It looks like control_points and tangents have different shapes."

    def __init__(
        self, M, basis_function, closed=False, control_points=None, tangents=None, padding_function=padding_function
    ):
        super().__init__(M, basis_function, closed, control_points=control_points, padding_function=padding_function)
        self.tangents = tangents

    def _get_tangents_xp_and_device(self):
        if self.tangents is None:
            raise RuntimeError("This spline object doesn't have any tangents yet.")
        xp = array_api_compat.array_namespace(self.tangents)
        device = array_api_compat.device(self.tangents)
        return xp, device

    def _get_control_points_and_tangents_xp_and_device(self):
        """
        Most methods require control points and tangents to be set before they
        can be used. This helper function checks if control points and tangents have been
        set and returns their array namespace and the device.
        """
        control_points_xp, control_points_device = self._get_control_points_xp_and_device()
        tangents_xp, tangents_device = self._get_tangents_xp_and_device()
        if control_points_xp is not tangents_xp:
            raise TypeError(
                f"The control points are a {control_points_xp.__name__.split('.')[-1]} array but the tangents are a {tangents_xp.__name__.split('.')[-1]} array."
            )
        if tangents_device != control_points_device:
            raise TypeError(
                f"Control points are on device {control_points_device} and tangents are on device {tangents_device}. "
                "They have to be on the same device."
            )
        return control_points_xp, control_points_device

    def _tangents_repr(self):
        if self.tangents is not None:
            xp, device = self._get_tangents_xp_and_device()
            tangents_repr = repr(self.tangents)
            tangents_repr = (
                re.split(r",\s*dtype\b", tangents_repr)[0] if "dtype" in tangents_repr else tangents_repr[:-1]
            )
            tangents_repr = re.split(r",\s*device\b", tangents_repr)[0] if "device" in tangents_repr else tangents_repr
            dtype_repr = f"{xp.__name__}.{repr(self.tangents.dtype)}"
            if array_api_compat.is_numpy_namespace(xp):
                tangents_repr = f"np.{tangents_repr}, dtype={dtype_repr})"
            elif array_api_compat.is_jax_namespace(xp):
                device_repr = f"jax.devices('{device.platform}')[{device.id}]"
                tangents_repr = tangents_repr.replace("Array", "array")
                tangents_repr = f"{xp.__name__}.{tangents_repr}, dtype={dtype_repr}, device={device_repr})"
            else:
                device_repr = f"{xp.__name__}.{repr(device)}"
                tangents_repr = f"{xp.__name__}.{tangents_repr}, dtype={dtype_repr}, device={device_repr})"
            return tangents_repr
        else:
            return "None"

    def __repr__(self):
        control_points_repr = self._control_points_repr()
        tangents_repr = self._tangents_repr()
        return f"splinebox.spline_curves.HermiteSpline(M={repr(self.M)}, basis_function={repr(self.basis_function)}, closed={repr(self.closed)}, control_points={control_points_repr}, tangents={tangents_repr})"

    def __eq__(self, other):
        if self.tangents is not None and other.tangents is not None:
            # Both splines have tangents
            xp = array_api_compat.array_namespace(self.tangents)
            if not xp.all(self.tangents == other.tangents):
                return False
        elif (self.tangents is None) != (other.tangents is None):
            # Only one spline has tangents
            return False
        return super().__eq__(other)

    @property
    def tangents(self):
        """
        The tangents of this spline.
        """
        return self._tangents

    @tangents.setter
    def tangents(self, values):
        if values is not None:
            if values.ndim != 2:
                raise ValueError(
                    "The tangents array has to be 2D. The first dimension encodes the tangents and the second corresponds to the dimensionality of the codomain of the spline."
                )
            n = len(values)
            if self.closed and n != self.M:
                raise ValueError(
                    f"The number of tangents must match M for a closed spline. You provided {n} tangents for a spline with M={self.M}."
                )
            padded_M = self.M + 2 * self.pad
            if not self.closed and n != padded_M:
                raise ValueError(
                    f"Non-closed splines are padded at the ends, i.e. the effective number of tangents is M + 2 * (ceil(support/2) - 1). You provided {n} tangents for a spline with M={self.M} and a basis function with support={self.basis_function.support}, expected {padded_M}."
                )
        self._invalidate_length_cache()
        self._tangents = values

    @property
    def basis_function(self):
        return self._basis_function

    @basis_function.setter
    def basis_function(self, value):
        if not value.multigenerator:
            raise ValueError(
                "It looks like you are trying to use a single generator to build a multigenerator spline model."
            )
        self._set_basis_function(value)

    def fit(self, points, boundary_condition="free"):
        if not array_api_compat.is_array_api_obj(points):
            raise TypeError("points has to be an array api compatible object, e.g. numpy array, torch tensor, ...")
        xp = array_api_compat.array_namespace(points)
        device = array_api_compat.device(points)

        n_points = len(points)
        if n_points < 2 * (self.M + 2 * self.pad):
            raise RuntimeError(
                f"You provided too few points. For a unique solution you need to provide at least 2*({self.M}+{2 * self.pad}) points to match the number of control points and tangents (including padding). You provided {len(points)} points. Consider providing more points or reducing the number of knots M."
            )
        if points.ndim != 2:
            raise ValueError(
                "The points should be provided as a 2D array, with the first dimension encoding the different data points and the second dimension encoding the dimensionality of the data points."
            )

        # We do the fit in numpy to be able to exploit scipy's sparse arrays
        if array_api_compat.is_jax_namespace(xp):
            import jax

            cpu_device = jax.devices("cpu")[0]
        else:
            cpu_device = "cpu"
        points = np.array(array_api_compat.to_device(points, cpu_device))
        n_control_points = self.M if self.closed else self.M + 2 * self.pad

        t = np.linspace(0, self.M, n_points + 1)[:-1] if self.closed else np.linspace(0, self.M - 1, n_points)

        bound = math.ceil(self.half_support)
        shift = np.arange(-bound + 1, bound + 1)
        tval = np.empty((len(t), len(shift)), dtype=float)
        indices = np.empty((len(t), len(shift)), dtype=int)
        self._compute_tval_and_indices_numba(t, shift, self.closed, self.M, self.pad, tval, indices)

        row = np.repeat(np.arange(indices.shape[0]), indices.shape[1] * 2)
        col = np.empty(2 * indices.shape[0] * indices.shape[1])
        col[::2] = indices.flatten()
        col[1::2] = col[::2] + n_control_points
        data = self.basis_function(tval).flatten()

        if not self.closed:
            mask = (col >= 0) & (col < 2 * n_control_points)
            row = row[mask]
            col = col[mask]
            data = data[mask]

        if self.closed or boundary_condition == "free":
            basis_function_values = scipy.sparse.csr_array((data, (row, col)), shape=(n_points, 2 * n_control_points))

            half = self.M if self.closed else self.M + 2 * self.pad

            if points.ndim == 1:
                solution = scipy.sparse.linalg.lsqr(basis_function_values, points)[0]
                self.control_points = solution[:half]
                self.tangents = solution[half:]
            else:
                self.control_points = np.empty((n_control_points, points.shape[1]))
                self.tangents = np.empty((n_control_points, points.shape[1]))
                for i in range(self.ndim):
                    solution = scipy.sparse.linalg.lsqr(basis_function_values, points[:, i])[0]
                    self.control_points[:, i] = solution[:half]
                    self.tangents[:, i] = solution[half:]

        elif boundary_condition == "clamped":
            if np.any(np.isnan(self.basis_function(np.arange(-self.pad, self.pad + 1), derivative=1))):
                raise RuntimeError(
                    f"For boundary condition 'clamped' the spline has to be C1 at the knots. The {self.basis_function} basis function is not C1. Consider choosing a different basis function or a different boundary condition."
                )

            mask = (col != n_control_points + self.pad) & (col != 2 * n_control_points - 1 - self.pad)
            row = row[mask]
            col = col[mask]
            data = data[mask]

            col[col > n_control_points + self.pad] -= 1
            col[col > 2 * n_control_points - 1 - self.pad - 1] -= 1

            basis_function_values = scipy.sparse.csr_array(
                (data, (row, col)), shape=(n_points, 2 * n_control_points - 2)
            )

            if points.ndim == 1:
                points = points[:, np.newaxis]
            self.control_points = np.empty((n_control_points, points.shape[1]))
            self.tangents = np.empty((n_control_points, points.shape[1]))
            for i in range(self.ndim):
                solution = scipy.sparse.linalg.lsqr(basis_function_values, points[:, i])[0]
                self.control_points[:, i] = solution[:n_control_points]

                self.tangents[: self.pad, i] = solution[n_control_points : n_control_points + self.pad]
                self.tangents[self.pad, i] = 0
                self.tangents[self.pad + 1 : n_control_points - 1 - self.pad, i] = solution[
                    n_control_points + self.pad : 2 * n_control_points - 2 - self.pad
                ]
                self.tangents[n_control_points - 1 - self.pad, i] = 0
                self.tangents[n_control_points - self.pad :, i] = solution[2 * n_control_points - 2 - self.pad :]
        elif boundary_condition == "natural":
            raise NotImplementedError("Boundary condition 'natural' is not implemented for Hermite splines.")
        else:
            raise ValueError(f"Unknown boundary_conditions {boundary_condition}")

        # Convert to the correct array type
        if not array_api_compat.is_numpy_namespace(xp):
            self.control_points = xp.asarray(self.control_points, device=device)
            self.tangents = xp.asarray(self.tangents, device=device)

    def basis_matrix(self, t, derivative=0, validate_input=True):
        r"""
        Computes the basis matrices for the control points and tangents.

        Parameters
        ----------
        t : array API compatible array
            The t values where the spline should be evaluated.
        derivative : int
            The degree of the derivative to compute.
        validate_input : bool
            If set to True, checks if `t` contains NaN values and raises
            a ValueError if it does. NaN input produces invalid results.
            However, running without validation is provided for JIT compatibilty.
            Default value is True.

        Returns
        -------
        bm0 : scipy.sparse.csr_array
            The basis matrix for the control points. If the control points
            are not numpy arrays, a dense array in the same namespace as the
            control points is returned instead, since scipy.sparse only
            supports numpy.
        bm1 : scipy.sparse.csr_array
            The basis matrix for the tangents. If the tangents are not numpy
            arrays, a dense array in the same namespace as the tangents is
            returned instead, since scipy.sparse only supports numpy.

        Raises
        ------
        ValueError
            If `t` contains NaN values and `validate_input` is True.
        """
        xp, device = self._get_control_points_and_tangents_xp_and_device()
        t, single_value = self._convert_to_array(t, xp, device)

        dtype = (
            xp.asarray(1.0).dtype
            if xp.isdtype(t.dtype, kind="integral") and xp.isdtype(self.control_points.dtype, kind="integral")
            else xp.result_type(t.dtype, self.control_points.dtype)
        )

        bound = math.ceil(self.half_support)
        shift = xp.arange(-bound + 1, bound + 1, device=device)
        n_control_points = self.M if self.closed else self.M + 2 * self.pad

        if array_api_compat.is_numpy_namespace(xp):
            minimum = xp.min(t)
            maximum = xp.max(t)
            if validate_input and bool(xp.isnan(maximum)):
                raise ValueError("t should not contain any NaN values.")

            tval = xp.empty((len(t), len(shift)), dtype=dtype, device=device)
            indices = xp.empty((len(t), len(shift)), dtype=int, device=device)
            self._compute_tval_and_indices_numba(t, shift, self.closed, self.M, self.pad, tval, indices)
            data = self.basis_function(tval, derivative=derivative)
            data0 = data[..., 0]
            data1 = data[..., 1]

            if not self.closed and (minimum < 0 or maximum > self.M - 1):
                mask = (indices >= 0) & (indices <= (self.M - 1 + 2 * self.pad))

                # Mask rows that are completely empty
                row_mask = np.any(mask, axis=1)
                data0 = data0[row_mask]
                data1 = data1[row_mask]
                indices = indices[row_mask]

                mask = mask[row_mask]
                data0[~mask] = 0
                data1[~mask] = 0

                data0 = data0.flatten()
                data1 = data1.flatten()
                indices = indices.flatten()

                indptr = np.full(len(t) + 1, len(indices))
                indptr[: len(indices) // len(shift) + 1] = np.arange(0, len(indices) + 1, len(shift))

            else:
                data0 = data0.flatten()
                data1 = data1.flatten()
                indices = indices.flatten()
                indptr = np.arange(0, len(indices) + 1, len(shift))
            bm0 = scipy.sparse.csr_array((data0, indices, indptr), shape=(len(t), n_control_points + 1), copy=False)
            bm0 = bm0[:, :n_control_points]
            bm1 = scipy.sparse.csr_array((data1, indices, indptr), shape=(len(t), n_control_points + 1), copy=False)
            bm1 = bm1[:, :n_control_points]
        else:
            nan_mask = xp.isnan(t)
            if validate_input and bool(xp.any(nan_mask)):
                raise ValueError("t should not contain any NaN values.")

            tval, indices = self._compute_tval_and_indices_xp(t, shift, self.closed, self.M, self.pad, xp, device)
            data = self.basis_function(xp.astype(tval, dtype), derivative=derivative)
            data0 = data[..., 0]
            data1 = data[..., 1]

            # Populate the basis matrices using static-shape operations so that
            # the method can be traced by jax.jit or torch.compile.
            columns = xp.arange(n_control_points, device=device)
            match = indices[:, :, xp.newaxis] == columns[xp.newaxis, xp.newaxis, :]
            zero = xp.zeros((), dtype=data.dtype, device=device)
            bm0 = xp.sum(xp.where(match, data0[:, :, xp.newaxis], zero), axis=1)
            bm1 = xp.sum(xp.where(match, data1[:, :, xp.newaxis], zero), axis=1)

            # A NaN in t gives meaningless indices and weights for its row
            # Overwrite the whole row with NaN.
            bm0 = xp.where(nan_mask[:, xp.newaxis], xp.asarray(xp.nan, dtype=bm0.dtype, device=device), bm0)
            bm1 = xp.where(nan_mask[:, xp.newaxis], xp.asarray(xp.nan, dtype=bm1.dtype, device=device), bm1)
        return bm0, bm1

    def __call__(self, t, derivative=0, validate_input=True):
        """
        Evaluate the spline or one of its derivatives at
        parameter value(s) `t`.

        Parameters
        ----------
        t : array API compatible array or float
            A 1D array or a single float value.
        derivative : int
            Can be 0, 1, 2 for the spline, and its
            first and second derivative respectively.
        validate_input : bool
            If set to True, checks if `t` contains NaN values and raises
            a ValueError if it does. NaN input produces invalid results.
            However, running without validation is provided for JIT compatibilty.
            Default value is True.

        Raises
        ------
        ValueError
            If `t` contains NaN values and `validate_input` is True.
        """
        xp, device = self._get_control_points_and_tangents_xp_and_device()
        t, single_value = self._convert_to_array(t, xp, device)

        bm0, bm1 = self.basis_matrix(t, derivative=derivative, validate_input=validate_input)

        if array_api_compat.is_torch_namespace(xp) and (
            bm0.dtype != self.control_points.dtype or bm1.dtype != self.tangents.dtype
        ):
            # Torch doesn't allow matrix multiplication with mixed dtypes
            # So we do explicit type-promotion
            dtype = xp.result_type(bm0.dtype, self.control_points.dtype, self.tangents.dtype)
            values = xp.astype(bm0, dtype) @ xp.astype(self.control_points, dtype) + xp.astype(bm1, dtype) @ xp.astype(
                self.tangents, dtype
            )
        else:
            values = bm0 @ self.control_points + bm1 @ self.tangents

        if single_value:
            values = values[0]

        return values

    def derivative_wrt_control_points(self, t, derivative=0):
        """
        Computes the partial derivatives of the spline or one of its derivatives
        with respect to the control points.

        For a Hermite spline this returns the basis matrix for the control-point
        component only (the tangent component is handled separately by
        :meth:`splinebox.spline_curves.HermiteSpline.derivative_wrt_tangents`).
        """
        return self.basis_matrix(t, derivative=derivative)[0]

    def derivative_wrt_tangents(self, t, derivative=0):
        """
        Computes the partial derivatives of the spline or one of its derivatives
        with respect to the tangents.

        Returns the basis matrix for the tangent component of a Hermite spline.
        """
        return self.basis_matrix(t, derivative=derivative)[1]

    def derivative_of_norm_squared_wrt_control_points(self, t, derivative=0):
        """
        Computes the partial derivatives of the squared norm with respect to the
        control points.

        For an analytical derivation see :ref:`theory/active_contours:Active contour model`.
        """
        bm = self.derivative_wrt_control_points(t, derivative=derivative)
        if isinstance(bm, scipy.sparse.csr_array):
            bm = bm.todense()
        return 2 * bm[:, :, np.newaxis] * self(t, derivative=derivative)[:, np.newaxis, :]

    def derivative_of_norm_squared_wrt_tangents(self, t, derivative=0):
        """
        Computes the partial derivatives of the squared norm with respect to the
        tangents.
        """
        bm = self.derivative_wrt_tangents(t, derivative=derivative)
        if isinstance(bm, scipy.sparse.csr_array):
            bm = bm.todense()
        return 2 * bm[:, :, np.newaxis] * self(t, derivative=derivative)[:, np.newaxis, :]

    def derivative_of_curvilinear_reparametrisation_energy_wrt_control_points(self, c=None):
        raise NotImplementedError(
            "The derivative of the curvilinear reparametrisation energy with respect to the control points is not implemented for Hermite splines."
        )

    def derivative_of_curvature_energy_wrt_control_points(self):
        raise NotImplementedError(
            "The derivative of the curvature energy with respect to the control points is not implemented for Hermite splines."
        )

    def scale(self, scaling_factor):
        xp, device = self._get_control_points_and_tangents_xp_and_device()
        super().scale(scaling_factor)
        self.tangents = self.tangents * scaling_factor

    def rotate(self, rotation_matrix, centred=True):
        xp, device = self._get_control_points_and_tangents_xp_and_device()

        super().rotate(rotation_matrix, centred=centred)

        if array_api_compat.is_torch_namespace(xp) and rotation_matrix.dtype != self.tangents.dtype:
            dtype = xp.result_type(rotation_matrix.dtype, self.tangents.dtype)
            rotation_matrix = xp.asarray(rotation_matrix, dtype=dtype, device=device)
            self.tangents = xp.asarray(self.tangents, dtype=dtype, device=device)

        self.tangents = xp.einsum("ij,kj->ki", rotation_matrix, self.tangents)

    def _to_dict(self, version):
        dictionary_representation = super()._to_dict(version)
        dictionary_representation["tangents"] = self.tangents.tolist()
        return dictionary_representation


def _prepared_dict_for_constructor(data, xp, dtype, device):
    """
    Helper function that processes the dictionaries loaded from
    json files. It ensures all of the values are valid and prepares
    a dictionary that can be passed to the constructor using `**`.

    Parameters
    ----------
    data : dict
        The dictionary from the json file.
    xp : array_api_compat namespace
        The array library for the control points and tangents.
    dtype : xp.dtype
        The data type for the control points and tangents.
    device : xp.device
        The device on which the array is created.
    """
    if not isinstance(data["version"], int):
        raise ValueError("version has to be an integer.")

    if not isinstance(data["M"], int):
        raise ValueError("M has to be an integer.")

    data["basis_function"] = splinebox.basis_functions.basis_function_from_name(data["basis_function"], M=data["M"])

    data["closed"] = str(data["closed"]).lower()
    true_strings = ["true", "1", "t", "y", "yes"]
    false_strings = ["false", "0", "f", "n", "no"]
    if data["closed"] not in true_strings and data["closed"] not in false_strings:
        raise ValueError(f"closed should be a string that can be interpreted as a boolean not {data['closed']}.")
    data["closed"] = data["closed"] in true_strings

    if "control_points" in data:
        data["control_points"] = xp.asarray(data["control_points"], dtype=dtype, device=device)
    if "tangents" in data:
        data["tangents"] = xp.asarray(data["tangents"], dtype=dtype, device=device)

    # The version of the json file is only required for parsing
    del data["version"]

    return data


def splines_to_json(path, splines, version=1):
    """
    Saves multiple splines in a single json file.

    Parameters
    ----------
    path : str or pathlib.Path
        The path where the json should be saved.
    splines : iterable
        For instance a list of :class:`splinebox.spline_curves.Spline`
        and :class:`splinebox.spline_curves.HermiteSpline` objects.
    version : int
        The version used to produce the json file.

    Examples
    --------
    Create two random splines...

    >>> spline1 = splinebox.Spline(M=5, basis_function=splinebox.B3(), closed=False)
    >>> spline1.control_points = np.random.rand(7, 3)
    >>> spline2 = splinebox.Spline(M=6, basis_function=splinebox.CatmullRom(), closed=True)
    >>> spline2.control_points = np.random.rand(6, 2)

    Next, we save them as a json file.

    >>> splinebox.splines_to_json("splines.json", [spline1, spline2])

    Then we can load them back into Python.

    >>> loaded_splines = splinebox.splines_from_json("splines.json")
    >>> loaded_splines[0] == spline1
    True
    >>> loaded_splines[1] == spline2
    True
    """
    dicts = []

    for spline in splines:
        dicts.append(spline._to_dict(version))

    with open(path, "w") as f:
        json.dump(dicts, f, indent=2)


def splines_from_json(path, xp=array_api_compat.numpy, dtype=None, device=None):
    """
    Loads multiple splines from a json file generated using
    :func:`splinebox.spline_curves.splines_to_json`.

    Parameters
    ----------
    path : str or pathlib.Path
        Path to the json file.
    xp : array_api_compat namespace
        The array library for the control points and tangents.
    dtype : xp.dtype
        The data type for the control points and tangents.
    device : xp.device
        The device on which the array is created.

    Returns
    -------
    splines : list
        A list of :class:`splinebox.spline_curves.Spline` and
        :class:`splinebox.spline_curves.HermiteSpline` objects.

    Examples
    --------
    Create two random splines...

    >>> spline1 = splinebox.Spline(M=5, basis_function=splinebox.B3(), closed=False)
    >>> spline1.control_points = np.random.rand(7, 3)
    >>> spline2 = splinebox.Spline(M=6, basis_function=splinebox.CatmullRom(), closed=True)
    >>> spline2.control_points = np.random.rand(6, 2)

    Next, we save them as a json file.

    >>> splinebox.splines_to_json("splines.json", [spline1, spline2])

    Then we can load them back into Python.

    >>> loaded_splines = splinebox.splines_from_json("splines.json")
    >>> loaded_splines[0] == spline1
    True
    >>> loaded_splines[1] == spline2
    True
    """
    splines = []
    with open(path) as f:
        data = json.load(f)

    if isinstance(data, dict):
        # this is a json file of a single spline
        data = [data]

    for spline_data in data:
        spline_data = _prepared_dict_for_constructor(spline_data, xp, dtype, device)

        if spline_data["basis_function"].multigenerator:
            # This is a basis function for a Hermite spline
            splines.append(HermiteSpline(**spline_data))
        else:
            splines.append(Spline(**spline_data))

    return splines
