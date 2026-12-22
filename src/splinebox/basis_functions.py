"""
This module provides a collection of basis function classes, each designed for constructing a specific type of spline.
The modular design enables users to easily explore different spline types, by swapping the basis function object when creating a spline.

All basis function classes inherit from the base class :class:`splinebox.basis_functions.BasisFunction`.
The base class defines methods such as :code:`__call__`, :code:`filter_periodic`, and :code:`filter_symmetric`.
The latter two methods should be overridden as appropriate in any subclass to ensure they align with the behaviour of the specific basis function.
To enable the :code:`__call__` method, subclasses must implement :code:`_func(t)`, :code:`_derivative_1(t)`, and :code:`_derivative_2(t)`, which correspond to the function itself and its first and second derivatives, respectively.

For more information on implementing a new basis function, see :class:`splinebox.basis_functions.BasisFunction`.

All basis functions are array API compatible and work with NumPy, PyTorch, and JAX arrays.
Basis function evaluations compile their kernels by default (Numba for NumPy, ``torch.compile`` for PyTorch, and ``jax.jit`` for JAX) when ``jit=True``. The filters ``filter_symmetric`` and ``filter_periodic`` default to ``jit=False`` and compile when called with ``jit=True``.
"""

import collections
import contextlib
import inspect
import math
import numbers
import sys
import warnings

import array_api_compat
import array_api_compat.numpy
import numba
import numpy as np


@contextlib.contextmanager
def _torch_compile_recompile_limit(limit=64):
    """
    Context manager that temporarily raises the torch dynamo recompile limit.

    Compiling the filters with torch.compile unrolls their loops statically,
    which means a separate graph is compiled for every combination of input
    shape and basis function parameters (e.g. the pole of the exponential
    basis function depends on ``M``). This can exceed the default recompile
    limit of a single code object, so it is temporarily raised while compiling.
    """
    import torch

    config = torch._dynamo.config
    key = "recompile_limit" if hasattr(config, "recompile_limit") else "cache_size_limit"
    old = getattr(config, key)
    setattr(config, key, max(old, limit))
    try:
        yield
    finally:
        setattr(config, key, old)


def _cached_compiled(fn, key, compile_fn):
    """
    Return a compiled version of ``fn``, caching the compiled wrapper.

    Constructing compiled wrappers, e.g. with ``torch.compile`` or
    ``jax.jit``, is expensive, so each wrapper is constructed only once.
    The wrappers are cached in the ``_compiled_wrapper_cache`` dictionary
    of the owning class. Wrappers compiled for bound methods capture the
    instance they were compiled for, so the cache is keyed by the
    instance's attributes in addition to the function. This allows fresh
    instances with the same state, e.g. a new ``Exponential(5)``, to
    reuse the wrapper compiled for a previous one, while instances with
    different state, e.g. ``Exponential(7)``, get their own wrapper. It
    relies on basis function attributes not being modified after the
    first compiled call, which holds because they are only set in
    ``__init__``. Note that this keeps the first instance with a given
    state alive for the lifetime of the process. Wrappers for plain
    functions are keyed by the function itself. ``key`` identifies the
    compilation configuration and must be distinct for functions that are
    compiled differently, e.g. for different backends.
    """
    if hasattr(fn, "__self__"):
        instance = fn.__self__
        owner = type(instance)
        cache_key = (fn.__func__, key, tuple(sorted(instance.__dict__.items())))
    else:
        parts = fn.__qualname__.split(".")[:-1]  # drop the function name
        owner = sys.modules[fn.__module__]
        for part in parts:
            owner = getattr(owner, part)
        cache_key = (fn, key)
    if cache_key not in owner._compiled_wrapper_cache:
        owner._compiled_wrapper_cache[cache_key] = compile_fn(fn)
    return owner._compiled_wrapper_cache[cache_key]


def _item_set(arr, idx, value, xp):
    """
    Assign ``value`` to ``arr[idx]`` and return the updated array.

    JAX arrays are immutable and do not support in-place item assignment,
    so the assignment is performed functionally using ``arr.at[idx].set``.
    All other backends support in-place assignment directly.
    """
    if array_api_compat.is_jax_namespace(xp):
        return arr.at[idx].set(value)
    arr[idx] = value
    return arr


def _item_add(arr, idx, value, xp):
    """
    Add ``value`` to ``arr[idx]`` and return the updated array.

    JAX arrays are immutable and do not support in-place item assignment,
    so the addition is performed functionally using ``arr.at[idx].add``.
    All other backends support in-place assignment directly.
    """
    if array_api_compat.is_jax_namespace(xp):
        return arr.at[idx].add(value)
    arr[idx] += value
    return arr


class BasisFunction:
    """
    Base class for all basis functions.
    This class should not be used directly, but instead classes for
    specific basis functions should inherit from this class.

    An example of how to implement your own basis function using
    inheriting from this class is given below.

    Parameters
    ----------
    multigenerator : boolean
        Indicates whether the basis function generates
        multiple outputs. This is used to distinguish basis
        functions designed for Hermite splines, which return two
        values instead of one.
    support : float
        The support of the function, i.e. the size of the area
        being mapped to non-zero values.

    Notes
    -----
    Basis functions support array API compatible arrays. The array namespace is inferred
    from the input array, and outputs are returned in the same namespace and on the same
    device. Filtering methods accept a ``jit`` argument, which is ``False`` by default for
    the filters and uses Numba, ``torch.compile``, or ``jax.jit`` depending on the backend.
    Basis function evaluation (``__call__``) compiles by default (``jit=True``).

    Examples
    --------
    This example shows how to implement a new basis function.

    >>> class MyBasis(splinebox.BasisFunction):
    ...     def __init__(self):
    ...         super().__init__(multigenerator=False, support=2)
    ...
    ...     def __str__(self):
    ...         return "MyBasis"
    ...
    ...     def __repr__(self):
    ...         # Change this if your new basis function is not in splinebox.basis_functions
    ...         return "splinebox.basis_functions.MyBasis()"
    ...
    ...     def _func_numba(self, t):
    ...         # Implement your function here
    ...         return val
    ...
    ...     def _derivative_1_numba(self, t):
    ...         # Implement the first derivative of your function here
    ...         return val
    ...
    ...     def _derivative_2_numba(self, t):
    ...         # Implement the second derivative of your function here
    ...         # or raise an error if not differentiable
    ...         raise RuntimeError("MyBasis isn't twice differentiable.")
    ...
    ...     def filter_symmetric(self, s):
    ...         # Implement the function that can turn knots into control points
    ...         # for an open spline
    ...         return s.astype(float)
    ...
    ...     def filter_periodic(self, s):
    ...         # Implement the function that can turn knots into control points
    ...         # for a closed spline
    ...         return s.astype(float)
    """

    _unimplemented_message = "This function is not implemented."
    _compiled_wrapper_cache: dict[tuple, collections.abc.Callable] = {}

    def __init__(self, multigenerator, support):
        self.multigenerator = multigenerator
        self.support = support

    def __str__(self):
        return "BasisFunction"

    def __repr__(self):
        return f"splinebox.basis_functions.BasisFunction(multigenerator={repr(self.multigenerator)}, support={repr(self.support)})"

    def __eq__(self, other):
        return (
            isinstance(other, type(self))
            and other.multigenerator == self.multigenerator
            and other.support == self.support
        )

    def __call__(self, t, derivative=0, jit=True):
        """
        Evaluate the function at position(s) t. You can optionally
        pass derivative=1 or 2 to obtain the respective derivative(s).

        Evaluate the function at position(s) `t`.

        Parameters
        ----------
        t : float or array API compatible array
            The points where the function should be evaluated.
        derivative : [0, 1, 2], default = 0
            Whether to evaluate the function (0) or its first (1)
            or second (2) derivative.

        Returns
        -------
        y : float or array API compatible array
            Values of the function or its first or second derivative
            at position(s) `t`.

        Examples
        --------
        >>> basis_function = splinebox.basis_functions.B1()
        >>> basis_function(0.5)
        0.5

        >>> t = np.array([-0.2, 0.5])
        >>> basis_function(t, derivative=1)
        array([ 1., -1.])
        """
        xp = array_api_compat.numpy if isinstance(t, int | float) else array_api_compat.array_namespace(t)

        # The xp functions can only accept arrays to for single value we use the numba version
        use_numba = (jit and array_api_compat.is_numpy_namespace(xp)) or isinstance(t, numbers.Number)

        # Select the function that should be run
        if derivative == 0:
            func = self._func_numba if use_numba else self._func_xp
        elif derivative == 1:
            func = self._derivative_1_numba if use_numba else self._derivative_1_xp
        elif derivative == 2:
            func = self._derivative_2_numba if use_numba else self._derivative_2_xp
        else:
            raise ValueError(f"derivative has to be 0, 1, or 2 not {derivative}")

        # Decide how to run the function
        if use_numba:
            return func(t)
        elif jit and array_api_compat.is_torch_namespace(xp):
            with _torch_compile_recompile_limit():
                return _cached_compiled(
                    func, "torch", lambda fn: xp.compile(fullgraph=True, dynamic=True, mode="reduce-overhead")(fn)
                )(t, xp)
        elif jit and array_api_compat.is_jax_namespace(xp):
            import jax

            return _cached_compiled(func, "jax", lambda fn: jax.jit(fn, static_argnames=["xp"]))(t, xp)
        else:
            return func(t, xp)

    def _func_numba(self, t):
        raise NotImplementedError(BasisFunction._unimplemented_message)

    def _func_xp(self, t, xp):
        raise NotImplementedError(BasisFunction._unimplemented_message)

    def _derivative_1_numba(self, t):
        raise NotImplementedError(BasisFunction._unimplemented_message)

    def _derivative_1_xp(self, t, xp):
        raise NotImplementedError(BasisFunction._unimplemented_message)

    def _derivative_2_numba(self, t):
        raise NotImplementedError(BasisFunction._unimplemented_message)

    def _derivative_2_xp(self, t, xp):
        raise NotImplementedError(BasisFunction._unimplemented_message)

    def filter_symmetric(self, s, jit=False):
        """
        Returns a filtered version of the input s,
        used to convert knots into control points for an **open spline**.

        Parameters
        ----------
        s : array API compatible array
            An array of knots of shape (n, dim) where n is the number
            of knots and dim is the dimensionality of the codomain, i.e.
            the space in which the curve lives. Note that the knots should
            be padded.

        Returns
        -------
        control_points : array API compatible array
            The control points for the spline passing through the knots provided.

        Examples
        --------
        For interpolating basis functions the filter is the identity.

        >>> knots = np.array([[4, 3], [2, 2], [1, 3]])
        >>> b1 = splinebox.basis_functions.B1()
        >>> b1.filter_symmetric(knots)
        array([[4., 3.],
               [2., 2.],
               [1., 3.]])

        For non-interpolating splines the returned control points are different.

        >>> b3 = splinebox.basis_functions.B3()
        >>> b3.filter_symmetric(knots)
        array([[5.25, 4.  ],
               [1.5 , 1.  ],
               [0.75, 4.  ]])

        We can confirm that the returned control points indeed result in the second knot provided.

        >>> control_points = b3.filter_symmetric(knots)
        >>> b3(-1) * control_points[0] + b3(0) * control_points[1] + b3(1) * control_points[2]
        array([2., 2.])

        To perform the same test for the first and the last knot, padding is required.
        """
        xp = array_api_compat.array_namespace(s)

        if not xp.isdtype(s.dtype, kind="real floating"):
            # Convert to default floating type
            s = xp.astype(s, xp.asarray(1.0).dtype)

        use_numba = jit and array_api_compat.is_numpy_namespace(xp)

        if use_numba:
            result = self._filter_symmetric_numba(s)
        elif jit and array_api_compat.is_torch_namespace(xp):
            with _torch_compile_recompile_limit():
                result = _cached_compiled(
                    self._filter_symmetric_xp,
                    "torch",
                    lambda fn: xp.compile(fullgraph=True, dynamic=False, mode="reduce-overhead")(fn),
                )(s, xp)
        elif jit and array_api_compat.is_jax_namespace(xp):
            import jax

            result = _cached_compiled(self._filter_symmetric_xp, "jax", lambda fn: jax.jit(fn, static_argnames=["xp"]))(
                s, xp
            )
        else:
            result = self._filter_symmetric_xp(s, xp)

        if s.ndim == 1:
            # array_api_compat.torch requires the axis argument for squeeze,
            # so the unit axes are determined explicitly.
            axes = tuple(axis for axis, size in enumerate(result.shape) if size == 1)
            return xp.squeeze(result, axis=axes) if axes else result
        return result

    def _filter_symmetric_numba(self, s):
        raise NotImplementedError(BasisFunction._unimplemented_message)

    def _filter_symmetric_xp(self, s, xp):
        raise NotImplementedError(BasisFunction._unimplemented_message)

    def filter_periodic(self, s, jit=False):
        """
        Returns a filtered version of the input s, used to convert
        knots into control points for a **closed spline**.

        Parameters
        ----------
        s : array API compatible array
            An array of knots of shape (n, dim) where n is the number
            of knots and dim is the dimensionality of the codomain, i.e.
            the space in which the curve lives. Note that the knots should
            be padded.

        Returns
        -------
        control_points : array API compatible array
            The control points for the spline passing through the knots provided.

        Examples
        --------
        For interpolating basis functions the filter is the identity.

        >>> knots = np.array([[4, 3], [2, 2], [1, 3]])
        >>> b1 = splinebox.basis_functions.B1()
        >>> b1.filter_periodic(knots)
        array([[4., 3.],
               [2., 2.],
               [1., 3.]])

        For non-interpolating splines the returned control points are different.

        >>> b3 = splinebox.basis_functions.B3()
        >>> b3.filter_periodic(knots)
        array([[ 5.667,  3.333],
               [ 1.667,  1.333],
               [-0.333,  3.333]])

        We can confirm that the returned control points indeed result in the knots provided.

        >>> control_points = b3.filter_periodic(knots)
        >>> b3(-1) * control_points[0] + b3(0) * control_points[1] + b3(1) * control_points[2]
        array([2., 2.])

        For the other two knots we need to take the periodicity into account.

        >>> b3(-1) * control_points[-1] + b3(0) * control_points[0] + b3(1) * control_points[1]
        array([4., 3.])

        >>> b3(-1) * control_points[1] + b3(0) * control_points[2] + b3(1) * control_points[0]
        array([1., 3.])
        """
        xp = array_api_compat.array_namespace(s)

        if not xp.isdtype(s.dtype, kind="real floating"):
            # Convert to default floating type
            s = xp.astype(s, xp.asarray(1.0).dtype)

        use_numba = jit and array_api_compat.is_numpy_namespace(xp)

        if use_numba:
            result = self._filter_periodic_numba(s)
        elif jit and array_api_compat.is_torch_namespace(xp):
            with _torch_compile_recompile_limit():
                result = _cached_compiled(
                    self._filter_periodic_xp,
                    "torch",
                    lambda fn: xp.compile(fullgraph=True, dynamic=False, mode="reduce-overhead")(fn),
                )(s, xp)
        elif jit and array_api_compat.is_jax_namespace(xp):
            import jax

            result = _cached_compiled(self._filter_periodic_xp, "jax", lambda fn: jax.jit(fn, static_argnames=["xp"]))(
                s, xp
            )
        else:
            result = self._filter_periodic_xp(s, xp)

        if s.ndim == 1:
            # array_api_compat.torch requires the axis argument for squeeze,
            # so the unit axes are determined explicitly.
            axes = tuple(axis for axis, size in enumerate(result.shape) if size == 1)
            return xp.squeeze(result, axis=axes) if axes else result
        return result

    def _filter_periodic_numba(self, s):
        raise NotImplementedError(BasisFunction._unimplemented_message)

    def _filter_periodic_xp(self, s, xp):
        raise NotImplementedError(BasisFunction._unimplemented_message)

    def refinement_mask(self):
        """
        This function is needed for local refinement (see [Badoual2016]_).
        Basis splines with the 'local refinement property' can be expressed as a
        linear combination of themselves. This is useful when you iteratively want
        to refine your spline with additional knots in a given interval.
        This creates a non-uniform spline, which is not supported by splinebox.
        We keep it here in case we ever decide to support non-uniform splines in the
        future.
        """
        raise NotImplementedError(BasisFunction._unimplemented_message)


class B1(BasisFunction):
    r"""
    Basis function for a linear (:math:`1^{\text{st}}` order) polynomial basis spline.

    For a detailed theoretical description -- including the equation and
    a plot of the function -- refer to the :ref:`theory/polynomial:Polynomial basis (B-spline)`
    section in the documentation.

    The constructor does not require any arguments.

    Examples
    --------

    >>> import splinebox
    >>> import numpy as np
    >>> import matplotlib.pyplot as plt

    Create a basis function object:

    >>> basis_function = splinebox.basis_functions.B1()

    Evaluate the basis function at a single position:

    >>> basis_function(0.5)
    0.5

    Evaluate the basis function at multiple positions simultaneously:

    >>> t = np.array([-0.2, 0, 0.5])
    >>> basis_function(t)
    array([0.8, 1. , 0.5])

    Compute the first derivative of the basis function at multiple positions:

    >>> basis_function(t, derivative=1)
    array([ 1., nan, -1.])

    >>> t = np.linspace(-1.4, 1.4, 500)
    >>> plt.plot(t, basis_function(t))  # doctest: +SKIP
    >>> plt.show()  # doctest: +SKIP
    """

    def __init__(self):
        super().__init__(False, 2)

    def __str__(self):
        return "B1"

    def __repr__(self):
        return "splinebox.basis_functions.B1()"

    @staticmethod
    @numba.vectorize([numba.float32(numba.float32), numba.float64(numba.float64)], nopython=True, cache=True)
    def _func_numba(t):  # pragma: no cover
        val = 0
        if abs(t) >= 0 and abs(t) < 1:
            val = 1 - abs(t)
        return val

    @staticmethod
    def _func_xp(t, xp):  # pragma: no cover
        return xp.where(
            xp.abs(t) < 1,
            1.0 - xp.abs(t),
            0.0,
        )

    @staticmethod
    @numba.vectorize([numba.float32(numba.float32), numba.float64(numba.float64)], nopython=True, cache=True)
    def _derivative_1_numba(t):  # pragma: no cover
        val = 0
        if t > -1 and t < 0:
            val = 1
        elif t > 0 and t < 1:
            val = -1
        elif t == 0 or t == -1 or t == 1:
            val = np.nan
        return val

    @staticmethod
    def _derivative_1_xp(t, xp):  # pragma: no cover
        abs_t = xp.abs(t)
        result = -xp.sign(t)
        result = xp.where((t == 0) | (abs_t == 1), xp.nan, result)
        return xp.where(abs_t > 1, 0.0, result)

    @staticmethod
    @numba.vectorize([numba.float32(numba.float32), numba.float64(numba.float64)], nopython=True, cache=True)
    def _derivative_2_numba(t):
        return np.nan if t in (-1, 0, 1) else 0

    @staticmethod
    def _derivative_2_xp(t, xp):
        return xp.where((t == -1) | (t == 0) | (t == 1), xp.nan, xp.asarray(0.0, dtype=t.dtype))

    @staticmethod
    def _filter_symmetric_numba(s):
        return s

    @staticmethod
    def _filter_symmetric_xp(s, xp):
        return s

    @staticmethod
    def _filter_periodic_numba(s):
        return s

    @staticmethod
    def _filter_periodic_xp(s, xp):
        return s

    def refinement_mask(self):
        order = int(self.support)
        mask = np.zeros(order + 1)
        _multinomial(order, 2, np.zeros(2, dtype=int), 0, 2, order, mask)
        return mask


class B2(BasisFunction):
    r"""
    Basis function for a quadratic (:math:`2^{\text{nd}}` order) polynomial basis spline.

    For a detailed theoretical description -- including the equation and
    a plot of the function -- refer to the :ref:`theory/polynomial:Polynomial basis (B-spline)`
    section in the documentation.

    The constructor does not require any arguments.

    Examples
    --------

    >>> import splinebox
    >>> import numpy as np
    >>> import matplotlib.pyplot as plt

    Create a basis function object:

    >>> basis_function = splinebox.basis_functions.B2()

    Evaluate the basis function at a single position:

    >>> basis_function(0.5)
    0.5

    Evaluate the basis function at multiple positions simultaneously:

    >>> t = np.array([-0.2, 0, 0.5])
    >>> basis_function(t)
    array([0.71, 0.75, 0.5 ])

    Compute the first derivative of the basis function at multiple positions:

    >>> basis_function(t, derivative=1)
    array([ 0.4, -0. , -1. ])

    >>> t = np.linspace(-2.1, 2.1, 500)
    >>> plt.plot(t, basis_function(t))  # doctest: +SKIP
    >>> plt.show()  # doctest: +SKIP
    """

    def __init__(self):
        super().__init__(False, 3)

    def __str__(self):
        return "B2"

    def __repr__(self):
        return "splinebox.basis_functions.B2()"

    @staticmethod
    @numba.vectorize([numba.float32(numba.float32), numba.float64(numba.float64)], nopython=True, cache=True)
    def _func_numba(t):  # pragma: no cover
        val = 0
        if t >= -1.5 and t <= -0.5:
            val = 0.5 * (t**2) + 1.5 * t + 1.125
        elif t > -0.5 and t <= 0.5:
            val = -t * t + 0.75
        elif t > 0.5 and t <= 1.5:
            val = 0.5 * (t**2) - 1.5 * t + 1.125
        return val

    @staticmethod
    @numba.vectorize([numba.float32(numba.float32), numba.float64(numba.float64)], nopython=True, cache=True)
    def _derivative_1_numba(t):  # pragma: no cover
        val = 0
        if t >= -1.5 and t <= -0.5:
            val = t + 1.5
        elif t > -0.5 and t <= 0.5:
            val = -2 * t
        elif t > 0.5 and t <= 1.5:
            val = t - 1.5
        return val

    @staticmethod
    @numba.vectorize([numba.float32(numba.float32), numba.float64(numba.float64)], nopython=True, cache=True)
    def _derivative_2_numba(t):  # pragma: no cover
        val = np.nan
        if t < -1.5:
            val = 0
        elif t > -1.5 and t < -0.5:
            val = 1
        elif t > -0.5 and t < 0.5:
            val = -2
        elif t > 0.5 and t < 1.5:
            val = 1
        elif t > 1.5:
            val = 0
        return val

    @staticmethod
    def _func_xp(t, xp):  # pragma: no cover
        return xp.where(
            (t >= -1.5) & (t <= -0.5),
            0.5 * (t**2) + 1.5 * t + 1.125,
            xp.where(
                (t > -0.5) & (t <= 0.5),
                -t * t + 0.75,
                xp.where(
                    (t > 0.5) & (t <= 1.5),
                    0.5 * (t**2) - 1.5 * t + 1.125,
                    0.0,
                ),
            ),
        )

    @staticmethod
    def _derivative_1_xp(t, xp):  # pragma: no cover
        return xp.where(
            (t >= -1.5) & (t <= -0.5),
            t + 1.5,
            xp.where(
                (t > -0.5) & (t <= 0.5),
                -2 * t,
                xp.where(
                    (t > 0.5) & (t <= 1.5),
                    t - 1.5,
                    0.0,
                ),
            ),
        )

    @staticmethod
    def _derivative_2_xp(t, xp):  # pragma: no cover
        return xp.where(
            t < -1.5,
            0.0,
            xp.where(
                (t > -1.5) & (t < -0.5),
                1.0,
                xp.where(
                    (t > -0.5) & (t < 0.5),
                    -2.0,
                    xp.where(
                        (t > 0.5) & (t < 1.5),
                        1.0,
                        xp.where(
                            t > 1.5,
                            xp.asarray(0.0, dtype=t.dtype),
                            xp.nan,
                        ),
                    ),
                ),
            ),
        )

    def refinement_mask(self):
        order = int(self.support)
        mask = np.zeros(order + 1)
        _multinomial(order, 2, np.zeros(2, dtype=int), 0, 2, order, mask)
        return mask


class B3(BasisFunction):
    r"""
    Basis function for a cubic (:math:`3^{\text{rd}}` order) polynomial basis spline.

    For a detailed theoretical description -- including the equation and
    a plot of the function -- refer to the :ref:`theory/polynomial:Polynomial basis (B-spline)`
    section in the documentation.

    The constructor does not require any arguments.

    Examples
    --------

    >>> import splinebox
    >>> import numpy as np
    >>> import matplotlib.pyplot as plt

    Create a basis function object:

    >>> basis_function = splinebox.basis_functions.B3()

    Evaluate the basis function at a single position:

    >>> basis_function(0.5)
    0.47916666666666663

    Evaluate the basis function at multiple positions simultaneously:

    >>> t = np.array([-0.2, 0, 0.5])
    >>> basis_function(t)
    array([0.631, 0.667, 0.479])

    Compute the first derivative of the basis function at multiple positions:

    >>> basis_function(t, derivative=1)
    array([ 0.34 ,  0.   , -0.625])

    >>> t = np.linspace(-2.1, 2.1, 500)
    >>> plt.plot(t, basis_function(t))  # doctest: +SKIP
    >>> plt.show()  # doctest: +SKIP
    """

    def __init__(self):
        super().__init__(False, 4)

    def __str__(self):
        return "B3"

    def __repr__(self):
        return "splinebox.basis_functions.B3()"

    @staticmethod
    @numba.vectorize([numba.float32(numba.float32), numba.float64(numba.float64)], nopython=True, cache=True)
    def _func_numba(t):  # pragma: no cover
        val = 0
        if abs(t) >= 0 and abs(t) < 1:
            val = 2 / 3 - (abs(t) ** 2) + (abs(t) ** 3) / 2
        elif abs(t) >= 1 and abs(t) <= 2:
            val = ((2 - abs(t)) ** 3) / 6
        return val

    @staticmethod
    @numba.vectorize([numba.float32(numba.float32), numba.float64(numba.float64)], nopython=True, cache=True)
    def _derivative_1_numba(t):  # pragma: no cover
        val = 0
        if t >= 0 and t < 1:
            val = -2 * t + 1.5 * t * t
        elif t > -1 and t < 0:
            val = -2 * t - 1.5 * t * t
        elif t >= 1 and t <= 2:
            val = -0.5 * ((2 - t) ** 2)
        elif t >= -2 and t <= -1:
            val = 0.5 * ((2 + t) ** 2)
        return val

    @staticmethod
    @numba.vectorize([numba.float32(numba.float32), numba.float64(numba.float64)], nopython=True, cache=True)
    def _derivative_2_numba(t):  # pragma: no cover
        val = 0
        if t >= 0 and t < 1:
            val = -2 + 3 * t
        elif t > -1 and t < 0:
            val = -2 - 3 * t
        elif t >= 1 and t <= 2:
            val = 2 - t
        elif t >= -2 and t <= -1:
            val = 2 + t
        return val

    @staticmethod
    def _func_xp(t, xp):  # pragma: no cover
        abs_t = xp.abs(t)
        return xp.where(
            abs_t < 1,
            2 / 3 - (abs_t**2) + (abs_t**3) / 2,
            xp.where(
                (abs_t >= 1) & (abs_t <= 2),
                ((2 - abs_t) ** 3) / 6,
                0.0,
            ),
        )

    @staticmethod
    def _derivative_1_xp(t, xp):  # pragma: no cover
        return xp.where(
            (t >= 0) & (t < 1),
            -2 * t + 1.5 * t * t,
            xp.where(
                (t > -1) & (t < 0),
                -2 * t - 1.5 * t * t,
                xp.where(
                    (t >= 1) & (t <= 2),
                    -0.5 * ((2 - t) ** 2),
                    xp.where(
                        (t >= -2) & (t <= -1),
                        0.5 * ((2 + t) ** 2),
                        0.0,
                    ),
                ),
            ),
        )

    @staticmethod
    def _derivative_2_xp(t, xp):  # pragma: no cover
        return xp.where(
            (t >= 0) & (t < 1),
            -2 + 3 * t,
            xp.where(
                (t > -1) & (t < 0),
                -2 - 3 * t,
                xp.where(
                    (t >= 1) & (t <= 2),
                    2 - t,
                    xp.where(
                        (t >= -2) & (t <= -1),
                        2 + t,
                        0.0,
                    ),
                ),
            ),
        )

    @staticmethod
    @numba.jit(nopython=True, nogil=True, cache=True)
    def _filter_symmetric_numba(s):  # pragma: no cover
        M = len(s)
        pole = -2 + np.sqrt(3)

        ndim = 1 if s.ndim == 1 else s.shape[1]

        cp = np.zeros((M, ndim), dtype=s.dtype)
        eps = 1e-8
        k0 = min(((2 * M) - 2, int(np.ceil(np.log(eps) / np.log(np.abs(pole))))))
        for k in np.arange(k0):
            m = k % (2 * M - 2)
            val = s[2 * M - 2 - m] if m >= M else s[m]
            cp[0] += val * (pole**m)
        cp[0] *= 1 / (1 - (pole ** (2 * M - 2)))

        for k in np.arange(1, M):
            cp[k] = s[k] + pole * cp[k - 1]

        cm = np.zeros((M, ndim), dtype=s.dtype)
        cm[M - 1] = cp[M - 1] + (pole * cp[M - 2])
        cm[M - 1] *= pole / ((pole**2) - 1)

        for k in np.arange(M - 2, -1, -1):
            cm[k] = pole * (cm[k + 1] - cp[k])

        c = cm * 6

        shape = c.shape
        c = c.flatten()
        c[np.abs(c) < eps] = 0
        c = c.reshape(shape)
        return c

    @staticmethod
    def _filter_symmetric_xp(s, xp):  # pragma: no cover
        M = len(s)
        pole = -2 + math.sqrt(3)

        ndim = 1 if s.ndim == 1 else s.shape[1]

        dtype = xp.asarray(1.0).dtype if xp.isdtype(s.dtype, kind="integral") else s.dtype
        device = s.device if hasattr(s, "device") else None
        cp = xp.zeros((M, ndim), dtype=dtype, device=device)
        eps = 1e-8
        k0 = min(((2 * M) - 2, int(math.ceil(math.log(eps) / math.log(abs(pole))))))
        for k in range(k0):
            m = k % (2 * M - 2)
            val = s[2 * M - 2 - m] if m >= M else s[m]
            cp = _item_add(cp, 0, val * (pole**m), xp)
        cp = _item_set(cp, 0, cp[0] * (1 / (1 - (pole ** (2 * M - 2)))), xp)

        for k in range(1, M):
            cp = _item_set(cp, k, s[k] + pole * cp[k - 1], xp)

        cm = xp.zeros((M, ndim), dtype=dtype, device=device)
        cm = _item_set(cm, M - 1, cp[M - 1] + (pole * cp[M - 2]), xp)
        cm = _item_set(cm, M - 1, cm[M - 1] * (pole / ((pole**2) - 1)), xp)

        for k in range(M - 2, -1, -1):
            cm = _item_set(cm, k, pole * (cm[k + 1] - cp[k]), xp)

        c = cm * 6

        return xp.where(xp.abs(c) < eps, 0, c)

    @staticmethod
    @numba.jit(nopython=True, nogil=True, cache=True)
    def _filter_periodic_numba(s):  # pragma: no cover
        M = len(s)
        pole = -2 + np.sqrt(3)

        ndim = 1 if s.ndim == 1 else s.shape[1]

        cp = np.zeros((M, ndim), dtype=s.dtype)
        for k in range(M):
            cp[0] += s[(M - k) % M] * (pole**k)
        cp[0] *= 1 / (1 - (pole**M))

        for k in range(1, M):
            cp[k] = s[k] + pole * cp[k - 1]

        cm = np.zeros((M, ndim), dtype=s.dtype)
        for k in range(M):
            cm[M - 1] += (pole**k) * cp[k]
        cm[M - 1] *= pole / (1 - (pole**M))
        cm[M - 1] += cp[M - 1]
        cm[M - 1] *= -pole

        for k in range(M - 2, -1, -1):
            cm[k] = pole * (cm[k + 1] - cp[k])

        c = cm * 6

        eps = 1e-8
        shape = c.shape
        c = c.flatten()
        c[np.abs(c) < eps] = 0
        c = c.reshape(shape)
        return c

    @staticmethod
    def _filter_periodic_xp(s, xp):  # pragma: no cover
        M = len(s)
        pole = -2 + math.sqrt(3)

        ndim = 1 if s.ndim == 1 else s.shape[1]

        dtype = xp.asarray(1.0).dtype if xp.isdtype(s.dtype, kind="integral") else s.dtype
        device = s.device if hasattr(s, "device") else None
        cp = xp.zeros((M, ndim), dtype=dtype, device=device)
        for k in range(M):
            cp = _item_add(cp, 0, s[(M - k) % M] * (pole**k), xp)
        cp = _item_set(cp, 0, cp[0] * (1 / (1 - (pole**M))), xp)

        for k in range(1, M):
            cp = _item_set(cp, k, s[k] + pole * cp[k - 1], xp)

        cm = xp.zeros((M, ndim), dtype=dtype, device=device)
        for k in range(M):
            cm = _item_add(cm, M - 1, (pole**k) * cp[k], xp)
        cm = _item_set(cm, M - 1, cm[M - 1] * (pole / (1 - (pole**M))), xp)
        cm = _item_add(cm, M - 1, cp[M - 1], xp)
        cm = _item_set(cm, M - 1, cm[M - 1] * -pole, xp)

        for k in range(M - 2, -1, -1):
            cm = _item_set(cm, k, pole * (cm[k + 1] - cp[k]), xp)

        c = cm * 6

        eps = 1e-8
        return xp.where(xp.abs(c) < eps, 0, c)

    def refinement_mask(self):
        order = int(self.support)
        mask = np.zeros(order + 1)
        _multinomial(order, 2, np.zeros(2, dtype=int), 0, 2, order, mask)
        return mask


class Exponential(BasisFunction):
    r"""
    Basis function for an exponential spline.

    For a detailed theoretical description -- including the equation and
    a plot of the function -- refer to the :ref:`theory/exponential:Exponential basis`
    section in the documentation.

    The constructor requires `M`, the number of knots in the spline, as an argument.

    Examples
    --------

    >>> import splinebox
    >>> import numpy as np
    >>> import matplotlib.pyplot as plt

    Create a basis function object:

    >>> basis_function = splinebox.basis_functions.Exponential(M=5)

    Evaluate the basis function at a single position:

    >>> basis_function(0.5)
    0.5

    Evaluate the basis function at multiple positions simultaneously:

    >>> t = np.array([-0.2, 0, 0.5])
    >>> basis_function(t)
    array([0.687, 0.724, 0.5  ])

    Compute the first derivative of the basis function at multiple positions:

    >>> basis_function(t, derivative=1)
    array([ 0.366,  0.   , -0.865])

    >>> t = np.linspace(-2.1, 2.1, 500)
    >>> plt.plot(t, basis_function(t))  # doctest: +SKIP
    >>> plt.show()  # doctest: +SKIP
    """

    def __init__(self, M):
        super().__init__(False, 3)
        self.M = M

    def __str__(self):
        return "Exponential"

    def __repr__(self):
        return f"splinebox.basis_functions.Exponential(M={repr(self.M)})"

    def __eq__(self, other):
        return isinstance(other, type(self)) and other.M == self.M

    def _func_numba(self, t):
        return self.__func_numba(t, self.support / 2, self.M)

    @staticmethod
    @numba.vectorize(
        [
            numba.float32(numba.float32, numba.float32, numba.float32),
            numba.float64(numba.float64, numba.float64, numba.float64),
        ],
        nopython=True,
        cache=True,
    )
    def __func_numba(t, half_support, M):  # pragma: no cover
        t += half_support

        alpha = np.pi / M
        L = 1 / (4 * np.sin(alpha) ** 2)

        val = 0
        if t >= 0 and t < 1:
            val = 2 * np.sin(alpha * t) ** 2
        elif t >= 1 and t < 2:
            val = np.cos(2 * alpha * (t - 2)) + np.cos(2 * alpha * (t - 1)) - 2 * np.cos(2 * alpha)
        elif t >= 2 and t <= 3:
            val = 2 * np.sin(alpha * (t - 3)) ** 2

        return L * val

    def _derivative_1_numba(self, t):
        return self.__derivative_1_numba(t, self.support / 2, self.M)

    @staticmethod
    @numba.vectorize(
        [
            numba.float32(numba.float32, numba.float32, numba.float32),
            numba.float64(numba.float64, numba.float64, numba.float64),
        ],
        nopython=True,
        cache=True,
    )
    def __derivative_1_numba(t, half_support, M):  # pragma: no cover
        t += half_support

        alpha = np.pi / M
        L = 1 / (4 * np.sin(alpha) ** 2)

        val = 0
        if t >= 0 and t <= 1:
            val = 4 * alpha * np.sin(alpha * t) * np.cos(alpha * t)
        elif t > 1 and t <= 2:
            val = 2 * alpha * (np.sin(2 * alpha * (2 - t)) + np.sin(2 * alpha * (1 - t)))
        elif t > 2 and t <= 3:
            val = 4 * alpha * np.sin(alpha * (t - 3)) * np.cos(alpha * (t - 3))

        return L * val

    def _derivative_2_numba(self, t):
        return self.__derivative_2_numba(t, self.support / 2, self.M)

    @staticmethod
    @numba.vectorize(
        [
            numba.float32(numba.float32, numba.float32, numba.float32),
            numba.float64(numba.float64, numba.float64, numba.float64),
        ],
        nopython=True,
        cache=True,
    )
    def __derivative_2_numba(t, half_support, M):  # pragma: no cover
        t += half_support

        alpha = np.pi / M
        L = 1 / (4 * np.sin(alpha) ** 2)

        val = np.nan
        if t < 0:
            val = 0
        elif t > 0 and t < 1:
            val = 4 * alpha**2 * (np.cos(alpha * t) ** 2 - np.sin(alpha * t) ** 2)
        elif t > 1 and t < 2:
            val = -4 * alpha**2 * (np.cos(2 * alpha * (2 - t)) + np.cos(2 * alpha * (1 - t)))
        elif t > 2 and t < 3:
            val = 4 * alpha**2 * (np.cos(alpha * (t - 3)) ** 2 - np.sin(alpha * (t - 3)) ** 2)
        elif t > 3:
            val = 0

        return L * val

    def _func_xp(self, t, xp):  # pragma: no cover
        half_support = self.support / 2
        t = t + half_support

        alpha = xp.pi / self.M
        dtype = xp.asarray(1.0).dtype if xp.isdtype(t.dtype, kind="integral") else t.dtype
        device = t.device if hasattr(t, "device") else None
        alpha = xp.asarray(alpha, dtype=dtype, device=device)
        L = 1 / (4 * xp.sin(alpha) ** 2)

        val = xp.where(
            (t >= 0) & (t < 1),
            2 * xp.sin(alpha * t) ** 2,
            xp.where(
                (t >= 1) & (t < 2),
                xp.cos(2 * alpha * (t - 2)) + xp.cos(2 * alpha * (t - 1)) - 2 * xp.cos(2 * alpha),
                xp.where(
                    (t >= 2) & (t <= 3),
                    2 * xp.sin(alpha * (t - 3)) ** 2,
                    0.0,
                ),
            ),
        )
        return L * val

    def _derivative_1_xp(self, t, xp):  # pragma: no cover
        half_support = self.support / 2
        t = t + half_support

        alpha = xp.pi / self.M
        dtype = xp.asarray(1.0).dtype if xp.isdtype(t.dtype, kind="integral") else t.dtype
        device = t.device if hasattr(t, "device") else None
        alpha = xp.asarray(alpha, dtype=dtype, device=device)
        L = 1 / (4 * xp.sin(alpha) ** 2)

        val = xp.where(
            (t >= 0) & (t <= 1),
            4 * alpha * xp.sin(alpha * t) * xp.cos(alpha * t),
            xp.where(
                (t > 1) & (t <= 2),
                2 * alpha * (xp.sin(2 * alpha * (2 - t)) + xp.sin(2 * alpha * (1 - t))),
                xp.where(
                    (t > 2) & (t <= 3),
                    4 * alpha * xp.sin(alpha * (t - 3)) * xp.cos(alpha * (t - 3)),
                    0.0,
                ),
            ),
        )
        return L * val

    def _derivative_2_xp(self, t, xp):  # pragma: no cover
        half_support = self.support / 2
        t = t + half_support

        alpha = xp.pi / self.M
        dtype = xp.asarray(1.0).dtype if xp.isdtype(t.dtype, kind="integral") else t.dtype
        device = t.device if hasattr(t, "device") else None
        alpha = xp.asarray(alpha, dtype=dtype, device=device)
        L = 1 / (4 * xp.sin(alpha) ** 2)

        val = xp.where(
            t < 0,
            0.0,
            xp.where(
                (t > 0) & (t < 1),
                4 * alpha**2 * (xp.cos(alpha * t) ** 2 - xp.sin(alpha * t) ** 2),
                xp.where(
                    (t > 1) & (t < 2),
                    -4 * alpha**2 * (xp.cos(2 * alpha * (2 - t)) + xp.cos(2 * alpha * (1 - t))),
                    xp.where(
                        (t > 2) & (t < 3),
                        4 * alpha**2 * (xp.cos(alpha * (t - 3)) ** 2 - xp.sin(alpha * (t - 3)) ** 2),
                        xp.where(
                            t > 3,
                            0.0,
                            xp.asarray(xp.nan, dtype=t.dtype),
                        ),
                    ),
                ),
            ),
        )
        return L * val

    def _filter_symmetric_numba(self, s):
        M = len(s)
        b0 = self._func_numba(np.array([0], dtype=s.dtype))
        b1 = self._func_numba(np.array([1], dtype=s.dtype))
        return self.__filter_symmetric_numba(s, M, b0, b1)

    @staticmethod
    @numba.jit(nopython=True, nogil=True, cache=True)
    def __filter_symmetric_numba(s, M, b0, b1):  # pragma: no cover
        ndim = 1 if s.ndim == 1 else s.shape[1]
        pole = (-b0 + np.sqrt(2 * b0 - 1)) / (1 - b0)

        cp = np.zeros((M, ndim), dtype=s.dtype)
        eps = 1e-8
        k0 = min(
            (
                (2 * M) - 2,
                int(np.ceil(np.log(eps) / np.log(np.abs(pole[0])))),
            )
        )
        for k in np.arange(k0):
            m = k % (2 * M - 2)
            val = s[2 * M - 2 - m] if m >= M else s[m]
            cp[0] += val * (pole**m)
        cp[0] *= 1 / (1 - (pole ** (2 * M - 2)))

        for k in range(1, M):
            cp[k] = s[k] + pole * cp[k - 1]

        cm = np.zeros((M, ndim), dtype=s.dtype)
        cm[M - 1] = cp[M - 1] + (pole * cp[M - 2])
        cm[M - 1] *= pole / ((pole * pole) - 1)
        for k in range(M - 2, -1, -1):
            cm[k] = pole * (cm[k + 1] - cp[k])

        c = cm / b1
        shape = c.shape
        c = c.flatten()
        c[np.abs(c) < eps] = 0
        c = c.reshape(shape)
        return c

    @staticmethod
    def __b0_b1(M):
        """
        The values of the basis function at 0 and 1, computed with pure python
        math so that the result can be compiled (e.g. with torch.compile).
        """
        alpha = math.pi / M
        L = 1 / (4 * math.sin(alpha) ** 2)
        b0 = L * (2 * math.cos(alpha) - 2 * math.cos(2 * alpha))
        b1 = 2 * L * math.sin(alpha / 2) ** 2
        return b0, b1

    def _filter_symmetric_xp(self, s, xp):  # pragma: no cover
        M = len(s)
        b0, b1 = self.__b0_b1(self.M)
        pole = (-b0 + math.sqrt(2 * b0 - 1)) / (1 - b0)

        ndim = 1 if s.ndim == 1 else s.shape[1]

        dtype = xp.asarray(1.0).dtype if xp.isdtype(s.dtype, kind="integral") else s.dtype
        device = s.device if hasattr(s, "device") else None
        cp = xp.zeros((M, ndim), dtype=dtype, device=device)
        eps = 1e-8
        k0 = min(((2 * M) - 2, int(math.ceil(math.log(eps) / math.log(abs(pole))))))
        for k in range(k0):
            m = k % (2 * M - 2)
            val = s[2 * M - 2 - m] if m >= M else s[m]
            cp = _item_add(cp, 0, val * (pole**m), xp)
        cp = _item_set(cp, 0, cp[0] * (1 / (1 - (pole ** (2 * M - 2)))), xp)

        for k in range(1, M):
            cp = _item_set(cp, k, s[k] + pole * cp[k - 1], xp)

        cm = xp.zeros((M, ndim), dtype=dtype, device=device)
        cm = _item_set(cm, M - 1, cp[M - 1] + (pole * cp[M - 2]), xp)
        cm = _item_set(cm, M - 1, cm[M - 1] * (pole / ((pole * pole) - 1)), xp)

        for k in range(M - 2, -1, -1):
            cm = _item_set(cm, k, pole * (cm[k + 1] - cp[k]), xp)

        c = cm / b1

        return xp.where(xp.abs(c) < eps, 0, c)

    def _filter_periodic_numba(self, s):
        M = len(s)
        b0 = self._func_numba(0)
        return self.__filter_periodic_numba(s, M, b0)

    @staticmethod
    @numba.jit(nopython=True, nogil=True, cache=True)
    def __filter_periodic_numba(s, M, b0):  # pragma: no cover
        ndim = 1 if s.ndim == 1 else s.shape[1]

        pole = (-b0 + np.sqrt(2 * b0 - 1)) / (1 - b0)

        cp = np.zeros((M, ndim), dtype=s.dtype)
        cp[0] = s[0]
        for k in range(1, M):
            cp[0] += s[k] * (pole ** (M - k))
        cp[0] *= 1 / (1 - (pole**M))

        for k in range(1, M):
            cp[k] = s[k] + (pole * cp[k - 1])

        cm = np.zeros((M, ndim), dtype=s.dtype)
        cm[M - 1] = cp[M - 1]
        for k in range(M - 1):
            cm[M - 1] += cp[k] * (pole ** (k + 1))
        cm[M - 1] *= 1 / (1 - (pole**M))
        cm[M - 1] *= (1 - pole) ** 2

        for k in range(M - 2, -1, -1):
            cm[k] = (pole * cm[k + 1]) + (((1 - pole) ** 2) * cp[k])

        c = cm

        eps = 1e-8
        shape = c.shape
        c = c.flatten()
        c[np.abs(c) < eps] = 0
        c = c.reshape(shape)
        return c

    def _filter_periodic_xp(self, s, xp):  # pragma: no cover
        M = len(s)
        b0, _ = self.__b0_b1(self.M)
        pole = (-b0 + math.sqrt(2 * b0 - 1)) / (1 - b0)

        ndim = 1 if s.ndim == 1 else s.shape[1]

        dtype = xp.asarray(1.0).dtype if xp.isdtype(s.dtype, kind="integral") else s.dtype
        device = s.device if hasattr(s, "device") else None
        cp = xp.zeros((M, ndim), dtype=dtype, device=device)
        cp = _item_set(cp, 0, s[0], xp)
        for k in range(1, M):
            cp = _item_add(cp, 0, s[k] * (pole ** (M - k)), xp)
        cp = _item_set(cp, 0, cp[0] * (1 / (1 - (pole**M))), xp)

        for k in range(1, M):
            cp = _item_set(cp, k, s[k] + (pole * cp[k - 1]), xp)

        cm = xp.zeros((M, ndim), dtype=dtype, device=device)
        cm = _item_set(cm, M - 1, cp[M - 1], xp)
        for k in range(M - 1):
            cm = _item_add(cm, M - 1, cp[k] * (pole ** (k + 1)), xp)
        cm = _item_set(cm, M - 1, cm[M - 1] * (1 / (1 - (pole**M))), xp)
        cm = _item_set(cm, M - 1, cm[M - 1] * ((1 - pole) ** 2), xp)

        for k in range(M - 2, -1, -1):
            cm = _item_set(cm, k, (pole * cm[k + 1]) + (((1 - pole) ** 2) * cp[k]), xp)

        c = cm

        eps = 1e-8
        return xp.where(xp.abs(c) < eps, 0, c)

    def refinement_mask(self):
        """
        TODO: This fails the tests. They are set to
        xfail for now but this should be checked at some point.
        """
        warnings.warn(
            "The refinement_mask method of Exponential currently fails our test. This has to be investigated. Double check your results when using it.",
            stacklevel=2,
        )
        order = int(self.support)
        mask = np.zeros(order + 1)

        denominator = 2 ** (order - 1)
        mask[0] = 1 / denominator
        mask[1] = (2 * np.cos(np.pi / self.M) + 1) / denominator
        mask[2] = mask[1]
        mask[3] = 1 / denominator

        return mask


class CatmullRom(BasisFunction):
    r"""
    Basis function for a Catmull Rom spline.

    For a detailed theoretical description -- including the equation and
    a plot of the function -- refer to the :ref:`theory/catmullrom:Catmull Rom basis`
    section in the documentation.

    The constructor does not require any arguments.

    Examples
    --------

    >>> import splinebox
    >>> import numpy as np
    >>> import matplotlib.pyplot as plt

    Create a basis function object:

    >>> basis_function = splinebox.basis_functions.CatmullRom()

    Evaluate the basis function at a single position:

    >>> basis_function(0.5)
    0.5625

    Evaluate the basis function at multiple positions simultaneously:

    >>> t = np.array([-0.2, 0, 0.5])
    >>> basis_function(t)
    array([0.912, 1.   , 0.562])

    Compute the first derivative of the basis function at multiple positions:

    >>> basis_function(t, derivative=1)
    array([ 0.82 , -0.   , -1.375])

    >>> t = np.linspace(-2.1, 2.1, 500)
    >>> plt.plot(t, basis_function(t))  # doctest: +SKIP
    >>> plt.show()  # doctest: +SKIP
    """

    def __init__(self):
        super().__init__(False, 4)

    def __str__(self):
        return "CatmullRom"

    def __repr__(self):
        return "splinebox.basis_functions.CatmullRom()"

    @staticmethod
    @numba.vectorize([numba.float32(numba.float32), numba.float64(numba.float64)], nopython=True, cache=True)
    def _func_numba(t):  # pragma: no cover
        val = 0
        if np.abs(t) >= 0 and np.abs(t) <= 1:
            val = (3 / 2) * (np.abs(t) ** 3) - (5 / 2) * (np.abs(t) ** 2) + 1
        elif np.abs(t) > 1 and np.abs(t) <= 2:
            val = (-1 / 2) * (np.abs(t) ** 3) + (5 / 2) * (np.abs(t) ** 2) - 4 * np.abs(t) + 2
        return val

    @staticmethod
    @numba.vectorize([numba.float32(numba.float32), numba.float64(numba.float64)], nopython=True, cache=True)
    def _derivative_1_numba(t):  # pragma: no cover
        val = 0
        if t >= 0 and t <= 1:
            val = t * (4.5 * t - 5)
        elif t >= -1 and t < 0:
            val = -t * (4.5 * t + 5)
        elif t > 1 and t <= 2:
            val = -1.5 * t * t + 5 * t - 4
        elif t >= -2 and t < -1:
            val = 1.5 * t * t + 5 * t + 4
        return val

    @staticmethod
    @numba.vectorize([numba.float32(numba.float32), numba.float64(numba.float64)], nopython=True, cache=True)
    def _derivative_2_numba(t):  # pragma: no cover
        val = 0
        if t >= 0 and t < 1:
            val = 9 * t - 5
        elif t > -1 and t < 0:
            val = -9 * t - 5
        elif t > 1 and t < 2:
            val = -3 * t + 5
        elif t > -2 and t < -1:
            val = 3 * t + 5
        elif np.abs(t) in (1, 2):
            val = np.nan
        return val

    @staticmethod
    def _func_xp(t, xp):  # pragma: no cover
        abs_t = xp.abs(t)
        return xp.where(
            abs_t <= 1,
            (3 / 2) * (abs_t**3) - (5 / 2) * (abs_t**2) + 1,
            xp.where(
                (abs_t > 1) & (abs_t <= 2),
                (-1 / 2) * (abs_t**3) + (5 / 2) * (abs_t**2) - 4 * abs_t + 2,
                0.0,
            ),
        )

    @staticmethod
    def _derivative_1_xp(t, xp):  # pragma: no cover
        return xp.where(
            (t >= 0) & (t <= 1),
            t * (4.5 * t - 5),
            xp.where(
                (t >= -1) & (t < 0),
                -t * (4.5 * t + 5),
                xp.where(
                    (t > 1) & (t <= 2),
                    -1.5 * t * t + 5 * t - 4,
                    xp.where(
                        (t >= -2) & (t < -1),
                        1.5 * t * t + 5 * t + 4,
                        0.0,
                    ),
                ),
            ),
        )

    @staticmethod
    def _derivative_2_xp(t, xp):  # pragma: no cover
        return xp.where(
            xp.abs(t) == 1,
            xp.nan,
            xp.where(
                xp.abs(t) == 2,
                xp.nan,
                xp.where(
                    (t >= 0) & (t < 1),
                    9 * t - 5,
                    xp.where(
                        (t > -1) & (t < 0),
                        -9 * t - 5,
                        xp.where(
                            (t > 1) & (t < 2),
                            -3 * t + 5,
                            xp.where(
                                (t > -2) & (t < -1),
                                3 * t + 5,
                                0.0,
                            ),
                        ),
                    ),
                ),
            ),
        )

    @staticmethod
    def _filter_symmetric_numba(s):
        return s

    @staticmethod
    def _filter_symmetric_xp(s, xp):
        return s

    @staticmethod
    def _filter_periodic_numba(s):
        return s

    @staticmethod
    def _filter_periodic_xp(s, xp):
        return s


class CubicHermite(BasisFunction):
    r"""
    Basis function for a cubic Hermite spline.

    For a detailed theoretical description -- including the equation and
    a plot of the function -- refer to the :ref:`theory/cubichermite:Cubic Hermite basis`
    section in the documentation.

    The constructor does not require any arguments.

    **Note**: This basis function is a :class:`multigenerator <splinebox.basis_functions.BasisFunction>` and
    :func:`__call__ <splinebox.basis_functions.BasisFunction.__call__>` returns two values.

    Examples
    --------

    >>> import splinebox
    >>> import numpy as np
    >>> import matplotlib.pyplot as plt

    Create a basis function object:

    >>> basis_function = splinebox.basis_functions.CubicHermite()

    Evaluate the basis function at a single position:

    >>> basis_function(0.5)
    array([0.5  , 0.125])

    Evaluate the basis function at multiple positions simultaneously:

    >>> t = np.array([-0.2, 0, 0.5])
    >>> basis_function(t)
    array([[ 0.896, -0.128],
           [ 1.   ,  0.   ],
           [ 0.5  ,  0.125]])

    Compute the first derivative of the basis function at multiple positions:

    >>> basis_function(t, derivative=1)
    array([[ 0.96,  0.32],
           [-0.  ,  1.  ],
           [-1.5 , -0.25]])

    >>> t = np.linspace(-2.1, 2.1, 500)
    >>> plt.plot(t, basis_function(t)[0])  # doctest: +SKIP
    >>> plt.plot(t, basis_function(t)[1], linestyle="-.")  # doctest: +SKIP
    >>> plt.show()  # doctest: +SKIP
    """

    def __init__(self):
        super().__init__(True, 2)

    def __str__(self):
        return "CubicHermite"

    def __repr__(self):
        return "splinebox.basis_functions.CubicHermite()"

    def _func_numba(self, t):
        return np.stack([self.h31_numba(t), self.h32_numba(t)], axis=-1)

    @staticmethod
    @numba.vectorize([numba.float32(numba.float32), numba.float64(numba.float64)], nopython=True, cache=True)
    def h31_numba(t):  # pragma: no cover
        val = 0
        if t >= 0 and t <= 1:
            val = (1 + (2 * t)) * (t - 1) * (t - 1)
        elif t < 0 and t >= -1:
            val = (1 - (2 * t)) * (t + 1) * (t + 1)
        return val

    @staticmethod
    @numba.vectorize([numba.float32(numba.float32), numba.float64(numba.float64)], nopython=True, cache=True)
    def h32_numba(t):  # pragma: no cover
        val = 0
        if t >= 0 and t <= 1:
            val = t * (t - 1) * (t - 1)
        elif t < 0 and t >= -1:
            val = t * (t + 1) * (t + 1)
        return val

    def _derivative_1_numba(self, t):
        return np.stack([self.h31prime_numba(t), self.h32prime_numba(t)], axis=-1)

    @staticmethod
    @numba.vectorize([numba.float32(numba.float32), numba.float64(numba.float64)], nopython=True, cache=True)
    def h31prime_numba(t):  # pragma: no cover
        val = 0
        if t >= 0 and t <= 1:
            val = 6 * t * (t - 1)
        elif t < 0 and t >= -1:
            val = -6 * t * (t + 1)
        return val

    @staticmethod
    @numba.vectorize([numba.float32(numba.float32), numba.float64(numba.float64)], nopython=True, cache=True)
    def h32prime_numba(t):  # pragma: no cover
        val = 0
        if t >= 0 and t <= 1:
            val = 3 * t * t - 4 * t + 1
        elif t < 0 and t >= -1:
            val = 3 * t * t + 4 * t + 1
        return val

    def _derivative_2_numba(self, t):
        return np.stack([self.h31primeprime_numba(t), self.h32primeprime_numba(t)], axis=-1)

    @staticmethod
    @numba.vectorize([numba.float32(numba.float32), numba.float64(numba.float64)], nopython=True, cache=True)
    def h31primeprime_numba(t):  # pragma: no cover
        val = 0
        if t >= 0 and t <= 1:
            val = 12 * t - 6
        elif t < 0 and t >= -1:
            val = -12 * t - 6
        return val

    @staticmethod
    @numba.vectorize([numba.float32(numba.float32), numba.float64(numba.float64)], nopython=True, cache=True)
    def h32primeprime_numba(t):  # pragma: no cover
        val = 0
        if t >= 0 and t <= 1:
            val = 6 * t - 4
        elif t < 0 and t >= -1:
            val = 6 * t + 4
        return val

    def _func_xp(self, t, xp):  # pragma: no cover
        return xp.stack([self.h31_xp(t, xp), self.h32_xp(t, xp)], axis=-1)

    @staticmethod
    def h31_xp(t, xp):  # pragma: no cover
        return xp.where(
            (t >= 0) & (t <= 1),
            (1 + (2 * t)) * (t - 1) * (t - 1),
            xp.where(
                (t < 0) & (t >= -1),
                (1 - (2 * t)) * (t + 1) * (t + 1),
                0.0,
            ),
        )

    @staticmethod
    def h32_xp(t, xp):  # pragma: no cover
        return xp.where(
            (t >= 0) & (t <= 1),
            t * (t - 1) * (t - 1),
            xp.where(
                (t < 0) & (t >= -1),
                t * (t + 1) * (t + 1),
                0.0,
            ),
        )

    def _derivative_1_xp(self, t, xp):  # pragma: no cover
        return xp.stack([self.h31prime_xp(t, xp), self.h32prime_xp(t, xp)], axis=-1)

    @staticmethod
    def h31prime_xp(t, xp):  # pragma: no cover
        return xp.where(
            (t >= 0) & (t <= 1),
            6 * t * (t - 1),
            xp.where(
                (t < 0) & (t >= -1),
                -6 * t * (t + 1),
                0.0,
            ),
        )

    @staticmethod
    def h32prime_xp(t, xp):  # pragma: no cover
        return xp.where(
            (t >= 0) & (t <= 1),
            3 * t * t - 4 * t + 1,
            xp.where(
                (t < 0) & (t >= -1),
                3 * t * t + 4 * t + 1,
                0.0,
            ),
        )

    def _derivative_2_xp(self, t, xp):  # pragma: no cover
        return xp.stack([self.h31primeprime_xp(t, xp), self.h32primeprime_xp(t, xp)], axis=-1)

    @staticmethod
    def h31primeprime_xp(t, xp):  # pragma: no cover
        return xp.where(
            (t >= 0) & (t <= 1),
            12 * t - 6,
            xp.where(
                (t < 0) & (t >= -1),
                -12 * t - 6,
                0.0,
            ),
        )

    @staticmethod
    def h32primeprime_xp(t, xp):  # pragma: no cover
        return xp.where(
            (t >= 0) & (t <= 1),
            6 * t - 4,
            xp.where(
                (t < 0) & (t >= -1),
                6 * t + 4,
                0.0,
            ),
        )

    def h31_autocorrelation(self, i, j, M):  # pragma: no cover
        """
        Derived by V. Uhlmann during her PhD.
        """
        warnings.warn("This function is untested.", stacklevel=2)
        if self.support > M:
            raise ValueError("Cannot compute h31Autocorrelation for M<" + str(self.support))
            return

        val = 0
        if np.abs(i - j) == 1:
            val = 9 / ((M - 1) * 70)
        elif i == j:
            val = 13 / ((M - 1) * 35) if i == 0 or i == M - 1 else 26 / ((M - 1) * 35)

        return val

    def h31_periodic_autocorrelation(self, n, M):  # pragma: no cover
        """
        Derived by V. Uhlmann during her PhD.
        """
        warnings.warn("This function is untested.", stacklevel=2)
        if self.support > M:
            raise ValueError("Cannot compute h31PeriodicAutocorrelation for M<" + str(self.support))
            return

        nmod = np.mod(n, M)
        val = 0
        if nmod == 0:
            val = 26 / (M * 35)
        elif (nmod == 1) or (nmod == M - 1):
            val = 9 / (M * 35) if M == 2 else 9 / (M * 70)

        return val

    def h32_autocorrelation(self, i, j, M):  # pragma: no cover
        """
        Derived by V. Uhlmann during her PhD.
        """
        warnings.warn("This function is untested.", stacklevel=2)
        if self.support > M:
            raise ValueError("Cannot compute h32Autocorrelation for M<" + str(self.support))
            return

        val = 0
        if np.abs(i - j) == 1:
            val = -1 / ((M - 1) * 140)
        elif i == j:
            val = 1 / ((M - 1) * 105) if i == 0 or i == M - 1 else 2 / ((M - 1) * 105)

        return val

    def h32_periodic_autocorrelation(self, n, M):  # pragma: no cover
        """
        Derived by V. Uhlmann during her PhD.
        """
        warnings.warn("This function is untested.", stacklevel=2)
        if self.support > M:
            raise ValueError("Cannot compute h32PeriodicAutocorrelation for M<" + str(self.support))
            return

        nmod = np.mod(n, M)
        val = 0
        if nmod == 0:
            val = 2 / (M * 105)
        elif (nmod == 1) or (nmod == M - 1):
            val = -1 / (M * 70) if M == 2 else -1 / (M * 140)

        return val

    def h3_crosscorrelation(self, i, j, M):  # pragma: no cover
        """
        Derived by V. Uhlmann during her PhD.
        """
        warnings.warn("This function is untested.", stacklevel=2)
        if self.support > M:
            raise ValueError("Cannot compute h3Crosscorrelation for M<" + str(self.support))
            return

        val = 0
        if i - j == 1:
            val = 13 / ((M - 1) * 420)
        elif i - j == -1:
            val = -13 / ((M - 1) * 420)
        elif i == j:
            if i == 0:
                val = 11 / ((M - 1) * 210)
            elif i == M - 1:
                val = -11 / ((M - 1) * 210)

        return val

    def h3_periodic_crosscorrelation(self, n, M):  # pragma: no cover
        """
        Derived by V. Uhlmann during her PhD.
        """
        warnings.warn("This function is untested.", stacklevel=2)
        if self.support > M:
            raise ValueError("Cannot compute h3PeriodicCrosscorrelation for M<" + str(self.support))
            return

        nmod = np.mod(n, M)
        val = 0
        if nmod == 1:
            if M != 2:
                val = 13 / (M * 420)
        elif nmod == M - 1:
            val = -13 / (M * 420)

        return val

    @staticmethod
    def _filter_symmetric_numba(s):
        return s

    @staticmethod
    def _filter_symmetric_xp(s, xp):
        return s

    @staticmethod
    def _filter_periodic_numba(s):
        return s

    @staticmethod
    def _filter_periodic_xp(s, xp):
        return s


class ExponentialHermite(BasisFunction):
    r"""
    Basis function for an exponential Hermite spline.

    For a detailed theoretical description -- including the equation and
    a plot of the function -- refer to the :ref:`theory/exponentialhermite:Exponential Hermite basis`
    section in the documentation.

    The constructor requires `M`, the number of knots in the spline, as an argument.

    **Note**: This basis function is a :class:`multigenerator <splinebox.basis_functions.BasisFunction>` and
    :func:`__call__ <splinebox.basis_functions.BasisFunction.__call__>` returns two values.

    Examples
    --------

    >>> import splinebox
    >>> import numpy as np
    >>> import matplotlib.pyplot as plt

    Create a basis function object:

    >>> basis_function = splinebox.basis_functions.ExponentialHermite(M=5)

    Evaluate the basis function at a single position:

    >>> basis_function(0.5)
    array([0.5  , 0.129])

    Evaluate the basis function at multiple positions simultaneously:

    >>> t = np.array([-0.2, 0, 0.5])
    >>> basis_function(t)
    array([[ 0.897, -0.13 ],
           [ 1.   ,  0.   ],
           [ 0.5  ,  0.129]])

    Compute the first derivative of the basis function at multiple positions:

    >>> basis_function(t, derivative=1)
    array([[ 0.955,  0.336],
           [-0.   ,  1.   ],
           [-1.51 , -0.255]])

    >>> t = np.linspace(-2.1, 2.1, 500)
    >>> plt.plot(t, basis_function(t)[0])  # doctest: +SKIP
    >>> plt.plot(t, basis_function(t)[1], linestyle="-.")  # doctest: +SKIP
    >>> plt.show()  # doctest: +SKIP
    """

    def __init__(self, M):
        super().__init__(True, 2)
        self.M = M

    def __str__(self):
        return "ExponentialHermite"

    def __repr__(self):
        return f"splinebox.basis_functions.ExponentialHermite(M={repr(self.M)})"

    def __eq__(self, other):
        return isinstance(other, type(self)) and other.M == self.M

    def _func_numba(self, t):
        return np.stack([self._he31_numba(t, self.M), self._he32_numba(t, self.M)], axis=-1)

    @staticmethod
    @numba.vectorize(
        [numba.float32(numba.float32, numba.float32), numba.float64(numba.float64, numba.float64)],
        nopython=True,
        cache=True,
    )
    def _he31_numba(t, M):  # pragma: no cover
        def _g1(t, M):
            val = 0
            if t >= 0 and t <= 1:
                alpha = np.pi / M
                denom = (alpha * np.cos(alpha)) - np.sin(alpha)
                num = (
                    (0.5 * (2 * alpha * np.cos(alpha) - np.sin(alpha)))
                    - (alpha * np.cos(alpha) * t)
                    - (0.5 * np.sin(alpha - (2 * alpha * t)))
                )
                val = num / denom
            return val

        val = _g1(t, M) if t >= 0 else _g1(-t, M)
        return val

    @staticmethod
    @numba.vectorize(
        [numba.float32(numba.float32, numba.float32), numba.float64(numba.float64, numba.float64)],
        nopython=True,
        cache=True,
    )
    def _he32_numba(t, M):  # pragma: no cover
        def _g2(t, M):
            val = 0
            if t >= 0 and t <= 1:
                alpha = np.pi / M
                denom = ((alpha * np.cos(alpha)) - np.sin(alpha)) * 8 * alpha * np.sin(alpha)
                num = (
                    -((2 * alpha * np.cos(2 * alpha)) - np.sin(2 * alpha))
                    - (4 * alpha * np.sin(alpha) * np.sin(alpha) * t)
                    - (2 * np.sin(alpha) * np.cos(2 * alpha * (t - 0.5)))
                    + (2 * alpha * np.cos(2 * alpha * (t - 1)))
                )
                val = num / denom
            return val

        val = _g2(t, M) if t >= 0 else -1 * _g2(-t, M)
        return val

    def _derivative_1_numba(self, t):
        return np.stack([self._he31prime_numba(t, self.M), self._he32prime_numba(t, self.M)], axis=-1)

    @staticmethod
    @numba.vectorize(
        [numba.float32(numba.float32, numba.float32), numba.float64(numba.float64, numba.float64)],
        nopython=True,
        cache=True,
    )
    def _he31prime_numba(t, M):  # pragma: no cover
        def _g1prime(t, M):
            val = 0
            if t >= 0 and t <= 1:
                alpha = np.pi / M
                denom = (alpha * np.cos(alpha)) - np.sin(alpha)
                num = -(alpha * np.cos(alpha)) + (alpha * np.cos(alpha - (2 * alpha * t)))
                val = num / denom
            return val

        val = _g1prime(t, M) if t >= 0 else -1 * _g1prime(-t, M)
        return val

    @staticmethod
    @numba.vectorize(
        [numba.float32(numba.float32, numba.float32), numba.float64(numba.float64, numba.float64)],
        nopython=True,
        cache=True,
    )
    def _he32prime_numba(t, M):  # pragma: no cover
        def _g2prime(t, M):
            val = 0
            if t >= 0 and t <= 1:
                alpha = np.pi / M
                denom = ((alpha * np.cos(alpha)) - np.sin(alpha)) * 8 * alpha * np.sin(alpha)
                num = (
                    -(4 * alpha * np.sin(alpha) * np.sin(alpha))
                    + (4 * alpha * np.sin(alpha) * np.sin(2 * alpha * (t - 0.5)))
                    - (4 * alpha**2 * np.sin(2 * alpha * (t - 1)))
                )
                val = num / denom
            return val

        val = _g2prime(t, M) if t >= 0 else _g2prime(-t, M)
        return val

    def _derivative_2_numba(self, t):
        return np.stack([self._he31primeprime_numba(t, self.M), self._he32primeprime_numba(t, self.M)], axis=-1)

    @staticmethod
    @numba.vectorize(
        [numba.float32(numba.float32, numba.float32), numba.float64(numba.float64, numba.float64)],
        nopython=True,
        cache=True,
    )
    def _he31primeprime_numba(t, M):  # pragma: no cover
        def _g1primeprime(t, M):
            val = 0
            if t >= 0 and t <= 1:
                alpha = np.pi / M
                denom = (alpha * np.cos(alpha)) - np.sin(alpha)
                num = 2 * alpha**2 * np.sin(alpha - (2 * alpha * t))
                val = num / denom
            return val

        val = _g1primeprime(t, M) if t >= 0 else _g1primeprime(-t, M)
        return val

    @staticmethod
    @numba.vectorize(
        [numba.float32(numba.float32, numba.float32), numba.float64(numba.float64, numba.float64)],
        nopython=True,
        cache=True,
    )
    def _he32primeprime_numba(t, M):  # pragma: no cover
        def _g2primeprime(t, M):
            val = 0
            if t >= 0 and t <= 1:
                alpha = np.pi / M
                denom = ((alpha * np.cos(alpha)) - np.sin(alpha)) * 8 * alpha * np.sin(alpha)
                num = +(8 * alpha**2 * np.sin(alpha) * np.cos(2 * alpha * (t - 0.5))) - (
                    8 * alpha**3 * np.cos(2 * alpha * (t - 1))
                )
                val = num / denom
            return val

        val = _g2primeprime(t, M) if t >= 0 else -1 * _g2primeprime(-t, M)
        return val

    def _func_xp(self, t, xp):  # pragma: no cover
        return xp.stack([self._he31_xp(t, self.M, xp), self._he32_xp(t, self.M, xp)], axis=-1)

    @staticmethod
    def _he31_xp(t, M, xp):  # pragma: no cover
        abs_t = xp.abs(t)
        alpha = xp.pi / M
        dtype = xp.asarray(1.0).dtype if xp.isdtype(t.dtype, kind="integral") else t.dtype
        device = t.device if hasattr(t, "device") else None
        alpha = xp.asarray(alpha, dtype=dtype, device=device)
        denom = (alpha * xp.cos(alpha)) - xp.sin(alpha)
        num = (
            (0.5 * (2 * alpha * xp.cos(alpha) - xp.sin(alpha)))
            - (alpha * xp.cos(alpha) * abs_t)
            - (0.5 * xp.sin(alpha - (2 * alpha * abs_t)))
        )
        return xp.where((abs_t >= 0) & (abs_t <= 1), num / denom, 0.0)

    @staticmethod
    def _he32_xp(t, M, xp):  # pragma: no cover
        abs_t = xp.abs(t)
        alpha = xp.pi / M
        dtype = xp.asarray(1.0).dtype if xp.isdtype(t.dtype, kind="integral") else t.dtype
        device = t.device if hasattr(t, "device") else None
        alpha = xp.asarray(alpha, dtype=dtype, device=device)
        denom = ((alpha * xp.cos(alpha)) - xp.sin(alpha)) * 8 * alpha * xp.sin(alpha)
        num = (
            -((2 * alpha * xp.cos(2 * alpha)) - xp.sin(2 * alpha))
            - (4 * alpha * xp.sin(alpha) * xp.sin(alpha) * abs_t)
            - (2 * xp.sin(alpha) * xp.cos(2 * alpha * (abs_t - 0.5)))
            + (2 * alpha * xp.cos(2 * alpha * (abs_t - 1)))
        )
        val = xp.where((abs_t >= 0) & (abs_t <= 1), num / denom, 0.0)
        return xp.where(t >= 0, val, -val)

    def _derivative_1_xp(self, t, xp):  # pragma: no cover
        return xp.stack([self._he31prime_xp(t, self.M, xp), self._he32prime_xp(t, self.M, xp)], axis=-1)

    @staticmethod
    def _he31prime_xp(t, M, xp):  # pragma: no cover
        abs_t = xp.abs(t)
        alpha = xp.pi / M
        dtype = xp.asarray(1.0).dtype if xp.isdtype(t.dtype, kind="integral") else t.dtype
        device = t.device if hasattr(t, "device") else None
        alpha = xp.asarray(alpha, dtype=dtype, device=device)
        denom = (alpha * xp.cos(alpha)) - xp.sin(alpha)
        num = -(alpha * xp.cos(alpha)) + (alpha * xp.cos(alpha - (2 * alpha * abs_t)))
        val = xp.where((abs_t >= 0) & (abs_t <= 1), num / denom, 0.0)
        return xp.where(t >= 0, val, -val)

    @staticmethod
    def _he32prime_xp(t, M, xp):  # pragma: no cover
        abs_t = xp.abs(t)
        alpha = xp.pi / M
        dtype = xp.asarray(1.0).dtype if xp.isdtype(t.dtype, kind="integral") else t.dtype
        device = t.device if hasattr(t, "device") else None
        alpha = xp.asarray(alpha, dtype=dtype, device=device)
        denom = ((alpha * xp.cos(alpha)) - xp.sin(alpha)) * 8 * alpha * xp.sin(alpha)
        num = (
            -(4 * alpha * xp.sin(alpha) * xp.sin(alpha))
            + (4 * alpha * xp.sin(alpha) * xp.sin(2 * alpha * (abs_t - 0.5)))
            - (4 * alpha**2 * xp.sin(2 * alpha * (abs_t - 1)))
        )
        return xp.where((abs_t >= 0) & (abs_t <= 1), num / denom, 0.0)

    def _derivative_2_xp(self, t, xp):  # pragma: no cover
        return xp.stack([self._he31primeprime_xp(t, self.M, xp), self._he32primeprime_xp(t, self.M, xp)], axis=-1)

    @staticmethod
    def _he31primeprime_xp(t, M, xp):  # pragma: no cover
        abs_t = xp.abs(t)
        alpha = xp.pi / M
        dtype = xp.asarray(1.0).dtype if xp.isdtype(t.dtype, kind="integral") else t.dtype
        device = t.device if hasattr(t, "device") else None
        alpha = xp.asarray(alpha, dtype=dtype, device=device)
        denom = (alpha * xp.cos(alpha)) - xp.sin(alpha)
        num = 2 * alpha**2 * xp.sin(alpha - (2 * alpha * abs_t))
        return xp.where((abs_t >= 0) & (abs_t <= 1), num / denom, 0.0)

    @staticmethod
    def _he32primeprime_xp(t, M, xp):  # pragma: no cover
        abs_t = xp.abs(t)
        alpha = xp.pi / M
        dtype = xp.asarray(1.0).dtype if xp.isdtype(t.dtype, kind="integral") else t.dtype
        device = t.device if hasattr(t, "device") else None
        alpha = xp.asarray(alpha, dtype=dtype, device=device)
        denom = ((alpha * xp.cos(alpha)) - xp.sin(alpha)) * 8 * alpha * xp.sin(alpha)
        num = +(8 * alpha**2 * xp.sin(alpha) * xp.cos(2 * alpha * (abs_t - 0.5))) - (
            8 * alpha**3 * xp.cos(2 * alpha * (abs_t - 1))
        )
        val = xp.where((abs_t >= 0) & (abs_t <= 1), num / denom, 0.0)
        return xp.where(t >= 0, val, -val)

    @staticmethod
    def _filter_symmetric_numba(s):
        return s

    @staticmethod
    def _filter_symmetric_xp(s, xp):
        return s

    @staticmethod
    def _filter_periodic_numba(s):
        return s

    @staticmethod
    def _filter_periodic_xp(s, xp):
        return s


def _multinomial(
    maxValue,
    numberOfCoefficiens,
    kArray,
    iteration,
    dilationFactor,
    order,
    mask,
):
    """
    Recursive function to compute the _multinomial coefficient of (x0+x1+...+xm-1)^N
    This function finds every {k0,...,km-1} such that k0+...+km-1=N
    (cf multinomial theorem on Wikipedia for a detailed explanation)
    """
    if numberOfCoefficiens == 1:
        kArray[iteration] = maxValue

        denominator = 1
        degree = 0
        for k in range(dilationFactor):
            denominator *= math.factorial(kArray[k])
            degree += k * kArray[k]

        coef = math.factorial(order) / denominator
        mask[int(degree)] += coef / (dilationFactor ** (order - 1))

    else:
        for k in range(maxValue + 1):
            kArray[iteration] = k
            _multinomial(
                maxValue - k,
                numberOfCoefficiens - 1,
                kArray,
                iteration + 1,
                dilationFactor,
                order,
                mask,
            )

    return


def inventory():
    """
    This function returns a dictionary with all
    implemented basis functions.
    The keys are the names of the basis functions and the
    values are the classes.

    Examples
    --------

    >>> splinebox.basis_functions.inventory()
    {'B1': <class 'splinebox.basis_functions.B1'>, 'B2': <class 'splinebox.basis_functions.B2'>, 'B3': <class 'splinebox.basis_functions.B3'>, 'CatmullRom': <class 'splinebox.basis_functions.CatmullRom'>, 'CubicHermite': <class 'splinebox.basis_functions.CubicHermite'>, 'Exponential': <class 'splinebox.basis_functions.Exponential'>, 'ExponentialHermite': <class 'splinebox.basis_functions.ExponentialHermite'>}
    """
    _inventory = inspect.getmembers(sys.modules[__name__])
    # Filter out everything that is not a class
    _inventory = list(filter(lambda pair: inspect.isclass(pair[1]), _inventory))
    # Remove the base class from the inventory
    _inventory = dict(filter(lambda pair: pair[0] != "BasisFunction", _inventory))
    return _inventory


def basis_function_from_name(name, **kwargs):
    """
    Returns a basis function object based on the name of the basis function.

    Parameters
    ----------
    name : str
        The name of the basis function (e.g. 'B1', 'ExponentialHermite', etc.)
    kwargs
        Additional keyword arguments that may be required to instantiate
        certain basis functions. For example, :code:`M`(the number of
        knots/control points) is required for exponential basis functions.

    Returns
    -------
    basis_function : Object of one of the subclasses of :class:`splinebox.basis_functions.BasisFunction`.
        An instance of a subclass of splinebox.basis_functions.BasisFunction,
        initialised according to the provided name and keyword arguments.

    Examples
    --------

    >>> splinebox.basis_functions.basis_function_from_name("B3")
    splinebox.basis_functions.B3()
    """
    basis_function_inventory = inventory()
    if name not in basis_function_inventory:
        raise ValueError(
            f"Unknown basis function '{name}'. Available basis functions are {list(basis_function_inventory.keys())}."
        )
    basis_function_class = basis_function_inventory[name]
    signature = inspect.signature(basis_function_class)
    basis_functions_kwargs = {}
    for param in signature.parameters.values():
        if param.name in kwargs:
            basis_functions_kwargs[param.name] = kwargs[param.name]
        elif param.default is not param.empty:
            basis_functions_kwargs[param.name] = param.default
        else:
            raise RuntimeError(
                f"{name} requires a keyword argument {param.name}, please specify it when calling `basis_function_from_name`"
            )
    return basis_function_class(**basis_functions_kwargs)
