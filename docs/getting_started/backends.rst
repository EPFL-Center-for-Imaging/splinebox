Array Backends, JIT, and Automatic Differentiation
===================================================

SplineBox implements the `Python array API standard <https://data-apis.org/array-api/>`_ through
`array-api-compat <https://data-apis.org/array-api-compat/>`_.
This means that splines can be constructed, evaluated, and fitted with NumPy arrays, PyTorch tensors, or JAX arrays.
The backend and device are inferred from the array you pass in, and results are returned in the same namespace and on the same device.
Operations such as fitting splines, evaluating derivatives, computing arc lengths or curvatures, and active-contour energies are all available on every supported backend.

NumPy is the default backend and is installed with SplineBox.
PyTorch and JAX are optional dependencies:

.. code-block::

   pip install torch
   pip install jax

Choose the backend by simply passing an array of that type, for example as ``knots``, ``control_points``, a parameter array ``t``, or as input to :meth:`splinebox.spline_curves.Spline.fit`.

.. code-block:: python

   import splinebox
   import numpy as np

   # NumPy backend
   spline = splinebox.Spline(M=4, basis_function=splinebox.B3(), closed=False)
   spline.knots = np.array([[0, 0], [1, 1], [2, 0], [3, 1]])
   values_numpy = spline(np.linspace(0, 3, 10))

.. code-block:: python

   import torch

   # PyTorch backend
   spline = splinebox.Spline(M=4, basis_function=splinebox.B3(), closed=False)
   spline.knots = torch.tensor([[0.0, 0.0], [1.0, 1.0], [2.0, 0.0], [3.0, 1.0]])
   values_torch = spline(torch.linspace(0, 3, 10))

.. code-block:: python

   import jax.numpy as jnp

   # JAX backend
   spline = splinebox.Spline(M=4, basis_function=splinebox.B3(), closed=False)
   spline.knots = jnp.array([[0.0, 0.0], [1.0, 1.0], [2.0, 0.0], [3.0, 1.0]])
   values_jax = spline(jnp.linspace(0, 3, 10))

The input array type must match the backend of the spline's control points.
For example, evaluating a spline whose control points are PyTorch tensors requires a PyTorch tensor (or a Python scalar) as parameter ``t``.
When evaluating with a scalar, the result uses the backend of the control points.

Fitting Splines
---------------

.. code-block:: python

   points = np.random.rand(100, 2)
   spline = splinebox.Spline(M=5, basis_function=splinebox.B3(), closed=True)
   spline.fit(points)

:meth:`~splinebox.spline_curves.Spline.fit` accepts arrays from any supported backend and returns the control points in the same namespace and on the same device as the input.
Internally, the least-squares solve uses SciPy's sparse solvers on the CPU.
Therefore, ``fit`` is not differentiable and cannot be compiled with ``jax.jit`` or ``torch.compile``.
If you need a spline inside a differentiable or JIT-compiled function, provide the control points directly and evaluate the spline instead.

Automatic Differentiation
-------------------------

Because all spline operations are implemented with differentiable array operations, gradients can flow through spline evaluation and geometric quantities.
This makes it possible to optimize spline control points, or any network parameters that produce them, with gradient-based optimizers.

In PyTorch, mark the control points with ``requires_grad=True`` and call ``backward`` on any scalar loss that depends on the spline:

.. code-block:: python

   import torch

   control_points = torch.tensor(
       [[0.0, 0.0], [1.0, 1.0], [2.0, 0.0], [3.0, 1.0], [4.0, 1.0], [5.0, 0.0]],
       requires_grad=True,
   )
   spline = splinebox.Spline(
       M=4, basis_function=splinebox.B3(), closed=False, control_points=control_points
   )

   t = torch.linspace(0, 3, 100)
   values = spline(t)
   loss = torch.sum(values**2)  # any differentiable loss of the spline
   loss.backward()
   print(spline.control_points.grad)

In JAX, differentiate a function of the control points with ``jax.grad`` or ``jax.value_and_grad``:

.. code-block:: python

   import jax
   import jax.numpy as jnp

   def loss_fn(control_points):
       spline = splinebox.Spline(
           M=4, basis_function=splinebox.B3(), closed=False, control_points=control_points
       )
       values = spline(jnp.linspace(0, 3, 100))
       return jnp.sum(values**2)

   value, gradient = jax.value_and_grad(loss_fn)(jnp.zeros((6, 2)))

This also works for derived quantities such as the first and second derivatives (``spline(t, derivative=1)``), arc length, curvature, and the active-contour energies:

.. code-block:: python

   # PyTorch
   spline.control_points = torch.tensor(
       [[0.0, 0.0], [1.0, 1.0], [2.0, 0.0], [3.0, 1.0], [4.0, 1.0], [5.0, 0.0]],
       requires_grad=True,
   )
   energy = spline.curvilinear_reparametrisation_energy()
   energy.backward()

   # JAX
   def energy_fn(control_points):
       jax_spline = splinebox.Spline(
           M=4, basis_function=splinebox.B3(), closed=False, control_points=control_points
       )
       return jax_spline.curvilinear_reparametrisation_energy()

   gradient = jax.grad(energy_fn)(jnp.zeros((6, 2)))

The analytical gradient helpers such as :meth:`~splinebox.spline_curves.Spline.derivative_of_curvilinear_reparametrisation_energy_wrt_control_points` are implemented for NumPy only.
For PyTorch and JAX, use their automatic differentiation instead.

Splines in Neural-Network Losses
--------------------------------

A spline evaluation is just another differentiable operation.
You can therefore place a spline inside the loss function of a neural network and backpropagate through the spline to the network weights.
For example, a network can predict the control points of a spline (or parameters that are transformed into control points), the spline can be evaluated and sampled from an image, and the resulting loss can be minimized with respect to the network parameters:

.. code-block:: python

   import torch


   class SplineRegressor(torch.nn.Module):
       def __init__(self, n_knots):
           super().__init__()
           self.net = torch.nn.Sequential(
               torch.nn.Linear(16, 64), torch.nn.ReLU(), torch.nn.Linear(64, n_knots * 2)
           )
           self.n_knots = n_knots
           self.basis_function = splinebox.B3()

       def forward(self, features):
           control_points = self.net(features).reshape(self.n_knots, 2)
           spline = splinebox.Spline(
               M=self.n_knots,
               basis_function=self.basis_function,
               closed=True,
               control_points=control_points,
           )
           return spline(torch.linspace(0, self.n_knots, 100))


   n_knots = 8
   model = SplineRegressor(n_knots=n_knots)
   features = torch.randn(16)
   t = torch.linspace(0, n_knots, 100)
   target = torch.stack((torch.cos(2 * torch.pi * t / n_knots), torch.sin(2 * torch.pi * t / n_knots)), dim=-1)

   optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
   for _ in range(10):
       optimizer.zero_grad()
       predicted = model(features)
       loss = torch.mean((predicted - target) ** 2)
       loss.backward()
       optimizer.step()

The same pattern works in JAX using ``jax.grad`` and ``jax.jit``.
For complete examples, see
`Active Contours with PyTorch <../_auto_examples/plot_active_contours_torch.html>`_,
`Active Contours with JAX <../_auto_examples/plot_active_contours_jax.html>`_,
`Differential Rendering with PyTorch <../_auto_examples/plot_celegans_differential_rendering_torch.html>`_,
and `Differential Rendering with JAX <../_auto_examples/plot_celegans_differential_rendering_jax.html>`_.

Differential rendering goes one step further than sampling a fixed image: a small differentiable renderer draws the spline into an image, and the difference between the rendering and an observed image is used as the loss.
This allows fitting splines directly to raw images without prior segmentation.

JIT Compilation
---------------

Basis function evaluations call compiled kernels by default (``jit=True``) for all backends, while the filters ``filter_symmetric`` and ``filter_periodic`` default to ``jit=False`` and compile when called with ``jit=True``:

- NumPy uses Numba.
- PyTorch uses ``torch.compile``.
- JAX uses ``jax.jit``.

The compiled wrappers are cached, so compiling happens only once per basis function configuration.

When a whole function is traced by ``jax.jit`` or ``torch.compile``, pass ``validate_input=False`` to :meth:`~splinebox.spline_curves.Spline.__call__` and :meth:`~splinebox.spline_curves.Spline.basis_matrix`.
Input validation needs to inspect the values of ``t`` to check for NaNs, which is not possible on traced arrays.

.. code-block:: python

   import jax
   import jax.numpy as jnp

   M = 8

   @jax.jit
   def evaluate(t, control_points):
       spline = splinebox.Spline(
           M=M, basis_function=splinebox.B3(), closed=False, control_points=control_points
       )
       return spline(t, validate_input=False)

   t = jnp.linspace(0, M - 1, 100)
   values = evaluate(t, jnp.zeros((M + 2, 2)))

For optimization loops, it is often faster to precompute the basis matrix once and perform the spline evaluation as a matrix multiplication inside the compiled function:

.. code-block:: python

   spline = splinebox.Spline(M=M, basis_function=splinebox.B3(), closed=False)
   spline.control_points = jnp.zeros((M + 2, 2))
   basis_matrix = spline.basis_matrix(t, validate_input=False)

   @jax.jit
   def evaluate_jitted(control_points):
       return basis_matrix @ control_points

On non-NumPy backends, :meth:`~splinebox.spline_curves.Spline.basis_matrix` returns a dense array in the backend namespace instead of a SciPy sparse matrix.

Limitations
-----------

- :class:`~splinebox.multivariate.MultivariateSpline` currently only supports NumPy arrays.
- :meth:`~splinebox.spline_curves.Spline.fit` is a NumPy/SciPy least-squares solver, returns the result in the input backend, but is not differentiable or JIT-compilable.
- The analytical gradient methods of :class:`~splinebox.spline_curves.Spline` are NumPy-only; use PyTorch or JAX autodiff on other backends.
