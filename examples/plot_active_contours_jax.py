"""
Active Contours with JAX
========================

This example demonstrates a basic active contours (snakes) implementation using splinebox with JAX as the array backend.
It uses JAX's automatic differentiation and JIT compilation to fit a spline contour to the astronaut's head.
"""

# sphinx_gallery_thumbnail_number = 4
# sphinx_gallery_tags = ["jax", "2D"]

import jax
import jax.numpy as jnp
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import scipy
import skimage
import splinebox.basis_functions
import splinebox.spline_curves

# %%
# Let's load the astronaut example image from skimage.
img = skimage.data.astronaut()

plt.imshow(img)
plt.show()

# %%
# To make the contour stick to the edges of the image, we compute an edge map.
# First, convert the image to grayscale, apply Gaussian smoothing to reduce noise, and then apply the Sobel filter for edge detection.
gray = skimage.color.rgb2gray(img)
smooth = skimage.filters.gaussian(gray, 3, preserve_range=False)
edge = skimage.filters.sobel(smooth)

plt.imshow(edge)
plt.show()

# %%
# The control points of our spline will be updated based on the edge image.
# We smooth the edge map so that its gradient provides a smooth attraction field
# for the contour, and convert it to a JAX array.
SIGMA = 3
smoothed_edge = scipy.ndimage.gaussian_filter(edge, SIGMA, mode="nearest", output=float)
edge_jax = jnp.asarray(smoothed_edge)

# %%
# Initialize the spline with 30 knots that form a circle around the astronaut's head.
M = 30
s = np.linspace(0, 2 * np.pi, M + 1)[:-1]
y = 100 + 100 * np.sin(s)
x = 220 + 100 * np.cos(s)
knots = np.array([y, x]).T

# %%
# We keep a copy of the initial knots so we can plot them later.
initial_knots = knots.copy()

# %%
# Now, we can construct a B3 spline and set its control points (coefficients)
# using the knots we generated above.
basis_function = splinebox.basis_functions.B3()
spline = splinebox.spline_curves.Spline(M=M, basis_function=basis_function, closed=True)
spline.knots = knots

t_initial = np.linspace(0, M, 400)
contour = spline(t_initial)
plt.imshow(img)
plt.scatter(knots[:, 1], knots[:, 0])
plt.plot(contour[:, 1], contour[:, 0])
plt.show()


# %%
# Next, we will fit the spline around the head using the active contour approach.
# The control points are updated in every iteration by minimising the energy function.
# The energy function consists of two terms:
#   (1) Image energy: measures the smoothed edge values below the spline.
#   (2) Internal energy: penalises curvy spline
# Both energy terms are computed with differentiable JAX operations, so their
# gradients with respect to the control points are obtained automatically with
# ``jax.value_and_grad``. We also JIT-compile the entire optimisation loop.

# Convert the control points to JAX and precompute the basis matrices for the
# contour values and their second derivatives.
spline.control_points = jnp.asarray(spline.control_points)
control_points = spline.control_points
t = jnp.linspace(0, M, 3000)[:-1]
basis_matrix = spline.basis_matrix(t)
second_derivative_basis_matrix = spline.basis_matrix(t, derivative=2)


def loss_fn(control_points):
    contour = basis_matrix @ control_points

    # Image energy: negative sum of the sampled edge values along the contour.
    image_energy = -jnp.sum(jax.scipy.ndimage.map_coordinates(edge_jax, contour.T, order=1))

    # Internal energy: penalise the squared magnitude of the second derivative.
    second_derivative = second_derivative_basis_matrix @ control_points
    internal_energy = 0.5 * jnp.mean(jnp.sum(second_derivative**2, axis=-1))

    return image_energy + internal_energy, contour


value_and_grad_fn = jax.value_and_grad(loss_fn, has_aux=True)

MAX_ITERATIONS = 5000
STORE_EVERY = 20
LEARNING_RATE = 1.0
GRADIENT_TOLERANCE = 0.5


@jax.jit
def fit(control_points):
    contours_buffer = jnp.zeros(
        (MAX_ITERATIONS // STORE_EVERY, len(t), control_points.shape[-1]), dtype=control_points.dtype
    )

    def condition(carry):
        _, iteration, gradient_norm, _ = carry
        return (iteration < MAX_ITERATIONS) & (gradient_norm >= GRADIENT_TOLERANCE)

    def body(carry):
        control_points, iteration, _, contours_buffer = carry

        (_, contour), gradients = value_and_grad_fn(control_points)

        contours_buffer = jax.lax.cond(
            iteration % STORE_EVERY == 0,
            lambda buffer: buffer.at[iteration // STORE_EVERY].set(contour),
            lambda buffer: buffer,
            contours_buffer,
        )

        gradient_norm = jnp.sum(jnp.linalg.norm(gradients, axis=1))

        # Take a step toward minimising the energy unless we have converged.
        control_points = jnp.where(
            gradient_norm < GRADIENT_TOLERANCE,
            control_points,
            control_points - LEARNING_RATE * gradients,
        )

        return control_points, iteration + 1, gradient_norm, contours_buffer

    return jax.lax.while_loop(
        condition,
        body,
        (control_points, jnp.asarray(0), jnp.asarray(jnp.inf, dtype=control_points.dtype), contours_buffer),
    )


final_control_points, iterations, _, contours_buffer = fit(control_points)

n_stored = (int(iterations) + STORE_EVERY - 1) // STORE_EVERY
contours = np.asarray(contours_buffer[:n_stored])

# %%
# In order to plot the spline as a smooth line, we have to evaluate it
# more densely than just at the knots.
samples = np.asarray(basis_matrix @ final_control_points)

final_spline = splinebox.spline_curves.Spline(
    M=M, basis_function=basis_function, closed=True, control_points=final_control_points
)
final_knots = np.asarray(final_spline.knots)

# %%
# Finally, we can plot the result.
plt.imshow(img)
plt.scatter(initial_knots[:, 1], initial_knots[:, 0], marker="x", color="black", label="initial knots")
colors = matplotlib.colormaps["viridis"](np.linspace(0, 1, len(contours)))
for contour, color in zip(contours, colors, strict=True):
    plt.plot(contour[:, 1], contour[:, 0], color=color, alpha=0.2)
plt.scatter(final_knots[:, 1], final_knots[:, 0], marker="o", label="final final_knots")
plt.plot(samples[:, 1], samples[:, 0], label="spline")
plt.legend()
plt.show()
