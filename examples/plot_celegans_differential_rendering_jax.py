"""
Fitting a Worm with Differential Rendering using JAX
====================================================
This example fits a 3D spline to every frame of ``celegans.tif``. The spline's
coordinates are ``(x, y, d)``: ``x`` and ``y`` describe the centreline of the worm,
and ``d`` is its local thickness.

A small differentiable renderer draws the spline into an image. JAX autodiff compares
that rendering directly with the (blurred) microscope image and optimizes the spline
with JIT-compiled gradient steps. No segmented image or skeleton is needed.

Data Source: `WormSwin <https://zenodo.org/records/7456803>`_

Data Used: csb-1_dataset 24_2_1_1
"""

# sphinx_gallery_thumbnail_number = 2
# sphinx_gallery_tags = ["jax", "autodiff", "differential rendering", "2D"]

import jax
import jax.numpy as jnp
import matplotlib.animation
import matplotlib.pyplot as plt
import numpy as np
import optax
import scipy.ndimage
import skimage.io
import splinebox

# %%
# The Observations
# ----------------
# We build the targets from the original images. A Gaussian blur suppresses pixel noise
# and makes the image a smooth target for optimization. We normalize the entire stack
# globally to ``[0, 1]`` so that it matches the range of the renderer.

stack = skimage.io.imread("celegans.tif")
n_frames, height, width = stack.shape
targets = scipy.ndimage.gaussian_filter(stack.astype(np.float32), sigma=(0, 1.2, 1.2))
targets = (targets - np.min(targets)) / (np.max(targets) - np.min(targets))

fig, axes = plt.subplots(1, 2, figsize=(10, 2.5))
axes[0].imshow(stack[0], cmap="gray")
axes[0].set_title("Original frame")
axes[1].imshow(targets[0], cmap="gray")
axes[1].set_title("Blurred target")
plt.show()

# %%
# A Spline in (x, y, d)
# ---------------------
# Splinebox supplies the B-spline basis and its derivatives. Precomputing the basis
# matrices lets us evaluate the spline with a single matrix multiplication inside JAX,
# so the spline itself is fully differentiable. We use an open cubic spline.
#
# The spline is initialized as a horizontal line with constant thickness. The starting
# position, extent, and thickness are approximate values for the first frame of this
# dataset, chosen to avoid requiring a segmentation or skeleton.

M = 9
spline = splinebox.Spline(
    M=M,
    basis_function=splinebox.B3(),
    closed=False,
)
n_control_points = spline.M + 2 * spline.pad

initial_control_points = np.empty((n_control_points, 3), dtype=np.float32)
initial_control_points[:, 0] = np.linspace(5, 83, n_control_points)
initial_control_points[:, 1] = 43.0
initial_control_points[:, 2] = 6.0
spline.control_points = jnp.asarray(initial_control_points)

t = jnp.linspace(0, spline.M - 1, 100)
basis_matrix = spline.basis_matrix(t)
second_basis_matrix = spline.basis_matrix(t, derivative=2)

# %%
# Differentiable Rendering
# ------------------------
# Each sample on the curve contributes a disk with radius ``d / 2``. For every pixel we
# compute the smallest signed distance to any of the disks, which represents their
# union. A sigmoid softens the boundary and maps negative distances (inside the worm)
# to dark values and positive distances (outside) to bright values, producing a smooth
# variable-width tube that can be compared directly with the blurred microscope image.

pixels_y, pixels_x = jnp.meshgrid(jnp.arange(height), jnp.arange(width), indexing="ij")


def render(control_points):
    x = basis_matrix @ control_points[:, 0]
    y = basis_matrix @ control_points[:, 1]
    radius = 0.5 * (basis_matrix @ control_points[:, 2])

    distances = jnp.sqrt((y[:, None, None] - pixels_y[None]) ** 2 + (x[:, None, None] - pixels_x[None]) ** 2 + 1e-6)
    signed_distance = jnp.min(distances - radius[:, None, None], axis=0)
    return jax.nn.sigmoid(signed_distance)


# %%
# Image Loss and Optimization
# ---------------------------
# The renderer returns a dark tube on a bright background, directly comparable to the
# blurred observation. We minimize the mean squared error plus a small smoothness
# penalty on the spline's second derivatives.
#
# The optimization uses Optax's Adam optimizer. All steps run in one JIT-compiled
# ``jax.lax.scan``, and JAX computes the gradient with respect to every control point
# using autodiff.

SMOOTHNESS = 1e-4
N_ITERATIONS = 200
LEARNING_RATE = 0.08
OPTIMIZER = optax.adam(LEARNING_RATE)


def loss(parameters, target):
    control_points = parameters
    data_term = jnp.mean((render(control_points) - target) ** 2)

    second_derivatives = second_basis_matrix @ parameters
    smoothness = jnp.mean(jnp.sum(second_derivatives**2, axis=-1))
    return data_term + SMOOTHNESS * smoothness


value_and_grad = jax.value_and_grad(loss)


@jax.jit
def fit(parameters, target):
    optimizer_state = OPTIMIZER.init(parameters)

    def step(carry, _):
        parameters, optimizer_state = carry
        value, gradient = value_and_grad(parameters, target)
        updates, optimizer_state = OPTIMIZER.update(gradient, optimizer_state, parameters)
        parameters = optax.apply_updates(parameters, updates)
        return (parameters, optimizer_state), value

    (parameters, _), losses = jax.lax.scan(step, (parameters, optimizer_state), None, length=N_ITERATIONS)
    return parameters, losses


# %%
# Fitting the Movie
# -----------------
# Each frame is initialized from the previous frame's result, so one compiled ``fit``
# function tracks the entire movie.

splines = []
losses_per_frame = []

for frame_index in range(n_frames):
    new_control_points, frame_losses = fit(spline.control_points, jnp.asarray(targets[frame_index]))
    losses_per_frame.append(np.asarray(frame_losses))
    spline.control_points = new_control_points
    splines.append(spline.copy())

coordinates_per_frame = [np.asarray(frame_spline(t)) for frame_spline in splines]
centrelines = [coordinates[:, :2] for coordinates in coordinates_per_frame]
rendered_images = [np.asarray(render(frame_spline.control_points)) for frame_spline in splines]

# %%
# Inspecting the Result
# ---------------------
# The left panel overlays the fitted centreline on the original frame. The middle panel
# shows the rendered worm and the right panel shows the difference between the blurred
# target and the rendering.

fig, axes = plt.subplots(1, 3, figsize=(12, 3))
axes[0].imshow(stack[0], cmap="gray")
axes[0].plot(centrelines[0][:, 0], centrelines[0][:, 1], color="tab:red", linewidth=1.2)
axes[0].set_title("Fitted centreline")
axes[1].imshow(rendered_images[0], cmap="gray", vmin=0, vmax=1)
axes[1].set_title("Rendered")
diff = targets[0] - rendered_images[0]
vmax = np.max(np.abs(diff))
axes[2].imshow(diff, cmap="bwr", vmin=-vmax, vmax=vmax)
axes[2].set_title("Difference")
fig.tight_layout()
plt.show()

# %%
# The thickness is the third spline coordinate. Because the spline lives in 3D, we can
# inspect the fitted curve in ``(x, y, d)`` space as well as its thickness profile along
# the image-plane centreline. A few representative frames are shown in the loss and
# thickness plots; the 3D curve is shown for the first frame.

frames_to_plot = np.unique([0, n_frames // 2, n_frames - 1])

fig = plt.figure(figsize=(12, 3.5))
loss_axis = fig.add_subplot(1, 3, 1)
for frame_index in frames_to_plot:
    loss_axis.plot(losses_per_frame[frame_index], label=f"frame {frame_index}")
loss_axis.set(xlabel="Iteration", ylabel="Loss", title="Convergence")
loss_axis.legend(fontsize=8)

thickness_axis = fig.add_subplot(1, 3, 2)
for frame_index in frames_to_plot:
    coordinates = coordinates_per_frame[frame_index]
    xy = coordinates[:, :2]
    arc_length = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=-1))))
    thickness_axis.plot(arc_length, coordinates[:, 2], label=f"frame {frame_index}")
thickness_axis.set(xlabel="Centreline arc length (pixels)", ylabel="Thickness d (pixels)", title="Fitted thickness")
thickness_axis.legend(fontsize=8)

spline_axis = fig.add_subplot(1, 3, 3, projection="3d")
coordinates = coordinates_per_frame[0]
spline_axis.plot(coordinates[:, 0], coordinates[:, 1], coordinates[:, 2])
spline_axis.set(xlabel="x", ylabel="y", zlabel="d", title="Spline in (x, y, d)")
fig.tight_layout()
plt.show()

# %%
# Tracking the Worm
# -----------------
# The animation shows the original frame with its fitted centreline alongside the
# rendered tube, whose width follows the spline's thickness coordinate.


def update(frame_index):
    original_image.set_data(stack[frame_index])
    rendered_image.set_data(rendered_images[frame_index])
    line.set_data(centrelines[frame_index][:, 0], centrelines[frame_index][:, 1])
    title.set_text(f"Frame {frame_index}: original + fitted centreline")
    return original_image, rendered_image, line, title


fig, axes = plt.subplots(1, 2, figsize=(10, 3))
original_image = axes[0].imshow(stack[0], cmap="gray")
(line,) = axes[0].plot(centrelines[0][:, 0], centrelines[0][:, 1], color="tab:red", linewidth=1.2)
title = axes[0].set_title("Frame 0: original + fitted centreline")
rendered_image = axes[1].imshow(rendered_images[0], cmap="gray", vmin=0, vmax=1)
axes[1].set_title("Rendered worm")
animation = matplotlib.animation.FuncAnimation(fig, update, frames=n_frames, interval=100, blit=True)
plt.show()
