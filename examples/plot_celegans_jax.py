"""
Tracking the Undulating Motion of C. elegans with JAX
=====================================================
This example demonstrates how to track the characteristic undulating pattern of a moving C. elegans using splinebox with JAX as the array backend.

Instead of fitting a spline independently to every frame, we track the worm with an active contour. Starting from the spline fitted to the first frame, the spline is updated sequentially for each subsequent frame. JAX automatic differentiation and JIT compilation are used to optimize the spline.

Data Source: `WormSwin <https://zenodo.org/records/7456803>`_

Data Used: csb-1_dataset 24_2_1_1

Preprocessing:

* Background: Maximum projections of frames 75-187 (to account for minor movements).
* Background Subtraction: Subtracted from each frame.
* Cropping: Frames 141-187, focusing on a single worm centered at the bottom.
* Image Adjustment: Rotation, contrast adjustment, and conversion to 8-bit.
"""

# sphinx_gallery_thumbnail_number = 3
# sphinx_gallery_tags = ["jax", "2D"]

import jax
import jax.numpy as jnp
import matplotlib.animation
import matplotlib.pyplot as plt
import numpy as np
import scipy.ndimage
import skimage
import splinebox

# %%
# Load the data and inspect it
# ----------------------------

stack = skimage.io.imread("celegans.tif")


def _update0(i):
    mpl_img.set_array(stack[i])
    return (mpl_img,)


fig, ax = plt.subplots(figsize=(7, 3))
mpl_img = ax.imshow(stack[0], cmap="Greys_r")
ax.set(xlim=(0, stack.shape[2]), ylim=(0, stack.shape[1]))
animation = matplotlib.animation.FuncAnimation(fig, _update0, len(stack), interval=100, blit=True)
plt.show()

# %%
# Segmentation of the Worm
# ------------------------
# Next, we segment the worm using Otsu's thresholding method to prepare for spline fitting.

thresh = skimage.filters.threshold_otsu(stack)
mask = stack < thresh


def _update1(i):
    mpl_img.set_array(stack[i])
    mpl_mask.set_array(mask[i])
    return (mpl_img, mpl_mask)


fig, ax = plt.subplots(figsize=(7, 3))
mpl_img = ax.imshow(stack[0], cmap="Greys_r")
mpl_mask = ax.imshow(mask[0], cmap="Reds", alpha=0.5)
ax.set(xlim=(0, stack.shape[2]), ylim=(0, stack.shape[1]))
animation = matplotlib.animation.FuncAnimation(fig, _update1, len(stack), interval=100, blit=True)
plt.show()

# %%
# Tracking the Worm with Active Contours
# --------------------------------------
# First, we clean up the masks and compute a signed distance transform for every frame. The signed distance is positive inside the worm and negative outside. It provides a smooth image energy for the active contour.
#
# The first frame is still initialized from its skeleton, but all subsequent frames are tracked sequentially. This avoids fitting a new skeleton in every frame and preserves the ordering of the worm's head and tail.

cleaned_masks = []
for m in mask:
    label_img = skimage.measure.label(m)
    label_biggest = np.argmax(np.bincount(label_img.flatten())[1:]) + 1
    m = label_img == label_biggest
    m = skimage.morphology.binary_opening(m)
    m = skimage.morphology.remove_small_holes(m, area_threshold=7)
    cleaned_masks.append(m)


def signed_distance(binary_mask):
    return scipy.ndimage.distance_transform_edt(binary_mask) - scipy.ndimage.distance_transform_edt(~binary_mask)


M = 7
basis_function = splinebox.basis_functions.Exponential(M)
initial_spline = splinebox.spline_curves.Spline(M=M, basis_function=basis_function, closed=False)
skeleton = skimage.morphology.skeletonize(cleaned_masks[0])
coords = np.stack(np.where(skeleton), axis=-1)
coords = coords[np.argsort(coords[:, 1])]
initial_spline.fit(coords)

# %%
# We evaluate the spline at a fixed set of parameters and precompute the basis matrices for its position, first derivative, and second derivative. An exponential basis function is selected for the spline to enable the generation of trigonometric functions.
#
# The active-contour energy has four terms:
#
# 1. An image energy that compares the signed distance of the worm mask with a slab around the spline. The slab follows the local width of the worm in the first frame. This keeps the spline centered on the worm and aligned with its width.
# 2. A curvature energy that penalizes the squared second derivative of the spline.
# 3. A length energy that keeps the spline's length close to its initial length and prevents it from shrinking.
# 4. A weak temporal energy that keeps the update close to the spline from the previous frame.

samples = jnp.linspace(0, M - 1, 80)
basis_matrix = jnp.asarray(initial_spline.basis_matrix(np.asarray(samples)).toarray())
first_derivative_basis_matrix = jnp.asarray(initial_spline.basis_matrix(np.asarray(samples), derivative=1).toarray())
second_derivative_basis_matrix = jnp.asarray(initial_spline.basis_matrix(np.asarray(samples), derivative=2).toarray())

control_points = jnp.asarray(initial_spline.control_points, dtype=jnp.float32)
initial_contour = basis_matrix @ control_points
initial_distance = jnp.asarray(signed_distance(cleaned_masks[0]), dtype=jnp.float32)
width_profile = jax.scipy.ndimage.map_coordinates(
    initial_distance, jnp.moveaxis(initial_contour, -1, 0), order=1, mode="nearest"
)
endpoint_widths = jnp.stack((width_profile[0], width_profile[-1]))
initial_length = jnp.sum(jnp.linalg.norm(jnp.diff(initial_contour, axis=0), axis=-1))
profile_offsets = jnp.linspace(-10.0, 10.0, 11)

CURVATURE_WEIGHT = 0.05
LENGTH_WEIGHT = 0.03
TEMPORAL_WEIGHT = 0.02
ENDPOINT_WEIGHT = 10.0
MAX_ITERATIONS = 500
LEARNING_RATE = 0.1


def energy(control_points, distance, previous_control_points):
    contour = basis_matrix @ control_points
    tangent = first_derivative_basis_matrix @ control_points
    tangent = tangent / (jnp.linalg.norm(tangent, axis=-1, keepdims=True) + 1e-8)
    normal = jnp.stack((-tangent[:, 1], tangent[:, 0]), axis=-1)

    profile_points = contour[:, None, :] + profile_offsets[None, :, None] * normal[:, None, :]
    profile = jax.scipy.ndimage.map_coordinates(distance, jnp.moveaxis(profile_points, -1, 0), order=1, mode="nearest")
    profile_model = width_profile[:, None] - jnp.abs(profile_offsets)[None, :]
    image_energy = jnp.mean((profile - profile_model) ** 2)

    # Constrain the two endpoints separately since they carry most of the information about the worm's extent.
    endpoints = jax.scipy.ndimage.map_coordinates(
        distance, jnp.stack((contour[0], contour[-1]), axis=-1), order=1, mode="nearest"
    )
    endpoint_energy = jnp.mean((endpoints - endpoint_widths) ** 2)

    second_derivative = second_derivative_basis_matrix @ control_points
    curvature_energy = 0.5 * jnp.mean(jnp.sum(second_derivative**2, axis=-1))

    length = jnp.sum(jnp.linalg.norm(jnp.diff(contour, axis=0), axis=-1))
    length_energy = (length - initial_length) ** 2

    temporal_energy = jnp.mean((control_points - previous_control_points) ** 2)

    return (
        image_energy
        + CURVATURE_WEIGHT * curvature_energy
        + LENGTH_WEIGHT * length_energy
        + ENDPOINT_WEIGHT * endpoint_energy
        + TEMPORAL_WEIGHT * temporal_energy
    )


value_and_grad = jax.value_and_grad(energy)


@jax.jit
def fit_frame(control_points, distance, previous_control_points):
    first_moment = jnp.zeros_like(control_points)
    second_moment = jnp.zeros_like(control_points)

    def step(carry, iteration):
        control_points, first_moment, second_moment = carry
        value, gradient = value_and_grad(control_points, distance, previous_control_points)

        first_moment = 0.9 * first_moment + 0.1 * gradient
        second_moment = 0.999 * second_moment + 0.001 * gradient**2
        corrected_first_moment = first_moment / (1 - 0.9 ** (iteration + 1))
        corrected_second_moment = second_moment / (1 - 0.999 ** (iteration + 1))
        control_points = control_points - LEARNING_RATE * corrected_first_moment / (
            jnp.sqrt(corrected_second_moment) + 1e-8
        )
        return (control_points, first_moment, second_moment), value

    (control_points, _, _), _ = jax.lax.scan(
        step, (control_points, first_moment, second_moment), jnp.arange(MAX_ITERATIONS)
    )
    return control_points


# %%
# To help the active contour capture the worm's motion between frames, we first translate the previous spline by the change in the masks' centers of mass. The jitted optimization then updates the spline's shape using the current frame's signed distance. Since the shapes of all arrays are fixed, the function is compiled only once and reused for every frame.

mask_centers = [np.mean(np.argwhere(m), axis=0) for m in cleaned_masks]
control_points_per_frame = [control_points]
previous_control_points = control_points

for i in range(1, len(cleaned_masks)):
    shift = jnp.asarray(mask_centers[i] - mask_centers[i - 1], dtype=jnp.float32)
    previous_control_points = previous_control_points + shift
    distance = jnp.asarray(signed_distance(cleaned_masks[i]), dtype=jnp.float32)
    control_points = fit_frame(previous_control_points, distance, previous_control_points)
    control_points_per_frame.append(control_points)
    previous_control_points = control_points

splines = [
    splinebox.spline_curves.Spline(
        M=M, basis_function=basis_function, closed=False, control_points=np.asarray(control_points)
    )
    for control_points in control_points_per_frame
]

t = np.linspace(0, M - 1, 500)


def _update2(i):
    mpl_img.set_array(stack[i])
    vals = splines[i](t)
    mpl_line.set_data(vals[:, 1], vals[:, 0])
    return (mpl_img, mpl_line)


fig, ax = plt.subplots(figsize=(7, 3))
mpl_img = ax.imshow(stack[0], cmap="Greys_r")
vals = splines[0](t)
(mpl_line,) = ax.plot(vals[:, 1], vals[:, 0])
ax.set(xlim=(0, stack.shape[2]), ylim=(0, stack.shape[1]))
animation = matplotlib.animation.FuncAnimation(fig, _update2, len(stack), interval=100, blit=True)
plt.show()

# %%
# Analyzing the Undulating Motion
# -------------------------------
# To focus on the undulating motion, we translate the splines to their center of mass and rotate them to align horizontally.

for spline in splines:
    start_point = np.squeeze(spline(0))
    stop_point = np.squeeze(spline(spline.M - 1))
    angle = np.arctan2(*(stop_point - start_point))
    c = np.cos(angle)
    s = np.sin(angle)
    rot_matrix = np.array([[c, -s], [s, c]])
    spline.rotate(rot_matrix)
    com = np.mean(spline(t), axis=0)
    spline.translate(-com)

# %%
# Finally, we visualize the isolated undulating movement and its associated curvature.


def _update3(i):
    vals = splines[i](t)
    curvature = splines[i].curvature(t)
    normals = splines[i].normal(t)
    comb = vals + d * curvature[:, np.newaxis] * normals
    for p, mpl_tooth in zip(ps, mpl_teeth, strict=True):
        mpl_tooth.set_data([[vals[p, 1], comb[p, 1]], [vals[p, 0], comb[p, 0]]])
    mpl_curvature.set_data(comb[:, 1], comb[:, 0])
    mpl_line.set_data(vals[:, 1], vals[:, 0])
    return (*mpl_teeth, mpl_curvature, mpl_line)


fig, ax = plt.subplots(figsize=(7, 3))
vals = splines[0](t)
curvature = splines[0].curvature(t)
normals = splines[0].normal(t)
d = 50
comb = vals + d * curvature[:, np.newaxis] * normals
mpl_teeth = []
ps = np.arange(0, len(comb), 10)
for p in ps:
    mpl_teeth.extend(ax.plot([vals[p, 1], comb[p, 1]], [vals[p, 0], comb[p, 0]], color="#568b22"))
(mpl_curvature,) = ax.plot(comb[:, 1], comb[:, 0])
(mpl_line,) = ax.plot(vals[:, 1], vals[:, 0])
ax.set(xlim=(-60, 60), ylim=(-25, 25))
animation = matplotlib.animation.FuncAnimation(fig, _update3, len(stack), interval=100, blit=True)
plt.show()
