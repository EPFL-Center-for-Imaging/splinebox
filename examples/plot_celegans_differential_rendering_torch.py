"""
Fitting a Worm with Differential Rendering using PyTorch
========================================================
This example fits a 3D spline to every frame of ``celegans.tif``. The spline's
coordinates are ``(x, y, d)``: ``x`` and ``y`` describe the centreline of the worm,
and ``d`` is its local thickness.

A small differentiable renderer draws the spline into an image. PyTorch autodiff compares
that rendering directly with the (blurred) microscope image and optimizes the spline
with gradient steps. No segmented image or skeleton is needed.

Data Source: `WormSwin <https://zenodo.org/records/7456803>`_

Data Used: csb-1_dataset 24_2_1_1
"""

# sphinx_gallery_thumbnail_number = 2
# sphinx_gallery_tags = ["pytorch", "autodiff", "differential rendering", "2D"]

import matplotlib.animation
import matplotlib.pyplot as plt
import numpy as np
import scipy.ndimage
import skimage.io
import splinebox
import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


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
# Splinebox can evaluate the spline and its derivatives directly through the
# :meth:`~splinebox.spline_curves.Spline.__call__` method. Because the control points
# are PyTorch tensors, gradients flow through this evaluation automatically. We use an
# open cubic spline.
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
spline.control_points = torch.tensor(initial_control_points, dtype=torch.float32, device=DEVICE)

t = torch.linspace(0, spline.M - 1, 100, device=DEVICE)

# %%
# Differentiable Rendering
# ------------------------
# Each sample on the curve contributes a disk with radius ``d / 2``. For every pixel we
# compute the smallest signed distance to any of the disks, which represents their
# union. A sigmoid softens the boundary and maps negative distances (inside the worm)
# to dark values and positive distances (outside) to bright values, producing a smooth
# variable-width tube that can be compared directly with the blurred microscope image.

pixels_y, pixels_x = torch.meshgrid(
    torch.arange(height, dtype=torch.float32, device=DEVICE),
    torch.arange(width, dtype=torch.float32, device=DEVICE),
    indexing="ij",
)


def render(spline):
    coordinates = spline(t)
    x = coordinates[:, 0]
    y = coordinates[:, 1]
    radius = 0.5 * coordinates[:, 2]

    distances = torch.sqrt((y[:, None, None] - pixels_y[None]) ** 2 + (x[:, None, None] - pixels_x[None]) ** 2 + 1e-6)
    signed_distance = torch.min(distances - radius[:, None, None], dim=0).values
    return torch.sigmoid(signed_distance)


# %%
# Image Loss and Optimization
# ---------------------------
# The renderer returns a dark tube on a bright background, directly comparable to the
# blurred observation. We minimize the mean squared error plus a small smoothness
# penalty on the spline's second derivatives.
#
# The optimization uses PyTorch's Adam optimizer. PyTorch computes the gradient with
# respect to every control point using autodiff through the spline evaluation and the
# differentiable renderer.

SMOOTHNESS = 1e-4
N_ITERATIONS = 200
LEARNING_RATE = 0.08


def loss(spline, target):
    data_term = torch.mean((render(spline) - target) ** 2)

    second_derivatives = spline(t, derivative=2)
    smoothness = torch.mean(torch.sum(second_derivatives**2, dim=-1))
    return data_term + SMOOTHNESS * smoothness


def fit(spline, target):
    parameters = spline.control_points.detach().clone().requires_grad_(True)
    spline.control_points = parameters
    optimizer = torch.optim.Adam([parameters], lr=LEARNING_RATE)

    losses = []
    for _ in range(N_ITERATIONS):
        optimizer.zero_grad()
        value = loss(spline, target)
        value.backward()
        optimizer.step()
        losses.append(value.detach())

    return spline, torch.stack(losses).cpu().numpy()


# %%
# Fitting the Movie
# -----------------
# Each frame is initialized from the previous frame's result, so the fitted spline
# tracks the entire movie.

splines = []
losses_per_frame = []

for frame_index in range(n_frames):
    target = torch.tensor(targets[frame_index], dtype=torch.float32, device=DEVICE)
    _, frame_losses = fit(spline, target)
    losses_per_frame.append(frame_losses)
    spline.control_points = spline.control_points.detach()
    splines.append(spline.copy())

with torch.no_grad():
    coordinates_per_frame = [frame_spline(t).cpu().numpy() for frame_spline in splines]
    centrelines = [coordinates[:, :2] for coordinates in coordinates_per_frame]
    rendered_images = [render(frame_spline).cpu().numpy() for frame_spline in splines]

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
