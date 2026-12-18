"""
Active Contours with PyTorch
============================

This example demonstrates a basic active contours (snakes) implementation using splinebox with PyTorch as the array backend.
It makes use of PyTorch's optimisation framework and automatic differentiation to fit a spline contour to the astronaut's head.
"""

# sphinx_gallery_thumbnail_number = 4
# sphinx_gallery_tags = ["pytorch", "2D"]

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import scipy
import skimage
import splinebox
import torch
import torch.nn.functional as F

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
# for the contour, and convert it to a PyTorch tensor.
SIGMA = 3
smoothed_edge = scipy.ndimage.gaussian_filter(edge, SIGMA, mode="nearest", output=float)
edge_torch = torch.tensor(smoothed_edge, dtype=torch.float32)


def sample_image(img, coords):
    """Sample ``img`` at ``(y, x)`` coordinates using bilinear interpolation."""
    height, width = img.shape
    # grid_sample expects coordinates in (x, y) order normalized to [-1, 1].
    grid = torch.stack(
        [
            (2 * coords[:, 1] + 1) / width - 1,
            (2 * coords[:, 0] + 1) / height - 1,
        ],
        dim=-1,
    )
    samples = F.grid_sample(
        img.unsqueeze(0).unsqueeze(0),
        grid.unsqueeze(0).unsqueeze(0),
        mode="bilinear",
        padding_mode="zeros",
        align_corners=False,
    )
    return samples.squeeze()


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
# using the knots we generated above. The control points are stored as a leaf
# PyTorch tensor that requires gradients so that the optimiser can update them.
spline = splinebox.spline_curves.Spline(M=M, basis_function=splinebox.basis_functions.B3(), closed=True)
spline.knots = knots
spline.control_points = torch.tensor(spline.control_points, dtype=torch.float32, requires_grad=True)

t = torch.linspace(0, M, 400)
contour = spline(t).detach().numpy()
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
# Both energy terms are computed with differentiable PyTorch operations, so their
# gradients with respect to the control points are obtained automatically with
# backpropagation through the spline evaluation and the bilinear image sampler.

# Store intermediate contours
contours = []

t = torch.linspace(0, spline.M, 3000)[:-1]
optimizer = torch.optim.SGD([spline.control_points], lr=1.0)

for _ in range(5000):
    optimizer.zero_grad()

    contour = spline(t)

    # Image energy: negative sum of the sampled edge values along the contour.
    image_energy = -torch.sum(sample_image(edge_torch, contour))

    # Internal energy: penalise the squared magnitude of the second derivative.
    second_derivative = spline(t, derivative=2)
    internal_energy = 0.5 * torch.mean(torch.sum(second_derivative**2, dim=-1))

    loss = image_energy + internal_energy
    loss.backward()

    contours.append(contour.detach().cpu().numpy().copy())

    # The process has converged when the step size is small
    gradient_norm = torch.sum(torch.linalg.vector_norm(spline.control_points.grad, dim=1))
    if gradient_norm < 0.5:
        break

    # Take a step toward minimising the energy
    optimizer.step()

# %%
# In order to plot the spline as a smooth line, we have to evaluate it
# more densely than just at the knots.
samples = spline(t).detach().cpu().numpy()

final_knots = spline.knots.detach().cpu().numpy()

# %%
# Finally, we can plot the result.
plt.imshow(img)
plt.scatter(initial_knots[:, 1], initial_knots[:, 0], marker="x", color="black", label="initial knots")
contours = contours[::20]
colors = matplotlib.colormaps["viridis"](np.linspace(0, 1, len(contours)))
for contour, color in zip(contours, colors, strict=True):
    plt.plot(contour[:, 1], contour[:, 0], color=color, alpha=0.2)
plt.scatter(final_knots[:, 1], final_knots[:, 0], marker="o", label="final final_knots")
plt.plot(samples[:, 1], samples[:, 0], label="spline")
plt.legend()
plt.show()
