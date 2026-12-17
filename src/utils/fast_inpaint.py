import numpy as np
from scipy.ndimage import gaussian_filter, distance_transform_edt


def fast_vectorized_inpaint(arr, mask, smooth_sigma=2.0):
    # nearest neighbour
    _, nearest_idx = distance_transform_edt(mask, return_indices=True)
    filled = arr[nearest_idx[0], nearest_idx[1]]

    # to handle Voronoi
    sigma_3d = (smooth_sigma, smooth_sigma, 0.0)
    blurred = gaussian_filter(filled, sigma=sigma_3d)

    out = np.where(mask[..., None], blurred, arr)
    return out