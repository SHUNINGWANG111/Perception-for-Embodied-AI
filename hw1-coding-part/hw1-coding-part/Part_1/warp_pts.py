import numpy as np
from est_homography import est_homography

def warp_pts(X, Y, interior_pts):
    """
    Warp interior_pts from video frame to logo frame
    using homography estimated from X -> Y
    """

    H = est_homography(X, Y)

    N = interior_pts.shape[0]
    warped_pts = []

    for i in range(N):
        x, y = interior_pts[i, 0], interior_pts[i, 1]

        p = np.array([x, y, 1.0])
        p_prime = H @ p

        # normalize homogeneous coordinate
        p_prime = p_prime / p_prime[2]

        warped_pts.append(p_prime[:2])

    warped_pts = np.array(warped_pts)
    return warped_pts
