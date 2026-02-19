import numpy as np

def est_homography(X, Y):
    """
    Estimate homography H such that Y ~ H * X
    X, Y: 4x2 arrays of corresponding points
    """

    N = X.shape[0]
    A = []

    for i in range(N):
        x, y = X[i, 0], X[i, 1]
        xp, yp = Y[i, 0], Y[i, 1]

        A.append([-x, -y, -1,  0,  0,  0, x*xp, y*xp, xp])
        A.append([ 0,  0,  0, -x, -y, -1, x*yp, y*yp, yp])

    A = np.array(A)

    # Solve Ah = 0 using SVD
    _, _, Vt = np.linalg.svd(A)
    h = Vt[-1, :]           # last row of V^T
    H = h.reshape(3, 3)

    return H
