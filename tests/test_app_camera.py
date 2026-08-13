import numpy as np

from universal_open3d_ml.app import OPEN3D_TO_GL_CAMERA, open3d_extrinsic_from_view_matrix


def test_open3d_extrinsic_from_view_matrix_matches_open3d_model_conversion() -> None:
    view = np.array(
        [
            [0.0, 0.0, -1.0, 3.0],
            [1.0, 0.0, 0.0, -2.0],
            [0.0, -1.0, 0.0, 5.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    extrinsic = open3d_extrinsic_from_view_matrix(view)
    model_after_open3d_setup = np.linalg.inv(extrinsic) @ OPEN3D_TO_GL_CAMERA

    np.testing.assert_allclose(model_after_open3d_setup, np.linalg.inv(view))

