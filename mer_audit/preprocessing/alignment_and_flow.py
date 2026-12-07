"""Frozen 224-pixel alignment and label-free 112-pixel motion encoding."""
from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

CANONICAL_WARP_SIZE = 224
SIZE = 112
FLOW_SCALE = 0.25
STRAIN_SCALE = 0.10
# Final 1.08x chart, in image-left to image-right order. Do not reapply zoom.
CANONICAL_5PT_224 = 224 * np.array(
    [[0.23, 0.304], [0.77, 0.304], [0.5, 0.5416], [0.3164, 0.7684], [0.6836, 0.7684]], dtype=np.float64
)


def create_tvl1_solver():
    if not hasattr(cv2, "optflow") or not hasattr(cv2.optflow, "DualTVL1OpticalFlow_create"):
        raise RuntimeError("Install opencv-contrib-python: the OpenCV Dual TV-L1 solver is required.")
    return cv2.optflow.DualTVL1OpticalFlow_create(
        tau=0.25, lambda_=0.15, theta=0.3, nscales=5, warps=5, epsilon=0.01,
        innnerIterations=30, outerIterations=10, scaleStep=0.8, gamma=0.0,
        medianFiltering=5, useInitialFlow=False,
    )


def estimate_onset_similarity_warp(landmarks_5pt: np.ndarray) -> np.ndarray:
    """Least-squares orientation-preserving similarity from the supplied native anchor."""
    points = np.asarray(landmarks_5pt, dtype=np.float64)
    if points.shape != (5, 2) or not np.isfinite(points).all():
        raise ValueError("Expected five finite pairs of native image coordinates.")
    x = points - points.mean(axis=0)
    y = CANONICAL_5PT_224 - CANONICAL_5PT_224.mean(axis=0)
    variance = np.square(x).sum() / len(points)
    if variance <= 0 or np.linalg.matrix_rank(x) < 2:
        raise ValueError("Degenerate facial landmarks.")
    left, values, right = np.linalg.svd(y.T @ x / len(points))
    correction = np.eye(2)
    if np.linalg.det(left @ right) < 0:
        correction[-1, -1] = -1
    rotation = left @ correction @ right
    scale = (values * np.diag(correction)).sum() / variance
    linear = scale * rotation
    if scale <= 0 or np.linalg.det(linear) <= 0:
        raise ValueError("Invalid similarity transform.")
    translation = CANONICAL_5PT_224.mean(axis=0) - linear @ points.mean(axis=0)
    return np.column_stack((linear, translation)).astype(np.float32)


def project_face_hull(polygon_xy: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Rasterize the anchor face outline on the aligned chart; landmarks alone are not a hull."""
    points = np.asarray(polygon_xy, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3 or not np.isfinite(points).all():
        raise ValueError("face_polygon_xy must contain at least three finite native coordinate pairs.")
    mapped = np.rint(cv2.transform(points[None], matrix)[0]).astype(np.int32)
    hull = cv2.convexHull(mapped)
    if cv2.contourArea(hull) <= 0:
        raise ValueError("Degenerate anchor face hull.")
    result = np.zeros((224, 224), np.uint8)
    cv2.fillConvexPoly(result, hull, 1)
    return result.astype(bool)


def warp_event_frames(raw_gray_frames: Sequence[np.ndarray], similarity_matrix: np.ndarray):
    """Share one native-to-chart warp; require all frames to share pixel geometry."""
    if len(raw_gray_frames) == 0:
        raise ValueError("No input frames.")
    first = np.asarray(raw_gray_frames[0]); matrix = np.asarray(similarity_matrix)
    if first.ndim != 2 or min(first.shape) < 2 or first.dtype != np.uint8:
        raise ValueError("Expected nonempty uint8 grayscale frames.")
    if matrix.shape != (2, 3) or not np.isfinite(matrix).all() or np.linalg.det(matrix[:, :2]) <= 0:
        raise ValueError("Expected an orientation-preserving 2x3 affine matrix.")
    h, w = first.shape
    grid = np.stack(np.meshgrid(np.arange(224), np.arange(224)), axis=-1).astype(np.float64)
    native = cv2.transform(grid, cv2.invertAffineTransform(matrix.astype(np.float64)))
    valid = (native[..., 0] >= 0) & (native[..., 0] <= w-1) & (native[..., 1] >= 0) & (native[..., 1] <= h-1)
    warped = []
    for frame in raw_gray_frames:
        if frame.shape != first.shape or frame.dtype != np.uint8:
            raise ValueError("Frame shape or pixel type changed within an event.")
        im = cv2.warpAffine(frame, matrix, (224, 224), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        im[~valid] = 0
        warped.append(im)
    return np.stack(warped), valid


def binary_mask(value, shape, name):
    mask = np.asarray(value)
    if mask.shape != shape or mask.dtype.kind not in 'bui' or not np.all((mask == 0) | (mask == 1)):
        raise ValueError(f"{name} must be a binary 0/1 mask with shape {shape}.")
    return mask.astype(bool, copy=False)


def _erode(mask, size):
    return cv2.erode(mask.astype(np.uint8), np.ones((size, size), np.uint8),
                     borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)


def _down_mask(mask):
    return cv2.resize(mask.astype(np.float32), (SIZE, SIZE), interpolation=cv2.INTER_AREA) >= 1.0


def compute_optical_strain(u, v):
    uy, ux = np.gradient(u)
    vy, vx = np.gradient(v)
    return np.sqrt(ux * ux + vy * vy + 0.5 * (uy + vx) ** 2)


def sample_uniform_t9_indices(onset: int, offset: int, available_indices: Sequence[int] | None = None):
    """Choose nearest available internal frames, breaking ties early; never replace an endpoint."""
    if offset <= onset:
        raise ValueError("Expected onset < offset.")
    want = [onset + (k * (offset - onset) + 4) // 8 for k in range(9)]
    if available_indices is None:
        return want
    actual = sorted(k for k in available_indices if onset <= k <= offset)
    if not actual or actual[0] != onset or actual[-1] != offset:
        raise ValueError("Both actual interval endpoints must be present.")
    return [min(actual, key=lambda j: (abs(j - k), j)) for k in want]


def _encode(frames, valid, hull, common, sym, pairs, frame_ids, solver):
    valid = binary_mask(valid, (224, 224), 'valid_224')
    hull = binary_mask(hull, (224, 224), 'face_hull_224')
    common = binary_mask(common, (224, 224), 'common_support_224')
    sym = binary_mask(sym, (112, 112), 'sym112_mask')
    if not sym.any() or not np.array_equal(sym, sym[:, ::-1]):
        raise ValueError("Expected a nonempty bilaterally symmetric output mask.")
    support = common & valid
    safe = _erode(_down_mask(support), 3)
    roi = safe & _erode(_down_mask(hull & valid), 5)
    if np.count_nonzero(roi) <= 100 or np.any(_erode(sym, 3) & ~safe):
        raise ValueError("Insufficient native support for the inner-face core or the median ROI.")
    masked = np.where(support[None], frames, np.uint8(0))
    if any(np.ptp(im[support]) == 0 for im in masked):
        raise ValueError("Flat image within supported face region.")
    images = [cv2.resize(im, (SIZE, SIZE), interpolation=cv2.INTER_AREA) for im in masked]
    if frame_ids is None:
        frame_ids = list(range(len(images)))
    if len(frame_ids) != len(images):
        raise ValueError("Expected one frame index for every sampled frame.")
    solver = create_tvl1_solver() if solver is None else solver
    codes = []
    for i, j in pairs:
        if frame_ids[i] == frame_ids[j]:
            if not np.array_equal(frames[i], frames[j]):
                raise ValueError("Duplicate frame index points to different image content.")
            codes.append(np.zeros((3, SIZE, SIZE), np.float32)); continue
        uv = solver.calc(images[i], images[j], None)
        if uv.shape != (SIZE, SIZE, 2) or not np.isfinite(uv).all():
            raise RuntimeError("Invalid TV-L1 flow field.")
        u, v = np.moveaxis(uv - np.median(uv[roi], axis=0), -1, 0)
        strain = compute_optical_strain(u, v)
        code = np.stack((np.arcsinh(u / FLOW_SCALE), np.arcsinh(v / FLOW_SCALE),
                         np.arcsinh(strain / STRAIN_SCALE))).astype(np.float32)
        code[:, ~(safe & sym)] = 0
        codes.append(code)
    return np.stack(codes)


def build_keyframe_flow_code(frames_3x224, valid_224, face_hull_224, common_support_224, sym112_mask,
                             flow_solver=None, *, frame_ids=None):
    if frames_3x224.shape != (3, 224, 224) or frames_3x224.dtype != np.uint8:
        raise ValueError("Expected three uint8 grayscale 224x224 chart frames.")
    return _encode(frames_3x224, valid_224, face_hull_224, common_support_224, sym112_mask,
                   ((0, 1), (1, 2)), frame_ids, flow_solver)


def build_t9_flow_codes(frames_9x224, valid_224, face_hull_224, common_support_224, sym112_mask,
                        mode='ref', flow_solver=None, *, frame_ids=None):
    if frames_9x224.shape != (9, 224, 224) or frames_9x224.dtype != np.uint8:
        raise ValueError("Expected nine uint8 grayscale 224x224 chart frames.")
    if mode not in ('ref', 'step'):
        raise ValueError("mode must be 'ref' or 'step'.")
    pairs = [(0 if mode == 'ref' else j-1, j) for j in range(1, 9)]
    return _encode(frames_9x224, valid_224, face_hull_224, common_support_224, sym112_mask,
                   pairs, frame_ids, flow_solver)
