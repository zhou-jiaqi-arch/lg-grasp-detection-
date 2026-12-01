"""
Standard rotated-rectangle grasp evaluation metrics.
A predicted grasp (x, y, w, h, theta) is considered successful if:
  1. Angle difference <= 30 degrees (modulo 180 degrees due to gripper symmetry)
  2. Rotated rectangle Jaccard Index (IoU) >= 0.25
"""

import math
from typing import List, Tuple
import cv2
import numpy as np


def angle_diff_deg(theta1_rad: float, theta2_rad: float) -> float:
    """Compute smallest angle difference in degrees modulo 180 degrees."""
    diff = abs(math.degrees(theta1_rad - theta2_rad)) % 180.0
    return min(diff, 180.0 - diff)


def rotated_rect_iou(
    rect1: Tuple[float, float, float, float, float],
    rect2: Tuple[float, float, float, float, float],
) -> float:
    """
    Compute exact IoU between two 2D rotated rectangles.
    Each rect is (cx, cy, w, h, theta_rad).
    """
    cx1, cy1, w1, h1, t1 = rect1
    cx2, cy2, w2, h2, t2 = rect2
    if w1 <= 1e-3 or h1 <= 1e-3 or w2 <= 1e-3 or h2 <= 1e-3:
        return 0.0

    r1 = ((float(cx1), float(cy1)), (float(w1), float(h1)), float(math.degrees(t1)))
    r2 = ((float(cx2), float(cy2)), (float(w2), float(h2)), float(math.degrees(t2)))

    area1 = float(w1 * h1)
    area2 = float(w2 * h2)
    ret, inter_pts = cv2.rotatedRectangleIntersection(r1, r2)
    if ret == cv2.INTERSECT_NONE or inter_pts is None or len(inter_pts) < 3:
        return 0.0

    hull = cv2.convexHull(inter_pts, returnPoints=True)
    inter_area = float(cv2.contourArea(hull))
    union_area = area1 + area2 - inter_area
    if union_area <= 1e-6:
        return 0.0
    return max(0.0, min(1.0, inter_area / union_area))


def is_grasp_success(
    pred: Tuple[float, float, float, float, float],
    gt_list: List[Tuple[float, float, float, float, float]],
    iou_thresh: float = 0.25,
    angle_thresh_deg: float = 30.0,
) -> Tuple[bool, float]:
    """
    Check if predicted grasp matches at least one ground-truth grasp.
    Returns (is_success, best_iou_among_angle_valid).
    """
    best_iou = 0.0
    for gt in gt_list:
        if angle_diff_deg(pred[4], gt[4]) <= angle_thresh_deg:
            iou = rotated_rect_iou(pred, gt)
            if iou > best_iou:
                best_iou = iou
            if iou >= iou_thresh:
                return True, best_iou
    return False, best_iou


def decode_grasp_from_maps(
    q_map: np.ndarray,
    cos_map: np.ndarray,
    sin_map: np.ndarray,
    w_map: np.ndarray,
    h_map: np.ndarray,
    img_size: int = 224,
) -> Tuple[float, float, float, float, float]:
    """
    Decode top-1 grasp rectangle (cx, cy, w, h, theta_rad) from dense prediction maps.
    """
    q_smooth = cv2.GaussianBlur(q_map.astype(np.float32), (5, 5), 0)
    max_idx = int(np.argmax(q_smooth))
    cy, cx = divmod(max_idx, q_smooth.shape[1])

    cos_val = float(cos_map[cy, cx])
    sin_val = float(sin_map[cy, cx])
    theta = 0.5 * math.atan2(sin_val, cos_val)

    w = float(np.clip(w_map[cy, cx], 0.02, 1.0) * img_size)
    h = float(np.clip(h_map[cy, cx], 0.02, 1.0) * img_size)
    return (float(cx), float(cy), w, h, theta)


def rect_to_box_points(rect: Tuple[float, float, float, float, float]) -> np.ndarray:
    """Convert (cx, cy, w, h, theta_rad) to 4 corner points (4, 2) for visualization."""
    cx, cy, w, h, theta = rect
    c, s = math.cos(theta), math.sin(theta)
    dx, dy = w / 2.0, h / 2.0
    corners = np.array(
        [[-dx, -dy], [dx, -dy], [dx, dy], [-dx, dy]], dtype=np.float32
    )
    rot = np.array([[c, -s], [s, c]], dtype=np.float32)
    pts = corners @ rot.T + np.array([cx, cy], dtype=np.float32)
    return pts
