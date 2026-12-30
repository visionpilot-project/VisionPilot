# This file is modified from https://github.com/open-mmlab/mmdetection3d/blob/master/mmdet3d/ops/iou3d/iou3d_utils.py
# VisionPilot: the compiled CUDA op (iou3d_op) is replaced by plain PyTorch, so nothing has to be built on Windows.
#
# Boxes are [x1, y1, x2, y2, angle]: the corners before rotation, then a clockwise rotation around the center.

import torch


def _corners(boxes):
    """(N, 5) boxes -> (N, 4, 2) rotated corners."""
    center = (boxes[:, None, :2] + boxes[:, None, 2:4]) / 2
    half = (boxes[:, None, 2:4] - boxes[:, None, :2]) / 2
    signs = boxes.new_tensor([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    offset = signs[None] * half
    cos, sin = torch.cos(boxes[:, 4:5]), torch.sin(boxes[:, 4:5])
    x = offset[..., 0] * cos + offset[..., 1] * sin
    y = -offset[..., 0] * sin + offset[..., 1] * cos
    return torch.stack([x, y], dim=-1) + center


def _inside(points, boxes, margin=1e-5):
    """points (N, M, 4, 2), boxes broadcastable to (N, M, 5) -> (N, M, 4) mask of points inside their box."""
    center = (boxes[..., None, :2] + boxes[..., None, 2:4]) / 2
    half = (boxes[..., None, 2:4] - boxes[..., None, :2]) / 2
    offset = points - center
    cos, sin = torch.cos(boxes[..., 4:5]), torch.sin(boxes[..., 4:5])
    x = offset[..., 0] * cos - offset[..., 1] * sin
    y = offset[..., 0] * sin + offset[..., 1] * cos
    return (x.abs() < half[..., 0] + margin) & (y.abs() < half[..., 1] + margin)


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def boxes_overlap_bev(boxes_a, boxes_b):
    """Calculate boxes Overlap in the bird view.

    Args:
        boxes_a (torch.Tensor): Input boxes a with shape (M, 5).
        boxes_b (torch.Tensor): Input boxes b with shape (N, 5).

    Returns:
        ans_overlap (torch.Tensor): Overlap result with shape (M, N).
    """
    m, n = boxes_a.shape[0], boxes_b.shape[0]
    if m == 0 or n == 0:
        return boxes_a.new_zeros((m, n))

    # Double precision: the boxes are small compared to their distance from the origin
    a, b = boxes_a.double(), boxes_b.double()
    corners_a = _corners(a)[:, None].expand(m, n, 4, 2)
    corners_b = _corners(b)[None].expand(m, n, 4, 2)

    # The overlap is a convex polygon. Its vertices are corners of one box inside the other, and edge crossings
    edges_a = (corners_a.roll(-1, dims=2) - corners_a)[:, :, :, None]  # (m, n, 4, 1, 2)
    edges_b = (corners_b.roll(-1, dims=2) - corners_b)[:, :, None]  # (m, n, 1, 4, 2)
    between = corners_b[:, :, None] - corners_a[:, :, :, None]  # (m, n, 4, 4, 2)
    denom = _cross(edges_a, edges_b)
    parallel = denom.abs() < 1e-9
    safe_denom = torch.where(parallel, torch.ones_like(denom), denom)
    t = _cross(between, edges_b) / safe_denom
    u = _cross(between, edges_a) / safe_denom
    crossing = ~parallel & (t >= 0) & (t <= 1) & (u >= 0) & (u <= 1)
    crossings = corners_a[:, :, :, None] + t[..., None] * edges_a

    points = torch.cat([corners_a, corners_b, crossings.reshape(m, n, 16, 2)], dim=2)  # (m, n, 24, 2)
    valid = torch.cat([_inside(corners_a, b[None]), _inside(corners_b, a[:, None]),
                       crossing.reshape(m, n, 16)], dim=2)

    # Sort the vertices by angle around their mean, then use the shoelace formula
    count = valid.sum(dim=2, keepdim=True)
    mean = (points * valid[..., None]).sum(dim=2, keepdim=True) / count.clamp(min=1)[..., None]
    points = points - mean
    angle = torch.atan2(points[..., 1], points[..., 0]).masked_fill(~valid, float('inf'))
    order = angle.argsort(dim=2)
    points = points.gather(2, order[..., None].expand(-1, -1, -1, 2))
    # Unused slots repeat the first vertex, so they add no area
    points = torch.where(valid.gather(2, order)[..., None], points, points[:, :, :1])
    area = _cross(points, points.roll(-1, dims=2)).sum(dim=2).abs() / 2
    return torch.where(count[..., 0] >= 3, area, torch.zeros_like(area)).to(boxes_a.dtype)


def boxes_iou_bev(boxes_a, boxes_b):
    """Calculate boxes IoU in the bird view.

    Args:
        boxes_a (torch.Tensor): Input boxes a with shape (M, 5).
        boxes_b (torch.Tensor): Input boxes b with shape (N, 5).

    Returns:
        ans_iou (torch.Tensor): IoU result with shape (M, N).
    """
    overlap = boxes_overlap_bev(boxes_a, boxes_b)
    area_a = (boxes_a[:, 2] - boxes_a[:, 0]) * (boxes_a[:, 3] - boxes_a[:, 1])
    area_b = (boxes_b[:, 2] - boxes_b[:, 0]) * (boxes_b[:, 3] - boxes_b[:, 1])
    return overlap / (area_a[:, None] + area_b[None] - overlap).clamp(min=1e-8)


def nms_cuda(boxes, scores, thresh, pre_maxsize=None, post_max_size=None):
    """Rotated non maximum suppression. Works on CPU and GPU, the name is kept from the original.

    Args:
        boxes (torch.Tensor): Input boxes with the shape of [N, 5]
            ([x1, y1, x2, y2, ry]).
        scores (torch.Tensor): Scores of boxes with the shape of [N].
        thresh (float): Threshold.
        pre_maxsize (int): Max size of boxes before nms. Default: None.
        post_maxsize (int): Max size of boxes after nms. Default: None.

    Returns:
        torch.Tensor: Indexes after nms.
    """
    order = scores.sort(0, descending=True)[1]
    if pre_maxsize is not None:
        order = order[:pre_maxsize]
    boxes = boxes[order]

    # The IoU matrix is computed at once, the greedy pass over it is faster on the CPU
    overlaps = (boxes_iou_bev(boxes, boxes) > thresh).cpu().numpy()
    suppressed = overlaps.diagonal() & False
    keep = []
    for i in range(len(overlaps)):
        if not suppressed[i]:
            keep.append(i)
            suppressed = suppressed | overlaps[i]
    keep = order[torch.tensor(keep, dtype=torch.long, device=order.device)]
    if post_max_size is not None:
        keep = keep[:post_max_size]
    return keep
