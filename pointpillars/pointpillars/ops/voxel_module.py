# This file is modified from https://github.com/open-mmlab/mmdetection3d/blob/master/mmdet3d/ops/voxel/voxelize.py
# VisionPilot: the compiled CUDA op (voxel_op) is replaced by plain PyTorch, so nothing has to be built on Windows.

import torch
import torch.nn as nn


@torch.no_grad()
def hard_voxelize(points, voxel_size, coors_range, max_points, max_voxels):
    """Group points into voxels, with the same result as the original op.

    Voxels are ordered by their first point. Each keeps its first max_points points, and only the first
    max_voxels voxels are kept.

    Args:
        points: [N, ndim] float tensor, the first three columns are x, y, z
        voxel_size: [x, y, z] size of a voxel
        coors_range: [x_min, y_min, z_min, x_max, y_max, z_max], points outside are dropped
    Returns:
        voxels: [M, max_points, ndim], zero padded
        coors: [M, 3] int tensor with the (x, y, z) index of each voxel
        num_points: [M] int tensor, points per voxel (at most max_points)
    """
    low = points.new_tensor(coors_range[:3])
    size = points.new_tensor(voxel_size)
    grid = torch.round((points.new_tensor(coors_range[3:]) - low) / size).long()

    coors = torch.floor((points[:, :3] - low) / size).long()
    inside = ((coors >= 0) & (coors < grid)).all(dim=1)
    points, coors = points[inside], coors[inside]
    n = points.size(0)
    if n == 0:
        return (points.new_zeros((0, max_points, points.size(1))),
                coors.new_zeros((0, 3), dtype=torch.int), coors.new_zeros((0, ), dtype=torch.int))

    # Number the voxels in the order in which their first point appears
    keys = (coors[:, 2] * grid[1] + coors[:, 1]) * grid[0] + coors[:, 0]
    unique_keys, voxel_ids = torch.unique(keys, return_inverse=True)
    index = torch.arange(n, device=points.device)
    first = index.new_full((unique_keys.size(0), ), n).scatter_reduce_(0, voxel_ids, index, reduce='amin')
    first, order = first.sort()
    rank = torch.empty_like(order)
    rank[order] = torch.arange(order.size(0), device=points.device)
    voxel_ids = rank[voxel_ids]

    # Position of each point inside its voxel. The stable sort keeps the input order
    sorted_ids, perm = torch.sort(voxel_ids, stable=True)
    counts = torch.bincount(sorted_ids)
    starts = counts.cumsum(0) - counts
    slot = index - starts[sorted_ids]

    num_voxels = min(counts.size(0), max_voxels)
    keep = (slot < max_points) & (sorted_ids < num_voxels)
    voxels = points.new_zeros((num_voxels, max_points, points.size(1)))
    voxels[sorted_ids[keep], slot[keep]] = points[perm[keep]]

    return voxels, coors[first[:num_voxels]].int(), counts[:num_voxels].clamp(max=max_points).int()


class Voxelization(nn.Module):

    def __init__(self,
                 voxel_size,
                 point_cloud_range,
                 max_num_points,
                 max_voxels):
        """
        Args:
            voxel_size (list): list [x, y, z] size of three dimension
            point_cloud_range (list):
                [x_min, y_min, z_min, x_max, y_max, z_max]
            max_num_points (int): max number of points per voxel
            max_voxels (tuple): max number of voxels in
                (training, testing) time
        """
        super().__init__()
        self.voxel_size = voxel_size
        self.point_cloud_range = point_cloud_range
        self.max_num_points = max_num_points
        self.max_voxels = max_voxels

    def forward(self, input):
        """
        input: shape=(N, c)
        """
        max_voxels = self.max_voxels[0] if self.training else self.max_voxels[1]
        return hard_voxelize(input, self.voxel_size, self.point_cloud_range,
                             self.max_num_points, max_voxels)

    def extra_repr(self):
        return (f'voxel_size={self.voxel_size}, point_cloud_range={self.point_cloud_range}, '
                f'max_num_points={self.max_num_points}, max_voxels={self.max_voxels}')
