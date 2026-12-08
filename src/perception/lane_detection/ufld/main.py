import sys
import os
import torch
import numpy as np
from pathlib import Path
import torchvision.transforms as transforms
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

from ufldv2.model.model_culane import get_model as get_culane_model
from ufldv2.utils.config import Config


from src.perception.lane_detection.slots import SLOT_LEFT_OUTER, SLOT_EGO_LEFT, SLOT_EGO_RIGHT, SLOT_RIGHT_OUTER


def pred2coords(
    pred,
    row_anchor,
    col_anchor,
    local_width=1,
    original_image_width=1640,
    original_image_height=590,
    min_row_exist_frac=0.5,
    min_col_exist_frac=0.25,
):
    """
    Decode UFLDv2 output into image points per lane line slot.

    Returns:
        dict slot -> float array (N, 2) of (u, v) pixels in the full frame. Slots whose line was not
        detected are missing from the dict, so a slot number always means the same line.
    """
    batch_size, num_grid_row, num_cls_row, num_lane_row = pred["loc_row"].shape
    batch_size, num_grid_col, num_cls_col, num_lane_col = pred["loc_col"].shape

    max_indices_row = pred["loc_row"].argmax(1).cpu()
    valid_row = pred["exist_row"].argmax(1).cpu()

    max_indices_col = pred["loc_col"].argmax(1).cpu()
    valid_col = pred["exist_col"].argmax(1).cpu()

    pred["loc_row"] = pred["loc_row"].cpu()
    pred["loc_col"] = pred["loc_col"].cpu()

    coords = {}
    row_lane_idx = [SLOT_EGO_LEFT, SLOT_EGO_RIGHT]
    col_lane_idx = [SLOT_LEFT_OUTER, SLOT_RIGHT_OUTER]

    for i in row_lane_idx:
        tmp = []
        if valid_row[0, :, i].sum() > num_cls_row * min_row_exist_frac:
            for k in range(valid_row.shape[1]):
                if valid_row[0, k, i]:
                    all_ind = torch.tensor(
                        list(
                            range(
                                max(0, max_indices_row[0, k, i] - local_width),
                                min(
                                    num_grid_row - 1,
                                    max_indices_row[0, k, i] + local_width,
                                )
                                + 1,
                            )
                        )
                    )

                    out_tmp = (
                        pred["loc_row"][0, all_ind, k, i].softmax(0)
                        * all_ind.float()
                    ).sum() + 0.5
                    out_tmp = out_tmp / (num_grid_row - 1) * original_image_width
                    tmp.append((float(out_tmp), float(row_anchor[k]) * original_image_height))
            coords[i] = np.array(tmp, dtype=np.float64).reshape(-1, 2)

    for i in col_lane_idx:
        tmp = []
        if valid_col[0, :, i].sum() > num_cls_col * min_col_exist_frac:
            for k in range(valid_col.shape[1]):
                if valid_col[0, k, i]:
                    all_ind = torch.tensor(
                        list(
                            range(
                                max(0, max_indices_col[0, k, i] - local_width),
                                min(
                                    num_grid_col - 1,
                                    max_indices_col[0, k, i] + local_width,
                                )
                                + 1,
                            )
                        )
                    )

                    out_tmp = (
                        pred["loc_col"][0, all_ind, k, i].softmax(0)
                        * all_ind.float()
                    ).sum() + 0.5
                    out_tmp = (
                        out_tmp / (num_grid_col - 1) * original_image_height
                    )
                    tmp.append((float(col_anchor[k]) * original_image_width, float(out_tmp)))
            coords[i] = np.array(tmp, dtype=np.float64).reshape(-1, 2)

    return coords


class UFLDv2Inference:
    def __init__(self, model_path, config_path, device=None, min_row_exist_frac=0.5, min_col_exist_frac=0.25):
        """
        Initialize UFLDv2 inference wrapper.

        Args:
            model_path (str): Path to the model checkpoint
            config_path (str): Path to the config file
            device (torch.device): Device to run inference on (cuda or cpu)
            min_row_exist_frac: Fraction of row anchors an ego line must be detected on to be kept
            min_col_exist_frac: Fraction of column anchors an outer line must be detected on to be kept
        """
        self.device = device or (torch.device('cuda:0') if torch.cuda.is_available() else torch.device('cpu'))
        self.model_path = Path(model_path)
        self.config_path = Path(config_path)
        self.min_row_exist_frac = min_row_exist_frac
        self.min_col_exist_frac = min_col_exist_frac

        self.cfg = self._load_config()
        self._setup_anchors()
        self.model = self._load_model()
        self.model.eval()

        self.img_transform = transforms.Compose([
            transforms.Resize((self.cfg.train_height, self.cfg.train_width)),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])

        print(f"[UFLDv2] Model loaded from {self.model_path}")
        print(f"[UFLDv2] Config: height={self.cfg.train_height}, width={self.cfg.train_width}, crop_ratio={self.cfg.crop_ratio}")
        print(f"[UFLDv2] Row anchors: {len(self.row_anchor)} points, Col anchors: {len(self.col_anchor)} points")

    def _load_config(self):
        """Load config from Python file."""
        cfg = Config.fromfile(str(self.config_path))
        return cfg

    def _setup_anchors(self):
        """Setup row and column anchors based on config."""
        self.row_anchor = torch.linspace(0.42, 1.0, self.cfg.num_row, dtype=torch.float32)
        self.col_anchor = torch.linspace(0.0, 1.0, self.cfg.num_col, dtype=torch.float32)

    def _load_model(self):
        """Load the model from checkpoint."""
        model = get_culane_model(self.cfg)
        model = model.to(self.device)

        if self.model_path.exists():
            checkpoint = torch.load(str(self.model_path), map_location=self.device)
            if 'model' in checkpoint:
                state_dict = checkpoint['model']
            else:
                state_dict = checkpoint

            compatible_state_dict = {}
            for k, v in state_dict.items():
                if 'module.' in k:
                    compatible_state_dict[k[7:]] = v
                else:
                    compatible_state_dict[k] = v

            model.load_state_dict(compatible_state_dict, strict=False)
            print(f"[UFLDv2] Loaded checkpoint from {self.model_path}")
        else:
            print(f"[UFLDv2] Warning: Model checkpoint not found at {self.model_path}")

        return model

    def _preprocess(self, image, debug=False):
        """Preprocess image for UFLDv2 inference."""
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)

        img_tensor = self.img_transform(image)
        img_tensor = img_tensor.unsqueeze(0).to(self.device)

        return img_tensor

    def infer(self, image, debug=False):
        """
        Run inference on an image and return the detected lane line points.

        Args:
            image (numpy array): RGB image (H, W, 3) in uint8. Image is cropped from bottom before processing.
            debug (bool): Whether to print debug info

        Returns:
            dict:
                lanes: slot -> float array (N, 2) of (u, v) points in full frame pixels (see SLOT_* constants),
                       only for detected lines
                max_points: slot -> number of anchors that slot is sampled on (for a detection quality ratio)
        """
        max_points = {
            SLOT_LEFT_OUTER: int(self.cfg.num_col),
            SLOT_EGO_LEFT: int(self.cfg.num_row),
            SLOT_EGO_RIGHT: int(self.cfg.num_row),
            SLOT_RIGHT_OUTER: int(self.cfg.num_col),
        }
        if image is None or image.size == 0:
            return {'lanes': {}, 'max_points': max_points}

        try:
            h_orig, w_orig = image.shape[:2]

            crop_h = int(h_orig * self.cfg.crop_ratio)
            cropped_image = image[h_orig - crop_h:, :, :]

            if debug:
                print(f"[UFLDv2] Original size: {h_orig}x{w_orig}, Cropped: {crop_h}px from bottom")

            img_tensor = self._preprocess(cropped_image, debug=debug)

            with torch.no_grad():
                pred = self.model(img_tensor)

            coords = pred2coords(
                pred,
                self.row_anchor,
                self.col_anchor,
                original_image_width=w_orig,
                original_image_height=h_orig,
                min_row_exist_frac=self.min_row_exist_frac,
                min_col_exist_frac=self.min_col_exist_frac,
            )

            return {'lanes': coords, 'max_points': max_points}

        except Exception as e:
            print(f"[UFLDv2] Inference error: {e}")
            import traceback
            traceback.print_exc()
            return {'lanes': {}, 'max_points': max_points}
