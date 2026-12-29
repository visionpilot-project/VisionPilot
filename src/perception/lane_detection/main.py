import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.perception.lane_detection.ufld.main import UFLDv2Inference
from config.config import MODELS_DIR, UFLD_MODEL

from pathlib import Path


_ufld_model = None


def _get_ufld_model(ufld_cfg=None):
    """Lazy-load UFLDv2 model on first use. ufld_cfg is the perception.yaml lane_detection.ufld section."""
    global _ufld_model
    if _ufld_model is None:
        ufld_cfg = ufld_cfg or {}
        model_path = UFLD_MODEL  # checkpoint is chosen in config/config.py
        config_path = Path(__file__).parent.parent.parent.parent / "ufldv2" / "configs" / "culane_res18.py"

        try:
            _ufld_model = UFLDv2Inference(
                str(model_path),
                str(config_path),
                min_row_exist_frac=ufld_cfg.get('min_row_exist_frac', 0.5),
                min_col_exist_frac=ufld_cfg.get('min_col_exist_frac', 0.25),
            )
            print("[MAIN] UFLDv2 model loaded successfully")
        except Exception as e:
            print(f"[MAIN] Failed to load UFLDv2 model: {e}")
            _ufld_model = False

    return _ufld_model if _ufld_model is not False else None


def process_frame_ufld(img, ufld_cfg=None):
    """
    Run UFLD on an RGB frame.
    Returns {'lanes': slot -> (N, 2) image points, 'max_points': slot -> anchors}, or None if UFLD is unavailable.
    """
    ufld_model = _get_ufld_model(ufld_cfg)
    if ufld_model is None:
        return None
    try:
        return ufld_model.infer(img)
    except Exception as e:
        print(f"[MAIN] UFLDv2 inference failed: {e}")
        return None
