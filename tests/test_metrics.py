import numpy as np

from anatograph_nnunet.evaluation.metrics import (
    component_count,
    dice_score,
    hd95,
    normalized_surface_dice,
)


def test_identical_cube_metrics():
    mask = np.zeros((12, 12, 12), dtype=np.uint8)
    mask[3:9, 3:9, 3:9] = 1
    assert dice_score(mask, mask) == 1.0
    assert hd95(mask, mask, (1.0, 1.0, 1.0)) == 0.0
    assert normalized_surface_dice(mask, mask, (1.0, 1.0, 1.0), 1.0) == 1.0
    assert component_count(mask) == 1


def test_disjoint_masks_have_zero_dice():
    first = np.zeros((8, 8, 8), dtype=np.uint8)
    second = np.zeros_like(first)
    first[1:3, 1:3, 1:3] = 1
    second[5:7, 5:7, 5:7] = 1
    assert dice_score(first, second) == 0.0
