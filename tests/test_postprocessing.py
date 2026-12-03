import numpy as np

from anatograph_nnunet.evaluation.postprocessing import (
    PostprocessingConfig,
    postprocess_segmentation,
    primary_dice,
    select_candidate,
)


def test_removes_only_tiny_component():
    segmentation = np.zeros((12, 12, 12), dtype=np.uint8)
    segmentation[2:8, 2:8, 2:8] = 1
    segmentation[10, 10, 10] = 1
    config = PostprocessingConfig("test", min_component_volume_mm3=2.0)
    processed = postprocess_segmentation(segmentation, (1.0, 1.0, 1.0), [1], config)
    assert processed[10, 10, 10] == 0
    assert processed[3, 3, 3] == 1


def test_hole_filling_never_overwrites_another_label():
    segmentation = np.zeros((9, 9, 9), dtype=np.uint8)
    segmentation[1:8, 1:8, 1:8] = 1
    segmentation[4, 4, 4] = 0
    segmentation[3, 3, 3] = 2
    config = PostprocessingConfig("test", max_hole_volume_mm3=2.0)
    processed = postprocess_segmentation(segmentation, (1.0, 1.0, 1.0), [1, 2], config)
    assert processed[4, 4, 4] == 1
    assert processed[3, 3, 3] == 2


def test_primary_dice_skips_labels_absent_from_both_arrays():
    target = np.zeros((4, 4, 4), dtype=np.uint8)
    prediction = np.zeros_like(target)
    target[1:3, 1:3, 1:3] = 1
    prediction[1:3, 1:3, 1:3] = 1
    assert primary_dice(prediction, target, [1, 2]) == 1.0


def test_selection_requires_gain_and_respects_case_drop_guard():
    scores = {
        "none": {"a": 0.80, "b": 0.80, "c": 0.80},
        "safe": {"a": 0.81, "b": 0.81, "c": 0.81},
        "unsafe": {"a": 0.90, "b": 0.90, "c": 0.70},
    }
    selected = select_candidate(
        scores,
        ["a", "b", "c"],
        maximum_case_drop=0.02,
        maximum_drop_fraction=0.0,
    )
    assert selected == "safe"
