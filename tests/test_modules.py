import tempfile
from pathlib import Path

import torch
from torch import nn

from anatograph_nnunet.losses.anatograph_loss import AnatoGraphAuxiliaryLoss, partial_joint_loss
from anatograph_nnunet.networks.anatograph import AnatoGraphNetwork
from anatograph_nnunet.refinement.class_aware_graph_refiner import (
    ClassAwareResidualGraphRefiner,
    aortaseg24_adjacency,
)
from anatograph_nnunet.refinement.sparse_refiner import FailureTriggeredNativeResolutionRefiner
from anatograph_nnunet.topology.ops import soft_skeletonize
from anatograph_nnunet.trainers.nnunet_trainer_anatograph import ensure_finite_losses
from anatograph_nnunet.utils.config import AnatoGraphSettings
from anatograph_nnunet.utils.pretrained import load_anatograph_pretrained_weights


class DummyBackbone(nn.Module):
    def __init__(self, classes: int):
        super().__init__()
        self.projection = nn.Conv3d(1, classes, 1)
        self.decoder = nn.Module()
        self.decoder.deep_supervision = False

    def forward(self, image):
        return self.projection(image)


def test_full_network_and_auxiliary_loss_backward():
    settings = AnatoGraphSettings(
        dataset_key="imagetbad",
        hidden_channels=4,
        factor_channels=4,
        refinement_crops=1,
        refinement_crop_size=(8, 8, 8),
    )
    network = AnatoGraphNetwork(DummyBackbone(4), 4, settings)
    image = torch.randn(1, 1, 12, 12, 12)
    target = torch.randint(0, 4, (1, 1, 12, 12, 12))
    output = network(image, return_auxiliary=True)
    assert output["final_logits"].shape == (1, 4, 12, 12, 12)
    loss, components = AnatoGraphAuxiliaryLoss(settings)(output, target)
    assert torch.isfinite(loss)
    assert set(components) == {"factor", "graph", "surface", "refinement", "auxiliary_total"}
    loss.backward()


def test_auxiliary_loss_cuda_autocast_safe():
    if not torch.cuda.is_available():
        return
    settings = AnatoGraphSettings(
        dataset_key="imagetbad",
        hidden_channels=4,
        factor_channels=4,
        refinement_crops=1,
        refinement_crop_size=(8, 8, 8),
    )
    network = AnatoGraphNetwork(DummyBackbone(4), 4, settings).cuda()
    image = torch.randn(1, 1, 12, 12, 12, device="cuda")
    target = torch.randint(0, 4, (1, 1, 12, 12, 12), device="cuda")
    with torch.autocast("cuda", dtype=torch.float16):
        output = network(image, return_auxiliary=True)
        loss, _ = AnatoGraphAuxiliaryLoss(settings)(output, target)
    assert torch.isfinite(loss)
    loss.backward()


def test_disabled_modules_preserve_backbone_output():
    settings = AnatoGraphSettings(enable_fclf=False, enable_bmgc=False, enable_ftnr=False)
    backbone = DummyBackbone(2)
    network = AnatoGraphNetwork(backbone, 2, settings)
    image = torch.randn(1, 1, 8, 8, 8)
    assert torch.allclose(network(image), backbone(image))


def test_refiner_zero_crop_path_and_skeleton_shape():
    refiner = FailureTriggeredNativeResolutionRefiner(2, hidden_channels=4, num_crops=0, crop_size=(4, 4, 4))
    image = torch.randn(1, 1, 8, 8, 8)
    field = torch.rand(1, 1, 8, 8, 8)
    output = refiner(image, field, field, field, field)
    assert output["refinement_correction"].count_nonzero() == 0
    assert soft_skeletonize(field).shape == field.shape


def test_aorta_class_graph_is_normalized_and_anatomically_sparse():
    adjacency = aortaseg24_adjacency()
    assert adjacency.shape == (24, 24)
    assert torch.allclose(adjacency.sum(1), torch.ones(24))
    assert adjacency[1, 3] > 0  # zone 0 continues to zone 1
    assert adjacency[17, 18] > 0  # zone 9 bifurcates to right common iliac
    assert adjacency[1, 23] == 0  # distant labels do not exchange direct messages


def test_class_aware_graph_refiner_is_identity_initialized_and_trainable():
    refiner = ClassAwareResidualGraphRefiner(24, hidden_channels=8, graph_steps=1)
    image = torch.randn(1, 1, 8, 8, 8)
    logits = torch.randn(1, 24, 8, 8, 8)
    output = refiner(image, logits)
    correction = output["class_graph_correction"]
    assert correction.shape == logits.shape
    assert torch.count_nonzero(correction) == 0
    correction.sum().backward()
    assert refiner.local_correction.weight.grad is not None


def test_class_aware_graph_refiner_large_volume_cuda_autocast_safe():
    if not torch.cuda.is_available():
        return
    refiner = ClassAwareResidualGraphRefiner(24, hidden_channels=8, graph_steps=1).cuda()
    # More than 65,504 voxels with a dominant class reproduces the FP16
    # whole-volume reduction overflow that occurred in the first E18 pilot.
    image = torch.randn(1, 1, 42, 42, 42, device="cuda")
    logits = torch.full((1, 24, 42, 42, 42), -8.0, device="cuda")
    logits[:, 0] = 8.0
    with torch.autocast("cuda", dtype=torch.float16):
        output = refiner(image, logits)
    assert torch.isfinite(output["class_graph_nodes"]).all()
    assert torch.isfinite(output["class_graph_correction"]).all()
    assert output["class_graph_nodes"].dtype == torch.float32
    assert output["class_graph_correction"].dtype == torch.float32


def test_e18_network_preserves_e10_logits_before_adapter_training():
    settings = AnatoGraphSettings(
        enable_fclf=False,
        enable_bmgc=False,
        enable_ftnr=False,
        enable_cagr=True,
        dataset_key="aortaseg24",
        cagr_hidden_channels=8,
        cagr_graph_steps=1,
    )
    backbone = DummyBackbone(24)
    network = AnatoGraphNetwork(backbone, 24, settings)
    image = torch.randn(1, 1, 8, 8, 8)
    assert torch.allclose(network(image), backbone(image))


def test_joint_partial_loss_ignores_unobserved_taxonomies():
    target = torch.full((1, 1, 3, 3, 3), 24, dtype=torch.long)
    logits = torch.zeros(1, 41, 3, 3, 3)
    first = partial_joint_loss(logits, target, ["avt_case_001"])
    logits[:, 40] = 100.0
    second = partial_joint_loss(logits, target, ["avt_case_001"])
    assert torch.allclose(first, second)


def test_pretrained_transfer_adapts_spatial_kernels_and_skips_segmentation_heads():
    class TransferNetwork(nn.Module):
        def __init__(self, depth: int, classes: int):
            super().__init__()
            self.backbone = nn.Module()
            self.backbone.conv = nn.Conv3d(1, 2, (depth, 3, 3), bias=False)
            self.backbone.seg_layers = nn.ModuleList([nn.Conv3d(2, classes, 1)])

    source = TransferNetwork(3, 5)
    target = TransferNetwork(1, 2)
    source.backbone.conv.weight.data.fill_(1.0)
    original_segmentation = target.backbone.seg_layers[0].weight.detach().clone()
    with tempfile.TemporaryDirectory() as directory:
        checkpoint = Path(directory) / "checkpoint.pth"
        torch.save({"network_weights": source.state_dict()}, checkpoint)
        report = load_anatograph_pretrained_weights(target, checkpoint, verbose=False)

    assert report["exact_tensor_count"] == 0
    assert len(report["adapted_spatial_kernels"]) == 1
    assert torch.allclose(target.backbone.conv.weight, torch.full_like(target.backbone.conv.weight, 3.0))
    assert torch.allclose(target.backbone.seg_layers[0].weight, original_segmentation)


def test_nonfinite_loss_guard_reports_component():
    ensure_finite_losses({"base": torch.tensor(1.0), "graph": torch.tensor(0.25)})
    try:
        ensure_finite_losses({"base": torch.tensor(1.0), "graph": torch.tensor(float("nan"))})
    except FloatingPointError as error:
        assert "graph" in str(error)
    else:
        raise AssertionError("Non-finite loss guard did not raise")
