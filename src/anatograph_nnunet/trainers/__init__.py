"""nnU-Net trainer extensions."""

__all__ = ["nnUNetTrainerAnatoGraph"]


def __getattr__(name):
    if name == "nnUNetTrainerAnatoGraph":
        from .nnunet_trainer_anatograph import nnUNetTrainerAnatoGraph

        return nnUNetTrainerAnatoGraph
    raise AttributeError(name)
