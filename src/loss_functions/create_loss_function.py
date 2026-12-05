#!/usr/bin/env python3
"""
create_loss_function.py

Provides a simple interface to create training and validation loss functions.
Currently supports AsymmetricLossSingleLabel, but can be extended.
"""

import torch

from timm.loss import cross_entropy, asymmetric_loss
from .weighted_asymm import WeightedAsymmetricLossSingleLabel
from .imbalance import IMBALANCE_LOSSES, create_imbalance_loss


def create_loss_functions(loss_name: str = 'asymmetric',
                          gamma_neg: float = 4.0,
                          gamma_pos: float = 1.0,
                          class_weights: torch.Tensor = None,
                          device: torch.device = torch.device('cuda'),
                          class_counts=None,):
    """
    Factory function to create train and validation loss functions.

    Args:
        loss_name (str): Name of the loss to use. Options: 'asymmetric', 'cross_entropy', ...
        gamma_neg (float): Gamma for negative class (AsymmetricLoss).
        gamma_pos (float): Gamma for positive class (AsymmetricLoss).
        device (torch.device): Device to move the loss to (CPU/GPU).

    Returns:
        train_loss_fn (torch.nn.Module): Loss function for training.
        validate_loss_fn (torch.nn.Module): Loss function for validation.
    """

    # class-imbalance losses (loss_functions/imbalance.py): their own train/validation pair
    if loss_name.lower() in IMBALANCE_LOSSES:
        train_loss_fn, validate_loss_fn = create_imbalance_loss(loss_name, class_counts)
        return train_loss_fn.to(device), validate_loss_fn.to(device)

    # switch-case dictionary mapping
    LOSS_MAP = {
        'asymmetric': lambda: asymmetric_loss.AsymmetricLossSingleLabel(
            gamma_neg=gamma_neg,
            gamma_pos=gamma_pos
        ),
        'cross_entropy': lambda: cross_entropy.LabelSmoothingCrossEntropy(),
        'w_asymmetric': lambda: WeightedAsymmetricLossSingleLabel(
            gamma_neg=gamma_neg,
            gamma_pos=gamma_pos,
            class_weights=class_weights
        )
    }

    if loss_name.lower() not in LOSS_MAP:
        raise ValueError(f"Unsupported loss_name: {loss_name}. Supported: {list(LOSS_MAP.keys())}")

    # Create loss instances
    train_loss_fn = LOSS_MAP[loss_name.lower()]().to(device)
    validate_loss_fn = LOSS_MAP[loss_name.lower()]().to(device)

    return train_loss_fn, validate_loss_fn