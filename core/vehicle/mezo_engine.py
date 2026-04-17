"""MeZO (Memory-efficient Zeroth-Order) engine for seed-based perturbation.

Implements the MeZO memory trick from the paper (Section III-C, Fig. 7):
- Perturbation vector z is never fully stored in memory
- Uses a fixed random seed to regenerate z on-the-fly three times per step:
  1. Perturb W + eps*z -> compute loss+
  2. Perturb W - eps*z -> compute loss- (by subtracting 2*eps*z)
  3. Update W -= lr * grad * z (resampling z with same seed)

This makes fine-tuning memory = inference memory.

ZO-KC extension: Perturbations are masked by indicator I,
so only key channels are perturbed and updated.
"""

from typing import Dict, Optional

import torch
import torch.nn as nn


class MeZOEngine:
    """Memory-efficient zeroth-order optimization engine.

    Provides seed-based perturbation and gradient estimation
    that avoids storing the full perturbation vector in memory.
    """

    def __init__(
        self,
        model: nn.Module,
        indicator: Dict[str, torch.Tensor],
        epsilon: float = 1e-3,
    ):
        """
        Args:
            model: Quantized model to fine-tune.
            indicator: Key channel indicator from HQCS.
                       Dict[layer_name -> BoolTensor(out_features)].
            epsilon: Perturbation scale for SPSA.
        """
        self.model = model
        self.indicator = indicator
        self.epsilon = epsilon

        # Build parameter-to-indicator mapping
        # Map each named parameter to its corresponding indicator mask
        self._param_masks = self._build_param_masks()

    def _build_param_masks(self) -> Dict[str, torch.Tensor]:
        """Build masks mapping model parameters to indicator masks.

        For each weight parameter in the model, create a binary mask
        where only key channel rows are True.
        """
        masks = {}
        for param_name, param in self.model.named_parameters():
            # Check if this parameter has a corresponding indicator
            # Strip '.weight' suffix for matching
            base_name = param_name.replace(".weight", "")
            if base_name in self.indicator:
                ind = self.indicator[base_name]
                # Create full mask matching parameter shape
                if param.dim() == 2:
                    # Linear weight: (out_features, in_features)
                    # Indicator is per output channel (out_features,)
                    mask = ind.unsqueeze(1).expand_as(param)
                elif param.dim() == 1:
                    # Bias or norm: (features,)
                    mask = ind
                else:
                    mask = torch.zeros_like(param, dtype=torch.bool)
                masks[param_name] = mask.to(param.device)
        return masks

    def perturb_parameters(
        self,
        seed: int,
        direction: float = 1.0,
    ) -> None:
        """Perturb model parameters in-place using seed-based random noise.

        W += direction * epsilon * z * I

        where z ~ N(0, 1) is generated from the given seed,
        and I is the key channel indicator mask.

        Args:
            seed: Random seed for generating perturbation.
            direction: +1 for forward perturbation, -1 for backward.
        """
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed)

        for param_name, param in self.model.named_parameters():
            if param_name not in self._param_masks:
                continue

            mask = self._param_masks[param_name]
            # Generate random perturbation z ~ N(0, 1)
            z = torch.randn(
                param.shape,
                generator=generator,
                device="cpu",
                dtype=param.dtype,
            ).to(param.device)

            # Apply masked perturbation: W += direction * eps * z * I
            param.data.add_(z * mask * self.epsilon * direction)

    def compute_zo_gradient(
        self,
        batch: Dict[str, torch.Tensor],
        seed: int,
    ) -> float:
        """Compute zeroth-order gradient estimate via SPSA (Eq. 23).

        grad_hat = (loss(W + eps*z) - loss(W - eps*z)) / (2 * eps) * z

        Uses the MeZO trick: perturb, evaluate, perturb back, evaluate,
        all using the same seed to regenerate z.

        Args:
            batch: Input batch dict with 'input_ids' (and optionally 'labels').
            seed: Random seed for perturbation.

        Returns:
            Scalar projected gradient: (loss+ - loss-) / (2*eps).
        """
        self.model.eval()

        # Step 1: Perturb W + eps*z, compute loss+
        self.perturb_parameters(seed, direction=1.0)
        with torch.no_grad():
            outputs_plus = self.model(**batch)
            loss_plus = outputs_plus.loss.item()

        # Step 2: Perturb W - 2*eps*z (going from W+eps*z to W-eps*z)
        self.perturb_parameters(seed, direction=-2.0)
        with torch.no_grad():
            outputs_minus = self.model(**batch)
            loss_minus = outputs_minus.loss.item()

        # Step 3: Restore W (go from W-eps*z back to W)
        self.perturb_parameters(seed, direction=1.0)

        # SPSA gradient estimate (scalar)
        projected_grad = (loss_plus - loss_minus) / (2 * self.epsilon)

        return projected_grad

    def update_parameters(
        self,
        seed: int,
        lr: float,
        projected_grad: float,
    ) -> None:
        """Update parameters using the ZO gradient (Eq. 24).

        W = W - lr * projected_grad * z * I

        Uses the same seed to regenerate z.

        Args:
            seed: Same random seed used in compute_zo_gradient.
            lr: Learning rate.
            projected_grad: Scalar projected gradient.
        """
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed)

        for param_name, param in self.model.named_parameters():
            if param_name not in self._param_masks:
                continue

            mask = self._param_masks[param_name]
            # Regenerate the same z
            z = torch.randn(
                param.shape,
                generator=generator,
                device="cpu",
                dtype=param.dtype,
            ).to(param.device)

            # Update: W -= lr * grad * z * I
            param.data.add_(z * mask * (-lr * projected_grad))

    def zo_step(
        self,
        batch: Dict[str, torch.Tensor],
        lr: float,
    ) -> float:
        """Perform one complete ZO-KC optimization step.

        Combines gradient estimation and parameter update.

        Args:
            batch: Input batch.
            lr: Learning rate.

        Returns:
            Estimated loss value (average of loss+ and loss-).
        """
        # Sample random seed
        seed = torch.randint(0, 2 ** 31, (1,)).item()

        # Compute ZO gradient
        # Step 1: Forward perturbation
        self.perturb_parameters(seed, direction=1.0)
        with torch.no_grad():
            loss_plus = self.model(**batch).loss.item()

        # Step 2: Backward perturbation
        self.perturb_parameters(seed, direction=-2.0)
        with torch.no_grad():
            loss_minus = self.model(**batch).loss.item()

        # Step 3: Restore
        self.perturb_parameters(seed, direction=1.0)

        # Compute projected gradient
        projected_grad = (loss_plus - loss_minus) / (2 * self.epsilon)

        # Step 4: Update parameters
        self.update_parameters(seed, lr, projected_grad)

        return (loss_plus + loss_minus) / 2
