"""ZO-KC: Zeroth-Order Fine-Tuning with Key Channels (Algorithm 2).

Implements the vehicle-side fine-tuning method:
1. Load quantized model M' and indicator I from HQCS checkpoint
2. Extract key channels: theta = W' * I
3. Fine-tune only key channels using MeZO (memory-efficient ZO-SGD)
4. Merge: W'' = W' * (1-I) + theta_updated

Key properties:
- Memory usage = inference memory (no backpropagation needed)
- Only key channels are perturbed and updated
- Convergence speedup due to reduced parameter count
"""

import logging
import os
from typing import Callable, Dict, Optional

import torch
import torch.nn as nn
from tqdm import tqdm

from core.vehicle.mezo_engine import MeZOEngine
from utils.logger import log_metrics
from utils.timer import Timer, StepTimer


class ZOKCFinetuner:
    """ZO-KC Fine-tuner implementing Algorithm 2.

    Fine-tunes only key channels of a quantized LLM using
    zeroth-order optimization with MeZO memory efficiency.
    """

    def __init__(
        self,
        model: nn.Module,
        indicator: Dict[str, torch.Tensor],
        config: dict,
        logger: logging.Logger = None,
    ):
        """
        Args:
            model: Quantized model (M') from HQCS.
            indicator: Key channel indicator I from HQCS.
                       Dict[layer_name -> BoolTensor(out_features)].
            config: Fine-tuning configuration.
            logger: Optional logger.
        """
        self.model = model
        self.indicator = indicator
        self.config = config
        self.logger = logger or logging.getLogger(__name__)
        self.device = next(model.parameters()).device

        # Fine-tuning parameters
        ft_cfg = config.get("fine_tuning", {})
        self.lr = ft_cfg.get("learning_rate", 1e-6)
        self.epsilon = ft_cfg.get("epsilon", 1e-3)
        self.num_epochs = ft_cfg.get("num_epochs", 5)
        self.max_steps = ft_cfg.get("max_steps", None)
        self.eval_every = ft_cfg.get("eval_every", 100)

        # Save original key channel weights for potential rollback
        self._original_key_weights = self._snapshot_key_weights()

        # Initialize MeZO engine
        self.engine = MeZOEngine(
            model=self.model,
            indicator=self.indicator,
            epsilon=self.epsilon,
        )

        # Log key channel statistics
        self._log_key_channel_stats()

    def _log_key_channel_stats(self):
        """Log statistics about key channels."""
        total_params = sum(p.numel() for p in self.model.parameters())
        key_params = 0
        for name, mask in self.engine._param_masks.items():
            key_params += mask.sum().item()

        self.logger.info(
            f"ZO-KC initialized: "
            f"total_params={total_params:,}, "
            f"key_params={key_params:,} "
            f"({key_params / total_params * 100:.2f}%)"
        )

    def _snapshot_key_weights(self) -> Dict[str, torch.Tensor]:
        """Save a snapshot of key channel weights."""
        snapshot = {}
        for name, param in self.model.named_parameters():
            base_name = name.replace(".weight", "")
            if base_name in self.indicator:
                ind = self.indicator[base_name]
                if param.dim() == 2:
                    snapshot[name] = param.data[ind].clone().cpu()
                elif param.dim() == 1:
                    snapshot[name] = param.data[ind].clone().cpu()
        return snapshot

    def fine_tune(
        self,
        train_loader: torch.utils.data.DataLoader,
        eval_fn: Optional[Callable] = None,
    ) -> Dict:
        """Run the full ZO-KC fine-tuning loop (Algorithm 2).

        Args:
            train_loader: Training data loader.
            eval_fn: Optional evaluation function: fn(model) -> accuracy.

        Returns:
            Dict with training metrics (losses, accuracies, etc.).
        """
        self.logger.info("Starting ZO-KC fine-tuning...")
        self.logger.info(
            f"  lr={self.lr}, eps={self.epsilon}, "
            f"epochs={self.num_epochs}, max_steps={self.max_steps}"
        )

        # Freeze all parameters (ZO doesn't use autograd)
        for param in self.model.parameters():
            param.requires_grad_(False)

        history = {
            "train_loss": [],
            "eval_accuracy": [],
            "steps": [],
        }

        global_step = 0
        step_timer = StepTimer()
        best_accuracy = 0.0

        for epoch in range(self.num_epochs):
            epoch_loss = 0.0
            epoch_steps = 0

            self.logger.info(f"Epoch {epoch + 1}/{self.num_epochs}")

            for batch in tqdm(train_loader, desc=f"Epoch {epoch + 1}"):
                # Move batch to device
                batch_device = {
                    k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                    for k, v in batch.items()
                }

                # Prepare model input
                model_input = {}
                if "input_ids" in batch_device:
                    model_input["input_ids"] = batch_device["input_ids"]
                if "attention_mask" in batch_device:
                    model_input["attention_mask"] = batch_device["attention_mask"]
                if "labels" in batch_device:
                    model_input["labels"] = batch_device["labels"]
                elif "input_ids" in batch_device:
                    model_input["labels"] = batch_device["input_ids"]

                # ZO-KC step
                with Timer() as t:
                    loss = self.engine.zo_step(model_input, self.lr)

                step_timer.step(t.elapsed)
                epoch_loss += loss
                epoch_steps += 1
                global_step += 1

                history["train_loss"].append(loss)
                history["steps"].append(global_step)

                # Logging
                if global_step % self.config.get("logging", {}).get("log_every", 10) == 0:
                    log_metrics(
                        {"loss": loss, "avg_time": step_timer.avg},
                        global_step,
                        self.logger,
                    )

                # Evaluation
                if eval_fn is not None and global_step % self.eval_every == 0:
                    accuracy = eval_fn(self.model)
                    history["eval_accuracy"].append(accuracy)
                    self.logger.info(
                        f"  Step {global_step}: eval_accuracy={accuracy:.4f}"
                    )
                    if accuracy > best_accuracy:
                        best_accuracy = accuracy

                # Check max steps
                if self.max_steps is not None and global_step >= self.max_steps:
                    self.logger.info(f"Reached max_steps={self.max_steps}")
                    break

            avg_epoch_loss = epoch_loss / max(epoch_steps, 1)
            self.logger.info(
                f"Epoch {epoch + 1} done: avg_loss={avg_epoch_loss:.4f}, "
                f"avg_step_time={step_timer.avg:.3f}s"
            )

            if self.max_steps is not None and global_step >= self.max_steps:
                break

        # Final evaluation
        if eval_fn is not None:
            final_accuracy = eval_fn(self.model)
            history["eval_accuracy"].append(final_accuracy)
            self.logger.info(f"Final accuracy: {final_accuracy:.4f}")

        self.logger.info(f"Best accuracy: {best_accuracy:.4f}")

        return history

    def merge_and_save(self, output_dir: str) -> None:
        """Merge fine-tuned key channels back and save model.

        W'' = W' * (1 - I) + theta_updated

        Since we update in-place, the model already has the merged weights.
        This method saves the final model state.
        """
        os.makedirs(output_dir, exist_ok=True)

        # Save model state dict
        state_dict = {
            k: v.cpu() for k, v in self.model.state_dict().items()
        }
        torch.save(state_dict, os.path.join(output_dir, "finetuned_model.pt"))

        # Save indicator for reference
        indicator_cpu = {k: v.cpu() for k, v in self.indicator.items()}
        torch.save(indicator_cpu, os.path.join(output_dir, "indicator.pt"))

        self.logger.info(f"Fine-tuned model saved to {output_dir}")
