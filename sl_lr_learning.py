import torch
import sys
import os
import torch.nn.functional as F  # Import MSE Loss
import wandb
import numpy as np

# Add project root to sys.path
project_root = os.path.abspath(
    os.path.join(os.path.dirname(__file__), ".")
)  # Adjusted for root script
if project_root not in sys.path:
    sys.path.append(project_root)

from exp_utils.setup_exp import set_exp
import hydra
from omegaconf import DictConfig, OmegaConf
from exp_utils.utils import (
    get_opt_scheduler_cfg,
    instantiate_filtered,
    save_checkpoint,
    save_tensor,
    load_checkpoint,
)
from exp_utils.metrics_logger import MetricsLogger, plateau_length
import json

# Adjusted imports for the new task
from experiments.single_location_linear_regression.train import train_model
from data.single_location_linear_regression.sl_lr_dataloader import (
    SingleLocationLinearRegressionDataloader,
    SingleLocationLinearRegressionTask,
)


def print_model_parameters(module):
    # (Function remains the same as in ar_ic_learning.py)
    if not hasattr(module, "parameters"):
        print("The provided object does not have parameters (it might not be a model).")
        return

    if hasattr(module, "named_parameters"):
        for name, param in module.named_parameters():
            print(f"Layer: {name} | Size: {param.size()} | Requires Grad: {param.requires_grad}")
    else:
        for idx, param in enumerate(module.parameters()):
            print(
                f"Layer: Unnamed_{idx} | Size: {param.size()} | Requires Grad: {param.requires_grad}"
            )


@hydra.main(version_base=None, config_path="conf", config_name="config")
def main(config: DictConfig) -> None:
    # Hydra / OmegaConf housekeeping
    OmegaConf.set_struct(config, False)

    # 1. Set up experiment in W&B
    wandb_writer, last_ckpt_path = set_exp(config)

    device = torch.device(config.run.device)

    # Determine input dimension based on the flag
    input_dim = config.dataset.dimension
    if config.dataset.get("show_relevant_token", False):  # Use .get for safety
        input_dim += 1
        print(f"show_relevant_token is True. Input dimension adjusted to {input_dim}")

    # 2. Create the model
    model_config_overrides = {
        "vocab_size": input_dim,  # Size of the input
        "output_size": config.dataset.dimension,  # Size of the output (ignore the eventual +1)
        "embedding_type": "linear",  # Linear embedding for regression (if used)
        "pos_enc": "sin_cos",  # we consider long sequences so we need to use cos_sin
        # "enable_norm": False,  # no norm for this task (hard to regress small / big values otherwise)
        "block_size": config.dataset.sequence_length + 1,  # +1 for the last prediction
    }
    if config.model.get("skip_embedding", False) or config.model.get(
        "force_embedding_dim_to_input_dim", False
    ):
        assert (
            input_dim % config.model.n_heads == 0
        ), f"Input dimension {input_dim} must be divisible by number of heads {config.model.n_heads}"  # to make sure that we can split the embedding dimension in n_heads
        model_config_overrides["embedding_dim"] = input_dim
        print(f"Forcing embedding_dim to be equal to input_dim: {input_dim}")

    model = instantiate_filtered(
        config.model, config.dataset, overwrite_cfgs=model_config_overrides
    ).to(device)
    print("Model Configuration:", config.model)
    print("Dataset Configuration:", config.dataset)
    print_model_parameters(model)

    # Optional PyTorch 2.0 compile
    # model = torch.compile(model)

    # 3. Create the optimizer and scheduler
    optimizer, scheduler = get_opt_scheduler_cfg(config.training, model)
    metrics_logger = MetricsLogger(config.run.out_dir) if config.training.get("csv_log", True) else None

    # Track iteration number
    iteration = 0

    # 4. Load checkpoint if exists
    if last_ckpt_path and os.path.exists(last_ckpt_path):
        iteration = load_checkpoint(
            last_ckpt_path, model, optimizer, scheduler
        )  # Pass scheduler too
        print(f"Resuming from iteration {iteration}")
    else:
        print("No checkpoint found. Starting from iteration 0 (scratch).")

    # 5. Calculate remaining iterations
    remaining_iters = config.training.iters - iteration
    if remaining_iters <= 0:
        print("All iterations completed in previous runs!")
        if wandb_writer:
            wandb_writer.finish()
        return

    # 6. Create the Task Generator
    task_generator = SingleLocationLinearRegressionTask(
        dimension=config.dataset.dimension,
        sequence_length=config.dataset.sequence_length,
        p_repeat=config.dataset.p_repeat,
        burstiness=config.dataset.burstiness,
        device=device,
        show_relevant_token=config.dataset.get("show_relevant_token", False),
        random_relevant_token_positions=config.dataset.get(
            "random_relevant_token_positions", False
        ),
        size_pool_repetition=config.dataset.get("size_pool_repetition", 1),
    )

    # 7. Create the primary dataloader using the shared task
    train_loader = SingleLocationLinearRegressionDataloader(
        task=task_generator,  # Pass the task object
        device=device,
        batch_size=config.training.batch_size,
        iters=remaining_iters,  # Dataloader should yield for remaining iters
        train_data_size=config.dataset.train_data_size,
        test_data_size=config.dataset.test_data_size,
        # Removed redundant parameters now in task_generator
    )

    # 8. Create the secondary eval dataloader if needed, using the *same* task
    eval_loader_generalization = None
    if config.dataset.burstiness_eval is not None or config.dataset.p_repeat_eval is not None:
        # Create a temporary task *only* if generation parameters differ, but reuse W

        burstiness_eval = (
            config.dataset.burstiness_eval
            if config.dataset.burstiness_eval is not None
            else config.dataset.burstiness
        )
        p_repeat_eval = (
            config.dataset.p_repeat_eval
            if config.dataset.p_repeat_eval is not None
            else task_generator.p_repeat  # Use training task's p_repeat if not specified
        )

        # Create a separate task instance for OOD evaluation parameters
        ood_task_generator = SingleLocationLinearRegressionTask(
            dimension=config.dataset.dimension,
            sequence_length=config.dataset.sequence_length,
            p_repeat=p_repeat_eval,
            burstiness=burstiness_eval,
            device=device,
            show_relevant_token=config.dataset.get("show_relevant_token", False),
            random_relevant_token_positions=config.dataset.get(
                "random_relevant_token_positions", False
            ),
        )
        # Crucially, overwrite the W matrix to be the same as the training task's W
        ood_task_generator.W = task_generator.W

        eval_loader_generalization = SingleLocationLinearRegressionDataloader(
            task=ood_task_generator,  # Pass the OOD task object
            device=device,
            batch_size=config.training.batch_size,
            iters=1,  # Only need one iteration for evaluation data
            train_data_size=config.training.batch_size,  # Minimal train data size
            test_data_size=config.dataset.test_data_size,  # Same test size as primary
        )

    # 9. Start training
    print(f"Starting training for {remaining_iters} iterations...")
    # Capture the loss histories returned by train_model
    loss_histories = train_model(
        model=model,
        train_loader=train_loader,
        eval_loader_generalization=eval_loader_generalization,
        optimizer=optimizer,
        device=device,
        wandb_writer=wandb_writer,
        iteration=iteration,
        remaining_iters=remaining_iters,
        eval_interval=config.training.eval_interval,
        scheduler=scheduler,
        out_dir=config.run.out_dir,
        save_interval=config.training.save_interval,
        plot_interval=config.training.plot_interval,
        config=config,
        save_checkpoint=config.training.save_checkpoint,
        metrics_logger=metrics_logger,
        stop_threshold=config.training.get("stop_threshold", None),
        steps_after_emergence=config.training.get("steps_after_emergence", 0),
        stop_multiple=config.training.get("stop_multiple", 1.0),
        grad_noise_every=config.training.get("grad_noise_every", None),
        grad_noise_batches=config.training.get("grad_noise_batches", 16),
    )

    # 10. Final save
    final_iter = loss_histories["final_step"]
    if config.training.save_checkpoint:
        save_checkpoint(
            f"{config.run.out_dir}/models/model_{final_iter}.pth",
            model,
            optimizer,
            final_iter,
        )
        # Also save the W matrix from the task generator
        save_tensor(
            f"{config.run.out_dir}/models/task.pth",
            {"W": task_generator.W, "burst_indices": task_generator.burst_indices},
        )
        print(f"Training finished. Final model saved at iteration {final_iter}.")
    else:
        print(f"Training finished. Checkpoint saving disabled.")

    # 11. Summary: plateau lengths at several thresholds, written to summary.json (and W&B if used)
    ev = loss_histories["eval_loss_history"]
    steps = loss_histories["eval_steps"]
    cum = loss_histories["cum_update_norm_history"]
    group_cum = loss_histories["group_update_norm_history"]
    displacement = loss_histories["displacement_history"]
    attention = [a.get("attn_rel_max") for a in loss_histories["attention_history"]]
    has_attention = len(attention) > 0 and all(a is not None for a in attention)
    thresholds = [0.6, 0.4, 0.2, 0.1]  # the plateau sits at loss 0.5; the report uses 0.1 (20% of it), as Zucchet et al.

    def value_at(step, series):
        """A per-evaluation series, linearly interpolated at a (fractional) step."""
        if step == float("inf") or len(steps) < 2:
            return float("inf")
        j = max(1, min(len(steps) - 1, next(k for k, st in enumerate(steps) if st >= step)))
        frac = (step - steps[j - 1]) / max(1, steps[j] - steps[j - 1])
        return series[j - 1] + frac * (series[j] - series[j - 1])

    two_rates = str(config.training.opt).lower() in ("muon", "adamw_split")
    summary = {
        "opt": str(config.training.opt),
        "muon_groups": str(config.training.get("muon_groups", "all")),
        "lr": float(config.training.lr),
        # learning rate of the parameters outside the hidden matrices (embedding, biases, output
        # layer). Plain Adam runs have one rate for everything, so there it equals lr.
        "adamw_lr": float((two_rates and config.training.get("adamw_lr")) or config.training.lr),
        "batch_size": int(config.training.batch_size),
        "pos_enc": model_config_overrides["pos_enc"],  # this script always uses sin/cos encodings
        "wd": float(config.training.wd),
        "dimension": int(config.dataset.dimension),
        "sequence_length": int(config.dataset.sequence_length),
        "seed": int(config.run.random_seed),
        "n_params": int(sum(p.numel() for p in model.parameters())),
        "final_step": int(final_iter),
        "max_iters": int(float(config.training.iters)),
        "emergence_step": loss_histories["emergence_step"],
        "final_train_loss": loss_histories["train_loss_history"][-1] if loss_histories["train_loss_history"] else None,
        "final_eval_loss_ID": ev["ID"][-1] if ev["ID"] else None,
        "final_eval_loss_OOD": ev["OOD"][-1] if ev["OOD"] else None,
        "cum_update_norm_total": loss_histories["cum_update_norm"],
        "exploded": any(ev["ID"][i] > 1.2 * ev["ID"][i - 1] + 0.05 for i in range(1, len(ev["ID"]))),
        "elapsed_sec": metrics_logger and round(__import__("time").time() - metrics_logger.start, 1),
    }
    for thr in thresholds:
        pl = plateau_length(steps, ev["ID"], thr)
        summary[f"plateau_steps@{thr}"] = pl
        # everything below is the value at that same point, interpolated between evaluations:
        # cumulative update norm (all parameters, then per parameter group) ...
        summary[f"plateau_update_norm@{thr}"] = value_at(pl, cum)
        for g, series in group_cum.items():
            summary[f"plateau_update_norm_{g}@{thr}"] = value_at(pl, series)
        # ... distance from the initial weights (total and per group) ...
        for g, series in displacement.items():
            summary[f"plateau_displacement_{g}@{thr}"] = value_at(pl, series)
        # ... and attention of the most focused head on the relevant token.
        if has_attention:
            summary[f"plateau_attention@{thr}"] = value_at(pl, attention)
    if has_attention:
        summary["uniform_attention"] = 1.0 / int(config.dataset.sequence_length)
        summary["final_attention"] = attention[-1]
        # first step at which the most focused head puts at least half of its attention on the
        # relevant token (same interpolation rule as the plateau length, on 1 - attention)
        summary["attention_steps@0.5"] = plateau_length(steps, [1.0 - a for a in attention], 0.5)
    if metrics_logger is not None:
        metrics_logger.write_summary(summary)
        metrics_logger.close()
    else:
        with open(os.path.join(config.run.out_dir, "summary.json"), "w") as f:
            json.dump(summary, f, indent=2, default=float)
    print("Summary:", json.dumps(summary, indent=2, default=float))
    if wandb_writer:
        wandb_writer.summary.update({k: v for k, v in summary.items() if v != float("inf")})
        wandb_writer.finish()


if __name__ == "__main__":
    main()
