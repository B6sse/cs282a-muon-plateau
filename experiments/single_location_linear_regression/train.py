import torch
from experiments.single_location_linear_regression.evaluate import evaluate_model  # Adjusted import
from tqdm import tqdm
from functools import partial
from exp_utils import utils
import torch.nn.functional as F  # Need loss function like MSE
import wandb
import collections  # Added for defaultdict
from optim.factory import PARAM_GROUPS, param_group_of


def gradient_noise(model, loader, loss_function, batch_size, params, group_of, max_batches=16):
    """Signal and noise of the mini-batch gradient, measured on disjoint batches of the test set.

    With gradients g_1..g_k of k batches (all parameters of one group flattened into one vector):
      gnoise_<group>  = sum_i ||g_i - mean||^2 / (k - 1)   variance of one batch gradient
      gsignal_<group> = ||mean||^2 - gnoise / k            unbiased estimate of ||E g||^2
                                                           (can come out slightly negative)
    The test set is fixed, so this draws no random numbers and leaves the training data stream
    unchanged. It does not touch the optimizer state either.
    """
    X, Y = loader.X_test, loader.Y_test
    k = min(int(max_batches), X.size(0) // batch_size)
    if k < 2:
        return {}
    was_training = model.training
    model.train()
    mean = [torch.zeros_like(p) for p in params]
    sq_norm = {g: 0.0 for g in PARAM_GROUPS}
    for i in range(k):
        model.zero_grad(set_to_none=True)
        sl = slice(i * batch_size, (i + 1) * batch_size)
        loss = loss_function(model(X[sl])[:, -1, :], Y[sl]).sum(axis=-1).mean()
        loss.backward()
        for j, (p, g) in enumerate(zip(params, group_of)):
            if p.grad is not None:
                mean[j] += p.grad / k
                sq_norm[g] += p.grad.double().pow(2).sum().item()
    model.zero_grad(set_to_none=True)
    model.train(was_training)
    mean_sq = {g: 0.0 for g in PARAM_GROUPS}
    for m, g in zip(mean, group_of):
        mean_sq[g] += m.double().pow(2).sum().item()
    out = {}
    for g in PARAM_GROUPS:
        noise = (sq_norm[g] - k * mean_sq[g]) / (k - 1)
        out[f"gnoise_{g}"] = noise
        out[f"gsignal_{g}"] = mean_sq[g] - noise / k
    return out


def train_model(
    model,
    train_loader,
    optimizer,
    device,
    wandb_writer,
    iteration,
    remaining_iters,
    eval_interval=100,
    scheduler=None,
    out_dir=None,
    save_interval=0.5e6,
    plot_interval=200000,
    eval_loader_generalization=None,
    config=None,
    save_checkpoint=True,
    metrics_logger=None,
    stop_threshold=None,
    steps_after_emergence=0,
    stop_multiple=1.0,
    grad_noise_every=None,
    grad_noise_batches=16,
):
    """
    Trains the model for the Single Location Linear Regression task.

    Additions for the Muon project:
      metrics_logger: exp_utils.metrics_logger.MetricsLogger, writes metrics.csv.
      stop_threshold / steps_after_emergence: early stopping. When the ID eval loss first
        falls to <= stop_threshold ("emergence") at step s, training continues until
        max(s + steps_after_emergence, stop_multiple * s) and then stops (stop_multiple=2
        gives "train for twice the plateau"). training.iters stays a hard cap.
      Every step also accumulates the cumulative update norm sum_t ||theta_{t+1} - theta_t||_F,
      which lets us measure plateau length in parameter movement instead of steps.

    Additions for the second round of experiments (all logged at every evaluation):
      update norm per parameter group (qk, vo, mlp, other; see optim/factory.py): the same sum,
        taken over the parameters of one group only.
      displacement: ||theta_t - theta_0||_F, in total and per group. The update norm is the
        length of the path, the displacement is how far the weights ended up from the start.
      attention on the relevant token: see evaluate.py.
      grad_noise_every / grad_noise_batches: if set, every this many steps (a multiple of
        eval_interval) measure signal and noise of the mini-batch gradient, see gradient_noise.
      Timing within one row of metrics.csv: losses, attention and displacement are measured
        just before the update of that step; the update norms already include it (as in the
        first round). The values in summary.json all refer to the point before the update.

    Args:
        model: The model to train (expects input shape [batch, seq_len, dim]).
        train_loader: Dataloader yielding (X, Y) batches.
        optimizer: The optimizer.
        device: Torch device.
        wandb_writer: WandB writer object.
        iteration: Starting iteration number.
        remaining_iters: Total number of iterations to run.
        eval_interval: How often to evaluate and log.
        scheduler: Learning rate scheduler (optional).
        out_dir: Directory to save checkpoints and plots.
        save_interval: How often to save model checkpoints.
        plot_interval: How often evaluation should generate plots.
        eval_loader_generalization: Optional secondary evaluation dataloader for the specified burstiness_eval and p_repeat_eval.
        save_checkpoint: Flag to save checkpoints.

    Returns:
        dict: A dictionary containing loss histories:
              'train_loss_history': List of training losses recorded at eval intervals.
              'eval_loss_history': Dictionary mapping type of evaluation loss type to list of losses.
    """
    _loss_function = partial(F.mse_loss, reduction="none")
    # Divide loss by 2 as pytorch's MSE does not divide by 2
    loss_function = lambda x, y: _loss_function(x, y) / 2

    train_loss_history = []
    eval_loss_history = {"ID": [], "OOD": []}  # Store eval loss for both ID and OOD
    eval_steps = []
    cum_update_norm_history = []
    emergence_step = None
    stop_at = None
    named_params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    params = [p for _, p in named_params]
    group_of = [param_group_of(n, p) for n, p in named_params]  # qk / vo / mlp / other

    # Running sums stay on the device (float64) and are read out only at evaluations.
    def zero():
        return torch.zeros((), dtype=torch.float64, device=params[0].device)

    cum_update_norm_t = zero()  # sum over steps of ||delta theta||_F, all parameters
    cum_group_t = {g: zero() for g in PARAM_GROUPS}  # the same, one parameter group at a time
    theta0 = [p.detach().clone() for p in params]  # starting point, for the displacement
    group_update_norm_history = {g: [] for g in PARAM_GROUPS}
    displacement_history = {g: [] for g in ("total",) + PARAM_GROUPS}
    attention_history = []
    eval_extras = {}

    for _, (X_batch, Y_batch) in tqdm(
        enumerate(train_loader), total=remaining_iters, initial=iteration
    ):

        # Move data to device
        X_batch = X_batch.to(device)
        Y_batch = Y_batch.to(device)

        # Evaluation and logging
        if iteration % eval_interval == 0:
            # ID evaluation (training distribution)
            eval_loss_ID, attention_stats = evaluate_model(
                model,
                train_loader,
                loss_function,
                device,
                iteration,
                wandb_writer,
                out_dir,
                plot_interval=plot_interval,
                prefix="ID",
                config=config,
                return_attention_stats=True,
            )
            eval_loss_history["ID"].append(eval_loss_ID)
            eval_steps.append(iteration)
            cum_update_norm_history.append(cum_update_norm_t.item())
            attention_history.append(attention_stats)
            eval_extras = dict(attention_stats)
            with torch.no_grad():
                disp_sq = {g: zero() for g in PARAM_GROUPS}
                for p, p0, g in zip(params, theta0, group_of):
                    disp_sq[g] += (p.detach() - p0).pow(2).sum().double()
                displacement = {g: disp_sq[g].sqrt().item() for g in PARAM_GROUPS}
                displacement["total"] = sum(disp_sq.values()).sqrt().item()
            for g in PARAM_GROUPS:
                group_update_norm_history[g].append(cum_group_t[g].item())
            for g, v in displacement.items():
                displacement_history[g].append(v)
                eval_extras[f"displacement_{g}"] = v
            if grad_noise_every and iteration % int(grad_noise_every) == 0:
                eval_extras.update(
                    gradient_noise(
                        model,
                        train_loader,
                        loss_function,
                        train_loader.batch_size,
                        params,
                        group_of,
                        max_batches=grad_noise_batches,
                    )
                )
            elif grad_noise_every:
                eval_extras.update({f"{k}_{g}": "" for k in ("gnoise", "gsignal") for g in PARAM_GROUPS})
            if (
                stop_threshold is not None
                and emergence_step is None
                and eval_loss_ID <= stop_threshold
            ):
                emergence_step = iteration
                stop_at = max(iteration + int(steps_after_emergence), int(float(stop_multiple) * iteration))
                print(f"Emergence: ID eval loss {eval_loss_ID:.4f} <= {stop_threshold} at step {iteration}; "
                      f"stopping at step {stop_at}.")

            # Secondary evaluation (if provided)
            if eval_loader_generalization is not None:
                eval_loss_OOD = evaluate_model(
                    model,
                    eval_loader_generalization,
                    loss_function,
                    device,
                    iteration,
                    wandb_writer,
                    out_dir,
                    plot_interval=plot_interval,
                    prefix="OOD",
                    config=config,
                )
                eval_loss_history["OOD"].append(eval_loss_OOD)

            torch.cuda.empty_cache()

        # Prepare inputs and targets
        model.train()

        # Forward pass
        optimizer.zero_grad()
        outputs = model(X_batch)
        predicted_Y = outputs[:, -1, :]

        # Calculate loss
        loss = loss_function(predicted_Y, Y_batch).sum(axis=-1).mean()
        current_train_loss = loss.item()

        # Backward and optimize
        loss.backward()
        with torch.no_grad():
            before = [p.detach().clone() for p in params]
        optimizer.step()
        with torch.no_grad():
            sq = {g: zero() for g in PARAM_GROUPS}
            for p, b, g in zip(params, before, group_of):
                sq[g] += (p.detach() - b).pow(2).sum().double()
            cum_update_norm_t += sum(sq.values()).sqrt()
            for g in PARAM_GROUPS:
                cum_group_t[g] += sq[g].sqrt()

        # Log Adam gradient rescaling magnitude
        if (
            wandb_writer is not None
            and isinstance(optimizer, torch.optim.Adam)
            and iteration % eval_interval == 0
        ):
            with torch.no_grad():
                learning_rate_metrics = {}
                eps = optimizer.param_groups[0]["eps"]  # Get epsilon from optimizer config

                for name, p in model.named_parameters():
                    if p.grad is None:
                        continue
                    if p in optimizer.state:
                        state = optimizer.state[p]
                        if "exp_avg_sq" in state:
                            exp_avg_sq = state["exp_avg_sq"]
                            # Calculate the magnitude: sqrt(v_t) + eps
                            # Take mean over the parameter tensor for a single value
                            rescaling_magnitude = (torch.sqrt(exp_avg_sq) + eps).mean().item()

                            # Log magnitude per parameter name
                            learning_rate_metrics[f"rescaled_lr/{name}"] = (
                                optimizer.param_groups[0]["lr"] / rescaling_magnitude
                            )

                if learning_rate_metrics:  # Log if we collected any metrics
                    wandb_writer.log(
                        {"Learning rate metrics": learning_rate_metrics}, step=iteration
                    )

        # Scheduler step
        if scheduler is not None:
            scheduler.step()
            lr = scheduler.get_last_lr()
            if wandb_writer is not None:
                wandb_writer.log({"Learning Rate": lr[0]}, step=iteration)

        # Log and store training loss (at eval interval)
        if iteration % eval_interval == 0:
            train_loss_history.append(current_train_loss)
            if wandb_writer is not None:
                wandb_writer.log({"Train Loss/MSE": current_train_loss}, step=iteration)
                wandb_writer.log({"cum_update_norm": cum_update_norm_t.item()}, step=iteration)
            if metrics_logger is not None:
                row = {
                    "step": iteration,
                    "train_loss": current_train_loss,
                    "eval_loss_ID": eval_loss_history["ID"][-1],
                    "eval_loss_OOD": eval_loss_history["OOD"][-1] if eval_loss_history["OOD"] else "",
                    "cum_update_norm": cum_update_norm_t.item(),
                    "lr": optimizer.param_groups[0]["lr"],
                }
                for g in PARAM_GROUPS:
                    row[f"update_norm_{g}"] = cum_group_t[g].item()
                row.update(eval_extras)  # attention, displacement, gradient noise
                metrics_logger.log(row)

        # Save checkpoint
        if save_checkpoint and iteration % save_interval == 0 and iteration > 0:
            utils.save_checkpoint(
                f"{out_dir}/models/model_{iteration}.pth", model, optimizer, iteration
            )

        if iteration >= train_loader.iters:  # Check if dataloader epoch finished
            print(f"Completed {iteration} iterations (end of dataloader epoch).")
            # The dataloader will automatically regenerate if loop continues

        iteration += 1

        if torch.isnan(loss).any():
            print(f"NaN loss encountered at iteration {iteration}. Stopping training.")
            break
        if stop_at is not None and iteration >= stop_at:
            print(f"Early stop at step {iteration} ({steps_after_emergence} steps after emergence).")
            break

    # Return collected histories
    results = {
        "train_loss_history": train_loss_history,
        "eval_loss_history": eval_loss_history,
        "eval_steps": eval_steps,
        "cum_update_norm_history": cum_update_norm_history,
        "cum_update_norm": cum_update_norm_t.item(),
        "group_update_norm_history": group_update_norm_history,
        "displacement_history": displacement_history,
        "attention_history": attention_history,
        "emergence_step": emergence_step,
        "final_step": iteration,
    }
    return results
