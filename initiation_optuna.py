"""Shared W5 architecture selection for the M1 and M2 initiation notebooks."""

import random
from datetime import datetime, timedelta
from itertools import product
from time import time

import optuna
import pandas as pd
import torch
from optuna.distributions import CategoricalDistribution
from optuna.trial import TrialState


class ArchitectureSampler(optuna.samplers.TPESampler):
    """Draw from the finite BEHRT grid without training the same model twice."""

    def __init__(self, grid, seed):
        super().__init__(seed=seed, n_startup_trials=10)
        self.seed = seed
        # A single categorical choice keeps the head count compatible with the
        # hidden dimension. The choice list stays fixed throughout the study.
        pairs = [f"{h}x{a}" for h in grid["hidden_size"] for a in grid["num_attention_heads"]
                 if h % a == 0]
        self.space = {
            "intermediate_size": CategoricalDistribution(grid["intermediate_size"]),
            "num_hidden_layers": CategoricalDistribution(grid["num_hidden_layers"]),
            "hidden_heads": CategoricalDistribution(pairs),
        }
        self.options = list(product(*(d.choices for d in self.space.values())))

    def infer_relative_search_space(self, study, trial):
        return self.space

    def sample_relative(self, study, trial, search_space):
        # Draw the three parameters together so we can reject a repeat before
        # it consumes a trial. Failed/interrupted fits remain eligible for retry.
        finished = study.get_trials(deepcopy=False, states=(TrialState.COMPLETE, TrialState.PRUNED))
        seen = {tuple(t.params[k] for k in search_space) for t in finished}
        for _ in range(12):
            choice = tuple(self.sample_independent(study, trial, k, d)
                           for k, d in search_space.items())
            if choice not in seen:
                return dict(zip(search_space, choice))
        # TPE can concentrate on a single combination late in a small search.
        remaining = [p for p in self.options if p not in seen]
        choice = random.Random(self.seed + trial.number).choice(remaining)
        return dict(zip(search_space, choice))


def _results(study):
    rows = []
    for t in study.get_trials(deepcopy=False):
        if t.state not in (TrialState.COMPLETE, TrialState.PRUNED):
            continue
        losses = t.intermediate_values
        best_epoch = min(losses, key=losses.get) if losses else None
        rows.append({
            "trial": t.number, "state": t.state.name, **t.user_attrs["architecture"],
            "best_epoch": best_epoch, "w5_loss": losses.get(best_epoch),
            "trial_seconds": t.duration.total_seconds(),
            "epochs_run": len(losses), "reason": t.user_attrs.get("reason", ""),
            "history_file": f"trials/trial_{t.number:03d}.csv" if losses else "",
        })
    return pd.DataFrame(rows)


def _time_left(table, rows, n_trials, max_epochs, patience, pruned):
    """Estimate the current fit and the entire W5 search, excluding final refit."""
    epoch = len(rows)
    seconds = sum(r["epoch_seconds"] for r in rows) / epoch
    best = min(rows, key=lambda r: r["validation_loss"])["epoch"]
    future_trials = n_trials - len(table) - 1
    if table.empty:
        # Until the first result, show a scenario at the current model's speed.
        expected_epochs = max_epochs
        future_seconds = future_trials * seconds * max_epochs
    else:
        # Short pruned trials affect the budget, but a fit that has already
        # outlasted them should use the lengths of longer fits for its own ETA.
        longer = table.loc[table.epochs_run > epoch, "epochs_run"]
        expected_epochs = longer.mean() if len(longer) else min(max_epochs, best + patience)
        future_seconds = future_trials * table.trial_seconds.mean()
    trial_left = max(0, expected_epochs - epoch) * seconds
    if pruned or epoch - best >= patience or epoch >= max_epochs:
        trial_left = 0
    return trial_left, trial_left + future_seconds


def _search_eta(seconds):
    finish = datetime.fromtimestamp(time() + seconds).astimezone()
    return f"search left ~{timedelta(seconds=round(seconds))} | finish ~{finish:%b %d %H:%M %z}"


def select_optuna_architecture(grid, train_candidate, directory, name, *, n_trials, seed,
                               max_epochs=30, patience=5):
    """Return the winning architecture, epoch and W5 loss. Budget is per study."""
    sampler = ArchitectureSampler(grid, seed)
    if type(n_trials) is not int or not 1 <= n_trials <= len(sampler.options):
        raise ValueError(f"OPTUNA_TRIALS must be between 1 and {len(sampler.options)}.")

    trial_dir = directory / "trials"
    trial_dir.mkdir(parents=True, exist_ok=True)
    results_path = directory / f"{name}_optuna_results.csv"
    study = optuna.create_study(
        study_name=f"{name}_w5", direction="minimize", load_if_exists=True,
        storage=f"sqlite:///{(directory / 'study.sqlite3').resolve().as_posix()}",
        sampler=sampler,
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=5),
    )
    table = _results(study)
    done = len(table)
    if done > n_trials:
        raise ValueError(f"This study already has {done} trials. Set OPTUNA_TRIALS to at least {done}.")
    print(f"{name.upper()} | {done}/{n_trials} trials already saved | {directory}", flush=True)
    if 0 < done < n_trials:
        print(_search_eta((n_trials - done) * table.trial_seconds.mean()), flush=True)

    def objective(trial):
        params = {key: trial.suggest_categorical(key, dist.choices)
                  for key, dist in sampler.space.items()}
        hidden, heads = map(int, params.pop("hidden_heads").split("x"))
        arch = dict(hidden_size=hidden, num_attention_heads=heads, **params)
        trial.set_user_attr("architecture", arch)
        print(f"Trial {done + 1}/{n_trials} (ID {trial.number}) | {arch}", flush=True)
        path = trial_dir / f"trial_{trial.number:03d}.csv"

        def report(rows):
            # Keep the learning curve even if Optuna stops this fit early.
            pd.DataFrame(rows).to_csv(path, index=False)
            last = rows[-1]
            trial.report(last["validation_loss"], step=last["epoch"])
            pruned = trial.should_prune()
            trial_left, search_left = _time_left(table, rows, n_trials, max_epochs, patience, pruned)
            assumption = f" (assuming {max_epochs} epochs/trial)" if table.empty else ""
            print(f"Trial {done + 1}/{n_trials} | epoch {last['epoch']:02d}/{max_epochs} "
                  f"| train {last['training_loss']:.5f} | W5 {last['validation_loss']:.5f} "
                  f"| {last['epoch_seconds']:.2f}s | trial left ~{timedelta(seconds=round(trial_left))} "
                  f"| {_search_eta(search_left)}{assumption}", flush=True)
            if pruned:
                trial.set_user_attr("reason", "W5 median pruning")
                raise optuna.TrialPruned("W5 median pruning")

        try:
            history = train_candidate(arch, report=report)
        except (MemoryError, RuntimeError) as exc:
            if not (isinstance(exc, (MemoryError, torch.OutOfMemoryError))
                    or "not enough memory" in str(exc).lower()
                    or "out of memory" in str(exc).lower()):
                raise
            trial.set_user_attr("reason", "out of memory")
            raise optuna.TrialPruned("Insufficient memory for this architecture") from exc
        return float(history.validation_loss.min())

    def save_progress(study, trial):
        nonlocal done, table
        table = _results(study)
        done = len(table)
        table.to_csv(results_path, index=False)
        if trial.user_attrs.get("reason") == "out of memory" and torch.cuda.is_available():
            torch.cuda.empty_cache()
        eta = _search_eta((n_trials - done) * table.trial_seconds.mean())
        print(f"Saved {done}/{n_trials} | {trial.state.name} "
              f"| trial took {timedelta(seconds=round(trial.duration.total_seconds()))} | {eta}",
              flush=True)

    if done < n_trials:
        study.optimize(objective, n_trials=n_trials - done, n_jobs=1, callbacks=[save_progress],
                       gc_after_trial=True)
    table = _results(study)
    table.to_csv(results_path, index=False)
    # A pruned fit can have a good individual epoch. Only completed fits qualify.
    completed = table[table.state == "COMPLETE"]
    if completed.empty:
        raise RuntimeError(f"No trial completed. Check the reasons in {results_path} before refitting.")
    winner = completed.loc[completed.w5_loss.idxmin()]
    print(f"Selected trial ID {winner.trial} from {len(completed)} completed fits.")
    return {k: int(winner[k]) for k in grid}, int(winner.best_epoch), float(winner.w5_loss)
