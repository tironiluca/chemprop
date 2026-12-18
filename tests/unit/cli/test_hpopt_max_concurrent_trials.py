"""Tests for ``--raytune-max-concurrent-trials``.

The flag used to be read only when ``--raytune-num-cpus`` or ``--raytune-num-gpus`` was given as
well, and even then only to divide those resources between workers; it never reached Ray Tune's
``TuneConfig``, so concurrency went uncapped. See
https://github.com/chemprop/chemprop/issues/1402.
"""

from argparse import Namespace

import pytest

from chemprop.cli.hpopt import NO_RAY, process_hpopt_args, tune_model

if not NO_RAY:
    from ray import tune


@pytest.mark.skipif(NO_RAY, reason="Ray not installed")
@pytest.mark.parametrize("max_concurrent_trials", [None, 1, 3])
def test_max_concurrent_trials_reaches_tune_config(monkeypatch, tmp_path, max_concurrent_trials):
    """The cap must reach Ray on its own, with no CPU or GPU budget given."""
    captured = {}

    class FakeTuner:
        def __init__(self, trainable, param_space=None, tune_config=None):
            captured["tune_config"] = tune_config

        def fit(self):
            return None

    monkeypatch.setattr(tune, "Tuner", FakeTuner)

    args = Namespace(
        raytune_trial_scheduler="FIFO",
        raytune_num_samples=4,
        raytune_num_cpus=None,
        raytune_num_gpus=None,
        raytune_max_concurrent_trials=max_concurrent_trials,
        raytune_num_workers=1,
        raytune_use_gpu=False,
        raytune_num_checkpoints_to_keep=1,
        raytune_search_algorithm="random",
        hpopt_save_dir=tmp_path,
        tracking_metric="val_loss",
        epochs=10,
        search_parameter_keywords=["depth"],
    )

    tune_model(args, None, None, None, "min", None, None)

    assert captured["tune_config"].max_concurrent_trials == max_concurrent_trials


@pytest.mark.parametrize("max_concurrent_trials", [0, -1])
def test_non_positive_max_concurrent_trials_is_rejected(tmp_path, max_concurrent_trials):
    args = Namespace(
        hpopt_save_dir=tmp_path,
        search_parameter_keywords=["depth"],
        mol_target_columns=["target"],
        atom_target_columns=None,
        bond_target_columns=None,
        from_foundation=None,
        constraints_path=None,
        raytune_max_concurrent_trials=max_concurrent_trials,
        raytune_num_samples=4,
        hyperopt_n_initial_points=None,
    )

    with pytest.raises(ValueError, match="at least 1"):
        process_hpopt_args(args)
