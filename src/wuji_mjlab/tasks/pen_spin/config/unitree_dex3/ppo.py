# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""PPO settings for Dex3-1 pen spinning."""

from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


def unitree_dex3_pen_spin_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  return RslRlOnPolicyRunnerCfg(
    obs_groups={"actor": ("policy",), "critic": ("critic",)},
    actor=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
      distribution_cfg={
        "class_name": "wuji_mjlab.rl.distribution:SoftplusGaussianDistribution",
        "init_std": 0.6,
        "min_std": 0.1,
      },
    ),
    critic=RslRlModelCfg(
      hidden_dims=(512, 512, 256), activation="elu", obs_normalization=True
    ),
    algorithm=RslRlPpoAlgorithmCfg(
      value_loss_coef=1.0,
      use_clipped_value_loss=False,
      clip_param=0.2,
      entropy_coef=0.002,
      num_learning_epochs=5,
      num_mini_batches=16,
      learning_rate=3.0e-4,
      schedule="adaptive",
      desired_kl=0.01,
      gamma=0.99,
      lam=0.95,
      max_grad_norm=1.0,
    ),
    # Both variants log here, so one can resume the other's checkpoints.
    experiment_name="unitree_dex3_pen_spin",
    logger="tensorboard",
    upload_model=False,
    save_interval=250,
    num_steps_per_env=32,
    max_iterations=5000,
  )
