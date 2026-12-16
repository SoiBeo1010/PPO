"""CSV log column schemas for OR-PPO training and validation (V8 legacy + V9 PlanOREnv)."""

from __future__ import annotations

from ot_ppo.ppo import v9_run
from ot_ppo.ppo.evaluate import LEGACY_SCHEDULING_KPIS, PLAN_KPIS

TRAIN_LOG_FIELDS = [
    "update",
    "weeks_seen",
    "episodes",
    "empty_episodes",
    "steps",
    "bank_pass",
    "return_mean",
    "return_std",
    "r_ot_mean",
    "r_cl_mean",
    "r_w_mean",
    "ot_action_min_mean",
    "ot_des_min_mean",
    "cl_min_mean",
    "w_mean_min",
    "w_ep_p95_min",
    "w_ppo_p90_min",
    "w_ppo_p95_min",
    "w_ppo_max_min",
    "pct_ppo",
    "pct_auto",
    "pct_forced",
    "pct_m1",
    "pct_m2",
    "pct_m3",
    "n_cancel_m2",
    "n_cancel_m3",
    "n_replanned",
    "n_unplaced",
    "policy_loss",
    "value_loss",
    "entropy",
    "approx_kl",
    "clip_frac",
    "explained_variance",
    "epochs_run",
    "lr_actor",
    "lr_critic",
    "rollout_sec",
    "update_sec",
    "ms_per_step",
]

KICKSTART_LOG_FIELDS = [
    "u_ppo_mean",        # mean weekly U of PPO (sampled actions) on this update's train weeks
    "u_open_mean",       # mean weekly U of Open on the same weeks
    "kick_full_gap",     # relative cost gap at which c reaches 1
    "kick_c",            # step 1
    "kick_c_tb",         # step 2
    "kick_ceiling",      # step 3
    "kick_lambda",       # ceiling * c_tb, the weight used in this update
    "guide_loss",
    "open_mass",         # probability PPO puts on Open's action set, over the guided states
    "pct_guided",        # states where a plan matches the (r, h, m) of OpenHeu
]

VAL_LOG_FIELDS = [
    "update",
    "weeks_seen",
    "n_episodes",
    "n_empty_episodes",
    "mean_steps",
    "return_mean",
    "return_std",
    "r_ot_mean",
    "r_cl_mean",
    "r_w_mean",
    "ot_action_min_mean",
    "ot_des_min_mean",
    "cl_min_mean",
    "w_mean_min",
    "w_ep_p95_min",
    "w_ppo_mean_min",
    "w_ppo_p90_min",
    "w_ppo_p95_min",
    "w_ppo_max_min",
    "n_cancel_m2_total",
    "n_cancel_m3_total",
    "n_replanned_total",
    "n_unplaced_total",
    "pct_m1",
    "pct_m2",
    "pct_m3",
    "pct_ppo",
    "pct_auto",
    "pct_forced",
    "eval_sec",
]

PLAN_TRAIN_LOG_FIELDS = [
    field for field in TRAIN_LOG_FIELDS if field not in ("r_cl_mean", "cl_min_mean", *LEGACY_SCHEDULING_KPIS)
] + [
    "r_move_penalty_mean",
    "move_penalty_min_mean",
    "n_ne_waiting_at_end_total",
    "bank_pass_by_instance",
    "steps_by_instance",
    "first_epoch_kl",
    *PLAN_KPIS,
]

PLAN_VAL_LOG_FIELDS = [
    field
    for field in VAL_LOG_FIELDS
    if field not in ("r_cl_mean", "cl_min_mean", *(f"{key}_total" for key in LEGACY_SCHEDULING_KPIS))
] + [
    "r_move_penalty_mean",
    "n_ne_waiting_at_end_total",
    *v9_run.PLAN_COST_FIELDS,
    *(f"{key}_ci_half" for key in v9_run.PLAN_COST_FIELDS),
    *PLAN_KPIS,
]
