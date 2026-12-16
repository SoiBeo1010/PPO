"""
config.py – Central configuration for the OR-PPO MDP environment.
All numeric constants live here; no magic numbers in other modules.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).parent.parent
# ===== v8 (G12_Huong_dan_thong_nhat_v8) =====
DATA_RAW_DIR = PROJECT_ROOT / "data_raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data_processed"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
STATIC_PARAMS_FILE = DATA_RAW_DIR / "StaticParameters.xlsx"
TRAIN_INSTANCES = {"I0": DATA_PROCESSED_DIR / "I0_baseline_electives.csv"}
NE_PARAMS_FILE = DATA_PROCESSED_DIR / "ne_params.json"
NE_V9_RUNTIME_FILE = DATA_PROCESSED_DIR / "ne_runtime_v9.json"
ELECTIVE_DEADLINES_FILE = DATA_PROCESSED_DIR / "elective_deadlines_v9.csv"
BANK_WEEKS = "1-4"  # Prompt 02
BANK_SEED = 20261125  # Prompt 02
SPLIT_IDS = {"train": 0, "val": 1, "test": 2}
SCENARIO_BANK_DIR = DATA_PROCESSED_DIR / "scenario_bank"
SCENARIO_BANK_V9_DIR = DATA_PROCESSED_DIR / "scenario_bank_v9"
ROLLING_V9_MANIFEST = DATA_PROCESSED_DIR / "baselines" / "v9_rolling_manifest.json"
V9_BANK_WEEKS = tuple(range(1, 11))
V9_BANK_K = {"train": 10, "val": 2, "test": 2}
TEST_INSTANCES = ("I4", "I5")
LOOKAHEAD_HR = 96.0
ENABLE_M2_M3 = True
ELECTIVE_DURATION_MODE = "lognormal"
F_ROW = 10
D_BASE = 40
TRAIN_PROVIDER = "MC_BANK"  # Prompt 07
EPISODES_TRAIN, EPISODES_VAL, EPISODES_TEST = 800, 80, 80  # Prompt 02
EPISODE_UNIT = "week"  # Prompt 03
RESERVE_ALL_SPECIALTIES = True  # Prompt 03
ASAP_START = False  # Prompt 03
NOTICE_SOURCE = "waitlist"  # Prompt 04
REWARD_SCALE_MIN = 60.0  # Prompt 04
# Reward v3 (Reward_Action2_MDP_VI_v3): R_t = -[U(S_{t+1}) - U(S_t)] / 60,
# U = OT + CL_REWARD_WEIGHT * CL + W_REWARD_WEIGHT * W, W = sum over E(S) + sum over Q(S) (waiting, not yet placed).
# "immediate": P04c behaviour (U = OT + CL, S_t+ at the same time, DES not in reward); regression only.
REWARD_MODE = "next_state"
W_REWARD_WEIGHT = 2.0   # lambda_W: 1 minute of emergency waiting = 2 minutes of overtime (v3)
CL_REWARD_WEIGHT = 2.0  # lambda_C: 1 minute of cancelled elective work = 2 minutes of overtime (v3; sensitivity {1.5, 2, 3})
# Action (r, h, m, k) used for training (env/plan_options.py): U = OT + W_REWARD_WEIGHT * (NE wait + sum lambda_i * days)
NE_DEADLINE_HR = 2.0                             # from the original arrival to the start of surgery
ELECTIVE_LIMIT_DAYS = {1: 30, 2: 90, 3: 360}     # H_i; lambda_i = 120 / H_i minutes of NE wait per day moved
ELECTIVE_DAYS_PER_WEEK = 6                      # Monday through Saturday
MOVE_WEIGHT_SCALE = 1.0                          # sensitivity on validation only: 1, 5, 20
MAX_PLANS = 512                                  # rows of the observation
PREDICT_MODE = "pwait"  # Prompt 08B (legacy: "gp", "plan")
RISK_PROFILE = False  # Prompt 05
FIT_THRESHOLD = 0.8  # Prompt 05

# Prompt 08B: Spot-level GP + continuous availability P_wait simulation
P_WAIT_H_HR = 12.0
P_WAIT_N_OUTER = 32   # Reduced 64 -> 32 in 08B2 Part F2 after 64x32 (137.53ms) & 64x16 (112.16ms) > 100ms
P_WAIT_N_INNER = 16   # Reduced 32 -> 16 in 08B2 Part F2 -> 32x16 achieves 94.22 ms/step <= 100ms
P_WAIT_SEED = 20261207
SIM_RESERVE_TOL_HR = 0.0

# Per-row GP features of the PPO state ("pwait", docx GP_trong_state_PPO_P_cho sections 3, 5, 7, 8):
# rows get P_fit_GP, dP_wait, dEW/60 and GP lag/24 after gap_after/10 -> F = 15 (False: F = 11).
ROW_GP_FEATURES = False  # off by default: ~0.6 s/step with dP_wait/dEW (config C); True -> 4 GP columns
# Plan-based per-row columns ("pwait"): P_fit and dP_het computed from the planned tau (legacy functions of
# tuple_table), cheap. Order of the row columns: gap_after/10, [P_fit, dP_het], [P_fit_GP, dP_wait, dEW/60, GP lag/24].
#   A: ROW_PLAN_FEATURES=False, ROW_GP_FEATURES=False -> F = 11
#   B: ROW_PLAN_FEATURES=True,  ROW_GP_FEATURES=False -> F = 13 (default)
#   C: ROW_PLAN_FEATURES=False, ROW_GP_FEATURES=True  -> F = 15 (both True -> F = 17)
ROW_PLAN_FEATURES = True
ROW_DELTA = True        # False: dP_wait = dEW = 0 (only P_fit_GP and GP lag are computed; fast)
ROW_DELTA_N_OUTER = 8    # GP samples of the dP_wait / dEW simulations (common random numbers, own bank)
ROW_DELTA_N_INNER = 16   # NE arrival draws per GP sample in those simulations
ROW_CASCADE_CUT_HR = 24.0  # m2 draft: chain delay followed up to t + H + this (inf = whole week, as apply_m2)

# ---------------------------------------------------------------------------
# Problem dimensions
# ---------------------------------------------------------------------------
N_OR = 21               # OR_1 … OR_21
N_SPECIALTY = 27        # Specialty_1 … Specialty_27
# N_SURGEON determined from data; placeholder for assertions
EXPECTED_N_SURGEON = 133   # from StaticParameters MemberOf matrix

# ---------------------------------------------------------------------------
# Time window
# ---------------------------------------------------------------------------
T_OPEN = 0.0        # hours from 08:00 (= 08:00)
T_CLOSE = 10.0      # hours from 08:00 (= 18:00)
# ---------------------------------------------------------------------------
# Surgeon availability windows (hours from 08:00)
# ---------------------------------------------------------------------------
MORNING_SHIFT_START = 0.0
MORNING_SHIFT_END = 5.0
AFTERNOON_SHIFT_START = 5.0
AFTERNOON_SHIFT_END = 10.0
# After T_CLOSE, any qualified surgeon can be called (only usable at OR 9 / OR 21 when NE_AFTER_HOURS_RESERVED_ONLY=True)
ON_CALL_OUTSIDE_REGULAR = True

# ---------------------------------------------------------------------------
# Prompt 08A: After-hours NE rules (OR 9 / OR 21 only outside regular hours)
# ---------------------------------------------------------------------------
RESERVED_ORS = (9, 21)
RESERVE_ACTIVATION_HR = 1.0
NE_AFTER_HOURS_RESERVED_ONLY = True   # 18:00–08:00: chỉ OR 9 / OR 21 nhận NE
NE_REGULAR_FINISH_BY_CLOSE = True     # NE ở OR thường: G + d_bar <= 18:00 cùng ngày
NE_LATE_TOL_MIN = 15.0                # NE ở OR thường bị đẩy trễ quá 18:00 + 15 phút -> xếp lại vào OR 9 / OR 21

# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Action / strategy indices
# ---------------------------------------------------------------------------
M1_IDX = 0   # insert, no shift
M2_IDX = 1   # insert + right-shift propagation
M3_IDX = 2   # cancel earliest conflicting elective, then insert

N_STRATEGIES = 3  # {m1, m2, m3}

# ---------------------------------------------------------------------------
# m3 residual handling
# ---------------------------------------------------------------------------
M3_RESIDUAL = "mask"   # "mask" | "allow"

# ---------------------------------------------------------------------------
# Episode / training limits
# ---------------------------------------------------------------------------
MAX_STEPS_PER_EPISODE = 500  # safety truncation limit

# ---------------------------------------------------------------------------
# Performance target
# ---------------------------------------------------------------------------
STEP_TIME_TARGET_MS = 50.0  # target ≤ 50 ms per step()

# ---------------------------------------------------------------------------
# Prompt 04c: Wait-window action mask (B1-B3)
# ---------------------------------------------------------------------------
# Only tuples with G <= G_min + WAIT_TOL_HR are eligible at each decision point.
# None disables the window (equivalent to old behaviour).
# 2.0 h ≈ mean NE expected block duration in the bank; chosen to prevent PPO from
# deferring indefinitely without a waiting-cost term in the reward.
WAIT_TOL_HR: float | None = 2.0

# Re-planning (Prompt 04c): cancelled electives use fixed v8 rule 6b (no reward bonus
# or end-of-episode penalty). Urgency and days_left_start remain in CSV for reporting only.
