# OR-PPO MDP, v8 Prompt 05R3

This project implements the G12 v8 workflow for Instance 0 only. Prompt 05R3 closes Steps 4–5 ($\tau_s$, $P_{\text{hết}}$, Gaussian Process) on the frozen Prompt 04c action/reward environment (`ASSUMPTIONS.md` A54–A58).

## Directory structure

- `data_raw/`: five source files, read-only.
- `data_processed/`: generated baseline, NE parameter, scenario bank, and GP dataset artifacts.
- `tools/baseline/`: Algorithm 1 heuristic (`Data_Cleaning.py`, `baseline.py`) and its runner `run_baseline.py`, which builds the elective baseline; `rolling_replan.py` re-plans every week with new elective requests (A61) and is the source of the elective baseline (A62); `run_closed_loop.py` runs plan -> environment -> plan week by week.
- `tools/data_prep/`: raw Excel to processed data scripts.
- `tools/audit/`: independent weekly schedule auditing (`audit_schedule.py`) and wait-window sensitivity (`wait_tol_sensitivity.py`).
- `tools/gp/`: GP dataset collection (`collect_gp_data.py`) and training (`train_gp.py`).
- `tools/smoke/`: environment smoke & speed benchmark (`run_env_smoke.py`).
- `ot_ppo/inputs/`, `ot_ppo/scenario/`, `ot_ppo/env/`, `ot_ppo/predict/`, `ot_ppo/policies/`, `ot_ppo/ppo/`: package implementation.
- `ot_ppo/tests/`: unit, integration, and frozen regression (`R0`) tests.
- `models/ppo/`, `models/gp/`: trained model outputs (`models/gp/gp_tau.joblib`).
- `results/step1_parameters/` through `results/step8_reactive/`: step-specific outputs.
- `audit/run_logs/`: verbatim command logs.
- `docs/`: v8 specifications and prompts.

## Data flow

`data_raw/` -> `tools/baseline/`, `tools/data_prep/` -> `data_processed/` -> `ot_ppo/`

`ot_ppo/` reads only the processed baseline, NE parameters, StaticParameters, scenario bank, GP outputs, and test fixtures.

## Commands (Python 3.15.1, see `requirements_lock.txt`)

```powershell
python tools/baseline/run_baseline.py
python tools/data_prep/extract_ne_params.py
python -m ot_ppo.scenario.monte_carlo --build
python -m pytest ot_ppo/tests -v
python tools/audit/audit_schedule.py --episodes 50 --split val --workers 4
python tools/audit/wait_tol_sensitivity.py --episodes 20 --split val
python tools/gp/collect_gp_data.py --split train --pool-rows 6000 --n-rows 1000
python tools/gp/collect_gp_data.py --split val --pool-rows 2000 --n-rows 1000
python tools/gp/train_gp.py
python tools/smoke/run_env_smoke.py
```

## Result naming

Results use `I0_<content>_<detail>.<suffix>`, for example `I0_baseline_electives_report.md`.

## v8 status

| Step | Status | Prompt |
|---|---|---|
| 1. Parameters | Complete | 01 |
| 2. Monte Carlo bank | Complete | 02 |
| 3. Environment (A: m1) | Complete | 03 |
| 3. Environment (B: m2, m3, audit) | Complete | 04 |
| 3. Environment (re-plan List(C), speed, audit n=50 x 4 policies: 0 violations) | Complete | 04b |
| 3. Environment (File 1 reward without W, wait window `WAIT_TOL_HR`, fixed v8 rule 6b, audit n=50 x 5 policies: 0 violations) | Complete | 04c |
| 4. Tau/P_hết (`Tτ1`–`Tτ6` constructed on `ScheduleState`) | Complete | 05R3 |
| 5. GP (1,000 stratified rows across 3 moments; 50% open scheduling / 50% random, A59; predict 27 spec: 2.511 ms mean, val 95% coverage: 0.9410) | Complete | 05R3 + A59 |
| Reward synchronised with File 1 v2 (U = OT + CL + λ_W·W, λ_W = 2, R_t = −[U(S_{t+1}) − U(S_t)]/60, `REWARD_MODE`) | Complete | 06R |
| 6. PPO training | Not started | 07 |
| 7. Evaluation/deploy | Not started | 08 |
| 8. Reactive | Not started | 09 |

| v8 path | Project path |
|---|---|
| `ot_ppo/data/ne_params.json` | `data_processed/ne_params.json` |
| `ot_ppo/data/scenario_bank/` | `data_processed/scenario_bank/` |
| `ot_ppo/data/gp_tau.joblib` | `models/gp/gp_tau.joblib` |
| `tools/extract_ne_params.py` | `tools/data_prep/extract_ne_params.py` |
| `tools/audit_schedule.py` | `tools/audit/audit_schedule.py` |
| `checkpoints/best_val.pt` | `models/ppo/I0_ppo_seed{k}_best_val.pt` |

The bank contains `scenarios_<split>.csv`, `ne_cases_<split>.csv`, `breakdowns_<split>.csv`, `elective_actual_<split>.csv`, and `breakdown_ne_preview_<split>.csv`. The preview file is report/test-only; runtime environments do not read it.

The weekly environment is built from `ot_ppo/env/week_env.py`, `schedule_state.py`, `tuple_search.py`, `des_week.py`, `breakdowns.py`, `reward_u.py`, `observation.py`, and `transitions.py`.

## Predictive block (Steps 4–5: tau_s, P_het, Gaussian Process)

Code: `ot_ppo/predict/` (`resource_index.py`, `tuple_table.py`, `predictor.py`, `gp_model.py`, `tau_actual.py`) and `tools/gp/` (`collect_gp_data.py`, `train_gp.py`). Optional: `WeekOREnv(loader, static, provider)` keeps `rows=(588, 10)` and `disruption=(40,)`; `WeekOREnv(..., predictor=Predictor(static, ne_params, mode="gp"))` gives `rows=(588, 13)` and `disruption=(337,)`.

`ot_ppo/predict/tau_actual.py` reads actual durations and must only be imported by `tools/gp/`; `test_G1_predict.py` checks that. Report: `results/step5_gp/I0_gp_train_report_open_sched.md`.

## Prompt 04c: File 1 reward, wait window, fixed rule 6b, speed

- **Reward (`ASSUMPTIONS.md` A54):** $U = \text{OT} + \text{CL}$ (minutes), $R_t = -\Delta U / 60$ at the same decision time; W removed from reward (tracked as KPI in `info["W_kpi_min"]` and `env.episode_kpis()` alongside `OT_action_min` / `OT_des_min`); DES end-of-week settling does not enter reward.
- **Action wait window (`ASSUMPTIONS.md` A55):** `WAIT_TOL_HR = 2.0` filters tuples to $G \le G_{\min} + 2.0$ after reserve OR auto-placement and before forced placement.
- **Re-planning (`ASSUMPTIONS.md` A56, A58):** Fixed v8 rule 6b (`replan_cancelled()`); no List(C) decision points.
- **Speed (`results/step3_4_environment_smoke/I0_env_smoke_val_p05r3.md`):** 20.6–31.4 ms per `step()` with `Predictor(mode="gp")` across all 5 policies (`<= 50 ms` target).

### Limits (for the final report)

- Disruption type OT (elective predicted to finish after 18:00, listed in Chapter 4) is out of scope for Instance 0: it needs its own overrun forecast and easily leaks future information. Overtime is handled only through the reward.
- Patient-side cancellations are not simulated; List(C) holds only m2 / m3 cancellations.
- Cancelled electives that have no valid 6b slot inside `[t0, t0 + 264)` stay in List(C) as `unplaced` (counted in KPIs, CL already charged once at cancellation; `ASSUMPTIONS.md` A53, A56, A58).
