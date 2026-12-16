"""Demo script for Prompt 08B Part H2: run 1 val week to decision point 10 and print 27-specialty table + sample windows."""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ot_ppo import config
from ot_ppo.env.week_env import WeekOREnv
from ot_ppo.inputs.loader import BaselineLoader
from ot_ppo.inputs.ne_params import load_ne_params
from ot_ppo.inputs.static_params import StaticParams
from ot_ppo.policies.open_scheduling_policy import OpenSchedulingPolicy
from ot_ppo.predict import Predictor
from ot_ppo.predict.pwait import compute_running_info, enumerate_windows
from ot_ppo.scenario.providers import FileScenarioProvider


def main() -> int:
    t0 = time.perf_counter()
    loader = BaselineLoader(config.TRAIN_INSTANCES["I0"], verbose=False).load()
    static = StaticParams(config.STATIC_PARAMS_FILE, verbose=False).load()
    ne_params = load_ne_params(config.NE_PARAMS_FILE)
    provider = FileScenarioProvider(config.SCENARIO_BANK_DIR).load_bank(config.SCENARIO_BANK_DIR, "val")
    scen = next(iter(provider.iter_split("val")))

    pred = Predictor(static, ne_params, mode="pwait", risk_profile=False, log=False)
    env = WeekOREnv(loader, static, provider, seed=0, predictor=pred)
    obs, _ = env.reset(options={"scenario": scen})
    pol = OpenSchedulingPolicy(env.omega_max)

    target_dp = 10
    for dp in range(1, target_dp):
        if env.terminated:
            break
        obs, *_ = env.step(pol.select(obs))

    res = env._predict_result
    lines = [
        f"Demo P_wait at decision point #{target_dp} (scenario={scen.scenario_id}, t={env.t_now:.4f}h, spec={env.current_ne.specialty if env.current_ne else None})",
        f"Params: PREDICT_MODE={pred.mode}, P_WAIT_H_HR={config.P_WAIT_H_HR}, N_OUTER={pred.rng_bank.n_outer}, N_INNER={pred.rng_bank.n_inner}, kappa={pred.gp_spot.kappa:.4f}",
        "",
        "| Spec | lambda | tau_plan (h) | tau1_mid (h) | sd1 | P_wait | P10 | P90 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in range(1, config.N_SPECIALTY + 1):
        lam = float(ne_params.lambda_s_per_hr[s - 1]) if s - 1 < len(ne_params.lambda_s_per_hr) else 0.0
        sm = res.summaries.get(s) if res is not None else None
        tau_plan = sm.tau_plan if sm is not None else 0.0
        t1 = res.tau1_mid.get(s, 0.0) if res is not None else 0.0
        sd1 = res.sd1.get(s, 0.0) if res is not None else 0.0
        pw = res.p_wait.get(s, 0.0) if res is not None else 0.0
        p10 = res.p_wait_p10.get(s, 0.0) if res is not None else 0.0
        p90 = res.p_wait_p90.get(s, 0.0) if res is not None else 0.0
        lines.append(
            f"| {s:2d} | {lam:.4f} | {tau_plan:8.4f} | {t1:8.4f} | {sd1:.4f} | {pw:.4f} | {p10:.4f} | {p90:.4f} |"
        )

    # Pick 2 spots for current NE's specialty (1 reserve OR 9/21, 1 regular OR if available)
    lines += ["", "## Sample windows (first 5 windows of 2 spots)"]
    s_cur = env.current_ne.specialty if env.current_ne is not None else 17
    tbl = pred.tbl
    r_ids, ov_or, ov_sg = compute_running_info(env.schedule, env.t_now)
    chosen_spots = []
    for want_res in (True, False):
        for r in tbl.spec_ors[s_cur]:
            if (r in config.RESERVED_ORS) != want_res:
                continue
            for h in tbl.spec_surgeons[s_cur]:
                ws = enumerate_windows(
                    res.index, r, h, env.t_now, config.P_WAIT_H_HR, static, res.breakdowns_by_day,
                    _tbl=tbl, _running_ids=r_ids, _overdue_or=ov_or, _overdue_sg=ov_sg,
                )
                if ws:
                    chosen_spots.append(((r, h), ws))
                    break
            if len(chosen_spots) >= (1 if want_res else 2):
                break
    for (r, h), ws in chosen_spots[:2]:
        lines.append(f"- Spot (OR={r}, Surg={h}) [spec={s_cur}, n_windows={len(ws)}]:")
        for w in ws[:5]:
            lines.append(
                f"  k={w.k}: seg_start={w.seg_start:.3f}, a_plan={w.a_plan:.3f}, s_max={w.s_max:.3f}, "
                f"f_max={w.f_max:.3f}, n_ahead={w.n_ahead}, sigma_ahead={w.sigma_ahead:.3f}, overdue={w.overdue:.3f}"
            )

    elapsed = time.perf_counter() - t0
    lines += ["", f"Elapsed: {elapsed:.2f} s"]
    out_txt = "\n".join(lines) + "\n"
    out_path = config.RESULTS_DIR / "step5_gp_spot" / "I0_demo_p_wait.txt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(out_txt, encoding="utf-8")
    print(out_txt)
    print(f"Saved {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
