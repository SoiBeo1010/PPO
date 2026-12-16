"""Closed weekly loop: rolling plan -> WeekOREnv (NE arrivals, OR breakdowns, policy) -> rolling plan.

Each week w:
  1. the environment gets the plan of week w and the announced plan of week w + 1 (look-ahead);
  2. the policy handles the non-elective arrivals and breakdowns of the week (open heuristic, random or PPO);
  3. what the week did to the electives goes back to the rolling plan: operated cases leave the waiting list, cases
     that lost their slot return to it, new slots (rule 6b, m2, delays) are kept;
  4. the requests received during week w join the waiting list and the not-operated cases are re-planned.

NE arrivals and breakdowns are sampled with the generators of the scenario bank (any week, BANK_SEED, --split, --k).
Not carried over: NE cases placed in week w + 1 (counted as NE_Next_Week; every week starts without them).

    python tools/baseline/run_closed_loop.py --weeks 20 --policy open --out data_processed/baseline/closed_loop_open
    python tools/baseline/run_closed_loop.py --weeks 20 --policy ppo --checkpoint models/ppo/I0_ppo_seed0_best_val.pt
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path
from types import MappingProxyType

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
for folder in (ROOT, ROOT / "tools" / "baseline", ROOT / "tools" / "data_prep"):
    sys.path.insert(0, str(folder))

import rolling_replan as rr  # noqa: E402
from build_baseline_input import REQUESTS, case_info, electives_frame  # noqa: E402
from ot_ppo import config  # noqa: E402
from ot_ppo.env.schedule_state import CaseStatus, CaseType  # noqa: E402
from ot_ppo.env.week_env import WeekOREnv  # noqa: E402
from ot_ppo.inputs.loader import BaselineLoader  # noqa: E402
from ot_ppo.inputs.ne_params import load_ne_params  # noqa: E402
from ot_ppo.inputs.static_params import StaticParams  # noqa: E402
from ot_ppo.policies.open_scheduling_policy import OpenSchedulingPolicy  # noqa: E402
from ot_ppo.policies.random_policy import RandomPolicy  # noqa: E402
from tools.data_prep.build_bank_v9 import sample_week_breakdowns, sample_week_ne  # noqa: E402
from ot_ppo.scenario.schema import NEEvent, WeekScenario  # noqa: E402

WEEK_HR = 168.0


def sample_scenario(ne_params, split: str, week: int, k: int) -> WeekScenario:
    """Same generators and seeds as the bank; elective durations are drawn by the env from the same per-case seed."""
    sid = f"MC_{split}_I0_W{week}_K{k:04d}"
    rows, _, _ = sample_week_ne(ne_params, split, "I0", week, k, sid)
    surgery = ne_params.surgery_duration["by_specialty"]
    events = [NEEvent(
        case_id=r["case_id"], time_hr=r["arrival_hr_of_day"], specialty=int(r["specialty"]),
        mu=float(surgery[str(r["specialty"])]["mu"]), sigma=float(surgery[str(r["specialty"])]["sigma"]),
        duration_expected_hr=r["dur_expected_hr"], setup_hr=r["setup_hr"], cleanup_hr=r["cleanup_hr"],
        duration_actual_hr=r["actual_block_hr"] - r["setup_hr"] - r["cleanup_hr"],
        arrival_abs_hr=r["arrival_abs_hr"], day_index=int(r["day_index"]), source=r["source"],
    ) for r in sorted(rows, key=lambda r: r["arrival_abs_hr"])]
    broken = sample_week_breakdowns(ne_params, week, k, split, sid)
    return WeekScenario(sid, split, "I0", week, k, "", tuple(events),
                        tuple((int(b["day_index"]), int(b["or_id"])) for b in broken), MappingProxyType({}))


def week_outcome(env: WeekOREnv, plan: pd.DataFrame, week: int) -> tuple[set, dict, dict]:
    """(cases that lost their slot, new slots in weeks w and w + 1, counts) after a finished week."""
    end = week * WEEK_HR
    live: dict[str, object] = {}
    by_breakdown = set()
    ne_next = 0
    for c in env.schedule.cases.values():
        if c.status == CaseStatus.CANCELLED:
            continue
        if c.case_type == CaseType.ELECTIVE:
            live[c.case_id.split("~R")[0]] = c
        else:
            ne_next += c.start_planned_hr >= end
            if c.case_type == CaseType.BREAKDOWN_NE:
                by_breakdown.add(c.case_id.removeprefix("BREAKDOWN_NE_").split("~R")[0])
    returned, moved = set(), {}
    for r in plan[plan["Week_ID"].isin([week, week + 1])].itertuples():
        c = live.get(r.Case_ID)
        if c is None:
            if r.Case_ID not in by_breakdown:                 # an elective of a broken OR is operated as BREAKDOWN_NE
                if r.Week_ID == week or r.Case_ID in {x.split("~R")[0] for x in env.schedule.cases}:
                    returned.add(r.Case_ID)
            continue
        if r.Week_ID == week and c.start_planned_hr < end - 1e-6:
            if c.status == CaseStatus.PENDING:                # never started
                returned.add(r.Case_ID)
                continue
        day = int(c.start_planned_hr // 24)
        slot = (day, f"OR_{c.or_id}", c.start_planned_hr - 24.0 * day)
        if (day, slot[1]) != (r.Day_Index, r.Scheduled_OR) or abs(slot[2] - r.Start_Time_hr) > 1e-6:
            moved[r.Case_ID] = slot
    counts = {"Returned": len(returned), "Moved_Next_Week": sum(d // 7 == week for d, _, _ in moved.values()), "By_Breakdown": len(by_breakdown),
              "NE_Next_Week": ne_next}
    return returned, moved, counts


def run(weeks: int, choose, predictor, requests: pd.DataFrame, split: str, k: int, roll=None, log=print):
    """Returns (Rolling, one dict of results per week). ``choose(env, obs)`` gives the action."""
    static = StaticParams(config.STATIC_PARAMS_FILE, verbose=False).load()
    ne_params = load_ne_params(config.NE_PARAMS_FILE)
    info = case_info(requests)
    if roll is None:
        roll = rr.Rolling.start(pd.read_excel(rr.DATA / "cleaned_patient_schedule.xlsx", sheet_name="WaitList"))
    results = []
    with tempfile.TemporaryDirectory(prefix="closed_loop_") as tmp:
        for _ in range(weeks):
            week = roll.current_week
            near = roll.plan[roll.plan["Week_ID"].isin([week, week + 1])].assign(Known_Week=week)
            path = Path(tmp) / "I0_baseline_electives.csv"
            electives_frame(near, info).to_csv(path, index=False)
            env = WeekOREnv(BaselineLoader(path, verbose=False).load(), static, None, seed=0, predictor=predictor)
            obs, _ = env.reset(options={"scenario": sample_scenario(ne_params, split, week, k)})
            ret, steps = 0.0, 0
            while not env.terminated:
                obs, reward, *_ = env.step(choose(env, obs))
                ret, steps = ret + reward, steps + 1
            returned, moved, counts = week_outcome(env, roll.plan, week)
            roll.advance(requests[requests["Week"] == week], returned, moved=moved)
            kpi = env.episode_kpis()
            results.append({"Week": week, "Return": ret, "Decisions": steps,
                            **{n: kpi[n] for n in ("W_mean_min", "OT_plan_min", "CL_min", "n_cancel_m2", "n_cancel_m3",
                                                   "n_replanned", "n_unplaced")},
                            **counts, "Operated": roll.history[-1]["Operated"],
                            "Waiting_After": roll.history[-1]["Waiting_After"]})
            log(results[-1])
    return roll, results


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--weeks", type=int, default=20)
    ap.add_argument("--policy", choices=["open", "random", "ppo"], default="open")
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--requests", type=Path, default=REQUESTS)
    ap.add_argument("--split", choices=sorted(config.SPLIT_IDS), default="val")
    ap.add_argument("--k", type=int, default=0)
    ap.add_argument("--out", type=Path, default=ROOT / "data_processed" / "baseline" / "closed_loop")
    args = ap.parse_args()

    predictor = None
    if args.policy == "ppo":
        if args.checkpoint is None:
            ap.error("--policy ppo needs --checkpoint")
        from ot_ppo.ppo.agent import PPOAgent
        from ot_ppo.ppo.config_ppo import PPOConfig
        from ot_ppo.predict import Predictor

        cfg = PPOConfig()
        static = StaticParams(config.STATIC_PARAMS_FILE, verbose=False).load()
        predictor = Predictor(static, load_ne_params(config.NE_PARAMS_FILE), mode=cfg.predict_mode,
                              risk_profile=cfg.risk_profile, log=False)
        holder = {}

        def choose(env, obs):
            if "agent" not in holder:
                holder["agent"] = PPOAgent(f_dim=env.f_row, d_dim=env.d_dim, config=cfg).load(args.checkpoint)
            return int(holder["agent"].act(obs, obs["action_mask"], deterministic=True)[0])
    elif args.policy == "open":
        def choose(env, obs):
            return OpenSchedulingPolicy(env.omega_max).select(obs)
    else:
        rnd = RandomPolicy(seed=0)

        def choose(env, obs):
            return int(rnd.select_action(obs["action_mask"]))

    roll, results = run(args.weeks, choose, predictor, pd.read_csv(args.requests), args.split, args.k,
                        log=lambda r: print(r, flush=True))
    roll.save(args.out)
    pd.DataFrame(results).to_csv(args.out / "weeks.csv", index=False, lineterminator="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
