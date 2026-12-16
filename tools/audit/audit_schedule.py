"""Independent audit of a weekly schedule (v8, Prompt 04c).

``audit_schedule(schedule, static, ...)`` takes the schedule of a ``WeekOREnv`` (end of an episode, or any moment)
and returns a list of violation strings; an empty list means a clean schedule. Checks:

 1. no two cases overlap on one OR;                      2. no two cases overlap for one surgeon;
 3. surgeons start inside their shift (Avail_Morn / Avail_Aft; outside 08:00-18:00 on-call is allowed);
 4. OR equipped for the specialty (OR 9 / 21 for NE/BREAKDOWN_NE only) and surgeon qualified (MemberOf);
 5. no case on an OR that is broken that day;            6. no lost case (input = executed + cancelled list);
 7. every m2 / m3 cancellation is justified (m2: new start >= 18:00 or surgeon off duty; m3: earliest baseline);
 8. no case starts before its arrival (NE) or before its baseline start (elective, never pulled earlier);
 9. Prompt 04c C2 rules for every ~R replanned elective: next working day (>= cancel_day+1, no Sunday),
    original surgeon, regular equipped OR (not 9/21), start >= cancel_time + Notice, finish <= 18:00,
    surgeon on duty throughout the entire block;
10. Prompt 04c wait-window constraint (G <= G_min + WAIT_TOL_HR) checked per PPO decision in ``run_one``.

CLI (run N sample episodes with a policy, UTF-8 report in results/step3_environment/)::

    python tools/audit/audit_schedule.py --episodes 50 --split val --workers 4
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ot_ppo import config  # noqa: E402
from ot_ppo.env.schedule_state import CaseStatus, CaseType, ScheduleState, WeekCase  # noqa: E402
from ot_ppo.env.transitions import on_duty_throughout  # noqa: E402

EPS = 1e-6
OUT_DIR = ROOT / "results" / "step3_environment"


def _interval(c: WeekCase) -> tuple[float, float]:
    """Start / end the case really has: actual times once started, plan before."""
    if c.status == CaseStatus.COMPLETED and c.start_actual_hr is not None and c.end_actual_hr is not None:
        return c.start_actual_hr, c.end_actual_hr
    if c.status == CaseStatus.RUNNING and c.start_actual_hr is not None:
        # plan-consistent end: the follower is planned after the expected end of a running case
        return c.start_actual_hr, c.start_actual_hr + c.expected_block_hr
    return c.start_planned_hr, c.end_planned_hr


def _live(schedule: ScheduleState) -> list[WeekCase]:
    return [c for c in schedule.cases.values() if c.status != CaseStatus.CANCELLED and c.or_id >= 0]


def audit_schedule(
    schedule: ScheduleState,
    static,
    breakdowns: tuple[tuple[int, int], ...] | set = (),
    input_elective_ids: set[str] | None = None,
    input_ne_ids: set[str] | None = None,
    list_c: set[str] | None = None,
) -> list[str]:
    v: list[str] = []
    live = _live(schedule)

    # 1 / 2: overlaps (actual intervals once started, plan before)
    for label, keyf in (("OR", lambda c: c.or_id), ("surgeon", lambda c: c.surgeon_id)):
        groups: dict[int, list[WeekCase]] = {}
        for c in live:
            groups.setdefault(keyf(c), []).append(c)
        for key, cases in groups.items():
            cases.sort(key=lambda c: (_interval(c)[0], c.case_id))
            for a, b in zip(cases, cases[1:]):
                if _interval(b)[0] < _interval(a)[1] - EPS:
                    v.append(f"[overlap] {label} {key}: {a.case_id} {_interval(a)} overlaps {b.case_id} {_interval(b)}")

    broken = set(tuple(x) for x in breakdowns)
    for c in live:
        s, _ = _interval(c)
        day = int(s // 24)
        # 3: shift at the start chosen by the decision / the baseline (a later chain delay is not a scheduling choice);
        #    outside 08:00-18:00 any qualified surgeon is on call
        s_chk = c.placed_start_hr if c.placed_start_hr is not None else c.baseline_start_hr
        day_chk = int(s_chk // 24)
        dow, tau = day_chk % 7, s_chk - 24.0 * day_chk
        if tau < 5.0 and not static.surgeon_avail_morn(dow, c.surgeon_id):
            v.append(f"[shift] {c.case_id}: surgeon {c.surgeon_id} is not on the morning shift at {s_chk:.2f}")
        elif 5.0 <= tau < 10.0 and not static.surgeon_avail_aft(dow, c.surgeon_id):
            v.append(f"[shift] {c.case_id}: surgeon {c.surgeon_id} is not on the afternoon shift at {s_chk:.2f}")
        # 4: equipment and membership
        or_ok = static.or_equipped(c.specialty, c.or_id) or (
            c.case_type != CaseType.ELECTIVE and c.or_id in (9, 21)
        )
        if not or_ok:
            v.append(f"[equipped] {c.case_id}: OR {c.or_id} is not equipped for specialty {c.specialty}")
        if not static.surgeon_qualifies(c.surgeon_id, c.specialty):
            v.append(f"[member] {c.case_id}: surgeon {c.surgeon_id} does not belong to specialty {c.specialty}")
        # 5: broken OR
        if (day, c.or_id) in broken:
            v.append(f"[broken] {c.case_id} runs on OR {c.or_id} on day {day} while it is broken")
        # 8: no start before arrival / baseline
        if c.case_type != CaseType.ELECTIVE and s < c.arrival_abs_hr - EPS:
            v.append(f"[early] {c.case_id} starts at {s:.3f} before its arrival {c.arrival_abs_hr:.3f}")
        if c.case_type == CaseType.ELECTIVE and s < c.baseline_start_hr - EPS:
            v.append(f"[early] {c.case_id} starts at {s:.3f} before its baseline start {c.baseline_start_hr:.3f}")
    for c in schedule.cases.values():
        if c.case_type != CaseType.ELECTIVE and c.status != CaseStatus.CANCELLED and c.or_id < 0:
            v.append(f"[unplaced] {c.case_id} ({c.case_type.value}) has no OR")

    # 9: Prompt 04c C2 rules for every ~R replanned elective
    for c in schedule.cases.values():
        if c.rescheduled_from is None:
            continue
        if c.or_id in (9, 21):
            v.append(f"[c2_or] {c.case_id} placed on reserve OR {c.or_id}")
        if not static.or_equipped(c.specialty, c.or_id):
            v.append(f"[c2_equipped] {c.case_id} on unequipped OR {c.or_id}")
        orig = schedule.cases.get(c.rescheduled_from)
        if orig is not None:
            if c.surgeon_id != orig.surgeon_id:
                v.append(f"[c2_surgeon] {c.case_id} surgeon {c.surgeon_id} != original {orig.surgeon_id}")
            t_cancel = orig.cancel_time_hr
            if t_cancel is not None:
                b_day = int(c.baseline_start_hr // 24)
                b_tau = c.baseline_start_hr - 24.0 * b_day
                if b_day % 7 == 6:
                    v.append(f"[c2_sunday] {c.case_id} replanned to Sunday day {b_day}")
                if b_day <= int(t_cancel // 24):
                    v.append(f"[c2_day] {c.case_id} replanned on day {b_day} <= cancel day {int(t_cancel // 24)}")
                if c.baseline_start_hr < t_cancel + c.notice_required_hr - EPS:
                    v.append(f"[c2_notice] {c.case_id} start {c.baseline_start_hr:.3f} < t_cancel+notice {t_cancel + c.notice_required_hr:.3f}")
                if c.baseline_start_hr + c.expected_block_hr > 24.0 * b_day + 10.0 + EPS:
                    v.append(f"[c2_closing] {c.case_id} ends after 18:00 on replan day {b_day}")
                if not on_duty_throughout(static, b_day % 7, c.surgeon_id, b_tau, c.expected_block_hr):
                    v.append(f"[c2_duty] {c.case_id} surgeon {c.surgeon_id} not on duty throughout [{b_tau:.2f}, {b_tau + c.expected_block_hr:.2f}]")

    # 6: no lost case
    ids = set(schedule.cases)
    if input_elective_ids is not None:
        for eid in sorted(input_elective_ids):
            c = schedule.cases.get(eid)
            if c is None:
                v.append(f"[lost] elective {eid} is missing from the schedule")
            elif c.status == CaseStatus.CANCELLED:
                if c.cancelled_by == "BREAKDOWN":
                    if f"BREAKDOWN_NE_{eid}" not in ids:
                        v.append(f"[lost] elective {eid} cancelled by a breakdown has no BREAKDOWN_NE")
                elif c.cancelled_by in ("M2", "M3"):
                    if f"{eid}~R" not in ids and not (list_c and eid in list_c):
                        v.append(f"[lost] elective {eid} cancelled by {c.cancelled_by} is neither re-planned nor in List(C)")
                else:
                    v.append(f"[lost] elective {eid} is CANCELLED without a reason")
    # also verify any replanned ~R case that got cancelled again
    for c in schedule.cases.values():
        if c.rescheduled_from is not None and c.status == CaseStatus.CANCELLED:
            if c.cancelled_by == "BREAKDOWN":
                if f"BREAKDOWN_NE_{c.case_id}" not in ids:
                    v.append(f"[lost] replanned {c.case_id} cancelled by breakdown has no BREAKDOWN_NE")
            elif c.cancelled_by in ("M2", "M3"):
                if f"{c.case_id}~R" not in ids and not (list_c and c.case_id in list_c):
                    v.append(f"[lost] replanned {c.case_id} cancelled by {c.cancelled_by} is neither re-planned nor in List(C)")
    if input_ne_ids is not None:
        for nid in sorted(input_ne_ids):
            c = schedule.cases.get(nid)
            if c is None or c.status == CaseStatus.CANCELLED:
                v.append(f"[lost] NE {nid} is missing or cancelled")
    for c in schedule.cases.values():          # List(C) bookkeeping: a case in List(C) is CANCELLED by m2/m3
        if list_c and c.case_id in list_c and (c.status != CaseStatus.CANCELLED or c.cancelled_by not in ("M2", "M3")):
            v.append(f"[list_c] {c.case_id} is in List(C) but is not cancelled by m2/m3")

    # 7: cancellations are justified
    for c in schedule.cases.values():
        if c.status != CaseStatus.CANCELLED or c.cancelled_by not in ("M2", "M3"):
            continue
        d = c.cancel_detail or {}
        if c.cancelled_by == "M2":
            reason, new_start, day = d.get("reason"), d.get("new_start"), d.get("day")
            if reason == "closing":
                if new_start is None or new_start - 24.0 * day < 10.0 - EPS:
                    v.append(f"[m2] {c.case_id} cancelled for closing but new start {new_start} is before 18:00")
            elif reason == "duty":
                tau = new_start - 24.0 * day
                ok = static.surgeon_avail_morn(day % 7, c.surgeon_id) if tau < 5.0 else static.surgeon_avail_aft(day % 7, c.surgeon_id)
                if ok:
                    v.append(f"[m2] {c.case_id} cancelled for duty but the surgeon is on shift at {new_start:.2f}")
            elif reason != "broken_or":
                v.append(f"[m2] {c.case_id} cancelled by m2 without a valid reason ({reason})")
        else:
            baselines = d.get("i_next_baselines") or []
            if not baselines or d.get("baseline") is None or d["baseline"] > min(baselines) + EPS:
                v.append(f"[m3] {c.case_id} is not the earliest-baseline case of I_next ({d})")
    return v


# ----------------------------------------------------------------------------------------------------------
# episode runner
# ----------------------------------------------------------------------------------------------------------
def audit_env(env) -> list[str]:
    """Audit the schedule an environment holds (inputs taken from its scenario and its baseline window)."""
    scenario = env.scenario
    electives = {c.case_id for c in env.schedule.cases.values()
                 if c.case_type == CaseType.ELECTIVE and c.rescheduled_from is None}
    ne_ids = {e.case_id for e in scenario.ne_events if env.t0 <= e.arrival_abs_hr < env.t0 + 168}
    return audit_schedule(env.schedule, env.static, scenario.breakdowns, electives, ne_ids, env.list_c)


POLICIES = ("greedy", "random", "greedy_m2", "greedy_m3", "lazy_m1")


def _make_policy(name: str, env, seed: int):
    from ot_ppo.policies.greedy_policy import GreedyEarliestPolicy, GreedyM2Policy, GreedyM3Policy, LazyM1Policy
    from ot_ppo.policies.random_policy import RandomPolicy

    if name == "random":
        return RandomPolicy(seed=seed)
    return {
        "greedy": GreedyEarliestPolicy,
        "greedy_m2": GreedyM2Policy,
        "greedy_m3": GreedyM3Policy,
        "lazy_m1": LazyM1Policy,
    }[name](env.omega_max)


_CACHE: dict = {}


def _inputs(split: str):
    if split not in _CACHE:
        from ot_ppo.inputs.loader import BaselineLoader
        from ot_ppo.inputs.static_params import StaticParams
        from ot_ppo.scenario.providers import FileScenarioProvider

        loader = BaselineLoader(config.TRAIN_INSTANCES["I0"], verbose=False).load()
        static = StaticParams(config.STATIC_PARAMS_FILE, verbose=False).load()
        provider = FileScenarioProvider(config.SCENARIO_BANK_DIR).load_bank(config.SCENARIO_BANK_DIR, split)
        _CACHE[split] = (loader, static, provider, list(provider.iter_split(split)))
    return _CACHE[split]


def run_one(args: tuple) -> dict:
    """One audited episode: (policy_name, index, split, seed). Top-level so that a process pool can pickle it."""
    from ot_ppo.env.week_env import WeekOREnv

    policy_name, idx, split, seed = args
    loader, static, provider, scenarios = _inputs(split)
    scenario = scenarios[idx]
    env = WeekOREnv(loader, static, provider, seed=seed)
    obs, _ = env.reset(options={"scenario": scenario})
    policy = _make_policy(policy_name, env, seed)
    steps, ret = 0, 0.0
    wait_violations: list[str] = []
    tol = config.WAIT_TOL_HR
    while not env.terminated:
        action = policy.select_action(obs["action_mask"]) if policy_name == "random" else policy.select(obs)
        # 10: Prompt 04c wait-window check for PPO-placed NE
        if tol is not None and env.current_infos:
            g_min = min(i.G for i in env.current_infos)
            chosen = next((i for i in env.current_infos if i.row_idx == action // 3), None)
            if chosen is None or chosen.G > g_min + tol + EPS:
                wait_violations.append(
                    f"[wait_tol] {env.current_ne.case_id}: chosen G={chosen.G if chosen else None} > {g_min + tol:.3f}"
                )
            for i in env.current_infos:
                if i.G > g_min + tol + EPS:
                    wait_violations.append(
                        f"[wait_tol_mask] {env.current_ne.case_id}: unmasked tuple G={i.G:.3f} > {g_min + tol:.3f}"
                    )
        obs, reward, *_ = env.step(action)
        ret += reward
        steps += 1
        if steps > config.MAX_STEPS_PER_EPISODE:
            raise RuntimeError("episode safety limit exceeded")
    reasons: dict[str, int] = {}
    for item in env.list_c_report():
        if item["outcome"] == "unplaced":
            reasons[item["reason"]] = reasons.get(item["reason"], 0) + 1
    return {
        "policy": policy_name, "scenario_id": scenario.scenario_id, "steps": steps, "return": ret,
        "auto": env.n_auto, "forced": env.n_forced, "cancel_m2": env.n_cancel_m2, "cancel_m3": env.n_cancel_m3,
        "shifted": env.n_shifted, "replanned": env.n_replanned, "left_in_list_c": len(env.list_c), "reasons": reasons,
        "violations": audit_env(env) + wait_violations,
    }


def run_episodes(policy_name: str, n: int, split: str = "val", first_seed: int = 5000, workers: int = 1):
    jobs = [(policy_name, idx, split, first_seed + idx) for idx in range(n)]
    if workers > 1:
        import multiprocessing as mp

        with mp.get_context("spawn").Pool(workers) as pool:
            rows = pool.map(run_one, jobs, chunksize=1)
    else:
        rows = [run_one(job) for job in jobs]
    for k, r in enumerate(rows, 1):
        print(f"{policy_name} {k}/{n} {r['scenario_id']}: {len(r['violations'])} violation(s)", flush=True)
    return rows


def _sum_reasons(rows: list[dict]) -> dict | str:
    out: dict[str, int] = {}
    for r in rows:
        for k, v in r["reasons"].items():
            out[k] = out.get(k, 0) + v
    return dict(sorted(out.items())) or "none"


def write_report(rows: list[dict], path: Path) -> None:
    lines = ["# I0 weekly schedule audit (Prompt 04c)", "", f"Episodes: {len(rows)}", ""]
    for policy in sorted({r["policy"] for r in rows}):
        sub = [r for r in rows if r["policy"] == policy]
        total = sum(len(r["violations"]) for r in sub)
        lines += [
            f"## {policy}", "",
            f"- episodes: {len(sub)}; violations: {total}",
            f"- mean return {sum(r['return'] for r in sub) / len(sub):.3f}; mean steps {sum(r['steps'] for r in sub) / len(sub):.1f}",
            f"- m2 cancellations {sum(r['cancel_m2'] for r in sub)}, m3 cancellations {sum(r['cancel_m3'] for r in sub)}, "
            f"shifted {sum(r['shifted'] for r in sub)}, re-planned {sum(r['replanned'] for r in sub)}, "
            f"left in List(C) (unplaced) at the end {sum(r['left_in_list_c'] for r in sub)}",
            f"- reasons for unplaced cases in List(C): {_sum_reasons(sub)}",
            "",
        ]
        for r in sub:
            for item in r["violations"][:20]:
                lines.append(f"- {r['scenario_id']}: {item}")
        lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--split", default="val")
    parser.add_argument("--policies", nargs="+", default=list(POLICIES), choices=POLICIES)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out-dir", default=str(OUT_DIR))
    parser.add_argument("--out-name", default=None)
    args = parser.parse_args()
    rows = []
    for name in args.policies:
        rows += run_episodes(name, args.episodes, args.split, workers=args.workers)
    fname = args.out_name or f"I0_audit_{args.split}_n{args.episodes}_p04c.md"
    out = Path(args.out_dir) / fname
    write_report(rows, out)
    bad = sum(len(r["violations"]) for r in rows)
    print(f"Wrote {out}; total violations: {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
