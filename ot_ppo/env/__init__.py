"""Operating-room scheduling environments and DES simulators.

Active V9 modules (used by PlanOREnv / P0-P2 / S0-S8):
  - plan_env.py       : Main V9 Gymnasium environment (action = complete plan (r, h, m, k))
  - plan_options.py   : Generates all valid complete plans (m1/m2/m3, k0/k1) & verifies feasibility
  - plan_des.py       : Discrete-event simulator for V9 plans (actual times, NE pull-earlier)
  - des_week.py       : Shared weekly DES base (elective/NE timing, delay propagation)
  - schedule_state.py : Public schedule data model (ScheduleState, WeekCase, CaseStatus)
  - tuple_search.py   : Earliest feasible NE start search (_find_G_core, enumerate_tuple_info)
  - or_hours.py       : Regular vs after-hours reserve OR opening rules
  - transitions.py    : Surgeon shift availability & schedule transition rules
  - breakdowns.py     : Published OR breakdown schedule helpers
  - observation.py    : Global disruption vector builder (40 base features)

Legacy V8 modules (kept intact for regression tests in ot_ppo/tests/):
  - week_env.py, actions.py, reward_u.py, or_env.py, des.py, schedule.py, busy_ledger.py, reward.py
"""
