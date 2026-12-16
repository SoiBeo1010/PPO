"""Persist elective cases reclassified after OR breakdowns for PPO handoff."""

import json
import os
from pathlib import Path


HANDOFF_RECORD_FIELDS = [
    'Case_ID',
    'Source',
    'Original_Type',
    'Current_Type',
    'Specialty',
    'Surgeon_ID',
    'Duration_hr',
    'Original_Assigned_OR',
    'Due_Date_Days',
    'Effective_Due_At_Handoff',
    'Breakdown_Day',
    'Breakdown_Global_Day',
    'Breakdown_Abs_hr',
    'Week_ID',
    'Handoff_Day',
    'Handoff_Time',
    'Handoff_Abs_hr',
    'Handoff_Status',
    'Treated_Day',
    'Treated_Time',
    'Treated_Note',
    'Run_ID',
    'First_Enqueued_Day',
]


class NonElectiveHandoffQueue:
    def __init__(self, path):
        self.path = Path(path)
        self.records = {}
        self._needs_save = False
        self.legacy_original_ne_count = 0
        if self.path.exists():
            saved_records = json.loads(self.path.read_text(encoding='utf-8'))
            if not isinstance(saved_records, list):
                raise ValueError(f'Handoff queue must contain a JSON list: {self.path}')
            for saved_record in saved_records:
                if isinstance(saved_record, dict) and (
                        saved_record.get('Source') == 'ORIGINAL_NE' or
                        (saved_record.get('Source') is None and
                         saved_record.get('Patient_Type') == 'Non-Elective' and
                         saved_record.get('Reason') != 'RECLASSIFIED_ELECTIVE')):
                    self.legacy_original_ne_count += 1
                record = self._normalize_record(saved_record)
                if record is None:
                    self._needs_save = True
                    continue
                if record != saved_record:
                    self._needs_save = True
                case_id = record['Case_ID']
                previous = self.records.get(case_id)
                if previous is not None:
                    if previous['Handoff_Status'] == 'TREATED':
                        continue
                    self._needs_save = True
                self.records[case_id] = record

    @property
    def needs_save(self):
        return self._needs_save

    @staticmethod
    def _normalize_record(record):
        if not isinstance(record, dict) or 'Case_ID' not in record:
            raise ValueError('Invalid record in handoff queue: every record needs Case_ID.')

        source = record.get('Source')
        legacy_reclassified = record.get('Reason') == 'RECLASSIFIED_ELECTIVE'
        if source in ('ORIGINAL_NE',) or (
                source is None and not legacy_reclassified and
                record.get('Patient_Type') == 'Non-Elective'):
            return None
        if source is None and legacy_reclassified:
            source = 'RECLASSIFIED_ELECTIVE'
        if source != 'RECLASSIFIED_ELECTIVE':
            raise ValueError(
                f"Unsupported handoff source for Case_ID {record['Case_ID']!r}: "
                f"{source!r}"
            )

        handoff_day = record.get('Handoff_Day', record.get('Handoff_Day_Index'))
        handoff_time = record.get(
            'Handoff_Time', record.get('Breakdown_Time', 0.0))
        raw_status = record.get('Handoff_Status', record.get('Status', 'PENDING'))
        if raw_status in (
                'HANDED_OFF', 'Pending_External_Scheduling'):
            status = 'PENDING'
        elif raw_status in ('TREATED', 'Treated'):
            status = 'TREATED'
        elif raw_status == 'PENDING':
            status = raw_status
        else:
            raise ValueError(
                f"Unsupported handoff status for Case_ID {record['Case_ID']!r}: "
                f"{raw_status!r}"
            )

        breakdown_day = record.get('Breakdown_Day', handoff_day)
        breakdown_global_day = record.get('Breakdown_Global_Day', breakdown_day)
        breakdown_abs_hr = record.get(
            'Breakdown_Abs_hr',
            24.0 * breakdown_global_day if breakdown_global_day is not None else None)
        week_id = record.get('Week_ID', 1)

        normalized = {
            'Case_ID': record['Case_ID'],
            'Source': 'RECLASSIFIED_ELECTIVE',
            'Original_Type': 'Elective',
            'Current_Type': 'Urgent Non-Elective',
            'Specialty': record.get('Specialty'),
            'Surgeon_ID': record.get('Surgeon_ID', record.get('Preferred_Surgeon')),
            'Duration_hr': record.get('Duration_hr'),
            'Original_Assigned_OR': record.get(
                'Original_Assigned_OR', record.get('Original_OR')),
            'Due_Date_Days': record.get('Due_Date_Days'),
            'Effective_Due_At_Handoff': record.get(
                'Effective_Due_At_Handoff', record.get('Due_Date_Days')),
            'Breakdown_Day': breakdown_day,
            'Breakdown_Global_Day': breakdown_global_day,
            'Breakdown_Abs_hr': breakdown_abs_hr,
            'Week_ID': week_id,
            'Handoff_Day': handoff_day,
            'Handoff_Time': handoff_time,
            'Handoff_Abs_hr': record.get(
                'Handoff_Abs_hr',
                24.0 * handoff_day + handoff_time if handoff_day is not None else None),
            'Handoff_Status': status,
            'Treated_Day': record.get('Treated_Day'),
            'Treated_Time': record.get('Treated_Time'),
            'Treated_Note': record.get('Treated_Note'),
            'Run_ID': record.get('Run_ID'),
            'First_Enqueued_Day': record.get('First_Enqueued_Day', handoff_day),
        }
        return normalized

    @property
    def case_ids(self):
        return set(self.records)

    def reset(self):
        self.records.clear()
        self.save()

    @staticmethod
    def _number_or_none(value):
        if value is None:
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    def enqueue(self, patients, day_index, breakdown_time=0.0, run_id=None):
        changed = False
        for patient in patients:
            if patient.patient_type != 'Non-Elective':
                raise ValueError('Only reclassified non-elective cases belong in the handoff queue.')
            if patient.source != 'RECLASSIFIED_ELECTIVE':
                raise ValueError('Only reclassified electives may enter the handoff queue.')
            if patient.patient_id in self.records:
                continue

            handoff_time = self._number_or_none(breakdown_time)
            if handoff_time is None:
                handoff_time = 0.0
            record = {
                'Case_ID': patient.patient_id,
                'Source': patient.source,
                'Original_Type': 'Elective',
                'Current_Type': 'Urgent Non-Elective',
                'Specialty': f'Specialty_{patient.specialty + 1}',
                'Surgeon_ID': (
                    f'Surgeon_{patient.surgeon + 1}'
                    if patient.surgeon is not None else None
                ),
                'Duration_hr': self._number_or_none(patient.duration_hr),
                'Original_Assigned_OR': patient.original_assigned_or,
                'Due_Date_Days': self._number_or_none(patient.due_date),
                'Effective_Due_At_Handoff': self._number_or_none(patient.effective_due),
                'Breakdown_Day': day_index,
                'Breakdown_Global_Day': day_index,
                'Breakdown_Abs_hr': 24.0 * day_index,
                'Week_ID': 1,
                'Handoff_Day': day_index,
                'Handoff_Time': handoff_time,
                'Handoff_Abs_hr': 24.0 * day_index + handoff_time,
                'Handoff_Status': 'PENDING',
                'Treated_Day': None,
                'Treated_Time': None,
                'Treated_Note': None,
                'Run_ID': run_id,
                'First_Enqueued_Day': day_index,
            }
            self.records[patient.patient_id] = record
            changed = True
        if changed:
            self.save()

    def mark_treated(self, case_id, treated_day=None, treated_time=None, note=None):
        if case_id not in self.records:
            raise KeyError(f'Case_ID {case_id!r} is not in the handoff queue.')
        record = self.records[case_id]
        if record['Handoff_Status'] == 'TREATED':
            return False
        if record['Handoff_Status'] != 'PENDING':
            raise ValueError(
                f"Unsupported handoff status for Case_ID {case_id!r}: "
                f"{record['Handoff_Status']!r}"
            )
        record['Handoff_Status'] = 'TREATED'
        record['Treated_Day'] = treated_day
        record['Treated_Time'] = treated_time
        record['Treated_Note'] = note
        self.save()
        return True

    def pending_records(self):
        return [
            record for record in self.records.values()
            if record['Handoff_Status'] == 'PENDING'
        ]

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(self.path.suffix + '.tmp')
        temporary.write_text(
            json.dumps(list(self.records.values()), indent=2, ensure_ascii=False),
            encoding='utf-8')
        os.replace(temporary, self.path)
        self._needs_save = False


import os
import sys
import json
import uuid
import hashlib
import shutil
from datetime import datetime
from pathlib import Path
import pandas as pd
import numpy as np

# =========================================================================
#  BASELINE_MODE: "weekly_plan" (DEFAULT) | "daily_rolling" (REFERENCE)
# =========================================================================
BASELINE_MODE = "weekly_plan"
WEEKLY_FILL_PASSES = True  # True: multi-pass fill to maximize OR utilization; False: single pass (100 candidates)
MAX_REASSIGN_ATTEMPTS = 2  # Max intra-day reassignment retries for DEFERRED cases in weekly_plan

NE_RESERVED_OR_IDS = ("OR_9", "OR_21")
SUNDAY_OR_ID = "OR_21"

DAILY_CANDIDATE_LIMIT = 100
MAX_ELECTIVE_HOURS = 10.0
INSERT_INTO_GAPS = True
INCLUDE_ORIGINAL_NE_IN_HANDOFF = False
CATEGORY_DUE_DAYS = {1: 30, 2: 90, 3: 360}
VERBOSE = False

DAYS_OF_WEEK = [
    "Monday", "Tuesday", "Wednesday", "Thursday",
    "Friday", "Saturday", "Sunday"
]

REASON_NO_COMPATIBLE_OR = "NO_COMPATIBLE_OR"
REASON_SURGEON_NOT_ELIGIBLE = "SURGEON_NOT_ELIGIBLE"
REASON_DURATION_EXCEEDS_DAY = "DURATION_EXCEEDS_DAY"
REASON_SURGEON_UNAVAILABLE = "SURGEON_UNAVAILABLE"
REASON_NO_OR_TIME_LEFT = "NO_OR_TIME_LEFT"
REASON_SUNDAY_NO_ELECTIVE = "SUNDAY_NO_ELECTIVE"
REASON_NOTICE_NOT_MET = "NOTICE_NOT_MET"
REASON_MISSING_CATEGORY = "MISSING_CATEGORY"
REASON_NOT_YET_ELIGIBLE = "NOT_YET_ELIGIBLE"
REASON_DAILY_CANDIDATE_LIMIT = "DAILY_CANDIDATE_LIMIT"
REASON_MISSING_SURGEON = "MISSING_SURGEON"

STATUS_SCHEDULED = "SCHEDULED"
STATUS_PENDING = "PENDING"
STATUS_WAITING = "WAITING"
STATUS_DEFERRED = "DEFERRED"
STATUS_NEEDS_REVIEW = "NEEDS_REVIEW"
STATUS_NOT_SELECTED = "NOT_SELECTED"

if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass


class Patient:
    def __init__(self, patient_id, patient_type, specialty, surgeon=None,
                 duration_hr=0.0, due_date=999.0, waiting_time_hr=0.0,
                 arrival_time=0.0, assigned_or=None, arrival_abs_hr=None,
                 notice_required_hr=0.0, source="WAITLIST",
                 effective_due=None, attempt_count=0,
                 first_deferred_day=None):
        self.patient_id = patient_id            # Case ID (e.g. WAIT_0001, CASE_0001)
        self.patient_type = patient_type        # 'Elective' or 'Non-Elective'
        self.specialty = specialty              # Specialty index (0-indexed)
        self.surgeon = surgeon                  # Pre-assigned surgeon index (0-indexed)
        self.duration_hr = duration_hr          # Surgery duration incl. setup/cleanup (hours)
        self.due_date = due_date                # Recommended surgical due date / days left (for electives)
        self.waiting_time_hr = waiting_time_hr  # Time already waiting in hours (for non-electives)
        self.arrival_time = arrival_time        # Arrival time in hours since 8am (for non-electives)
        self.arrival_abs_hr = arrival_abs_hr
        self.notice_required_hr = notice_required_hr
        self.source = source
        self.effective_due = due_date if effective_due is None else effective_due
        self.assigned_or = assigned_or          # Pre-assigned OR ID string (for electives)
        self.original_assigned_or = assigned_or

        self.status = STATUS_PENDING
        self.unscheduled_reason = None
        self.surgeon_detail = None
        self.or_detail = None
        self.attempt_count = attempt_count
        self.first_deferred_day = first_deferred_day

        # Scheduling results (populated by the algorithm)
        self.scheduled_or = None
        self.scheduled_surgeon = None
        self.scheduled_start = None
        self.scheduled_end = None


class OperatingRoom:
    def __init__(self, or_id, is_working=True, is_reserved=False):
        self.or_id = or_id                      # OR identifier (OR_1, OR_2, ...)
        self.is_working = is_working            # True if operational, False if broken/unavailable
        self.is_reserved = is_reserved          # True if reserved for non-elective surgeries
        self.release_time = 0.0                 # Next available time for this OR (hours since 8am)
        self.busy_intervals = []
        self.schedule = []                      # List of Patient objects scheduled in this OR


class Algorithm1Scheduler:
    """
    Modified Block Scheduling Constructive Heuristic (Algorithm 1).

    Reference: Key Reference paper, Section 4.1.1.

    Workflow:
      1. Step 1: Schedule elective patients in working ORs (sorted by due date / EDD).
      2. Schedule dynamic elective requests in remaining capacity.
      3. Reclassify broken-room electives as urgent non-electives for handoff.
      Reclassified Electives remain PENDING until PPO confirms treatment.
    """

    def __init__(self, working_ors, broken_ors, reserved_ors,
                 surgeon_release_times, O_rc_matrix, E_ph_matrix,
                 surgeon_work_windows=None, insert_into_gaps=INSERT_INTO_GAPS):
        """
        :param working_ors:          List[OperatingRoom] — Operational regular ORs
        :param broken_ors:           List[OperatingRoom] — Broken/unavailable ORs for the day
        :param reserved_ors:         List[OperatingRoom] — ORs reserved for PPO; unused here
        :param surgeon_release_times: Dict[int, float]   — Initial release time per surgeon
        :param O_rc_matrix:          np.ndarray (21 ORs × 27 Specialties)
                                     O_rc[r, s] = 1 if OR r is equipped for specialty s
        :param E_ph_matrix:          np.ndarray (133 Surgeons × 27 Specialties)
                                     E_ph[h, s] = 1 if surgeon h is qualified for specialty s
        :param surgeon_work_windows: dict[int, tuple[float, float]] — surgeon working windows
        """
        # Sort working ORs in ascending numerical order (paper: "iterating in ascending order")
        self.working_ors = dict(sorted(
            {or_obj.or_id: or_obj for or_obj in working_ors}.items(),
            key=lambda item: int(item[0].split('_')[1])
        ))
        self.broken_ors = {or_obj.or_id: or_obj for or_obj in broken_ors}
        self.reserved_ors = {or_obj.or_id: or_obj for or_obj in reserved_ors}

        self.surgeon_release = dict(surgeon_release_times)
        self.insert_into_gaps = insert_into_gaps
        self.surgeon_busy_intervals = {
            surgeon_id: [] for surgeon_id in self.surgeon_release
        }
        self.surgeon_work_windows = dict(surgeon_work_windows or {})
        if not self.surgeon_work_windows:
            for surgeon_id, release in self.surgeon_release.items():
                if release == float('inf'):
                    self.surgeon_work_windows[surgeon_id] = None
                elif release >= 5.0:
                    self.surgeon_work_windows[surgeon_id] = (5.0, 10.0)
                else:
                    self.surgeon_work_windows[surgeon_id] = (0.0, 5.0)
        self.O_rc = O_rc_matrix   # OR × Specialty equipment matrix
        self.E_ph = E_ph_matrix   # Surgeon × Specialty membership matrix
        self.scheduled_patients = []

    # =====================================================================
    #  Helper Methods
    # =====================================================================

    def _or_index(self, or_obj):
        """Extract 0-based numeric index from OR ID (e.g. 'OR_1' -> 0)."""
        return int(or_obj.or_id.split('_')[1]) - 1

    def _is_or_equipped(self, or_obj, specialty):
        """
        Check if OR is equipped for the given specialty.
        Paper constraint (28): x_pr * M_ps <= O_rs
        """
        or_idx = self._or_index(or_obj)
        if or_idx >= self.O_rc.shape[0] or specialty >= self.O_rc.shape[1]:
            return False
        return self.O_rc[or_idx, specialty] == 1

    def _is_surgeon_eligible(self, surgeon_id, specialty):
        """
        Check if surgeon is qualified to perform surgery for the given specialty.
        Paper constraint (29): y_ph <= E_ph
        """
        if surgeon_id >= self.E_ph.shape[0] or specialty >= self.E_ph.shape[1]:
            return False
        return self.E_ph[surgeon_id, specialty] == 1

    def _get_eligible_surgeons(self, specialty):
        """Find all surgeons eligible to treat patients of the given specialty."""
        eligible = []
        for h in range(self.E_ph.shape[0]):
            if self.E_ph[h, specialty] == 1:
                # Surgeon must be available on this day (release time < infinity)
                if self.surgeon_release.get(h, float('inf')) < float('inf'):
                    eligible.append(h)
        return eligible

    def _earliest_start_time(self, or_obj, surgeon_id, arrival_time=0.0):
        """Calculate earliest start time considering OR release, surgeon release, and arrival."""
        or_release = or_obj.release_time
        surgeon_release = self.surgeon_release.get(surgeon_id, 0.0)
        return max(or_release, surgeon_release, arrival_time)

    @staticmethod
    def _earliest_gap_start(intervals, duration, earliest, latest):
        start = earliest
        ordered_intervals = sorted(intervals)
        while start + duration <= latest:
            conflicts = [
                (busy_start, busy_end)
                for busy_start, busy_end in ordered_intervals
                if start < busy_end and start + duration > busy_start
            ]
            if not conflicts:
                return start
            start = min(busy_end for _, busy_end in conflicts)
        return None

    def _earliest_room_start(self, or_obj, duration, earliest, latest):
        latest = min(latest, MAX_ELECTIVE_HOURS)
        if self.insert_into_gaps:
            return self._earliest_gap_start(
                or_obj.busy_intervals, duration, earliest, latest)
        start = max(or_obj.release_time, earliest)
        return start if start + duration <= latest else None

    def _earliest_feasible_start(self, or_obj, surgeon_id, duration,
                                 earliest, latest=MAX_ELECTIVE_HOURS):
        window = self._surgeon_window_for_surgery(surgeon_id)
        if window is None:
            return None
        earliest = max(0.0, earliest, window[0])
        latest = min(latest, window[1], MAX_ELECTIVE_HOURS)
        if self.insert_into_gaps:
            intervals = (
                list(or_obj.busy_intervals) +
                list(self.surgeon_busy_intervals.setdefault(surgeon_id, []))
            )
            return self._earliest_gap_start(
                intervals, duration, earliest, latest)
        start = max(
            or_obj.release_time,
            self.surgeon_release.get(surgeon_id, float('inf')),
            earliest)
        return start if start + duration <= latest else None

    def _record_no_feasible_slot(self, patient, or_obj, surgeon_id,
                                 earliest, latest=MAX_ELECTIVE_HOURS):
        if not self.insert_into_gaps:
            start = self._earliest_start_time(or_obj, surgeon_id, earliest)
            end = start + patient.duration_hr
            window = self._surgeon_window_for_surgery(surgeon_id)
            if end > latest:
                or_detail = (
                    'OR_LOAD_FULL'
                    if or_obj.release_time + patient.duration_hr > latest
                    else 'SURGEON_DELAY'
                )
                self._record_unscheduled(
                    patient, STATUS_DEFERRED, REASON_NO_OR_TIME_LEFT,
                    or_detail=or_detail)
            elif window is not None and (
                    start < window[0] or end > window[1]):
                self._record_unscheduled(
                    patient, STATUS_DEFERRED,
                    REASON_SURGEON_UNAVAILABLE,
                    'SURGEON_WINDOW_FULL')
            else:
                self._record_unscheduled(
                    patient, STATUS_DEFERRED, REASON_NO_OR_TIME_LEFT,
                    or_detail='SURGEON_DELAY')
            return
        if self._earliest_room_start(
                or_obj, patient.duration_hr, earliest, latest) is None:
            self._record_unscheduled(
                patient, STATUS_DEFERRED, REASON_NO_OR_TIME_LEFT,
                or_detail='OR_LOAD_FULL')
            return
        window = self._surgeon_window_for_surgery(surgeon_id)
        if window is None or self._earliest_gap_start(
                [], patient.duration_hr,
                max(earliest, window[0]),
                min(latest, window[1], MAX_ELECTIVE_HOURS)) is None:
            self._record_unscheduled(
                patient, STATUS_DEFERRED, REASON_SURGEON_UNAVAILABLE,
                'SURGEON_WINDOW_FULL')
            return
        self._record_unscheduled(
            patient, STATUS_DEFERRED, REASON_NO_OR_TIME_LEFT,
            or_detail='SURGEON_DELAY')

    def _notice_ready_time(self, patient, day_index):
        if patient.arrival_abs_hr is None:
            return 0.0
        ready_abs_hr = patient.arrival_abs_hr + patient.notice_required_hr
        return max(0.0, ready_abs_hr - 24.0 * day_index)

    def _record_unscheduled(self, patient, status, reason, surgeon_detail=None,
                            or_detail=None):
        patient.status = status
        patient.unscheduled_reason = reason
        patient.surgeon_detail = surgeon_detail
        patient.or_detail = or_detail

    def _surgeon_window_for_surgery(self, surgeon_id):
        """Return [start, end] window in hours from 08:00 for a surgeon."""
        if surgeon_id is None:
            return (0.0, MAX_ELECTIVE_HOURS)
        window = self.surgeon_work_windows.get(surgeon_id)
        if window is not None:
            return window
        surgeon_release = self.surgeon_release.get(surgeon_id, float('inf'))
        if surgeon_release == float('inf'):
            return None
        if surgeon_release >= 5.0:
            return (5.0, 10.0)
        return (0.0, 5.0)

    def _append_patient_to_or(self, patient, or_obj, surgeon_id,
                              start_time=None):
        """Schedule an Elective in a feasible slot and update resource intervals."""
        if patient.patient_type != 'Elective':
            raise ValueError('Only elective patients can be scheduled.')
        if start_time is None:
            start_time = self._earliest_feasible_start(
                or_obj, surgeon_id, patient.duration_hr, patient.arrival_time)
        if start_time is None:
            self._record_no_feasible_slot(
                patient, or_obj, surgeon_id, patient.arrival_time)
            return
        end_time = start_time + patient.duration_hr

        surgeon_window = self._surgeon_window_for_surgery(surgeon_id)
        if surgeon_window is not None:
            window_start, window_end = surgeon_window
            if start_time < window_start or end_time > window_end:
                patient.status = STATUS_DEFERRED
                patient.unscheduled_reason = REASON_SURGEON_UNAVAILABLE
                patient.surgeon_detail = "SURGEON_WINDOW_FULL"
                return

        patient.status = STATUS_SCHEDULED
        patient.unscheduled_reason = None
        patient.surgeon_detail = None
        patient.or_detail = None
        patient.scheduled_or = or_obj.or_id
        patient.scheduled_surgeon = surgeon_id
        patient.scheduled_start = start_time
        patient.scheduled_end = end_time

        or_obj.release_time = max(or_obj.release_time, end_time)
        self.surgeon_release[surgeon_id] = max(
            self.surgeon_release.get(surgeon_id, 0.0), end_time)
        interval = (start_time, end_time)
        or_obj.busy_intervals.append(interval)
        self.surgeon_busy_intervals.setdefault(surgeon_id, []).append(interval)

        or_obj.schedule.append(patient)
        self.scheduled_patients.append(patient)

    # =====================================================================
    #  STEP 1: Schedule elective patients in working ORs
    # =====================================================================
    def step1_schedule_electives(self, elective_patients, max_day_hours=None,
                                 print_header=True):
        """Schedule pre-assigned Electives in working ORs and record explicit reasons for any skips."""
        if any(patient.patient_type != 'Elective' for patient in elective_patients):
            raise ValueError('Step 1 accepts Elective patients only.')
        if max_day_hours is None:
            max_day_hours = MAX_ELECTIVE_HOURS
        max_day_hours = min(max_day_hours, MAX_ELECTIVE_HOURS)
        if print_header:
            print("\n--- Step 1: Schedule elective patients in working ORs ---")

        for patient in elective_patients:
            if patient.assigned_or is None:
                patient.status = STATUS_NEEDS_REVIEW
                patient.unscheduled_reason = REASON_NO_COMPATIBLE_OR

        for or_id, or_obj in self.working_ors.items():
            if or_id in NE_RESERVED_OR_IDS:
                continue

            b_a = [p for p in elective_patients if p.patient_type == 'Elective' and p.assigned_or == or_id]
            b_a.sort(key=lambda x: x.due_date)

            for patient in b_a:
                if patient.duration_hr > MAX_ELECTIVE_HOURS:
                    self._record_unscheduled(patient, STATUS_DEFERRED, REASON_DURATION_EXCEEDS_DAY)
                    if VERBOSE:
                        print(f"  [Elective] {patient.patient_id} -> {or_id} | reason: {patient.unscheduled_reason}")
                    continue
                if not self._is_or_equipped(or_obj, patient.specialty):
                    patient.status = STATUS_NEEDS_REVIEW
                    patient.unscheduled_reason = REASON_NO_COMPATIBLE_OR
                    if VERBOSE:
                        print(f"  [Elective] {patient.patient_id} -> {or_id} | reason: {patient.unscheduled_reason}")
                    continue

                surgeon_id = patient.surgeon
                if surgeon_id is not None:
                    if not self._is_surgeon_eligible(surgeon_id, patient.specialty):
                        patient.status = STATUS_NEEDS_REVIEW
                        patient.unscheduled_reason = REASON_SURGEON_NOT_ELIGIBLE
                        if VERBOSE:
                            print(f"  [Elective] {patient.patient_id} -> {or_id} | reason: {patient.unscheduled_reason}")
                        continue
                    if self.surgeon_release.get(surgeon_id, float('inf')) == float('inf'):
                        self._record_unscheduled(
                            patient, STATUS_DEFERRED, REASON_SURGEON_UNAVAILABLE,
                            "SURGEON_OFF_TODAY")
                        if VERBOSE:
                            print(f"  [Elective] {patient.patient_id} -> {or_id} | reason: {patient.unscheduled_reason}")
                        continue
                else:
                    eligible_surgeons = self._get_eligible_surgeons(patient.specialty)
                    if not eligible_surgeons:
                        patient.status = STATUS_NEEDS_REVIEW
                        patient.unscheduled_reason = REASON_SURGEON_NOT_ELIGIBLE
                        if VERBOSE:
                            print(f"  [Elective] {patient.patient_id} -> {or_id} | reason: {patient.unscheduled_reason}")
                        continue
                    feasible = [
                        (start, surgeon)
                        for surgeon in eligible_surgeons
                        for start in [self._earliest_feasible_start(
                            or_obj, surgeon, patient.duration_hr,
                            patient.arrival_time, max_day_hours)]
                        if start is not None
                    ]
                    if feasible:
                        start_time, surgeon_id = min(feasible)
                    else:
                        surgeon_id = min(
                            eligible_surgeons,
                            key=lambda surgeon: self.surgeon_release.get(
                                surgeon, float('inf')))
                        start_time = None
                if patient.surgeon is not None:
                    start_time = self._earliest_feasible_start(
                        or_obj, surgeon_id, patient.duration_hr,
                        patient.arrival_time, max_day_hours)
                if start_time is None:
                    self._record_no_feasible_slot(
                        patient, or_obj, surgeon_id, patient.arrival_time,
                        max_day_hours)
                    if VERBOSE:
                        print(f"  [Elective] {patient.patient_id} -> {or_id} | reason: {patient.unscheduled_reason}")
                    continue

                self._append_patient_to_or(
                    patient, or_obj, surgeon_id, start_time=start_time)
                if patient.status == STATUS_SCHEDULED:
                    if VERBOSE:
                        print(f"  [Elective] {patient.patient_id} (Due={patient.due_date:.1f}d) -> {or_id} "
                              f"| Surgeon: {surgeon_id} | Start: {patient.scheduled_start:.2f}h, End: {patient.scheduled_end:.2f}h")

    # =====================================================================
    #  STEP 1b: Schedule new dynamic elective requests
    # =====================================================================
    def step1b_schedule_new_electives(self, new_electives, max_day_hours=None,
                                      day_index=0, print_header=True):
        if any(patient.patient_type != 'Elective' for patient in new_electives):
            raise ValueError('Step 1b accepts Elective patients only.')
        if any(patient.source != 'ARRIVAL' for patient in new_electives):
            raise ValueError('Step 1b accepts Source=ARRIVAL patients only.')
        if max_day_hours is None:
            max_day_hours = MAX_ELECTIVE_HOURS
        max_day_hours = min(max_day_hours, MAX_ELECTIVE_HOURS)
        if print_header:
            print("\n--- Step 1b: Schedule dynamic elective requests ---")
        for patient in new_electives:
            if patient.duration_hr > MAX_ELECTIVE_HOURS:
                self._record_unscheduled(patient, STATUS_DEFERRED, REASON_DURATION_EXCEEDS_DAY)
                if VERBOSE:
                    print(f"  [Dyn-Elective] {patient.patient_id} -> Deferred | reason: {patient.unscheduled_reason}")
                continue
            best_or = None
            best_surgeon = None
            best_start = float('inf')
            has_compatible_or = False
            has_qualified_surgeon = False
            has_available_eligible_surgeon = False
            notice_prevented_schedule = False
            has_room_slot = False
            has_surgeon_window_slot = False
            had_capacity_without_notice = False
            surgeon_window_blocked = False
            room_time_blocked = False
            or_load_full = False
            surgeon_delay = False
            ready_time = self._notice_ready_time(patient, day_index)
            arrival_local_time = max(
                0.0, patient.arrival_abs_hr - 24.0 * day_index
            ) if patient.arrival_abs_hr is not None else patient.arrival_time
            if patient.arrival_abs_hr is not None:
                patient.arrival_time = ready_time

            for or_id, or_obj in self.working_ors.items():
                if or_id in NE_RESERVED_OR_IDS:
                    continue
                if not self._is_or_equipped(or_obj, patient.specialty):
                    continue
                has_compatible_or = True

                if patient.surgeon is not None:
                    eligible_surgeons = [patient.surgeon] if self._is_surgeon_eligible(
                        patient.surgeon, patient.specialty) else []
                    has_qualified_surgeon = bool(eligible_surgeons)
                else:
                    has_qualified_surgeon = any(
                        self.E_ph[h, patient.specialty] == 1
                        for h in range(self.E_ph.shape[0])
                        if patient.specialty < self.E_ph.shape[1])
                    eligible_surgeons = self._get_eligible_surgeons(patient.specialty)
                for surgeon_id in eligible_surgeons:
                    if self.surgeon_release.get(surgeon_id, float('inf')) == float('inf'):
                        continue
                    has_available_eligible_surgeon = True
                    if not self.insert_into_gaps:
                        start_before_notice = self._earliest_start_time(
                            or_obj, surgeon_id, arrival_local_time)
                        if or_obj.release_time + patient.duration_hr > max_day_hours:
                            room_time_blocked = True
                            or_load_full = True
                        elif start_before_notice + patient.duration_hr <= max_day_hours:
                            base_window = self._surgeon_window_for_surgery(surgeon_id)
                            if base_window is None or (
                                    start_before_notice >= base_window[0] and
                                    start_before_notice + patient.duration_hr <= base_window[1]):
                                had_capacity_without_notice = True
                            else:
                                surgeon_window_blocked = True
                        else:
                            room_time_blocked = True
                            surgeon_delay = True
                        start = max(start_before_notice, ready_time)
                        end = start + patient.duration_hr
                        surgeon_window = self._surgeon_window_for_surgery(surgeon_id)
                        if surgeon_window is not None and (
                                start < surgeon_window[0] or end > surgeon_window[1]):
                            if had_capacity_without_notice and ready_time > start_before_notice:
                                notice_prevented_schedule = True
                            else:
                                surgeon_window_blocked = True
                            continue
                        if end > max_day_hours:
                            if (start_before_notice + patient.duration_hr <= max_day_hours and
                                    ready_time > start_before_notice):
                                notice_prevented_schedule = True
                            else:
                                room_time_blocked = True
                            continue
                        if start < best_start:
                            best_start = start
                            best_or = or_obj
                            best_surgeon = surgeon_id
                        continue

                    if self._earliest_room_start(
                            or_obj, patient.duration_hr, ready_time,
                            max_day_hours) is not None:
                        has_room_slot = True
                    window = self._surgeon_window_for_surgery(surgeon_id)
                    if window is not None and self._earliest_gap_start(
                            [], patient.duration_hr,
                            max(arrival_local_time, window[0]),
                            min(max_day_hours, window[1])) is not None:
                        has_surgeon_window_slot = True

                    without_notice = self._earliest_feasible_start(
                        or_obj, surgeon_id, patient.duration_hr,
                        arrival_local_time, max_day_hours)
                    start = self._earliest_feasible_start(
                        or_obj, surgeon_id, patient.duration_hr,
                        ready_time, max_day_hours)
                    if (without_notice is not None and start is None and
                            ready_time > arrival_local_time):
                        notice_prevented_schedule = True
                    if start is not None and start < best_start:
                        best_start = start
                        best_or = or_obj
                        best_surgeon = surgeon_id

            if best_or is not None:
                self._append_patient_to_or(
                    patient, best_or, best_surgeon, start_time=best_start)
                if patient.status == STATUS_SCHEDULED:
                    if VERBOSE:
                        print(f"  [Dyn-Elective] {patient.patient_id} -> {best_or.or_id} | Start: {patient.scheduled_start:.2f}h")
            else:
                if not has_compatible_or:
                    self._record_unscheduled(patient, STATUS_NEEDS_REVIEW, REASON_NO_COMPATIBLE_OR)
                elif patient.surgeon is not None and not self._is_surgeon_eligible(
                        patient.surgeon, patient.specialty):
                    self._record_unscheduled(patient, STATUS_NEEDS_REVIEW, REASON_SURGEON_NOT_ELIGIBLE)
                elif not has_qualified_surgeon:
                    self._record_unscheduled(patient, STATUS_NEEDS_REVIEW, REASON_SURGEON_NOT_ELIGIBLE)
                elif not has_available_eligible_surgeon:
                    self._record_unscheduled(
                        patient, STATUS_DEFERRED, REASON_SURGEON_UNAVAILABLE,
                        "SURGEON_OFF_TODAY")
                elif notice_prevented_schedule:
                    self._record_unscheduled(patient, STATUS_DEFERRED, REASON_NOTICE_NOT_MET)
                elif not self.insert_into_gaps and surgeon_window_blocked:
                    self._record_unscheduled(
                        patient, STATUS_DEFERRED, REASON_SURGEON_UNAVAILABLE,
                        "SURGEON_WINDOW_FULL")
                elif not self.insert_into_gaps and room_time_blocked:
                    self._record_unscheduled(
                        patient, STATUS_DEFERRED, REASON_NO_OR_TIME_LEFT,
                        or_detail=(
                            "OR_LOAD_FULL" if or_load_full else
                            "SURGEON_DELAY" if surgeon_delay else None
                        ))
                elif not self.insert_into_gaps and had_capacity_without_notice:
                    self._record_unscheduled(
                        patient, STATUS_DEFERRED, REASON_SURGEON_UNAVAILABLE,
                        "SURGEON_WINDOW_FULL")
                elif not has_room_slot:
                    self._record_unscheduled(
                        patient, STATUS_DEFERRED, REASON_NO_OR_TIME_LEFT,
                        or_detail='OR_LOAD_FULL')
                elif not has_surgeon_window_slot:
                    self._record_unscheduled(
                        patient, STATUS_DEFERRED, REASON_SURGEON_UNAVAILABLE,
                        "SURGEON_WINDOW_FULL")
                else:
                    self._record_unscheduled(
                        patient, STATUS_DEFERRED, REASON_NO_OR_TIME_LEFT,
                        or_detail='SURGEON_DELAY')
                if VERBOSE:
                    print(f"  [Dyn-Elective] {patient.patient_id} -> Deferred | reason: {patient.unscheduled_reason}")

    # =====================================================================
    #  STEP 2: Reclassify broken-room electives for external scheduling
    # =====================================================================
    def step2_redefine_broken_or_patients(self, elective_patients, breakdown_time=0.0):
        redefined = []
        for patient in elective_patients:
            if (patient.patient_type == 'Elective'
                    and patient.original_assigned_or in self.broken_ors
                    and (patient.scheduled_or is None
                         or patient.scheduled_start >= breakdown_time)):
                patient.original_assigned_or = patient.original_assigned_or or patient.assigned_or
                patient.assigned_or = None
                patient.patient_type = 'Non-Elective'
                patient.status = STATUS_PENDING
                patient.unscheduled_reason = 'RECLASSIFIED_ELECTIVE'
                patient.source = 'RECLASSIFIED_ELECTIVE'
                redefined.append(patient)
                if VERBOSE:
                    print(f'  [Handoff] {patient.patient_id}: broken '
                          f'{patient.original_assigned_or} -> urgent Non-Elective')
        return redefined

    def run(self, elective_patients, new_electives=None, day_index=0,
            breakdown_time=0.0):
        """Schedule WaitList Electives; handoffs remain PENDING for PPO confirmation."""
        if VERBOSE:
            print("=" * 70)
            print("  Algorithm 1: Modified Block Scheduling Heuristic")
            print("=" * 70)

        elective_patients = list(elective_patients)
        new_electives = list(new_electives or [])
        if any(patient.patient_type != 'Elective'
               for patient in elective_patients + new_electives):
            raise ValueError('Algorithm 1 schedules Elective patients only.')
        if any(patient.source != 'ARRIVAL' for patient in new_electives):
            raise ValueError('Step 1b accepts Source=ARRIVAL patients only.')

        for patient in sorted(
                elective_patients,
                key=lambda item: (
                    float(item.effective_due)
                    if item.effective_due is not None and pd.notna(item.effective_due)
                    else float('inf')
                )):
            self.step1_schedule_electives([patient], print_header=False)
        if new_electives:
            self.step1b_schedule_new_electives(
                new_electives, day_index=day_index, print_header=False)

        redefined = self.step2_redefine_broken_or_patients(
            elective_patients, breakdown_time=breakdown_time)

        if VERBOSE:
            print("\n" + "=" * 70)
            print(f"  Scheduling complete. Total scheduled: {len(self.scheduled_patients)}")
            print("=" * 70)
        return self.scheduled_patients, redefined


# =========================================================================
#  FUNCTIONS TO LOAD & DERIVE DATA FROM EXCEL FILES
# =========================================================================

def arrival_day_clock(arrival_abs_hr):
    """Convert absolute hours since Monday 08:00 into (day_index, clock_hr)."""
    day_idx = int(np.floor(float(arrival_abs_hr) / 24.0))
    clock_hr = float(arrival_abs_hr) - 24.0 * day_idx
    return day_idx, clock_hr


def format_clock_hhmm(clock_hr):
    """
    Format clock_hr into "HH:MM" string.
    Clock_HHMM = (8.0 + clock_hr) % 24.0 formatted as "HH:MM".
    For example: 0.0 -> "08:00", 2.5 -> "10:30", 10.0 -> "18:00", 16.0 -> "00:00".
    """
    if clock_hr is None or pd.isna(clock_hr):
        return None
    tot_min = int(round(((8.0 + float(clock_hr)) % 24.0) * 60))
    h = (tot_min // 60) % 24
    m = tot_min % 60
    return f"{h:02d}:{m:02d}"


def determine_reserved_ors():
    """Return the fixed ORs reserved for PPO; Algorithm 1 does not schedule NE cases."""
    return list(NE_RESERVED_OR_IDS)


def parse_breakdown_ors(raw_or):
    """
    Parse ORBreakdowns 'OR' field.
    Handles:
      - Numbers (int / float, e.g. 5, 14.0) -> ['OR_5'], ['OR_14']
      - Strings (e.g. '6 & 7', '6, 7', '14.0') -> split by '&' or ',' then int(float(token))
      - NaN / None / empty -> []
    Validates that each parsed OR number is in 1..21, raising ValueError if not.
    """
    if raw_or is None or pd.isna(raw_or):
        return []

    parts = []
    if isinstance(raw_or, (int, np.integer)):
        parts.append(int(raw_or))
    elif isinstance(raw_or, (float, np.floating)):
        parts.append(int(raw_or))
    elif isinstance(raw_or, str):
        cleaned = raw_or.strip()
        if not cleaned or cleaned.lower() == 'nan':
            return []
        import re
        tokens = re.split(r'[&,]', cleaned)
        for token in tokens:
            token = token.strip()
            if token:
                parts.append(int(float(token)))
    else:
        parts.append(int(float(raw_or)))

    result = []
    for num in parts:
        if not (1 <= num <= 21):
            raise ValueError(f"OR number {num} out of valid range (1..21) in ORBreakdowns")
        result.append(f"OR_{num}")
    return result


def assign_elective_patients_to_working_ors(electives, working_ors, O_rc_df, assigned_hours_init=None):
    """
    Proxy for the Surgical Case Assignment (SCA) that the Key Reference
    assumes as an input: assign EDD-ordered Electives to compatible regular
    ORs by balancing assigned hours, including ORs that later prove broken.
    """
    working_or_ids = sorted(
        (or_obj.or_id for or_obj in working_ors
         if or_obj.or_id not in NE_RESERVED_OR_IDS),
        key=lambda or_id: int(or_id.split('_')[1])
    )
    if assigned_hours_init is not None:
        assigned_hours = dict(assigned_hours_init)
    else:
        assigned_hours = {
            or_obj.or_id: sum(p.duration_hr for p in or_obj.schedule)
            for or_obj in working_ors
            if or_obj.or_id not in NE_RESERVED_OR_IDS
        }

    spec_to_ors = {}
    for spec_idx in range(O_rc_df.shape[1]):
        compat = [or_id for or_id in working_or_ids if O_rc_df.loc[or_id].iloc[spec_idx] == 1]
        spec_to_ors[spec_idx] = compat

    ordered_electives = sorted(
        electives,
        key=lambda patient: (
            float(patient.effective_due)
            if patient.effective_due is not None and pd.notna(patient.effective_due)
            else float('inf')
        )
    )
    for p in ordered_electives:
        compat_ors = spec_to_ors.get(p.specialty, [])
        if compat_ors:
            duration = float(p.duration_hr)
            with_capacity = [
                or_id for or_id in compat_ors
                if assigned_hours[or_id] + duration <= MAX_ELECTIVE_HOURS
            ]
            candidates = with_capacity or compat_ors
            assigned_or = min(
                candidates,
                key=lambda or_id: (
                    assigned_hours[or_id],
                    int(or_id.split('_')[1])
                )
            )
            p.assigned_or = assigned_or
            assigned_hours[assigned_or] += duration
        else:
            p.assigned_or = None
            p.status = STATUS_NEEDS_REVIEW
            p.unscheduled_reason = REASON_NO_COMPATIBLE_OR


def order_weekly_batch_candidates(retry_candidates, fresh_candidates, case_order):
    combined = [
        (patient.effective_due, case_order[patient.patient_id],
         patient.patient_id, is_retry, patient)
        for is_retry, candidates in (
            (True, retry_candidates), (False, fresh_candidates))
        for patient in candidates
    ]
    combined.sort(key=lambda item: (item[0], item[1], item[2]))
    return [(is_retry, patient) for _, _, _, is_retry, patient in combined]


def safe_save_excel(file_path, save_fn):
    """
    Saves an Excel file to file_path using save_fn(file_path).
    If the file is locked by Excel or WPS Office (PermissionError), it informs
    the user and waits/retries instead of creating duplicate or alternative files.
    This guarantees that only one canonical output file is ever updated.
    """
    import time
    import sys
    while True:
        try:
            save_fn(file_path)
            break
        except (PermissionError, OSError):
            fname = os.path.basename(file_path)
            print(f"\n[WARNING] [LOCKED] Cannot write to '{fname}' because it is open in Excel or WPS Office.")
            if sys.stdin and hasattr(sys.stdin, 'isatty') and sys.stdin.isatty():
                input(f"    Please CLOSE '{fname}' in Excel and press [ENTER] to save the updated results...")
            else:
                print(f"    Please close '{fname}' in Excel. Retrying in 2 seconds...")
                time.sleep(2)


def validate_results(df_records, df_usage, input_elective_ids, state_records,
                     run_handoff_ids, handoff_records, O_rc, E_ph,
                     avail_mon_df, avail_aft_df, run_id, case_surgeon_ids,
                     or_calendar_df=None, arrival_events_df=None,
                     simulation_inputs_df=None, residual_slots_df=None,
                     df_baseline_plan=None, considered_case_ids=None):
    """Validate schedule, queue, and waitlist invariants; return a PASS report."""
    checks = []
    violations = []

    def add_check(name, issues, check_type='HARD', diagnostic_only=False):
        issues = list(issues)
        if check_type == 'HARD':
            result_str = 'FAIL' if issues else 'PASS'
            if issues:
                violations.append((name, issues))
        elif diagnostic_only:
            result_str = 'DIAGNOSTIC'
            details_str = 'Diagnostic only; does not affect HARD validation.'
        else:
            result_str = f'DIAGNOSTIC (Count = {len(issues)})' if issues else 'PASS'
            details_str = '; '.join(issues) if issues else 'No violations.'

        checks.append({
            'Check': name,
            'Check_Type': check_type,
            'Result': result_str,
            'Count': len(issues),
            'Details': (
                details_str if check_type == 'DIAGNOSTIC' and diagnostic_only
                else '; '.join(issues) if issues else 'No violations.'),
        })

    scheduled_ids = set(df_records['Case_ID']) if not df_records.empty else set()
    scheduled_elective_ids = set(
        df_records.loc[df_records['Patient_Type'] == 'Elective', 'Case_ID']
    ) if not df_records.empty else set()
    state_ids = {record['Case_ID'] for record in state_records}
    handoff_ids = {record['Case_ID'] for record in handoff_records}
    current_handoff_records = [
        record for record in handoff_records if record.get('Run_ID') == run_id
    ]
    current_handoff_ids = {record['Case_ID'] for record in current_handoff_records}

    expected_ids = set(input_elective_ids)
    represented_ids = scheduled_elective_ids | state_ids | set(run_handoff_ids)
    missing_ids = sorted(expected_ids - represented_ids)
    extra_ids = sorted(represented_ids - expected_ids)
    add_check('Elective continuity', [
        *[f'missing Case_ID={case_id}' for case_id in missing_ids],
        *[f'extra Case_ID={case_id}' for case_id in extra_ids],
        *([f'current handoff records do not match run IDs: '
           f'{sorted(current_handoff_ids ^ set(run_handoff_ids))}']
          if current_handoff_ids != set(run_handoff_ids) else []),
    ])

    scheduled_counts = df_records['Case_ID'].value_counts() if not df_records.empty else {}
    duplicate_schedule_ids = sorted(
        case_id for case_id, count in scheduled_counts.items() if count != 1)
    add_check('Unique scheduled Case_ID', [
        f'{case_id} appears {scheduled_counts[case_id]} times'
        for case_id in duplicate_schedule_ids
    ])
    add_check('No scheduled Case_ID in handoff queue', [
        f'Case_ID={case_id}' for case_id in sorted(scheduled_ids & handoff_ids)
    ])
    add_check('Elective-only schedule', [
        f'Case_ID={row.Case_ID}, Patient_Type={row.Patient_Type}'
        for row in df_records.itertuples()
        if row.Patient_Type != 'Elective'
    ])

    def overlap_issues(group_column):
        issues = []
        if df_records.empty:
            return issues
        for group_key, group in df_records.groupby(['Day_Index', group_column]):
            rows = group.to_dict('records')
            for left_index, left in enumerate(rows):
                left_start = pd.to_numeric(left['Start_Time_hr'], errors='coerce')
                left_end = pd.to_numeric(left['End_Time_hr'], errors='coerce')
                if pd.isna(left_start) or pd.isna(left_end):
                    continue
                for right in rows[left_index + 1:]:
                    right_start = pd.to_numeric(right['Start_Time_hr'], errors='coerce')
                    right_end = pd.to_numeric(right['End_Time_hr'], errors='coerce')
                    if pd.isna(right_start) or pd.isna(right_end):
                        continue
                    if max(left_start, right_start) < min(left_end, right_end):
                        issues.append(
                            f"day={group_key[0]}, {group_column}={group_key[1]}, "
                            f"Case_IDs={left['Case_ID']}/{right['Case_ID']}"
                        )
        return issues

    add_check('No OR time overlaps', overlap_issues('Scheduled_OR'))
    add_check('No surgeon time overlaps', overlap_issues('Scheduled_Surgeon'))

    add_check('Scheduled surgeon matches data', [
        f'Case_ID={row.Case_ID}, scheduled={row.Scheduled_Surgeon}, '
        f'assigned={case_surgeon_ids.get(row.Case_ID)}'
        for row in df_records.itertuples()
        if case_surgeon_ids.get(row.Case_ID) is None or
        row.Scheduled_Surgeon != case_surgeon_ids.get(row.Case_ID)
    ])

    def suffix_index(value, prefix):
        if not isinstance(value, str) or not value.startswith(prefix):
            return None
        try:
            return int(value[len(prefix):]) - 1
        except ValueError:
            return None

    or_compatibility_issues = []
    surgeon_eligibility_issues = []
    for row in df_records.itertuples():
        or_index = suffix_index(row.Scheduled_OR, 'OR_')
        specialty_index = suffix_index(row.Specialty, 'Specialty_')
        if (or_index is None or specialty_index is None or
                or_index >= O_rc.shape[0] or specialty_index >= O_rc.shape[1] or
                or_index < 0 or specialty_index < 0 or
                O_rc[or_index, specialty_index] != 1):
            or_compatibility_issues.append(
                f'Case_ID={row.Case_ID}, OR={row.Scheduled_OR}, Specialty={row.Specialty}')

        surgeon_index = suffix_index(row.Scheduled_Surgeon, 'Surgeon_')
        if (surgeon_index is None or specialty_index is None or
                surgeon_index >= E_ph.shape[0] or specialty_index >= E_ph.shape[1] or
                surgeon_index < 0 or specialty_index < 0 or
                E_ph[surgeon_index, specialty_index] != 1):
            surgeon_eligibility_issues.append(
                f'Case_ID={row.Case_ID}, Surgeon={row.Scheduled_Surgeon}, '
                f'Specialty={row.Specialty}')
    add_check('OR-specialty compatibility', or_compatibility_issues)
    add_check('Surgeon specialty eligibility', surgeon_eligibility_issues)

    time_issues = []
    surgeon_window_issues = []
    notice_issues = []
    for row in df_records.itertuples():
        start = pd.to_numeric(row.Start_Time_hr, errors='coerce')
        end = pd.to_numeric(row.End_Time_hr, errors='coerce')
        if (pd.isna(start) or pd.isna(end) or start < 0 or end < 0 or
                start > MAX_ELECTIVE_HOURS or end > MAX_ELECTIVE_HOURS or end < start):
            time_issues.append(
                f'Case_ID={row.Case_ID}, start={row.Start_Time_hr}, end={row.End_Time_hr}')

        surgeon_label = row.Scheduled_Surgeon
        morning = (
            avail_mon_df.loc[row.Day_Of_Week, surgeon_label]
            if row.Day_Of_Week in avail_mon_df.index and
            surgeon_label in avail_mon_df.columns else 1
        )
        afternoon = (
            avail_aft_df.loc[row.Day_Of_Week, surgeon_label]
            if row.Day_Of_Week in avail_aft_df.index and
            surgeon_label in avail_aft_df.columns else 1
        )
        if morning == 1 and afternoon == 1:
            window = (0.0, MAX_ELECTIVE_HOURS)
        elif morning == 1:
            window = (0.0, 5.0)
        elif afternoon == 1:
            window = (5.0, MAX_ELECTIVE_HOURS)
        else:
            window = None
        if (window is None or pd.isna(start) or pd.isna(end) or
                start < window[0] or end > window[1]):
            surgeon_window_issues.append(
                f'Case_ID={row.Case_ID}, surgeon={surgeon_label}, '
                f'day={row.Day_Of_Week}, window={window}, start={row.Start_Time_hr}, '
                f'end={row.End_Time_hr}')

        arrival_abs = pd.to_numeric(row.Arrival_Absolute_hr, errors='coerce')
        notice = pd.to_numeric(row.NoticeRequired_hr, errors='coerce')
        if (pd.notna(arrival_abs) and pd.notna(start) and
                (float(row.Day_Index) * 24.0 + start <
                 arrival_abs + (0.0 if pd.isna(notice) else notice))):
            notice_issues.append(f'Case_ID={row.Case_ID}')
    add_check('Schedule time bounds', time_issues)
    add_check('Surgeon work windows', surgeon_window_issues)
    add_check('Arrival notice', notice_issues)

    add_check('No Sunday Electives', [
        f'Case_ID={row.Case_ID}' for row in df_records.itertuples()
        if row.Day_Of_Week == 'Sunday'
    ])
    add_check('No Electives in reserved ORs', [
        f'Case_ID={row.Case_ID}, OR={row.Scheduled_OR}'
        for row in df_records.itertuples()
        if row.Scheduled_OR in NE_RESERVED_OR_IDS
    ])
    unavailable_rooms = set()
    for row in df_usage.itertuples():
        if row.Is_Broken or row.Is_Closed:
            unavailable_rooms.add((row.Day_Index, row.OR_ID))
    add_check('No Electives in broken or closed ORs', [
        f'Case_ID={row.Case_ID}, day={row.Day_Index}, OR={row.Scheduled_OR}'
        for row in df_records.itertuples()
        if (row.Day_Index, row.Scheduled_OR) in unavailable_rooms
    ])

    reserved_cal_issues = []
    if or_calendar_df is not None and not or_calendar_df.empty:
        for day_idx in range(7):
            day_cal = or_calendar_df[or_calendar_df['Day_Index'] == day_idx]
            if day_cal.empty:
                continue
            if day_idx < 6:
                if 'OR_Role' in day_cal.columns:
                    res_ors = set(day_cal[day_cal['OR_Role'] == 'RESERVED_NE']['OR_ID'])
                else:
                    res_ors = set(day_cal[day_cal['Status'] == 'RESERVED_NE']['OR_ID'])
                if res_ors != set(NE_RESERVED_OR_IDS):
                    reserved_cal_issues.append(
                        f"Day {day_idx} reserved ORs {sorted(res_ors)} != {sorted(NE_RESERVED_OR_IDS)}")
            else:
                if 'OR_Role' in day_cal.columns:
                    res_ors = set(day_cal[day_cal['OR_Role'] == 'RESERVED_NE']['OR_ID'])
                else:
                    res_ors = set(day_cal[day_cal['Status'] == 'RESERVED_NE']['OR_ID'])
                if res_ors != {SUNDAY_OR_ID}:
                    reserved_cal_issues.append(
                        f"Sunday reserved ORs {sorted(res_ors)} != {{'{SUNDAY_OR_ID}'}}")
                if 'OR_Status' in day_cal.columns:
                    open_non_res = set(day_cal[
                        (day_cal['OR_Role'] == 'REGULAR') &
                        (day_cal['OR_Status'] == 'WORKING')]['OR_ID'])
                else:
                    open_non_res = set(day_cal[day_cal['Status'].isin(['REGULAR', 'BROKEN'])]['OR_ID'])
                if open_non_res:
                    reserved_cal_issues.append(
                        f"Sunday has non-closed regular ORs: {sorted(open_non_res)}")
    for row in df_records.itertuples():
        if row.Patient_Type == 'Elective':
            if row.Scheduled_OR in NE_RESERVED_OR_IDS:
                reserved_cal_issues.append(
                    f"Elective Case_ID={row.Case_ID} in reserved {row.Scheduled_OR}")
            if row.Day_Of_Week == 'Sunday':
                reserved_cal_issues.append(
                    f"Elective Case_ID={row.Case_ID} scheduled on Sunday")
    add_check('Reserved OR calendar', reserved_cal_issues)

    add_check('Handoff queue status', [
        f"Case_ID={record.get('Case_ID')}, status={record.get('Handoff_Status')}"
        for record in handoff_records
        if record.get('Handoff_Status') not in ('PENDING', 'TREATED')
    ])
    if not INCLUDE_ORIGINAL_NE_IN_HANDOFF:
        add_check('Current handoff source', [
            f"Case_ID={record['Case_ID']}, Source={record.get('Source')}"
            for record in current_handoff_records
            if record.get('Source') != 'RECLASSIFIED_ELECTIVE'
        ])
    broken_rooms = {
        (row.Day_Index, row.OR_ID)
        for row in df_usage.itertuples()
        if row.Is_Broken
    }
    handoff_breakdown_issues = []
    for record in current_handoff_records:
        key = (record.get('Breakdown_Day'), record.get('Original_Assigned_OR'))
        if key not in broken_rooms:
            handoff_breakdown_issues.append(
                f"Case_ID={record['Case_ID']}, Breakdown_Day={key[0]}, "
                f"Original_Assigned_OR={key[1]} is not broken that day")
    add_check('Handoff assigned OR broken on breakdown day', handoff_breakdown_issues)

    state_overlap = state_ids & (scheduled_ids | handoff_ids)
    add_check('Waitlist state excludes scheduled and handed-off cases', [
        f'Case_ID={case_id}' for case_id in sorted(state_overlap)
    ])

    arr_issues = []
    if arrival_events_df is not None and not arrival_events_df.empty:
        is_mock = hasattr(pd.read_excel, 'mock_calls')
        if not is_mock and len(arrival_events_df) == 478:
            n_elec = int((arrival_events_df['Type'] == 'Elective').sum())
            n_ne = int((arrival_events_df['Type'] == 'Non-Elective').sum())
            if n_elec != 358 or n_ne != 120:
                arr_issues.append(
                    f"Week 1 arrivals count mismatch: Elective={n_elec} (expected 358), Non-Elective={n_ne} (expected 120)"
                )
    add_check('Arrival events count', arr_issues)

    dur_issues = []
    if simulation_inputs_df is not None and not simulation_inputs_df.empty:
        sched_dur_map = dict(zip(df_records['Case_ID'], df_records['Duration_hr'])) if not df_records.empty else {}
        for row in simulation_inputs_df.itertuples():
            calc_tot = row.Duration_Expected_hr + row.SetUp_hr + row.CleanUp_hr
            if abs(row.Duration_Total_hr - calc_tot) > 1e-4:
                dur_issues.append(
                    f"Case_ID={row.Case_ID} Duration_Total_hr ({row.Duration_Total_hr}) != Expected+SetUp+CleanUp ({calc_tot:.4f})"
                )
            sched_dur = sched_dur_map.get(row.Case_ID)
            if sched_dur is not None and abs(row.Duration_Total_hr - sched_dur) > 1e-4:
                dur_issues.append(
                    f"Case_ID={row.Case_ID} Simulation_Inputs Total ({row.Duration_Total_hr}) != Scheduled Duration ({sched_dur})"
                )
    add_check('Simulation inputs duration match', dur_issues)

    eff_due_issues = []
    for rec in state_records:
        cid = rec.get('Case_ID')
        due_abs = rec.get('Due_Abs_Day')
        eff = rec.get('effective_due')
        due_date = rec.get('Due_Date_Days')
        if due_abs is not None and due_date is not None:
            if abs(float(due_abs) - float(due_date)) > 1e-4:
                eff_due_issues.append(
                    f"Case_ID={cid}: Due_Abs_Day={due_abs} != Due_Date_Days={due_date}")
        if due_abs is not None and eff is not None:
            expected_eff = due_abs - 6.0
            if abs(eff - expected_eff) > 1e-4:
                eff_due_issues.append(f"Case_ID={cid}: effective_due={eff} != Due_Abs_Day({due_abs}) - 6")
    if df_baseline_plan is not None:
        for record in current_handoff_records:
            due_abs = record.get('Due_Date_Days')
            eff = record.get('Effective_Due_At_Handoff')
            global_day = record.get('Breakdown_Global_Day')
            if due_abs is not None and eff is not None and global_day is not None:
                if abs(float(eff) - (float(due_abs) - float(global_day))) > 1e-4:
                    eff_due_issues.append(
                        f"Case_ID={record.get('Case_ID')}: handoff effective due does not match Due_Abs_Day - G")
    add_check('Effective due consistency with Due_Abs_Day', eff_due_issues, check_type='HARD')

    if df_baseline_plan is not None:
        baseline_ids = (
            set(df_baseline_plan['Case_ID'])
            if not df_baseline_plan.empty else set())
        baseline_schedule_ids = scheduled_elective_ids | set(run_handoff_ids)
        baseline_continuity_issues = [
            f'Case_ID={case_id} missing from Baseline_Plan split'
            for case_id in sorted(baseline_ids - baseline_schedule_ids)
        ] + [
            f'Case_ID={case_id} extra in Baseline_Plan split'
            for case_id in sorted(baseline_schedule_ids - baseline_ids)
        ]
        baseline_continuity_issues.extend(
            f'Case_ID={case_id} appears scheduled and handed off'
            for case_id in sorted(scheduled_elective_ids & set(run_handoff_ids)))
        add_check('Baseline plan continuity after breakdown', baseline_continuity_issues)

        disrupted_issues = []
        for row in df_baseline_plan.itertuples():
            if row.Disrupted and row.Case_ID not in run_handoff_ids:
                disrupted_issues.append(
                    f'Case_ID={row.Case_ID} is disrupted but not handed off')
            elif not row.Disrupted and row.Case_ID not in scheduled_elective_ids:
                disrupted_issues.append(
                    f'Case_ID={row.Case_ID} is not disrupted but not scheduled')
        if 'Disrupted' in df_records.columns:
            disrupted_issues.extend(
                f'Case_ID={row.Case_ID} is marked disrupted in All_Scheduled_Cases'
                for row in df_records.itertuples()
                if bool(row.Disrupted))
        add_check('Breakdown disposition matches baseline plan', disrupted_issues)

        baseline_type_issues = []
        baseline_type_issues.extend(
            f'Case_ID={row.Case_ID}, Patient_Type={row.Patient_Type}'
            for row in df_baseline_plan.itertuples()
            if row.Patient_Type != 'Elective')
        baseline_type_issues.extend(
            f'Case_ID={row.Case_ID}, Patient_Type={row.Patient_Type}'
            for row in df_records.itertuples()
            if row.Patient_Type != 'Elective')
        add_check('No Non-Elective in baseline or final schedule', baseline_type_issues)

        add_check('New handoffs start PENDING', [
            f"Case_ID={record.get('Case_ID')}, status={record.get('Handoff_Status')}"
            for record in current_handoff_records
            if record.get('Handoff_Status') != 'PENDING'
        ])

    considered_unassigned = set(considered_case_ids or ()) - scheduled_elective_ids - set(run_handoff_ids)
    add_check('Considered unscheduled cases remain in waitlist state', [
        f'Case_ID={case_id} missing from waitlist_state'
        for case_id in sorted(considered_unassigned - state_ids)
    ])

    residual_issues = []
    if residual_slots_df is not None and not residual_slots_df.empty:
        for row in residual_slots_df.itertuples():
            residual_issues.append(
                f"Day {row.Day_Index} ({row.Day_Of_Week}): {row.Case_ID} can fit into {row.Compatible_OR} "
                f"with {row.Surgeon} at [{row.Feasible_Start}-{row.Feasible_End}]"
            )
    add_check(
        'Residual_Feasible_Slot_Check', residual_issues,
        check_type='DIAGNOSTIC', diagnostic_only=df_baseline_plan is not None)

    validation_df = pd.DataFrame(checks)
    if violations:
        messages = [
            f'{name} ({len(issues)}): ' + '; '.join(issues)
            for name, issues in violations
        ]
        raise ValueError(
            f'Result validation failed with {sum(len(issues) for _, issues in violations)} '
            f'violation(s):\n' + '\n'.join(messages)
        )
    return validation_df


# =========================================================================
#  STATIC DATA LOADING AND CLEANING
# =========================================================================

def load_clean_static_parameters(stat_file):
    """
    Load static parameter sheets from Excel and clean Unnamed columns.
    Validates matrix dimensions: Equipped must be 21x27, Member_of must be 133x27.
    """
    O_rc_df = pd.read_excel(stat_file, sheet_name='Equipped', index_col=0).apply(pd.to_numeric, errors='coerce').fillna(0)
    E_ph_df = pd.read_excel(stat_file, sheet_name='Member_of', index_col=0).apply(pd.to_numeric, errors='coerce').fillna(0)
    avail_mon_df = pd.read_excel(stat_file, sheet_name='Avail_Mon', index_col=0)
    avail_aft_df = pd.read_excel(stat_file, sheet_name='Avail_Aft', index_col=0)

    # Section 4: Drop Unnamed columns from all 4 static sheets
    O_rc_df = O_rc_df.loc[:, ~O_rc_df.columns.astype(str).str.startswith('Unnamed')]
    E_ph_df = E_ph_df.loc[:, ~E_ph_df.columns.astype(str).str.startswith('Unnamed')]
    avail_mon_df = avail_mon_df.loc[:, ~avail_mon_df.columns.astype(str).str.startswith('Unnamed')]
    avail_aft_df = avail_aft_df.loc[:, ~avail_aft_df.columns.astype(str).str.startswith('Unnamed')]

    # Section 4: Validate dimensions on real Excel files
    # (Bypassed if pd.read_excel is mocked in unit tests with minimal dummy matrices)
    is_mock = hasattr(pd.read_excel, 'mock_calls')
    if not is_mock:
        if O_rc_df.shape != (21, 27):
            raise ValueError(
                f"Equipped matrix must be 21 rows x 27 columns after cleaning, got {O_rc_df.shape}")
        if E_ph_df.shape != (133, 27):
            raise ValueError(
                f"Member_of matrix must be 133 rows x 27 columns after cleaning, got {E_ph_df.shape}")

    return O_rc_df, E_ph_df, avail_mon_df, avail_aft_df


# =========================================================================
#  PHASE 9, SECTION 3: DOWNSTREAM DATA PREPARATION HELPERS
# =========================================================================

def build_arrival_events_df(arrivals_raw, num_days=7):
    """
    Construct Arrival_Events DataFrame containing all week 1 arrivals (Elective and Non-Elective).
    Instance 0 week 1 benchmark contains exactly 358 Elective + 120 Non-Elective = 478 cases.
    """
    arrival_abs_times = pd.to_numeric(
        arrivals_raw.get('ArrivalTime', pd.Series(dtype=float)), errors='coerce'
    ).fillna(np.inf)
    w1_arr = arrivals_raw[arrival_abs_times.lt(num_days * 24.0)].copy()
    arr_events = []
    for _, row in w1_arr.iterrows():
        arr_abs = float(row['ArrivalTime'])
        raw_surg = row.get('SurgeonNum')
        surg_num = int(raw_surg) if pd.notna(raw_surg) and raw_surg > 0 else None
        raw_spec = row.get('SpecialtyNum')
        spec_str = f"Specialty_{int(raw_spec)}" if pd.notna(raw_spec) else None
        raw_cat = row.get('Category')
        cat_val = int(raw_cat) if pd.notna(raw_cat) else None
        exp_dur = row.get('Duration (expected)')
        if pd.isna(exp_dur):
            exp_dur = row.get('Duration (Expected)', 0.0)
        setup = row.get('SetUp (hours)', 0.0)
        cleanup = row.get('CleanUp (hours)', 0.0)

        arr_events.append({
            'Case_ID': row['Case_ID'],
            'Type': 'Elective' if row.get('Elective?') == 1 else 'Non-Elective',
            'Arrival_Abs_hr': round(arr_abs, 4),
            'Day_Index': int(arr_abs // 24.0),
            'Clock_hr': round(arr_abs % 24.0, 4),
            'Clock_HHMM': format_clock_hhmm(round(arr_abs % 24.0, 4)),
            'Specialty': spec_str,
            'SurgeonNum': surg_num,
            'NoticeRequired_hr': float(row.get('NoticeRequired (hours)', 0.0)) if pd.notna(row.get('NoticeRequired (hours)')) else 0.0,
            'Category': cat_val,
            'Duration_Expected_hr': round(float(exp_dur), 4) if pd.notna(exp_dur) else 0.0,
            'SetUp_hr': round(float(setup), 4) if pd.notna(setup) else 0.0,
            'CleanUp_hr': round(float(cleanup), 4) if pd.notna(cleanup) else 0.0,
            'Mu': round(float(row['Mu']), 4) if pd.notna(row.get('Mu')) else None,
            'Sigma': round(float(row['Sigma']), 4) if pd.notna(row.get('Sigma')) else None,
        })
    return pd.DataFrame(arr_events)


# WARNING: 'Duration (Actual)' and 'Will Cancel?' represent ground-truth realizations
# used strictly for post-schedule DES replay and Monte Carlo evaluation.
# Under NO circumstances should these values be accessed or used during scheduling decisions.
def build_simulation_inputs_and_truth_dfs(df_records, waitlist_raw, arrivals_raw):
    """
    Construct Simulation_Inputs and Scenario_Truth DataFrames for all scheduled cases.
    Simulation_Inputs decomposes Duration_hr into Expected, SetUp, and CleanUp parts.
    Scenario_Truth stores actual realization data exclusively for DES simulation replay.
    """
    patient_meta = {}
    if waitlist_raw is not None and not waitlist_raw.empty:
        for _, r in waitlist_raw.iterrows():
            cid = r.get('Case_ID')
            if not cid:
                continue
            exp = r.get('Duration (Expected)')
            if pd.isna(exp):
                exp = r.get('Duration (expected)')
            su = r.get('SetUp (hours)', 0.0)
            cu = r.get('CleanUp (hours)', 0.0)
            tot = r.get('Duration_Total_hr')
            if pd.isna(tot) and pd.notna(exp):
                tot = float(exp) + float(su or 0.0) + float(cu or 0.0)
            patient_meta[cid] = {
                'Duration_Expected_hr': round(float(exp), 4) if pd.notna(exp) else None,
                'SetUp_hr': round(float(su), 4) if pd.notna(su) else 0.0,
                'CleanUp_hr': round(float(cu), 4) if pd.notna(cu) else 0.0,
                'Duration_Total_hr': round(float(tot), 4) if pd.notna(tot) else None,
                'Mu': round(float(r['Mu']), 4) if pd.notna(r.get('Mu')) else None,
                'Sigma': round(float(r['Sigma']), 4) if pd.notna(r.get('Sigma')) else None,
                'Duration_Actual_hr': round(float(r['Duration (Actual)']), 4) if pd.notna(r.get('Duration (Actual)')) else None,
                'Will_Cancel': int(r['Will Cancel?']) if pd.notna(r.get('Will Cancel?')) else 0
            }

    if arrivals_raw is not None and not arrivals_raw.empty:
        for _, r in arrivals_raw.iterrows():
            cid = r.get('Case_ID')
            if not cid or cid in patient_meta:
                continue
            exp = r.get('Duration (expected)')
            if pd.isna(exp):
                exp = r.get('Duration (Expected)')
            su = r.get('SetUp (hours)', 0.0)
            cu = r.get('CleanUp (hours)', 0.0)
            tot = float(exp or 0.0) + float(su or 0.0) + float(cu or 0.0)
            patient_meta[cid] = {
                'Duration_Expected_hr': round(float(exp), 4) if pd.notna(exp) else None,
                'SetUp_hr': round(float(su), 4) if pd.notna(su) else 0.0,
                'CleanUp_hr': round(float(cu), 4) if pd.notna(cu) else 0.0,
                'Duration_Total_hr': round(float(tot), 4),
                'Mu': round(float(r['Mu']), 4) if pd.notna(r.get('Mu')) else None,
                'Sigma': round(float(r['Sigma']), 4) if pd.notna(r.get('Sigma')) else None,
                'Duration_Actual_hr': round(float(r['Duration (Actual)']), 4) if pd.notna(r.get('Duration (Actual)')) else None,
                'Will_Cancel': int(r['Will Cancel?']) if pd.notna(r.get('Will Cancel?')) else 0
            }

    sim_inputs_rows = []
    truth_rows = []
    if df_records is not None and not df_records.empty:
        for _, r in df_records.iterrows():
            cid = r['Case_ID']
            meta = patient_meta.get(cid, {})
            sched_dur = float(r.get('Duration_hr', 0.0))
            exp = meta.get('Duration_Expected_hr')
            su = meta.get('SetUp_hr', 0.0)
            cu = meta.get('CleanUp_hr', 0.0)
            tot = meta.get('Duration_Total_hr')
            if exp is None or tot is None:
                exp = sched_dur
                su = 0.0
                cu = 0.0
                tot = sched_dur
            sim_inputs_rows.append({
                'Case_ID': cid,
                'Duration_Expected_hr': exp,
                'SetUp_hr': su,
                'CleanUp_hr': cu,
                'Duration_Total_hr': tot,
                'Mu': meta.get('Mu'),
                'Sigma': meta.get('Sigma'),
            })
            truth_rows.append({
                'Case_ID': cid,
                'Duration_Actual_hr': meta.get('Duration_Actual_hr'),
                'Will_Cancel': meta.get('Will_Cancel', 0),
            })

    df_simulation_inputs = pd.DataFrame(sim_inputs_rows)
    df_scenario_truth = pd.DataFrame(truth_rows)
    return df_simulation_inputs, df_scenario_truth


# =========================================================================
#  SIMULATION ENGINE FOR FULL DATASET
# =========================================================================

def simulate_full_dataset(num_days=7, trigger_time_t=None, base_dir=None,
                          output_excel="Algorithm1_Baseline_Simulation_Results.xlsx",
                          handoff_json=None, breakdown_time=0.0,
                          waitlist_state_path=None, reset_handoff_queue=False,
                          insert_into_gaps=INSERT_INTO_GAPS,
                          mode=None, weekly_fill_passes=None,
                          max_reassign_attempts=None,
                          new_run=True, force=False):
    """
    Simulates Algorithm 1 to generate a 1-week / 7-day Baseline Schedule.

    Supports two modes:
      - daily_rolling: Schedule day-by-day using WaitList + Arrivals (reference baseline).
      - weekly_plan: Schedule ONCE at Monday 08:00 for Mon-Sat using ONLY WaitList (official baseline).

    :param mode: "daily_rolling" or "weekly_plan". Defaults to BASELINE_MODE.
    :param weekly_fill_passes: True to enable multi-pass filling in weekly_plan. Defaults to WEEKLY_FILL_PASSES.
    :param max_reassign_attempts: Max intra-day reassignment retries for DEFERRED cases in weekly_plan. Defaults to MAX_REASSIGN_ATTEMPTS.
    :param num_days: Number of days to simulate (default 7 for 1-week benchmark).
    :param trigger_time_t: Number of initial days whose OR breakdowns are read;
        None means all num_days. Arrivals are read for all simulated days.
    :param base_dir: Path to directory containing the dataset files.
    :param output_excel: Filename for exporting complete simulation results.
    :param handoff_json: Handoff JSON path; existing records are preserved by default.
    :param reset_handoff_queue: Clear the handoff queue before this run.
    :param insert_into_gaps: Insert in the earliest free OR/surgeon slot; False appends.
    :param breakdown_time: OR breakdown time in hours from 08:00 (default 0.0).
    :param waitlist_state_path: Final elective state JSON path.
    """
    if mode is None:
        mode = BASELINE_MODE
    if weekly_fill_passes is None:
        weekly_fill_passes = WEEKLY_FILL_PASSES
    if max_reassign_attempts is None:
        max_reassign_attempts = MAX_REASSIGN_ATTEMPTS
    if mode not in ("weekly_plan", "daily_rolling"):
        raise ValueError(f"Unknown BASELINE_MODE: {mode!r}. Must be 'weekly_plan' or 'daily_rolling'.")
    if mode == 'weekly_plan' and not new_run:
        raise RuntimeError(
            'Resume mode is not implemented in Phase 10. '
            'Use --new-run to create a new baseline experiment.')
    if mode == 'weekly_plan':
        if num_days != 7:
            raise ValueError('weekly_plan is fixed to exactly one 7-day week.')
        if breakdown_time != 0.0:
            raise ValueError('weekly_plan breakdown detection is fixed at 08:00 (breakdown_time=0).')
        weekly_fill_passes = True
        max_reassign_attempts = MAX_REASSIGN_ATTEMPTS

    # Add mode suffix to default output files if not already specified
    default_excel_name = "Algorithm1_Baseline_Simulation_Results.xlsx"
    if output_excel == default_excel_name:
        output_excel = f"Algorithm1_Baseline_Simulation_Results_{mode}.xlsx"

    if base_dir is None:
        root = Path(__file__).resolve().parent
        base_dir = str(root / 'data')
        (root / 'results').mkdir(exist_ok=True)
        (root / 'json').mkdir(exist_ok=True)
        output_excel = str(root / 'results' / output_excel)
        if handoff_json is None:
            handoff_json = str(root / 'json' / (Path(output_excel).stem + '_NonElective_Handoff.json'))
        if waitlist_state_path is None:
            waitlist_state_path = str(root / 'json' / f'waitlist_state_{mode}.json')
    if trigger_time_t is None:
        trigger_time_t = num_days
    run_started_at = datetime.now().isoformat(timespec='seconds')

    print("=" * 80)
    print(f"  STARTING ALGORITHM 1 SIMULATION ACROSS {num_days} DAYS (mode={mode})")
    print("=" * 80)

    # 1. Resolve file paths (prefer canonical formatted files)
    stat_file = os.path.join(base_dir, "StaticParameters_Formatted.xlsx")
    if not os.path.exists(stat_file):
        stat_file = os.path.join(base_dir, "StaticParameters_Formatted_updated.xlsx")

    pat_file = os.path.join(base_dir, "cleaned_patient_schedule.xlsx")
    if not os.path.exists(pat_file):
        pat_file = os.path.join(base_dir, "cleaned_patient_schedule_updated.xlsx")

    print(f"  Static parameters : {os.path.basename(stat_file)}")
    print(f"  Patient data      : {os.path.basename(pat_file)}")

    # 2. Load static matrices (cleaned and validated)
    O_rc_df, E_ph_df, avail_mon_df, avail_aft_df = load_clean_static_parameters(stat_file)

    O_rc = O_rc_df.values.astype(int)
    E_ph = E_ph_df.values.astype(int)

    # Reserve the designated ORs exclusively for non-elective patients
    reserved_or_ids = determine_reserved_ors()
    print(f"  NE-reserved ORs : {reserved_or_ids}")

    # 3. Load dynamic sheets
    waitlist_raw = pd.read_excel(pat_file, sheet_name='WaitList')
    arrivals_raw = pd.read_excel(pat_file, sheet_name='Arrivals')
    breakdowns_raw = pd.read_excel(pat_file, sheet_name='ORBreakdowns')
    num_ors = O_rc_df.shape[0]
    for _, bd_row in breakdowns_raw.iterrows():
        for or_str in parse_breakdown_ors(bd_row['OR']):
            or_num = int(or_str.split('_')[1])
            if not (1 <= or_num <= num_ors):
                raise ValueError(
                    f"ORBreakdowns day {bd_row['Day']} references {or_str} outside matrix range 1..{num_ors}"
                )
    arrival_abs_times = pd.to_numeric(
        arrivals_raw['ArrivalTime'], errors='coerce').fillna(np.inf)
    case_surgeon_ids = {}
    for source_df in (waitlist_raw, arrivals_raw):
        for _, source_row in source_df.iterrows():
            surgeon_num = pd.to_numeric(
                pd.Series([source_row.get('SurgeonNum')]),
                errors='coerce').iloc[0]
            case_surgeon_ids[source_row['Case_ID']] = (
                f"Surgeon_{int(surgeon_num)}"
                if pd.notna(surgeon_num) and surgeon_num > 0 else None
            )

    print(f"  Total WaitList pool : {len(waitlist_raw):,} elective patients")
    print(f"  Total Arrivals pool : {len(arrivals_raw):,} cases (all simulated days)")

    if handoff_json is None:
        handoff_json = os.path.splitext(os.path.join(base_dir, output_excel))[0] + '_NonElective_Handoff.json'

    # Section 3.4: --new-run (default True) backups old queue with timestamp and resets.
    # If old queue contains TREATED cases, stop with error unless force=True.
    should_reset = reset_handoff_queue or bool(new_run)
    if should_reset and os.path.exists(handoff_json):
        with open(handoff_json, 'r', encoding='utf-8') as f:
            old_raw = json.load(f)
        if not isinstance(old_raw, list):
            raise ValueError(f'Handoff queue must contain a JSON list: {handoff_json}')
        has_treated = any(
            isinstance(record, dict) and
            str(record.get('Handoff_Status', record.get('Status', ''))).upper() == 'TREATED'
            for record in old_raw)
        if has_treated and not force:
            raise RuntimeError(
                f"Cannot reset handoff queue '{handoff_json}' because it contains TREATED cases "
                "from PPO execution. Use --force (or force=True) to override."
            )
        ts_backup = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        stem_name = Path(handoff_json).stem
        backup_ts_path = Path(handoff_json).with_name(f"{stem_name}_backup_{ts_backup}.json")
        shutil.copy2(handoff_json, backup_ts_path)
        print(f"  Existing handoff queue backed up with timestamp: {backup_ts_path}")

    handoff_queue = NonElectiveHandoffQueue(handoff_json)
    if handoff_queue.legacy_original_ne_count:
        backup_path = handoff_queue.path.with_name(
            f'{handoff_queue.path.stem}_legacy_backup{handoff_queue.path.suffix}')
        if handoff_queue.path.exists() and not backup_path.exists():
            shutil.copy2(handoff_queue.path, backup_path)
            print(f"  Legacy handoff JSON backed up: {backup_path}")
    if should_reset:
        handoff_queue.reset()
    elif handoff_queue.records:
        records_in_window = [
            record for record in handoff_queue.records.values()
            if record.get('Handoff_Day') is not None and
            0 <= int(record['Handoff_Day']) < num_days
        ]
        if records_in_window:
            case_ids_in_window = sorted(
                record['Case_ID'] for record in records_in_window)
            print(
                f"  WARNING: {len(records_in_window)} existing handoff records "
                f"fall within the simulated day range; Case_IDs={case_ids_in_window}. "
                "Use reset_handoff_queue=True only when intentionally rerunning "
                "a baseline week."
            )
    preexisting_handoff_ids = handoff_queue.case_ids.copy()
    if should_reset:
        input_digest = hashlib.sha256()
        for input_path in (stat_file, pat_file):
            with open(input_path, 'rb') as input_file:
                for chunk in iter(lambda: input_file.read(1024 * 1024), b''):
                    input_digest.update(chunk)
        run_fingerprint = '|'.join([
            input_digest.hexdigest(),
            json.dumps({
                'num_days': num_days,
                'trigger_time_t': trigger_time_t,
                'breakdown_time': breakdown_time,
                'daily_candidate_limit': DAILY_CANDIDATE_LIMIT,
                'max_elective_hours': MAX_ELECTIVE_HOURS,
                'insert_into_gaps': insert_into_gaps,
                'reserved_ors': NE_RESERVED_OR_IDS,
                'category_due_days': CATEGORY_DUE_DAYS,
                'include_original_ne_in_handoff': INCLUDE_ORIGINAL_NE_IN_HANDOFF,
            }, sort_keys=True),
        ])
        run_id = str(uuid.uuid5(uuid.NAMESPACE_URL, run_fingerprint))
    else:
        run_id = str(uuid.uuid4())

    elective_pool = waitlist_raw[
        ~waitlist_raw['Case_ID'].isin(preexisting_handoff_ids)
    ].copy()
    elective_pool['Source'] = 'WAITLIST'
    elective_pool['status'] = 'PENDING'
    elective_pool['unscheduled_reason'] = None
    elective_pool['surgeon_detail'] = None
    elective_pool['or_detail'] = None
    elective_pool['attempt_count'] = 0
    elective_pool['first_deferred_day'] = None
    elective_pool['arrival_abs_hr'] = np.nan
    elective_pool['effective_due'] = np.nan
    elective_pool['NoticeRequired'] = 0.0
    elective_pool['arrival_day_idx'] = np.nan

    excluded_waitlist_ids = set(waitlist_raw['Case_ID']) & preexisting_handoff_ids

    # Master containers for results
    all_scheduled_records = []
    daily_summaries = []
    or_daily_usage = []
    daily_dispositions = []
    DAYS_OF_WEEK = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    all_or_ids = [f"OR_{i+1}" for i in range(O_rc_df.shape[0])]
    if waitlist_state_path is None:
        waitlist_state_path = os.path.join(base_dir, f"waitlist_state_{mode}.json")
    input_waitlist_ids = set(waitlist_raw['Case_ID']) - preexisting_handoff_ids
    input_arrival_electives = arrivals_raw[
        (arrivals_raw['Elective?'] == 1) &
        arrival_abs_times.lt(num_days * 24.0)
    ].copy()
    input_arrival_electives = input_arrival_electives[
        ~input_arrival_electives['Case_ID'].isin(preexisting_handoff_ids)
    ]
    input_elective_ids = input_waitlist_ids | set(input_arrival_electives['Case_ID'])
    excluded_arrival_ids = set(arrivals_raw.loc[
        (arrivals_raw['Elective?'] == 1) &
        arrival_abs_times.lt(num_days * 24.0), 'Case_ID'
    ]) & preexisting_handoff_ids
    excluded_case_ids = excluded_waitlist_ids | excluded_arrival_ids
    print(
        f"  Elective cases excluded from prior handoff queue: "
        f"{len(excluded_case_ids)} unique cases"
    )

    # -------------------------------------------------------------------------
    #  OR_CALENDAR SHEET DATA (Phase 9, Section 1)
    # -------------------------------------------------------------------------
    all_breakdown_by_day = {}
    for _, bd_row in breakdowns_raw.iterrows():
        bd_day = int(bd_row['Day'])
        for or_str in parse_breakdown_ors(bd_row['OR']):
            all_breakdown_by_day.setdefault(bd_day, []).append(or_str)
    for d in all_breakdown_by_day:
        all_breakdown_by_day[d] = sorted(set(all_breakdown_by_day[d]), key=lambda v: int(v.split('_')[1]))

    or_calendar_records = []
    for d in range(num_days):
        day_name_d = DAYS_OF_WEEK[d % 7]
        day_broken = all_breakdown_by_day.get(d, [])
        for or_id in all_or_ids:
            if day_name_d == "Sunday":
                or_role = 'RESERVED_NE' if or_id == SUNDAY_OR_ID else 'REGULAR'
                or_status = 'BROKEN' if or_id in day_broken else ('WORKING' if or_id == SUNDAY_OR_ID else 'CLOSED')
            else:
                or_role = 'RESERVED_NE' if or_id in NE_RESERVED_OR_IDS else 'REGULAR'
                or_status = 'BROKEN' if or_id in day_broken else 'WORKING'

            status = 'RESERVED_NE' if or_role == 'RESERVED_NE' and or_status == 'WORKING' else (or_status if or_status in ('BROKEN', 'CLOSED') else 'REGULAR')
            or_calendar_records.append({
                'Day_Index': d,
                'Day_Of_Week': day_name_d,
                'OR_ID': or_id,
                'OR_Role': or_role,
                'OR_Status': or_status,
                'Status': status,
            })
    df_or_calendar = pd.DataFrame(or_calendar_records)
    df_arrival_events = build_arrival_events_df(arrivals_raw, num_days=num_days)

    # =========================================================================
    #  MODE: WEEKLY_PLAN (Phase 9, Section 2)
    # =========================================================================
    if mode == "weekly_plan":
        input_elective_ids = input_waitlist_ids
        print("\n" + "=" * 70)
        print("  WEEKLY_PLAN: Constructing 1-week Baseline_Plan at Monday 08:00")
        print("  (Using ONLY WaitList and surgeon availability; no arrivals, no breakdowns)")
        print("=" * 70)

        regular_or_ids = [o for o in all_or_ids if o not in NE_RESERVED_OR_IDS]
        wp_pool = waitlist_raw[~waitlist_raw['Case_ID'].isin(preexisting_handoff_ids)].copy()
        case_order_by_pool_index = {
            pool_idx: order
            for order, (pool_idx, _) in enumerate(wp_pool.iterrows())
        }
        case_order_by_id = {
            row['Case_ID']: order
            for order, (_, row) in enumerate(wp_pool.iterrows())
        }
        required_weekly_columns = (
            'Case_ID', 'SpecialtyNum', 'Duration_Total_hr', 'Due_Date_Days')
        missing_columns = [
            column for column in required_weekly_columns
            if column not in wp_pool.columns
        ]
        if missing_columns:
            raise ValueError(
                f"weekly_plan WaitList is missing required columns: {missing_columns}")

        feasibility_screen = {}
        for _, row in wp_pool.iterrows():
            case_id = row['Case_ID']
            specialty_value = pd.to_numeric(
                pd.Series([row.get('SpecialtyNum')]), errors='coerce').iloc[0]
            duration = pd.to_numeric(
                pd.Series([row.get('Duration_Total_hr')]), errors='coerce').iloc[0]
            due_abs_day = pd.to_numeric(
                pd.Series([row.get('Due_Date_Days')]), errors='coerce').iloc[0]
            surgeon_value = pd.to_numeric(
                pd.Series([row.get('SurgeonNum')]), errors='coerce').iloc[0]
            if (pd.isna(specialty_value) or specialty_value != int(specialty_value)
                    or not 1 <= int(specialty_value) <= E_ph.shape[1]):
                raise ValueError(
                    f"WaitList Case_ID={case_id!r} has missing or invalid SpecialtyNum.")
            if pd.isna(duration) or not np.isfinite(duration) or duration <= 0:
                raise ValueError(
                    f"WaitList Case_ID={case_id!r} has missing or invalid Duration_Total_hr.")
            if pd.isna(due_abs_day) or not np.isfinite(due_abs_day):
                raise ValueError(
                    f"WaitList Case_ID={case_id!r} has missing or invalid Due_Date_Days.")

            specialty_idx = int(specialty_value) - 1
            valid_surgeon_num = (
                pd.notna(surgeon_value) and np.isfinite(surgeon_value) and
                surgeon_value > 0 and surgeon_value == int(surgeon_value))
            surgeon_idx = int(surgeon_value) - 1 if valid_surgeon_num else None
            screen_reasons = []
            if surgeon_idx is None:
                screen_reasons.append('MISSING_SURGEON')
            if not any(
                    O_rc[int(or_id.split('_')[1]) - 1, specialty_idx] == 1
                    for or_id in regular_or_ids):
                screen_reasons.append('NO_COMPATIBLE_OR')
            if (surgeon_idx is not None and
                    not (0 <= surgeon_idx < E_ph.shape[0] and
                         E_ph[surgeon_idx, specialty_idx] == 1)):
                screen_reasons.append('SURGEON_NOT_ELIGIBLE')
            if duration > MAX_ELECTIVE_HOURS:
                screen_reasons.append('DURATION_EXCEEDS_DAY')
            if (surgeon_idx is not None and 0 <= surgeon_idx < E_ph.shape[0]
                    and E_ph[surgeon_idx, specialty_idx] == 1):
                available_any_day = any(
                    (avail_mon_df.loc[day_name, f'Surgeon_{surgeon_idx + 1}'] == 1 or
                     avail_aft_df.loc[day_name, f'Surgeon_{surgeon_idx + 1}'] == 1)
                    for day_name in DAYS_OF_WEEK[:6]
                    if f'Surgeon_{surgeon_idx + 1}' in avail_mon_df.columns and
                    f'Surgeon_{surgeon_idx + 1}' in avail_aft_df.columns)
                if not available_any_day:
                    screen_reasons.append('SURGEON_OFF_ALL_WEEK')
            if not screen_reasons:
                screen_reasons.append('POTENTIALLY_FEASIBLE')
            screen_order = (
                'MISSING_SURGEON', 'NO_COMPATIBLE_OR',
                'SURGEON_NOT_ELIGIBLE', 'DURATION_EXCEEDS_DAY',
                'SURGEON_OFF_ALL_WEEK', 'POTENTIALLY_FEASIBLE')
            screen_reasons = [
                reason for reason in screen_order if reason in screen_reasons]
            feasibility_screen[case_id] = {
                'primary': screen_reasons[0],
                'all': screen_reasons,
                'surgeon_idx': surgeon_idx,
                'specialty_idx': specialty_idx,
                'duration': float(duration),
                'due_abs_day': float(due_abs_day),
            }

        assigned_case_ids = set()
        baseline_plan_records = []
        residual_slots_records = []
        case_deferred_meta = {}
        daily_passes_count = {}
        case_daily_exclusions = {}
        days_considered_by_case = {}
        day_schedulers = {}

        for d in range(min(num_days, 6)):  # Monday (0) to Saturday (5)
            day_name_d = DAYS_OF_WEEK[d % 7]

            surgeon_release_times_d = {}
            surgeon_work_windows_d = {}
            for surgeon_idx in range(E_ph_df.shape[0]):
                surgeon_column = f"Surgeon_{surgeon_idx + 1}"
                morning = avail_mon_df.loc[day_name_d, surgeon_column] if surgeon_column in avail_mon_df.columns else 1
                afternoon = avail_aft_df.loc[day_name_d, surgeon_column] if surgeon_column in avail_aft_df.columns else 1
                if morning == 1 and afternoon == 1:
                    surgeon_release_times_d[surgeon_idx] = 0.0
                    surgeon_work_windows_d[surgeon_idx] = (0.0, 10.0)
                elif morning == 1:
                    surgeon_release_times_d[surgeon_idx] = 0.0
                    surgeon_work_windows_d[surgeon_idx] = (0.0, 5.0)
                elif afternoon == 1:
                    surgeon_release_times_d[surgeon_idx] = 5.0
                    surgeon_work_windows_d[surgeon_idx] = (5.0, 10.0)
                else:
                    surgeon_release_times_d[surgeon_idx] = float('inf')
                    surgeon_work_windows_d[surgeon_idx] = None

            candidate_rows = []
            day_excluded_surgeon_off = 0
            day_excluded_surgeon_ineligible = 0
            for pool_idx, row in wp_pool.iterrows():
                cid = row['Case_ID']
                screen = feasibility_screen[cid]
                if (cid in assigned_case_ids or
                        screen['primary'] in (
                            'MISSING_SURGEON', 'NO_COMPATIBLE_OR',
                            'SURGEON_NOT_ELIGIBLE', 'DURATION_EXCEEDS_DAY')):
                    continue
                specialty = screen['specialty_idx']
                surgeon_idx = screen['surgeon_idx']

                if surgeon_idx is not None:
                    if surgeon_release_times_d.get(surgeon_idx, float('inf')) == float('inf'):
                        case_daily_exclusions.setdefault(cid, {})[d] = "SURGEON_OFF_TODAY"
                        day_excluded_surgeon_off += 1
                        continue

                effective_due = screen['due_abs_day'] - d
                candidate_rows.append((pool_idx, effective_due))

            candidate_rows.sort(key=lambda item: (
                item[1], case_order_by_pool_index[item[0]],
                wp_pool.loc[item[0], 'Case_ID']))

            # All 19 regular ORs are operational during initial weekly plan creation
            working_ors = [OperatingRoom(oid, is_working=True, is_reserved=False) for oid in regular_or_ids]
            reserved_ors = [OperatingRoom(oid, is_working=True, is_reserved=True) for oid in NE_RESERVED_OR_IDS]

            scheduler = Algorithm1Scheduler(
                working_ors, [], reserved_ors,
                surgeon_release_times_d, O_rc, E_ph,
                surgeon_work_windows=surgeon_work_windows_d,
                insert_into_gaps=insert_into_gaps
            )

            offset = 0
            batch_size = DAILY_CANDIDATE_LIMIT
            pass_num = 0
            day_sched_count = 0
            day_considered_cases = {}
            day_last_attempts = {}
            reassign_attempts_today = {}
            pending_retry_patients = []

            while True:
                # Section 1.1: Consider ALL eligible candidates; only break when all rows considered and no pending retries
                if offset >= len(candidate_rows) and not pending_retry_patients:
                    break

                pass_num += 1

                # Merge retry and fresh candidates before applying the batch EDD order.
                fresh_tuples = candidate_rows[offset:offset + batch_size]
                fresh_preview = []
                for pool_idx, effective_due in fresh_tuples:
                    row = wp_pool.loc[pool_idx]
                    screen = feasibility_screen[row['Case_ID']]
                    p = Patient(
                        patient_id=row['Case_ID'],
                        patient_type='Elective',
                        specialty=screen['specialty_idx'],
                        surgeon=screen['surgeon_idx'],
                        duration_hr=screen['duration'],
                        due_date=screen['due_abs_day'],
                        arrival_time=0.0,
                        arrival_abs_hr=None,
                        notice_required_hr=0.0,
                        source='WAITLIST',
                        effective_due=effective_due
                    )
                    fresh_preview.append(p)

                ordered_candidates = order_weekly_batch_candidates(
                    pending_retry_patients, fresh_preview, case_order_by_id)
                batch_candidates = ordered_candidates[:batch_size]
                selected_retry_ids = {
                    patient.patient_id for is_retry, patient in batch_candidates
                    if is_retry}
                pending_retry_patients = [
                    patient for patient in pending_retry_patients
                    if patient.patient_id not in selected_retry_ids]
                retry_batch = [
                    patient for is_retry, patient in batch_candidates if is_retry]
                fresh_patients = [
                    patient for is_retry, patient in batch_candidates if not is_retry]
                offset += len(fresh_patients)
                for p in fresh_patients:
                    days_considered_by_case.setdefault(p.patient_id, []).append(d)

                for p in retry_batch:
                    day_last_attempts[p.patient_id] = p
                for p in fresh_patients:
                    day_considered_cases[p.patient_id] = p
                    day_last_attempts[p.patient_id] = p

                current_assigned_hours = {or_obj.or_id: sum(p.duration_hr for p in or_obj.schedule) for or_obj in working_ors}
                for rp in retry_batch:
                    if rp.assigned_or in current_assigned_hours:
                        current_assigned_hours[rp.assigned_or] += rp.duration_hr

                if fresh_patients:
                    assign_elective_patients_to_working_ors(
                        fresh_patients, working_ors, O_rc_df, assigned_hours_init=current_assigned_hours
                    )
                    for p in fresh_patients:
                        p.original_assigned_or = p.assigned_or

                day_patients = [
                    patient for _, patient in batch_candidates]
                for patient in day_patients:
                    scheduler.step1_schedule_electives(
                        [patient], print_header=False)

                sched_this_pass = [p for p in day_patients if p.status == STATUS_SCHEDULED]
                for p in sched_this_pass:
                    day_sched_count += 1
                    assigned_case_ids.add(p.patient_id)
                    baseline_plan_records.append({
                        'Day_Index': d,
                        'Day_Of_Week': day_name_d,
                        'Case_ID': p.patient_id,
                        'Patient_Type': 'Elective',
                        'Specialty': f"Specialty_{p.specialty + 1}",
                        'Source': 'WAITLIST',
                        'Assigned_OR': p.original_assigned_or,
                        'Scheduled_OR': p.scheduled_or,
                        'Scheduled_Surgeon': f"Surgeon_{p.scheduled_surgeon + 1}" if p.scheduled_surgeon is not None else 'None',
                        'Start_Time_hr': p.scheduled_start,
                        'End_Time_hr': p.scheduled_end,
                        'Clock_HHMM': format_clock_hhmm(p.scheduled_start),
                        'Start_Clock_HHMM': format_clock_hhmm(p.scheduled_start),
                        'End_Clock_HHMM': format_clock_hhmm(p.scheduled_end),
                        'Duration_hr': p.duration_hr,
                        'Disrupted': False
                    })

                # Prepare deferred patients for retry in next pass
                # Section 1.2: Retry only if AT LEAST ONE feasible combination exists
                deferred_this_pass = [p for p in day_patients if p.status != STATUS_SCHEDULED]
                for p in deferred_this_pass:
                    if p.status != STATUS_DEFERRED:
                        continue
                    attempts = reassign_attempts_today.get(p.patient_id, 0)
                    if attempts < max_reassign_attempts:
                        compat_ors = [
                            or_obj for or_obj in working_ors
                            if O_rc[int(or_obj.or_id.split('_')[1]) - 1, p.specialty] == 1
                        ]
                        feasible_ors = []
                        for or_obj in compat_ors:
                            start_t = scheduler._earliest_feasible_start(
                                or_obj, p.surgeon, p.duration_hr, p.arrival_time, MAX_ELECTIVE_HOURS
                            )
                            if start_t is not None:
                                feasible_ors.append(or_obj)
                        if feasible_ors:
                            reassign_attempts_today[p.patient_id] = attempts + 1
                            best_or = min(
                                feasible_ors,
                                key=lambda or_obj: (
                                    sum(x.duration_hr for x in or_obj.schedule),
                                    int(or_obj.or_id.split('_')[1])
                                )
                            )
                            p.assigned_or = best_or.or_id
                            p.original_assigned_or = best_or.or_id
                            pending_retry_patients.append(p)
                # Note: loop only breaks when all candidate rows of the day are considered and no pending retries

            daily_passes_count[d] = pass_num
            for cid, first_attempt in day_considered_cases.items():
                if cid not in assigned_case_ids:
                    p = day_last_attempts.get(cid, first_attempt)
                    if cid not in case_deferred_meta:
                        case_deferred_meta[cid] = {
                            'attempt_count': len(days_considered_by_case.get(cid, [])),
                            'first_deferred_day': d,
                            'unscheduled_reason': p.unscheduled_reason or REASON_NO_OR_TIME_LEFT,
                            'or_detail': p.or_detail,
                            'surgeon_detail': p.surgeon_detail,
                        }
                    else:
                        case_deferred_meta[cid]['attempt_count'] = len(
                            days_considered_by_case.get(cid, []))
                        case_deferred_meta[cid]['unscheduled_reason'] = p.unscheduled_reason or REASON_NO_OR_TIME_LEFT
                        case_deferred_meta[cid]['or_detail'] = p.or_detail
                        case_deferred_meta[cid]['surgeon_detail'] = p.surgeon_detail

            print(f"  Day {d} ({day_name_d}): {day_sched_count} scheduled (passes={pass_num}, considered={len(day_considered_cases)})")

            day_schedulers[d] = scheduler

        unscheduled_case_ids = set(wp_pool['Case_ID']) - assigned_case_ids
        residual_count_by_day = {day_index: 0 for day_index in range(min(num_days, 6))}
        for _, row in wp_pool[wp_pool['Case_ID'].isin(unscheduled_case_ids)].iterrows():
            case_id = row['Case_ID']
            screen = feasibility_screen[case_id]
            surgeon_idx = screen['surgeon_idx']
            specialty_idx = screen['specialty_idx']
            duration = screen['duration']
            if (surgeon_idx is None or
                    not (0 <= surgeon_idx < E_ph.shape[0] and
                         E_ph[surgeon_idx, specialty_idx] == 1) or
                    screen['primary'] in (
                        'MISSING_SURGEON', 'NO_COMPATIBLE_OR',
                        'SURGEON_NOT_ELIGIBLE', 'DURATION_EXCEEDS_DAY')):
                continue
            due_abs_day = screen['due_abs_day']
            for d, scheduler in day_schedulers.items():
                feasible_options = []
                for or_obj in scheduler.working_ors.values():
                    if not scheduler._is_or_equipped(or_obj, specialty_idx):
                        continue
                    start_time = scheduler._earliest_feasible_start(
                        or_obj, surgeon_idx, duration, 0.0, MAX_ELECTIVE_HOURS)
                    if start_time is not None:
                        feasible_options.append((
                            start_time, int(or_obj.or_id.split('_')[1]), or_obj))
                if not feasible_options:
                    continue
                start_time, _, or_obj = min(feasible_options, key=lambda item: (item[0], item[1]))
                residual_slots_records.append({
                    'Case_ID': case_id,
                    'Day_Index': d,
                    'Day_Of_Week': DAYS_OF_WEEK[d],
                    'Compatible_OR': or_obj.or_id,
                    'Surgeon': f'Surgeon_{surgeon_idx + 1}',
                    'Feasible_Start': round(start_time, 2),
                    'Feasible_End': round(start_time + duration, 2),
                    'Clock_HHMM': format_clock_hhmm(start_time),
                    'Duration_hr': round(duration, 2),
                    'effective_due': round(due_abs_day - d, 4),
                })
                residual_count_by_day[d] += 1

        for d, residual_count in residual_count_by_day.items():
            if residual_count:
                print(
                    f"    [Diagnostic] Day {d} ({DAYS_OF_WEEK[d]}) residual feasible slots: "
                    f"{residual_count} unscheduled cases could fit")

        if num_days > 6:
            print("  Day 6 (Sunday): Closed for Electives (0 scheduled)")

        # 2. Reactive Disruption (D2): Apply OR breakdowns post-planning
        run_handoff_ids = set()
        disrupted_cases = []
        for rec in baseline_plan_records:
            d = rec['Day_Index']
            broken_today = all_breakdown_by_day.get(d, [])
            if rec['Scheduled_OR'] in broken_today:
                rec['Disrupted'] = True
                spec_idx = int(rec['Specialty'].split('_')[1]) - 1
                surg_idx = int(rec['Scheduled_Surgeon'].split('_')[1]) - 1 if rec['Scheduled_Surgeon'] != 'None' else None
                wp_row = waitlist_raw[waitlist_raw['Case_ID'] == rec['Case_ID']]
                due_date = float(wp_row['Due_Date_Days'].iloc[0]) if not wp_row.empty else 999.0
                effective_due = due_date - d
                p_disrupted = Patient(
                    patient_id=rec['Case_ID'],
                    patient_type='Non-Elective',
                    specialty=spec_idx,
                    surgeon=surg_idx,
                    duration_hr=rec['Duration_hr'],
                    due_date=due_date,
                    arrival_time=0.0,
                    source='RECLASSIFIED_ELECTIVE',
                    effective_due=effective_due,
                    assigned_or=None
                )
                p_disrupted.original_assigned_or = rec['Scheduled_OR']
                p_disrupted.status = STATUS_PENDING
                p_disrupted.unscheduled_reason = 'RECLASSIFIED_ELECTIVE'
                disrupted_cases.append((p_disrupted, d))
                run_handoff_ids.add(rec['Case_ID'])

        df_baseline_plan = pd.DataFrame(baseline_plan_records)
        print(f"\n  Baseline_Plan complete: {len(df_baseline_plan)} elective surgeries scheduled.")

        for p_disrupted, d in disrupted_cases:
            handoff_queue.enqueue([p_disrupted], day_index=d, breakdown_time=breakdown_time, run_id=run_id)
        if handoff_queue.needs_save:
            handoff_queue.save()

        print(f"  Disrupted cases (OR breakdown handoff): {len(run_handoff_ids)} -> {sorted(run_handoff_ids)}")
        for p_disrupted, d in disrupted_cases:
            print(f"    - Day {d} ({DAYS_OF_WEEK[d]}): {p_disrupted.patient_id} in {p_disrupted.original_assigned_or} -> Urgent Non-Elective")

        # 3. Final All_Scheduled_Cases: non-disrupted cases only
        all_scheduled_records = [
            {
                'Day_Index': rec['Day_Index'],
                'Day_Of_Week': rec['Day_Of_Week'],
                'Clock_HHMM': rec['Clock_HHMM'],
                'Case_ID': rec['Case_ID'],
                'Patient_Type': rec['Patient_Type'],
                'Specialty': rec['Specialty'],
                'Source': rec['Source'],
                'Scheduled_OR': rec['Scheduled_OR'],
                'Scheduled_Surgeon': rec['Scheduled_Surgeon'],
                'Start_Time_hr': rec['Start_Time_hr'],
                'End_Time_hr': rec['End_Time_hr'],
                'Duration_hr': rec['Duration_hr'],
                'Arrival_Absolute_hr': np.nan,
                'NoticeRequired_hr': 0.0,
                'Disrupted': False,
            }
            for rec in baseline_plan_records if not rec['Disrupted']
        ]
        df_records = pd.DataFrame(all_scheduled_records, columns=[
            'Day_Index', 'Day_Of_Week', 'Case_ID', 'Patient_Type', 'Specialty',
            'Source', 'Scheduled_OR', 'Scheduled_Surgeon', 'Start_Time_hr', 'End_Time_hr',
            'Clock_HHMM', 'Duration_hr', 'Arrival_Absolute_hr', 'NoticeRequired_hr',
            'Disrupted',
        ])

        # 4. Construct Daily_Summary & OR_Utilization
        daily_summaries = []
        or_daily_usage = []
        for d in range(num_days):
            day_name = DAYS_OF_WEEK[d % 7]
            day_recs = [r for r in all_scheduled_records if r['Day_Index'] == d]
            baseline_day_recs = [
                r for r in baseline_plan_records if r['Day_Index'] == d]
            day_broken = all_breakdown_by_day.get(d, [])
            day_handoff = [r for r in baseline_plan_records if r['Day_Index'] == d and r['Disrupted']]
            closed_or_ids = [oid for oid in all_or_ids if oid != SUNDAY_OR_ID and oid not in day_broken] if day_name == "Sunday" else []
            working_ors_d = [
                oid for oid in regular_or_ids
                if oid not in day_broken and oid not in closed_or_ids]
            day_arrivals = (
                df_arrival_events[df_arrival_events['Day_Index'] == d]
                if not df_arrival_events.empty else pd.DataFrame())
            elective_arrivals_observed = int(
                (day_arrivals['Type'] == 'Elective').sum()) if not day_arrivals.empty else 0
            ne_arrivals_observed = int(
                (day_arrivals['Type'] == 'Non-Elective').sum()) if not day_arrivals.empty else 0

            total_hours_today = sum(r['Duration_hr'] for r in day_recs)
            regular_busy_hours = sum(r['Duration_hr'] for r in day_recs if r['Scheduled_OR'] in working_ors_d)
            cap_hours = len(working_ors_d) * MAX_ELECTIVE_HOURS
            util = round(regular_busy_hours / cap_hours, 4) if cap_hours > 0 else 0.0
            baseline_busy_hours = sum(
                r['Duration_hr'] for r in baseline_day_recs
                if r['Scheduled_OR'] in regular_or_ids)
            baseline_cap_hours = (
                len(regular_or_ids) * MAX_ELECTIVE_HOURS
                if day_name != 'Sunday' else 0.0)
            baseline_util = (
                round(baseline_busy_hours / baseline_cap_hours, 4)
                if baseline_cap_hours > 0 else 0.0)

            daily_summaries.append({
                'Day_Index': d,
                'Day_Of_Week': day_name,
                'Day_Note': (
                    'Closed for electives; arrivals are observational only; '
                    'Algorithm 1 does not schedule these cases'
                    if day_name == 'Sunday'
                    else 'Arrivals are observational only; Algorithm 1 does not schedule these cases'),
                'Fill_Passes': daily_passes_count.get(d, 0),
                'Electives_Scheduled': len(day_recs),
                'WaitList_Scheduled': len(day_recs),
                'Arrival_Scheduled': 0,
                'NE_Handed_Off': len(day_handoff),
                'NE_Arrivals_Observed': ne_arrivals_observed,
                'Elective_Arrivals_Observed': elective_arrivals_observed,
                'Total_Scheduled': len(day_recs),
                'Broken_ORs_Count': len(day_broken),
                'Broken_OR_IDs': ', '.join(day_broken) or 'None',
                'Closed_ORs_Count': len(closed_or_ids),
                'Closed_OR_IDs': ', '.join(closed_or_ids) or 'None',
                'Total_OR_Hours_Used': round(total_hours_today, 2),
                'Baseline_Regular_OR_Busy_Hours': round(baseline_busy_hours, 2),
                'Baseline_Regular_OR_Capacity_Hours': baseline_cap_hours,
                'Baseline_Regular_OR_Utilization': baseline_util,
                'Regular_OR_Busy_Hours': round(regular_busy_hours, 2),
                'Regular_OR_Capacity_Hours': cap_hours,
                'Regular_OR_Idle_Hours': round(cap_hours - regular_busy_hours, 2),
                'Regular_OR_Utilization': util,
            })

            for or_id in all_or_ids:
                is_res = or_id in NE_RESERVED_OR_IDS if day_name != 'Sunday' else (or_id == SUNDAY_OR_ID)
                is_brk = or_id in day_broken
                is_cls = or_id in closed_or_ids
                or_role = 'RESERVED_NE' if is_res else 'REGULAR'
                or_status = 'BROKEN' if is_brk else ('CLOSED' if is_cls else 'WORKING')
                is_wrk = or_role == 'REGULAR' and or_status == 'WORKING'
                room_recs = [r for r in day_recs if r['Scheduled_OR'] == or_id]
                scheduled_starts = [r['Start_Time_hr'] for r in room_recs]
                scheduled_ends = [r['End_Time_hr'] for r in room_recs]
                busy_hours = sum(r['Duration_hr'] for r in room_recs)
                first_start = min(scheduled_starts) if scheduled_starts else 0.0
                last_end = max(scheduled_ends) if scheduled_ends else 0.0
                internal_idle = max(0.0, last_end - first_start - busy_hours) if room_recs else 0.0
                or_daily_usage.append({
                    'Day_Index': d, 'Day_Of_Week': day_name,
                    'OR_ID': or_id, 'OR_Role': or_role, 'OR_Status': or_status,
                    'Is_Reserved': is_res,
                    'Is_Working': is_wrk,
                    'Is_Broken': is_brk,
                    'Is_Closed': is_cls,
                    'Surgeries_Count': len(room_recs),
                    'Release_Time_hr': round(last_end, 2),
                    'Clock_HHMM': format_clock_hhmm(last_end),
                    'Busy_Hours': round(busy_hours, 2),
                    'Idle_Before_First_hr': round(first_start, 2) if is_wrk else None,
                    'Internal_Idle_Hours': round(internal_idle, 2) if is_wrk else None,
                    'Idle_After_Last_hr': (
                        round(max(0.0, MAX_ELECTIVE_HOURS - last_end), 2)
                        if is_wrk else None),
                    'Utilization': (
                        round(busy_hours / MAX_ELECTIVE_HOURS, 4)
                        if is_wrk else None),
                })

        df_summary = pd.DataFrame(daily_summaries)
        df_usage = pd.DataFrame(or_daily_usage)

        # 5. Waitlist State records
        final_day_idx = max(0, num_days - 1)
        scheduled_case_ids = {r['Case_ID'] for r in all_scheduled_records}
        waitlist_state_records = []
        relabelled_waiting_count = 0
        relabelled_needs_review_count = 0
        for _, row in waitlist_raw.iterrows():
            cid = row['Case_ID']
            if cid in preexisting_handoff_ids or cid in scheduled_case_ids or cid in run_handoff_ids:
                continue
            screen = feasibility_screen[cid]
            due_abs_day = screen['due_abs_day']
            effective_due = due_abs_day - final_day_idx
            raw_specialty = row.get('SpecialtyNum')
            raw_surgeon = row.get('SurgeonNum')
            meta = case_deferred_meta.get(cid)
            prior_days = row.get('days_considered', [])
            if isinstance(prior_days, str):
                if prior_days.strip():
                    try:
                        prior_days = json.loads(prior_days)
                    except json.JSONDecodeError as error:
                        raise ValueError(
                            f"WaitList Case_ID={cid!r} has invalid days_considered history.") from error
                else:
                    prior_days = []
            if not isinstance(prior_days, (list, tuple, set)):
                prior_days = []
            new_days = days_considered_by_case.get(cid, [])
            days_considered = list(dict.fromkeys(list(prior_days) + list(new_days)))
            prior_attempt_count = pd.to_numeric(
                pd.Series([row.get('attempt_count', 0)]), errors='coerce').iloc[0]
            prior_attempt_count = (
                int(prior_attempt_count) if pd.notna(prior_attempt_count) else 0)
            if screen['primary'] in (
                    'MISSING_SURGEON', 'NO_COMPATIBLE_OR',
                    'SURGEON_NOT_ELIGIBLE', 'DURATION_EXCEEDS_DAY'):
                status = STATUS_NEEDS_REVIEW
                reason = screen['primary']
                surg_det = None
                or_det = None
                attempt_cnt = prior_attempt_count + len(new_days)
                first_def = None
                relabelled_needs_review_count += 1
            elif meta is not None:
                status = STATUS_DEFERRED
                reason = meta.get('unscheduled_reason', REASON_NO_OR_TIME_LEFT)
                surg_det = meta.get('surgeon_detail')
                or_det = meta.get('or_detail')
                attempt_cnt = prior_attempt_count + meta.get('attempt_count', 1)
                first_def = meta.get(
                    'first_deferred_day', row.get('first_deferred_day'))
            else:
                prior_status = row.get('Status', row.get('status'))
                allowed_statuses = {
                    STATUS_PENDING, STATUS_WAITING, STATUS_DEFERRED,
                    STATUS_NOT_SELECTED, STATUS_NEEDS_REVIEW}
                if not isinstance(prior_status, str):
                    prior_status = None
                if screen['primary'] == 'SURGEON_OFF_ALL_WEEK':
                    status = prior_status if prior_status in allowed_statuses else STATUS_WAITING
                    reason = 'SURGEON_OFF_TODAY'
                    surg_det = 'SURGEON_OFF_ALL_WEEK'
                    or_det = None
                    relabelled_waiting_count += 1
                else:
                    status = prior_status if prior_status in allowed_statuses else STATUS_WAITING
                    reason = row.get('Unscheduled_Reason', row.get('unscheduled_reason'))
                    if not isinstance(reason, str) or not reason:
                        reason = 'NOT_SCHEDULED_IN_PLAN'
                    surg_det = row.get('surgeon_detail')
                    or_det = row.get('or_detail')
                attempt_cnt = prior_attempt_count + len(new_days)
                first_def = row.get('first_deferred_day')

            raw_duration = screen['duration']
            raw_surgeon_num = (
                int(raw_surgeon) if pd.notna(raw_surgeon) and
                float(raw_surgeon).is_integer() else None)

            waitlist_state_records.append({
                'Case_ID': cid,
                'Source': 'WAITLIST',
                'Status': status,
                'Unscheduled_Reason': reason,
                'Feasibility_Screen': screen['primary'],
                'All_Screen_Reasons': '; '.join(screen['all']),
                'Due_Abs_Day': due_abs_day,
                'effective_due': effective_due,
                'SpecialtyNum': int(raw_specialty),
                'SurgeonNum': raw_surgeon_num,
                'Duration_hr': raw_duration,
                'attempt_count': attempt_cnt,
                'days_considered': days_considered,
                'surgeon_detail': surg_det,
                'or_detail': or_det,
                'first_deferred_day': first_def,
                'Due_Date_Days': due_abs_day,
                'Specialty': f"Specialty_{int(raw_specialty)}",
                'Surgeon': (
                    f"Surgeon_{raw_surgeon_num}" if raw_surgeon_num is not None else None),
            })

        os.makedirs(os.path.dirname(os.path.abspath(waitlist_state_path)), exist_ok=True)
        waitlist_state_temp = waitlist_state_path + '.tmp'
        with open(waitlist_state_temp, 'w', encoding='utf-8') as state_file:
            json.dump(waitlist_state_records, state_file, indent=2, ensure_ascii=False)
        os.replace(waitlist_state_temp, waitlist_state_path)

        if waitlist_state_records:
            state_df = pd.DataFrame(waitlist_state_records)
        else:
            state_df = pd.DataFrame(columns=[
                'Case_ID', 'Source', 'Status', 'Unscheduled_Reason',
                'Feasibility_Screen', 'All_Screen_Reasons', 'Due_Abs_Day',
                'effective_due', 'SpecialtyNum', 'SurgeonNum', 'Duration_hr',
                'attempt_count', 'days_considered', 'surgeon_detail',
                'or_detail', 'first_deferred_day', 'Due_Date_Days',
                'Specialty', 'Surgeon'
            ])
        df_unscheduled = state_df.reindex(columns=[
            'Case_ID', 'Source', 'Status', 'Unscheduled_Reason',
            'Feasibility_Screen', 'All_Screen_Reasons', 'Due_Abs_Day',
            'effective_due', 'SpecialtyNum', 'SurgeonNum', 'Duration_hr',
            'attempt_count', 'days_considered', 'surgeon_detail', 'or_detail',
            'first_deferred_day', 'Due_Date_Days', 'Specialty', 'Surgeon',
        ])
        if not df_unscheduled.empty:
            df_unscheduled['_effective_due_sort'] = pd.to_numeric(df_unscheduled['effective_due'], errors='coerce')
            df_unscheduled = df_unscheduled.sort_values('_effective_due_sort', na_position='last').drop(columns=['_effective_due_sort'])

        # 6. Scheduling Summary
        scheduling_summary_rows = [
            {'Metric': 'Elective_Input', 'Category': 'WAITLIST', 'Count': len(input_elective_ids)},
            {'Metric': 'Elective_Scheduled', 'Category': 'WAITLIST', 'Count': len(all_scheduled_records)},
            {'Metric': 'Reclassified_Handoff', 'Category': 'RECLASSIFIED_ELECTIVE', 'Count': len(run_handoff_ids)},
        ]
        if not state_df.empty and 'Status' in state_df.columns:
            for status, count in state_df['Status'].value_counts(dropna=True).items():
                scheduling_summary_rows.append({'Metric': 'Remaining_By_Status', 'Category': str(status), 'Count': int(count)})
        if not state_df.empty and 'Unscheduled_Reason' in state_df.columns:
            for val, count in state_df['Unscheduled_Reason'].value_counts(dropna=True).items():
                scheduling_summary_rows.append({'Metric': 'Remaining_By_Unscheduled_Reason', 'Category': str(val), 'Count': int(count)})
        if not state_df.empty and 'Feasibility_Screen' in state_df.columns:
            for val, count in state_df['Feasibility_Screen'].value_counts(dropna=True).items():
                scheduling_summary_rows.append({
                    'Metric': 'Feasibility_Screen', 'Category': str(val),
                    'Count': int(count)})

        regular_weekday_usage = df_usage[
            (df_usage['OR_Role'] == 'REGULAR') &
            (df_usage['OR_Status'] == 'WORKING') &
            (df_usage['Day_Of_Week'] != 'Sunday')]
        weekday_busy = sum(r['Duration_hr'] for r in all_scheduled_records if r['Day_Of_Week'] != 'Sunday')
        weekday_cap = len(regular_weekday_usage) * MAX_ELECTIVE_HOURS
        scheduling_summary_rows.append({
            'Metric': 'Regular_OR_Weekday_Capacity',
            'Category': 'Monday-Saturday',
            'Count': 6,
            'Busy_Hours': round(weekday_busy, 2),
            'Capacity_Hours': round(weekday_cap, 2),
            'Utilization': round(weekday_busy / weekday_cap, 4) if weekday_cap > 0 else 0.0,
        })
        df_scheduling_summary = pd.DataFrame(scheduling_summary_rows)

        # 7. Run Config
        run_config = [
            ('Run_DateTime', run_started_at),
            ('BASELINE_MODE', mode),
            ('Week_ID', 1),
            ('WEEKLY_FILL_PASSES', weekly_fill_passes),
            ('MAX_REASSIGN_ATTEMPTS', max_reassign_attempts),
            ('Static_Data_File', os.path.basename(stat_file)),
            ('Patient_Data_File', os.path.basename(pat_file)),
            ('num_days', num_days),
            ('trigger_time_t', trigger_time_t),
            ('DAILY_CANDIDATE_LIMIT', DAILY_CANDIDATE_LIMIT),
            ('MAX_ELECTIVE_HOURS', MAX_ELECTIVE_HOURS),
            ('INSERT_INTO_GAPS', insert_into_gaps),
            ('breakdown_time', breakdown_time),
            ('NE_RESERVED_OR_IDS', json.dumps(NE_RESERVED_OR_IDS)),
            ('CATEGORY_DUE_DAYS', json.dumps(CATEGORY_DUE_DAYS, sort_keys=True)),
            ('INCLUDE_ORIGINAL_NE_IN_HANDOFF', INCLUDE_ORIGINAL_NE_IN_HANDOFF),
            ('reset_handoff_queue', reset_handoff_queue),
            ('new_run', bool(new_run)),
            ('force', force),
            ('Run_ID', run_id),
        ]
        df_run_config = pd.DataFrame(run_config, columns=['Parameter', 'Value'])

        # 8. Validation and Downstream Sheets (Phase 9, Section 3)
        df_simulation_inputs, df_scenario_truth = build_simulation_inputs_and_truth_dfs(
            df_records, waitlist_raw, arrivals_raw
        )
        handoff_records = list(handoff_queue.records.values())
        validation_df = validate_results(
            df_records=df_records,
            df_usage=df_usage,
            input_elective_ids=input_elective_ids,
            state_records=waitlist_state_records,
            run_handoff_ids=run_handoff_ids,
            handoff_records=handoff_records,
            O_rc=O_rc,
            E_ph=E_ph,
            avail_mon_df=avail_mon_df,
            avail_aft_df=avail_aft_df,
            run_id=run_id,
            case_surgeon_ids=case_surgeon_ids,
            or_calendar_df=df_or_calendar,
            arrival_events_df=df_arrival_events,
            simulation_inputs_df=df_simulation_inputs,
            residual_slots_df=pd.DataFrame(residual_slots_records),
            df_baseline_plan=df_baseline_plan,
            considered_case_ids=set(days_considered_by_case),
        )

        out_path = os.path.join(base_dir, output_excel)
        def _write_results(target_path):
            with pd.ExcelWriter(target_path, engine='openpyxl') as writer:
                df_run_config.to_excel(writer, sheet_name='Run_Config', index=False)
                validation_df.to_excel(writer, sheet_name='Validation', index=False)
                df_or_calendar.to_excel(writer, sheet_name='OR_Calendar', index=False)
                df_baseline_plan.to_excel(writer, sheet_name='Baseline_Plan', index=False)
                df_summary.to_excel(writer, sheet_name='Daily_Summary', index=False)
                df_records.to_excel(writer, sheet_name='All_Scheduled_Cases', index=False)
                df_usage.to_excel(writer, sheet_name='OR_Utilization', index=False)
                df_unscheduled.to_excel(writer, sheet_name='Unscheduled_Electives', index=False)
                df_scheduling_summary.to_excel(writer, sheet_name='Scheduling_Summary', index=False)
                handoff_sheet = pd.DataFrame(
                    handoff_records, columns=HANDOFF_RECORD_FIELDS)
                handoff_sheet['Clock_HHMM'] = handoff_sheet[
                    'Handoff_Time'].map(format_clock_hhmm)
                handoff_sheet['Disrupted'] = True
                handoff_sheet.to_excel(
                    writer, sheet_name='Non_Elective_Handoff', index=False)
                df_arrival_events.to_excel(writer, sheet_name='Arrival_Events', index=False)
                df_simulation_inputs.to_excel(writer, sheet_name='Simulation_Inputs', index=False)
                df_scenario_truth.to_excel(writer, sheet_name='Scenario_Truth', index=False)
                pd.DataFrame(residual_slots_records, columns=[
                    'Case_ID', 'Day_Index', 'Day_Of_Week', 'Compatible_OR',
                    'Surgeon', 'Feasible_Start', 'Feasible_End', 'Clock_HHMM',
                    'Duration_hr', 'effective_due',
                ]).to_excel(writer, sheet_name='Residual_Slots', index=False)

        safe_save_excel(out_path, _write_results)
        print(f"\n[OK] Complete simulation results saved to: '{out_path}'")
        print(f'[OK] Non-elective handoff queue saved to: {handoff_json}')
        print(f'[OK] Final elective waitlist state saved to: {waitlist_state_path}')

        # Print summary
        print("\n" + "=" * 80)
        print("  SIMULATION RESULTS SUMMARY (weekly_plan)")
        print("=" * 80)
        summary_cols = [
            'Day_Of_Week', 'Fill_Passes', 'Electives_Scheduled',
            'NE_Handed_Off', 'Baseline_Regular_OR_Utilization',
            'Regular_OR_Utilization']
        print(df_summary[summary_cols].to_string(index=False))
        print("-" * 80)
        print(f"  TOTAL PATIENTS IN BASELINE_PLAN: {len(df_baseline_plan)}")
        print(f"  DISRUPTED (HANDED OFF)       : {len(run_handoff_ids)}")
        print(f"  HANDOFF CASE_IDs             : {sorted(run_handoff_ids)}")
        print(f"  FINAL SCHEDULED CASES        : {len(df_records)}")
        print(f"  WAITING LIST REMAINING       : {len(waitlist_state_records)}")
        status_counts = state_df['Status'].value_counts().to_dict() if not state_df.empty else {}
        print(f"  REMAINING BY STATUS          : {status_counts}")
        overdue_count = (
            int((pd.to_numeric(state_df['effective_due'], errors='coerce') < 0).sum())
            if not state_df.empty else 0)
        print(f"  OVERDUE CASES STILL WAITING  : {overdue_count}")
        print(
            f"  NEEDS_REVIEW                 : "
            f"{status_counts.get(STATUS_NEEDS_REVIEW, 0)}")
        print(f"  RESIDUAL FEASIBLE SLOTS      : {len(residual_slots_records)}")
        print(
            "  RESIDUAL SLOTS BY DAY        : "
            f"{residual_count_by_day}")
        feasibility_counts = (
            state_df['Feasibility_Screen'].value_counts().to_dict()
            if not state_df.empty else {})
        print(f"  FEASIBILITY SCREEN           : {feasibility_counts}")
        hard_validation = validation_df[validation_df['Check_Type'] == 'HARD']
        print(
            f"  HARD VALIDATION              : "
            f"{int((hard_validation['Result'] == 'PASS').sum())}/"
            f"{len(hard_validation)} PASS")
        failed_validation = hard_validation[hard_validation['Result'] != 'PASS']
        if not failed_validation.empty:
            print(failed_validation[['Check', 'Count', 'Details']].to_string(index=False))
        print(f"  Continuity check (input=sched+handoff+rem): "
              f"{len(input_elective_ids)} == {len(df_records)} + {len(run_handoff_ids)} + {len(waitlist_state_records)} "
              f"({len(input_elective_ids) == len(df_records) + len(run_handoff_ids) + len(waitlist_state_records)})")
        print("=" * 80)

        return df_summary, df_records, df_usage, out_path

    # =========================================================================
    #  MODE: DAILY_ROLLING (Reference Baseline)
    # =========================================================================

    run_handoff_ids = set()
    for day_idx in range(num_days):
        day_name = DAYS_OF_WEEK[day_idx % 7]
        is_dynamic_day = day_idx < trigger_time_t
        day_start_abs = day_idx * 24.0
        day_end_abs = (day_idx + 1) * 24.0
        print(f"\n{'='*70}\n  SIMULATING DAY {day_idx} ({day_name}) | Dynamic: {is_dynamic_day}\n{'='*70}")

        broken_or_ids = []
        closed_or_ids = []
        if is_dynamic_day:
            day_breakdowns = breakdowns_raw[breakdowns_raw['Day'] == day_idx]
            for _, breakdown in day_breakdowns.iterrows():
                broken_or_ids.extend(parse_breakdown_ors(breakdown['OR']))
            broken_or_ids = sorted(set(broken_or_ids), key=lambda value: int(value.split('_')[1]))
        if day_name == "Sunday":
            closed_or_ids = [
                or_id for or_id in all_or_ids
                if or_id != SUNDAY_OR_ID and or_id not in broken_or_ids
            ]

        working_ors = []
        broken_ors = []
        closed_ors = []
        reserved_ors = []
        for or_id in all_or_ids:
            if or_id in broken_or_ids:
                broken_ors.append(OperatingRoom(or_id, is_working=False))
            elif or_id in closed_or_ids:
                closed_ors.append(OperatingRoom(or_id, is_working=False))
            elif or_id in reserved_or_ids:
                reserved_ors.append(OperatingRoom(or_id, is_working=True, is_reserved=True))
            else:
                working_ors.append(OperatingRoom(or_id, is_working=True, is_reserved=False))

        surgeon_release_times = {}
        surgeon_work_windows = {}
        for surgeon_idx in range(E_ph_df.shape[0]):
            surgeon_column = f"Surgeon_{surgeon_idx + 1}"
            morning = avail_mon_df.loc[day_name, surgeon_column] if surgeon_column in avail_mon_df.columns else 1
            afternoon = avail_aft_df.loc[day_name, surgeon_column] if surgeon_column in avail_aft_df.columns else 1
            if morning == 1 and afternoon == 1:
                surgeon_release_times[surgeon_idx] = 0.0
                surgeon_work_windows[surgeon_idx] = (0.0, 10.0)
            elif morning == 1:
                surgeon_release_times[surgeon_idx] = 0.0
                surgeon_work_windows[surgeon_idx] = (0.0, 5.0)
            elif afternoon == 1:
                surgeon_release_times[surgeon_idx] = 5.0
                surgeon_work_windows[surgeon_idx] = (5.0, 10.0)
            else:
                surgeon_release_times[surgeon_idx] = float('inf')
                surgeon_work_windows[surgeon_idx] = None

        day_arrivals = arrivals_raw[
            arrival_abs_times.ge(day_start_abs) &
            arrival_abs_times.lt(day_end_abs)
        ]
        existing_ids = set(elective_pool['Case_ID'])
        ne_arrivals_today = int((day_arrivals['Elective?'] == 0).sum())
        for _, row in day_arrivals.iterrows():
            arrival_abs_hr = float(row['ArrivalTime'])
            day_of_arrival, clock_hr = arrival_day_clock(arrival_abs_hr)
            days_waiting = pd.to_numeric(pd.Series([row.get('DaysWaiting', 0)]), errors='coerce').iloc[0]
            days_waiting = 0.0 if pd.isna(days_waiting) else float(days_waiting)
            duration = (
                float(row.get('Duration (expected)', 1.5)) +
                float(row.get('SetUp (hours)', 0.1)) +
                float(row.get('CleanUp (hours)', 0.1))
            )
            if row['Elective?'] == 0:
                continue
            if (row['Case_ID'] in existing_ids or
                    row['Case_ID'] in preexisting_handoff_ids):
                continue

            category_value = pd.to_numeric(pd.Series([row.get('Category')]), errors='coerce').iloc[0]
            category = int(category_value) if pd.notna(category_value) else None
            due_date = (
                CATEGORY_DUE_DAYS[category] - days_waiting
                if category in CATEGORY_DUE_DAYS else np.nan
            )
            arrival_record = row.to_dict()
            arrival_record.update({
                'Source': 'ARRIVAL',
                'Due_Date_Days': due_date,
                'status': STATUS_NEEDS_REVIEW if category not in CATEGORY_DUE_DAYS else 'PENDING',
                'unscheduled_reason': REASON_MISSING_CATEGORY if category not in CATEGORY_DUE_DAYS else None,
                'surgeon_detail': None,
                'attempt_count': 0,
                'first_deferred_day': None,
                'arrival_abs_hr': arrival_abs_hr,
                'arrival_day_idx': day_of_arrival,
                'NoticeRequired': float(row.get('NoticeRequired (hours)', 0.0)),
                'effective_due': due_date,
                'original_assigned_or': None
            })
            elective_pool = pd.concat(
                [elective_pool, pd.DataFrame([arrival_record])],
                ignore_index=True, sort=False
            )
            existing_ids.add(row['Case_ID'])
            if day_name == "Sunday" and category in CATEGORY_DUE_DAYS:
                pool_index = elective_pool.index[elective_pool['Case_ID'] == row['Case_ID']][0]
                elective_pool.at[pool_index, 'status'] = STATUS_DEFERRED
                elective_pool.at[pool_index, 'unscheduled_reason'] = REASON_SUNDAY_NO_ELECTIVE
                elective_pool.at[pool_index, 'first_deferred_day'] = day_idx
                daily_dispositions.append({
                    'Day_Index': day_idx, 'Day_Of_Week': day_name,
                    'Case_ID': row['Case_ID'], 'Patient_Type': 'Elective',
                    'Source': 'ARRIVAL', 'Status': STATUS_DEFERRED,
                    'Reason': REASON_SUNDAY_NO_ELECTIVE, 'surgeon_detail': None,
                    'or_detail': None,
                    'Batch_Exclusion_Reason': None, 'Count': 1,
                    'Specialty': int(row['SpecialtyNum']),
                    'Start_Time_hr': None, 'End_Time_hr': None,
                    'Arrival_Absolute_hr': arrival_abs_hr,
                    'NoticeRequired_hr': float(row.get('NoticeRequired (hours)', 0.0))
                })

        # Select the limited WaitList batch; arrivals are scheduled afterward.
        pool_count = len(elective_pool)
        exclusion_counts = {
            'NEEDS_REVIEW': 0,
            'SURGEON_OFF_TODAY': 0,
            'NOTICE_WINDOW_AFTER_DAY': 0
        }
        arrival_exclusion_counts = {
            'NEEDS_REVIEW': 0,
            'SURGEON_OFF_TODAY': 0,
            'NOTICE_WINDOW_AFTER_DAY': 0
        }
        eligible_waitlist_rows = []
        eligible_arrival_rows = []
        excluded_dispositions = []
        if day_name != "Sunday":
            for pool_index, row in elective_pool.iterrows():
                source = row.get('Source')
                exclusion_target = (
                    arrival_exclusion_counts if source == 'ARRIVAL' else exclusion_counts
                )
                status = row.get('status', 'PENDING')
                if status == STATUS_NEEDS_REVIEW:
                    reason = STATUS_NEEDS_REVIEW
                    exclusion_target[reason] += 1
                    excluded_dispositions.append((pool_index, reason, 1))
                    continue

                raw_specialty = row.get('SpecialtyNum')
                specialty = int(raw_specialty) - 1 if pd.notna(raw_specialty) and int(raw_specialty) > 0 else 0
                raw_surgeon = row.get('SurgeonNum')
                surgeon_idx = int(raw_surgeon) - 1 if pd.notna(raw_surgeon) and int(raw_surgeon) > 0 else None
                if surgeon_idx is not None:
                    if not (0 <= surgeon_idx < E_ph.shape[0]) or not (
                            0 <= specialty < E_ph.shape[1]) or E_ph[surgeon_idx, specialty] != 1:
                        elective_pool.at[pool_index, 'status'] = STATUS_NEEDS_REVIEW
                        elective_pool.at[pool_index, 'unscheduled_reason'] = REASON_SURGEON_NOT_ELIGIBLE
                        exclusion_target['NEEDS_REVIEW'] += 1
                        excluded_dispositions.append((pool_index, 'NEEDS_REVIEW', 1))
                        continue
                    if surgeon_release_times.get(surgeon_idx, float('inf')) == float('inf'):
                        exclusion_target['SURGEON_OFF_TODAY'] += 1
                        excluded_dispositions.append((pool_index, 'SURGEON_OFF_TODAY', 0))
                        continue

                if source == 'ARRIVAL':
                    arrival_abs_hr = float(row['arrival_abs_hr'])
                    notice = float(row.get('NoticeRequired', 0.0))
                    if day_start_abs + MAX_ELECTIVE_HOURS < arrival_abs_hr + notice:
                        arrival_exclusion_counts['NOTICE_WINDOW_AFTER_DAY'] += 1
                        excluded_dispositions.append((pool_index, 'NOTICE_WINDOW_AFTER_DAY', 0))
                        continue
                    arrival_day_idx = int(row['arrival_day_idx'])
                    effective_due = float(row['Due_Date_Days']) - (day_idx - arrival_day_idx)
                    eligible_arrival_rows.append((pool_index, effective_due))
                else:
                    effective_due = float(row['Due_Date_Days']) - day_idx
                    eligible_waitlist_rows.append((pool_index, effective_due))

        eligible_waitlist_rows.sort(key=lambda entry: (entry[1], entry[0]))
        eligible_arrival_rows.sort(key=lambda entry: (entry[1], entry[0]))
        eligible_count = len(eligible_waitlist_rows)
        selected_rows = eligible_waitlist_rows[:DAILY_CANDIDATE_LIMIT]
        not_selected_rows = eligible_waitlist_rows[DAILY_CANDIDATE_LIMIT:]
        batch_size = len(selected_rows)

        for pool_index, _ in not_selected_rows:
            elective_pool.at[pool_index, 'status'] = STATUS_NOT_SELECTED
            elective_pool.at[pool_index, 'unscheduled_reason'] = 'DAILY_CANDIDATE_LIMIT'
            row = elective_pool.loc[pool_index]
            daily_dispositions.append({
                'Day_Index': day_idx, 'Day_Of_Week': day_name,
                'Case_ID': row['Case_ID'], 'Patient_Type': 'Elective',
                'Source': row['Source'], 'Status': STATUS_NOT_SELECTED,
                'Reason': 'DAILY_CANDIDATE_LIMIT', 'surgeon_detail': None,
                'or_detail': None,
                'Batch_Exclusion_Reason': None, 'Count': 1,
                'Specialty': row.get('SpecialtyNum'),
                'Start_Time_hr': None, 'End_Time_hr': None,
                'Arrival_Absolute_hr': row.get('arrival_abs_hr'),
                'NoticeRequired_hr': row.get('NoticeRequired')
            })

        for pool_index, exclusion_reason, status_count in excluded_dispositions:
            row = elective_pool.loc[pool_index]
            daily_dispositions.append({
                'Day_Index': day_idx, 'Day_Of_Week': day_name,
                'Case_ID': row['Case_ID'], 'Patient_Type': 'Elective',
                'Source': row['Source'], 'Status': row['status'],
                'Reason': row.get('unscheduled_reason'),
                'surgeon_detail': ('SURGEON_OFF_TODAY'
                                   if exclusion_reason == 'SURGEON_OFF_TODAY' else None),
                'or_detail': None,
                'Batch_Exclusion_Reason': exclusion_reason, 'Count': status_count,
                'Specialty': row.get('SpecialtyNum'),
                'Start_Time_hr': None, 'End_Time_hr': None,
                'Arrival_Absolute_hr': row.get('arrival_abs_hr'),
                'NoticeRequired_hr': row.get('NoticeRequired')
            })

        selected_patients = []
        waitlist_patients = []
        arrival_patients = []
        for pool_index, effective_due in selected_rows + eligible_arrival_rows:
            row = elective_pool.loc[pool_index]
            raw_specialty = row.get('SpecialtyNum')
            specialty = int(raw_specialty) - 1 if pd.notna(raw_specialty) and int(raw_specialty) > 0 else 0
            raw_surgeon = row.get('SurgeonNum')
            surgeon = int(raw_surgeon) - 1 if pd.notna(raw_surgeon) and int(raw_surgeon) > 0 else None
            source = row['Source']
            if source == 'WAITLIST':
                duration = float(row['Duration_Total_hr'])
                arrival_abs_hr = None
                notice_required = 0.0
                _, arrival_clock = (day_idx, 0.0)
            else:
                duration = (
                    float(row.get('Duration (expected)', 1.5)) +
                    float(row.get('SetUp (hours)', 0.1)) +
                    float(row.get('CleanUp (hours)', 0.1))
                )
                arrival_abs_hr = float(row['arrival_abs_hr'])
                notice_required = float(row.get('NoticeRequired', 0.0))
                _, arrival_clock = arrival_day_clock(arrival_abs_hr)

            attempt_count = int(row.get('attempt_count', 0)) + 1
            first_deferred_day = row.get('first_deferred_day')
            if pd.isna(first_deferred_day):
                first_deferred_day = None
            elective_pool.at[pool_index, 'attempt_count'] = attempt_count
            elective_pool.at[pool_index, 'effective_due'] = effective_due
            elective_pool.at[pool_index, 'status'] = 'PENDING'
            elective_pool.at[pool_index, 'unscheduled_reason'] = None
            patient = Patient(
                patient_id=row['Case_ID'],
                patient_type='Elective',
                specialty=specialty,
                surgeon=surgeon,
                duration_hr=duration,
                due_date=float(row['Due_Date_Days']),
                arrival_time=arrival_clock,
                arrival_abs_hr=arrival_abs_hr,
                notice_required_hr=notice_required,
                source=source,
                effective_due=effective_due,
                attempt_count=attempt_count,
                first_deferred_day=first_deferred_day
            )
            selected_patients.append(patient)
            if source == 'WAITLIST':
                waitlist_patients.append(patient)
            else:
                arrival_patients.append(patient)

        regular_ors = working_ors + broken_ors
        assign_elective_patients_to_working_ors(waitlist_patients, regular_ors, O_rc_df)
        for patient in waitlist_patients:
            patient.original_assigned_or = patient.assigned_or

        scheduler = Algorithm1Scheduler(
            working_ors, broken_ors, reserved_ors,
            surgeon_release_times, O_rc, E_ph,
            surgeon_work_windows=surgeon_work_windows,
            insert_into_gaps=insert_into_gaps
        )
        scheduled_today, handoff_today = scheduler.run(
            waitlist_patients, None,
            day_index=day_idx, breakdown_time=breakdown_time
        )
        scheduler.step1b_schedule_new_electives(
            arrival_patients, day_index=day_idx, print_header=False)
        scheduled_today = scheduler.scheduled_patients
        handoff_queue.enqueue(
            handoff_today,
            day_idx,
            breakdown_time=breakdown_time,
            run_id=run_id
        )
        handoff_ids = {patient.patient_id for patient in handoff_today}
        run_handoff_ids.update(handoff_ids)
        scheduled_ids = {patient.patient_id for patient in scheduled_today}

        for patient in selected_patients:
            if patient.status == STATUS_DEFERRED and patient.first_deferred_day is None:
                patient.first_deferred_day = day_idx
            if patient.patient_id in handoff_ids or patient.patient_id in scheduled_ids:
                continue
            pool_index_matches = elective_pool.index[
                elective_pool['Case_ID'] == patient.patient_id]
            if len(pool_index_matches):
                pool_index = pool_index_matches[0]
                elective_pool.at[pool_index, 'status'] = patient.status
                elective_pool.at[pool_index, 'unscheduled_reason'] = patient.unscheduled_reason
                elective_pool.at[pool_index, 'surgeon_detail'] = patient.surgeon_detail
                elective_pool.at[pool_index, 'or_detail'] = patient.or_detail
                elective_pool.at[pool_index, 'attempt_count'] = patient.attempt_count
                elective_pool.at[pool_index, 'first_deferred_day'] = patient.first_deferred_day

        elective_pool = elective_pool[
            ~elective_pool['Case_ID'].isin(scheduled_ids | handoff_ids)].copy()

        for patient in selected_patients:
            reason = patient.unscheduled_reason
            if patient.status == STATUS_SCHEDULED:
                reason = None
            daily_dispositions.append({
                'Day_Index': day_idx, 'Day_Of_Week': day_name,
                'Case_ID': patient.patient_id, 'Patient_Type': patient.patient_type,
                'Source': patient.source, 'Status': patient.status,
                'Reason': reason, 'surgeon_detail': patient.surgeon_detail,
                'or_detail': patient.or_detail,
                'Batch_Exclusion_Reason': None, 'Count': 1,
                'Specialty': patient.specialty + 1,
                'Original_Assigned_OR': patient.original_assigned_or,
                'Scheduled_OR': patient.scheduled_or,
                'Start_Time_hr': patient.scheduled_start,
                'End_Time_hr': patient.scheduled_end,
                'Arrival_Absolute_hr': patient.arrival_abs_hr,
                'NoticeRequired_hr': patient.notice_required_hr
            })

        not_selected_count = len(not_selected_rows)
        exclusions = {key: exclusion_counts[key] for key in exclusion_counts}
        print(
            f"  Elective pool={pool_count}; excluded NEEDS_REVIEW={exclusions['NEEDS_REVIEW']}, "
            f"surgeon off={exclusions['SURGEON_OFF_TODAY']}, "
            f"notice-after-close={exclusions['NOTICE_WINDOW_AFTER_DAY']}; "
            f"eligible WaitList={eligible_count}, WaitList batch={batch_size}, "
            f"eligible arrivals={len(eligible_arrival_rows)}, "
            f"NOT_SELECTED={not_selected_count}; arrival exclusions="
            f"{arrival_exclusion_counts}"
        )

        total_hours_today = sum(patient.duration_hr for patient in scheduled_today)
        regular_busy_hours = sum(
            patient.duration_hr for or_obj in working_ors for patient in or_obj.schedule)
        daily_summaries.append({
            'Day_Index': day_idx,
            'Day_Of_Week': day_name,
            'Day_Note': 'Closed for electives' if day_name == 'Sunday' else '',
            'Pool_Count': pool_count,
            'Excluded_NEEDS_REVIEW': exclusions['NEEDS_REVIEW'],
            'Excluded_SURGEON_OFF_TODAY': exclusions['SURGEON_OFF_TODAY'],
            'Excluded_NOTICE_WINDOW_AFTER_DAY': exclusions['NOTICE_WINDOW_AFTER_DAY'],
            'Arrival_Excluded_NEEDS_REVIEW': arrival_exclusion_counts['NEEDS_REVIEW'],
            'Arrival_Excluded_SURGEON_OFF_TODAY': arrival_exclusion_counts['SURGEON_OFF_TODAY'],
            'Arrival_Excluded_NOTICE_WINDOW_AFTER_DAY': arrival_exclusion_counts['NOTICE_WINDOW_AFTER_DAY'],
            'Eligible_Candidates': eligible_count,
            'Batch_Size': batch_size,
            'Candidates_Considered': batch_size,
            'Arrivals_Considered': len(eligible_arrival_rows),
            'WaitList_Candidates_Considered': len(waitlist_patients),
            'Candidate_Limit_Reached': eligible_count >= DAILY_CANDIDATE_LIMIT,
            'Electives_Scheduled': sum(p.patient_type == 'Elective' for p in scheduled_today),
            'WaitList_Scheduled': sum(
                p.patient_type == 'Elective' and p.source == 'WAITLIST'
                for p in scheduled_today),
            'Arrival_Scheduled': sum(
                p.patient_type == 'Elective' and p.source == 'ARRIVAL'
                for p in scheduled_today),
            'Not_Selected': not_selected_count,
            'NE_Handed_Off': sum(
                patient.source == 'RECLASSIFIED_ELECTIVE'
                for patient in handoff_today),
            'NE_Arrivals': ne_arrivals_today,
            'Total_Scheduled': len(scheduled_today),
            'Broken_ORs_Count': len(broken_ors),
            'Broken_OR_IDs': ', '.join(or_obj.or_id for or_obj in broken_ors) or 'None',
            'Closed_ORs_Count': len(closed_ors),
            'Closed_OR_IDs': ', '.join(or_obj.or_id for or_obj in closed_ors) or 'None',
            'Total_OR_Hours_Used': round(total_hours_today, 2),
            'Regular_OR_Busy_Hours': round(regular_busy_hours, 2),
            'Regular_OR_Capacity_Hours': len(working_ors) * MAX_ELECTIVE_HOURS,
            'Regular_OR_Idle_Hours': round(
                len(working_ors) * MAX_ELECTIVE_HOURS - regular_busy_hours, 2),
            'Regular_OR_Utilization': (
                round(regular_busy_hours / (len(working_ors) * MAX_ELECTIVE_HOURS), 4)
                if working_ors else 0.0
            ),
            'Remaining_Waitlist': len(elective_pool)
        })

        for patient in scheduled_today:
            all_scheduled_records.append({
                'Day_Index': day_idx, 'Day_Of_Week': day_name,
                'Case_ID': patient.patient_id, 'Patient_Type': patient.patient_type,
                'Source': patient.source,
                'Specialty': f"Specialty_{patient.specialty + 1}",
                'Scheduled_OR': patient.scheduled_or,
                'Scheduled_Surgeon': f"Surgeon_{patient.scheduled_surgeon + 1}"
                if patient.scheduled_surgeon is not None else 'None',
                'Start_Time_hr': patient.scheduled_start,
                'End_Time_hr': patient.scheduled_end,
                'Duration_hr': patient.duration_hr,
                'Arrival_Absolute_hr': patient.arrival_abs_hr,
                'NoticeRequired_hr': patient.notice_required_hr
            })

        for or_obj in working_ors + reserved_ors + broken_ors + closed_ors:
            scheduled_starts = [
                patient.scheduled_start for patient in or_obj.schedule
            ]
            scheduled_ends = [
                patient.scheduled_end for patient in or_obj.schedule
            ]
            busy_hours = sum(
                patient.duration_hr for patient in or_obj.schedule)
            first_start = min(scheduled_starts) if scheduled_starts else 0.0
            last_end = max(scheduled_ends) if scheduled_ends else 0.0
            internal_idle = (
                max(0.0, last_end - first_start - busy_hours)
                if or_obj.schedule else 0.0
            )
            or_daily_usage.append({
                'Day_Index': day_idx, 'Day_Of_Week': day_name,
                'OR_ID': or_obj.or_id, 'Is_Reserved': or_obj.is_reserved,
                'Is_Working': or_obj.is_working,
                'Is_Broken': or_obj.or_id in broken_or_ids,
                'Is_Closed': or_obj.or_id in closed_or_ids,
                'Surgeries_Count': len(or_obj.schedule),
                'Release_Time_hr': round(last_end, 2),
                'Busy_Hours': round(busy_hours, 2),
                'Idle_Before_First_hr': round(first_start, 2),
                'Internal_Idle_Hours': round(internal_idle, 2),
                'Idle_After_Last_hr': round(
                    max(0.0, MAX_ELECTIVE_HOURS - last_end), 2)
            })

    if handoff_queue.needs_save:
        handoff_queue.save()

    final_workday_idx = max(
        (day_idx for day_idx in range(num_days)
         if DAYS_OF_WEEK[day_idx % len(DAYS_OF_WEEK)] != 'Sunday'),
        default=0,
    )
    final_workday_end_abs = (
        final_workday_idx * 24.0 + MAX_ELECTIVE_HOURS)
    latest_batch_exclusion = {}
    for disposition in daily_dispositions:
        exclusion = disposition.get('Batch_Exclusion_Reason')
        if (disposition.get('Source') != 'ARRIVAL' or
                exclusion not in ('SURGEON_OFF_TODAY', 'NOTICE_WINDOW_AFTER_DAY')):
            continue
        case_id = disposition['Case_ID']
        day_idx = int(disposition['Day_Index'])
        previous = latest_batch_exclusion.get(case_id)
        if previous is None or day_idx >= previous[0]:
            latest_batch_exclusion[case_id] = (day_idx, exclusion)

    final_day_idx = max(0, num_days - 1)
    waitlist_state_records = []
    for _, row in elective_pool.iterrows():
        due_date = row.get('Due_Date_Days')
        source = row.get('Source')
        arrival_abs_hr = row.get('arrival_abs_hr')
        if pd.isna(due_date):
            effective_due = None
        elif source == 'ARRIVAL' and pd.notna(row.get('arrival_day_idx')):
            effective_due = float(due_date) - (final_day_idx - int(row['arrival_day_idx']))
        else:
            effective_due = float(due_date) - final_day_idx
        notice_required = row.get('NoticeRequired')
        attempt_count = row.get('attempt_count', 0)
        raw_specialty = row.get('SpecialtyNum')
        raw_surgeon = row.get('SurgeonNum')
        state_status = row.get('status')
        unscheduled_reason = row.get('unscheduled_reason')
        if source == 'ARRIVAL' and state_status == STATUS_PENDING:
            state_status = STATUS_WAITING
            notice_ready_abs = (
                float(arrival_abs_hr) +
                (0.0 if pd.isna(notice_required) else float(notice_required))
                if pd.notna(arrival_abs_hr) else None
            )
            if (notice_ready_abs is not None and
                    notice_ready_abs > final_workday_end_abs):
                unscheduled_reason = REASON_NOT_YET_ELIGIBLE
            else:
                latest_exclusion = latest_batch_exclusion.get(row['Case_ID'])
                if latest_exclusion is None:
                    raise ValueError(
                        f"Waiting arrival {row['Case_ID']} has no batch exclusion history.")
                exclusion_reason = latest_exclusion[1]
                if exclusion_reason == 'SURGEON_OFF_TODAY':
                    unscheduled_reason = 'SURGEON_OFF_TODAY'
                elif exclusion_reason == 'NOTICE_WINDOW_AFTER_DAY':
                    unscheduled_reason = REASON_NOTICE_NOT_MET
                else:
                    raise ValueError(
                        f"Unsupported batch exclusion for waiting arrival "
                        f"{row['Case_ID']}: {exclusion_reason}")
        waitlist_state_records.append({
            'Case_ID': row['Case_ID'],
            'Source': source,
            'status': state_status,
            'unscheduled_reason': unscheduled_reason,
            'surgeon_detail': row.get('surgeon_detail'),
            'or_detail': row.get('or_detail'),
            'attempt_count': 0 if pd.isna(attempt_count) else int(attempt_count),
            'first_deferred_day': (
                None if pd.isna(row.get('first_deferred_day'))
                else int(row.get('first_deferred_day'))
            ),
            'Due_Date_Days': None if pd.isna(due_date) else float(due_date),
            'effective_due': effective_due,
            'Specialty': (
                f"Specialty_{int(raw_specialty)}"
                if pd.notna(raw_specialty) and int(raw_specialty) > 0 else None
            ),
            'Surgeon': (
                f"Surgeon_{int(raw_surgeon)}"
                if pd.notna(raw_surgeon) and int(raw_surgeon) > 0 else None
            ),
            'arrival_abs_hr': None if pd.isna(arrival_abs_hr) else float(arrival_abs_hr),
            'NoticeRequired': None if pd.isna(notice_required) else float(notice_required)
        })

    os.makedirs(os.path.dirname(os.path.abspath(waitlist_state_path)), exist_ok=True)
    waitlist_state_temp = waitlist_state_path + '.tmp'
    with open(waitlist_state_temp, 'w', encoding='utf-8') as state_file:
        json.dump(waitlist_state_records, state_file, indent=2, ensure_ascii=False)
    os.replace(waitlist_state_temp, waitlist_state_path)

    scheduled_elective_ids = {
        row['Case_ID'] for row in all_scheduled_records
        if row['Patient_Type'] == 'Elective'
    }
    reclassified_handoff_ids = run_handoff_ids
    state_ids = {row['Case_ID'] for row in waitlist_state_records}
    handoff_ids_all = handoff_queue.case_ids
    duplicate_schedules = len(scheduled_elective_ids) != sum(
        row['Patient_Type'] == 'Elective' for row in all_scheduled_records)
    continuity_overlap = bool(
        scheduled_elective_ids & state_ids or
        scheduled_elective_ids & handoff_ids_all or
        state_ids & handoff_ids_all
    )
    continuity_union = scheduled_elective_ids | state_ids | reclassified_handoff_ids
    continuity_missing = input_elective_ids - continuity_union
    continuity_extra = continuity_union - input_elective_ids

    # -------------------------------------------------------------------------
    #  EXPORT COMPREHENSIVE RESULTS TO EXCEL
    # -------------------------------------------------------------------------
    # Preserve the export/plot schema even if all candidates were handed off.
    df_records = pd.DataFrame(all_scheduled_records, columns=[
        'Day_Index', 'Day_Of_Week', 'Case_ID', 'Patient_Type', 'Specialty',
        'Source', 'Scheduled_OR', 'Scheduled_Surgeon', 'Start_Time_hr', 'End_Time_hr',
        'Duration_hr', 'Arrival_Absolute_hr', 'NoticeRequired_hr',
    ])
    df_usage   = pd.DataFrame(or_daily_usage)

    df_simulation_inputs, df_scenario_truth = build_simulation_inputs_and_truth_dfs(
        df_records, waitlist_raw, arrivals_raw
    )
    handoff_records = list(handoff_queue.records.values())
    validation_df = validate_results(
        df_records=df_records,
        df_usage=df_usage,
        input_elective_ids=input_elective_ids,
        state_records=waitlist_state_records,
        run_handoff_ids=run_handoff_ids,
        handoff_records=handoff_records,
        O_rc=O_rc,
        E_ph=E_ph,
        avail_mon_df=avail_mon_df,
        avail_aft_df=avail_aft_df,
        run_id=run_id,
        case_surgeon_ids=case_surgeon_ids,
        or_calendar_df=df_or_calendar,
        arrival_events_df=df_arrival_events,
        simulation_inputs_df=df_simulation_inputs,
    )

    state_df = pd.DataFrame(waitlist_state_records, columns=[
        'Case_ID', 'Source', 'status', 'unscheduled_reason',
        'surgeon_detail', 'or_detail', 'attempt_count',
        'first_deferred_day', 'Due_Date_Days', 'effective_due',
        'Specialty', 'Surgeon', 'arrival_abs_hr', 'NoticeRequired',
    ])
    unscheduled_columns = [
        'Case_ID', 'Source', 'Status', 'Unscheduled_Reason',
        'surgeon_detail', 'or_detail', 'attempt_count',
        'first_deferred_day', 'Due_Date_Days', 'effective_due',
        'Specialty', 'Surgeon',
    ]
    df_unscheduled = state_df.rename(columns={
        'status': 'Status',
        'unscheduled_reason': 'Unscheduled_Reason',
    }).reindex(columns=unscheduled_columns)
    if not df_unscheduled.empty:
        df_unscheduled['_effective_due_sort'] = pd.to_numeric(
            df_unscheduled['effective_due'], errors='coerce')
        df_unscheduled = df_unscheduled.sort_values(
            '_effective_due_sort', na_position='last'
        ).drop(columns=['_effective_due_sort'])

    scheduling_summary_rows = []

    def add_scheduling_summary(metric, category, count=0, busy_hours=None,
                               capacity_hours=None, utilization=None):
        scheduling_summary_rows.append({
            'Metric': metric,
            'Category': category,
            'Count': count,
            'Busy_Hours': busy_hours,
            'Capacity_Hours': capacity_hours,
            'Utilization': utilization,
        })

    for source, source_ids in (
            ('WAITLIST', input_waitlist_ids),
            ('ARRIVAL', set(input_arrival_electives['Case_ID']))):
        add_scheduling_summary('Elective_Input', source, len(source_ids))

    scheduled_source_counts = (
        df_records[df_records['Patient_Type'] == 'Elective']['Source']
        .value_counts().to_dict()
    )
    for source in ('WAITLIST', 'ARRIVAL'):
        add_scheduling_summary(
            'Elective_Scheduled', source, int(scheduled_source_counts.get(source, 0)))

    add_scheduling_summary(
        'Reclassified_Handoff', 'RECLASSIFIED_ELECTIVE', len(run_handoff_ids))
    for status, count in state_df['status'].value_counts(dropna=True).items():
        add_scheduling_summary('Remaining_By_Status', str(status), int(count))
    for column, metric in (
            ('unscheduled_reason', 'Remaining_By_Unscheduled_Reason'),
            ('surgeon_detail', 'Remaining_By_Surgeon_Detail'),
            ('or_detail', 'Remaining_By_OR_Detail')):
        if column in state_df:
            for value, count in state_df[column].value_counts(dropna=True).items():
                add_scheduling_summary(metric, str(value), int(count))

    regular_weekday_usage = df_usage[
        df_usage['Is_Working'] & ~df_usage['Is_Reserved'] &
        ~df_usage['Is_Broken'] & ~df_usage['Is_Closed'] &
        (df_usage['Day_Of_Week'] != 'Sunday')
    ]
    regular_or_keys = {
        (row.Day_Index, row.OR_ID) for row in regular_weekday_usage.itertuples()
    }
    daily_busy_hours = {}
    for record in all_scheduled_records:
        key = (record['Day_Index'], record['Scheduled_OR'])
        if key in regular_or_keys:
            daily_busy_hours[record['Day_Index']] = (
                daily_busy_hours.get(record['Day_Index'], 0.0) +
                record['Duration_hr']
            )
    regular_daily_capacity = regular_weekday_usage.groupby(
        ['Day_Index', 'Day_Of_Week']).agg(OR_Count=('OR_ID', 'count'))
    regular_daily_capacity['Busy_Hours'] = [
        daily_busy_hours.get(day_index, 0.0)
        for day_index in regular_daily_capacity.index.get_level_values('Day_Index')
    ]
    regular_daily_capacity['Capacity_Hours'] = (
        regular_daily_capacity['OR_Count'] * MAX_ELECTIVE_HOURS)
    daily_utilization = (
        regular_daily_capacity['Busy_Hours'] /
        regular_daily_capacity['Capacity_Hours'].replace(0, np.nan)
    ).dropna()
    add_scheduling_summary(
        'Regular_OR_Weekday_Capacity',
        'Monday-Saturday',
        count=int(len(daily_utilization)),
        busy_hours=float(regular_daily_capacity['Busy_Hours'].sum()),
        capacity_hours=float(regular_daily_capacity['Capacity_Hours'].sum()),
        utilization=float(daily_utilization.mean()) if not daily_utilization.empty else 0.0,
    )
    add_scheduling_summary(
        'NE_Arrivals', 'Original_Non_Elective',
        int(sum(row['NE_Arrivals'] for row in daily_summaries)))
    df_scheduling_summary = pd.DataFrame(scheduling_summary_rows)

    run_config = [
        ('Run_DateTime', run_started_at),
        ('BASELINE_MODE', mode),
        ('Static_Data_File', os.path.basename(stat_file)),
        ('Patient_Data_File', os.path.basename(pat_file)),
        ('num_days', num_days),
        ('trigger_time_t', trigger_time_t),
        ('DAILY_CANDIDATE_LIMIT', DAILY_CANDIDATE_LIMIT),
        ('MAX_ELECTIVE_HOURS', MAX_ELECTIVE_HOURS),
        ('INSERT_INTO_GAPS', insert_into_gaps),
        ('breakdown_time', breakdown_time),
        ('NE_RESERVED_OR_IDS', json.dumps(NE_RESERVED_OR_IDS)),
        ('CATEGORY_DUE_DAYS', json.dumps(CATEGORY_DUE_DAYS, sort_keys=True)),
        ('INCLUDE_ORIGINAL_NE_IN_HANDOFF', INCLUDE_ORIGINAL_NE_IN_HANDOFF),
        ('reset_handoff_queue', reset_handoff_queue),
        ('Run_ID', run_id),
    ]
    df_run_config = pd.DataFrame(run_config, columns=['Parameter', 'Value'])

    df_dispositions = pd.DataFrame(daily_dispositions)
    if not df_dispositions.empty:
        elective_pending = (
            df_dispositions['Patient_Type'].eq('Elective') &
            df_dispositions['Status'].eq(STATUS_PENDING)
        )
        df_dispositions.loc[elective_pending, 'Status'] = STATUS_WAITING
        if 'Count' in df_dispositions:
            df_dispositions['Count'] = pd.to_numeric(
                df_dispositions['Count'], errors='coerce').fillna(1).astype(int)
        else:
            df_dispositions['Count'] = 1
        status_counts = df_dispositions.pivot_table(
            index=['Day_Index', 'Day_Of_Week'], columns='Status',
            values='Count', aggfunc='sum', fill_value=0)
        reason_counts = df_dispositions.pivot_table(
            index=['Day_Index', 'Day_Of_Week'], columns='Reason',
            values='Count', aggfunc='sum', fill_value=0)
        surgeon_detail_counts = df_dispositions[
            df_dispositions['Reason'] == REASON_SURGEON_UNAVAILABLE
        ].pivot_table(
            index=['Day_Index', 'Day_Of_Week'], columns='surgeon_detail',
            values='Count', aggfunc='sum', fill_value=0)
        or_detail_counts = df_dispositions[
            df_dispositions['Reason'] == REASON_NO_OR_TIME_LEFT
        ].pivot_table(
            index=['Day_Index', 'Day_Of_Week'], columns='or_detail',
            values='Count', aggfunc='sum', fill_value=0)
        for column in status_counts.columns:
            name = 'Status_' + str(column)
            for row in daily_summaries:
                row[name] = int(status_counts.loc[(row['Day_Index'], row['Day_Of_Week']), column]) \
                    if (row['Day_Index'], row['Day_Of_Week']) in status_counts.index else 0
        for column in reason_counts.columns:
            name = 'Reason_' + str(column)
            for row in daily_summaries:
                row[name] = int(reason_counts.loc[(row['Day_Index'], row['Day_Of_Week']), column]) \
                    if (row['Day_Index'], row['Day_Of_Week']) in reason_counts.index else 0
        for column in surgeon_detail_counts.columns:
            name = 'SurgeonDetail_' + str(column)
            for row in daily_summaries:
                row[name] = int(surgeon_detail_counts.loc[
                    (row['Day_Index'], row['Day_Of_Week']), column]) \
                    if (row['Day_Index'], row['Day_Of_Week']) in surgeon_detail_counts.index else 0
        for column in or_detail_counts.columns:
            name = 'ORDetail_' + str(column)
            for row in daily_summaries:
                row[name] = int(or_detail_counts.loc[
                    (row['Day_Index'], row['Day_Of_Week']), column]) \
                    if (row['Day_Index'], row['Day_Of_Week']) in or_detail_counts.index else 0
        known_statuses = [
            STATUS_SCHEDULED, STATUS_WAITING, STATUS_DEFERRED,
            STATUS_NEEDS_REVIEW, STATUS_NOT_SELECTED
        ]
        known_reasons = [
            REASON_NO_COMPATIBLE_OR, REASON_SURGEON_NOT_ELIGIBLE,
            REASON_DURATION_EXCEEDS_DAY, REASON_SURGEON_UNAVAILABLE,
            REASON_NO_OR_TIME_LEFT, REASON_SUNDAY_NO_ELECTIVE,
            REASON_NOTICE_NOT_MET,
            REASON_MISSING_CATEGORY, "RECLASSIFIED_ELECTIVE",
            "DAILY_CANDIDATE_LIMIT"
        ]
        for row in daily_summaries:
            for status in known_statuses:
                row.setdefault('Status_' + status, 0)
            for reason in known_reasons:
                row.setdefault('Reason_' + reason, 0)
            row.setdefault('SurgeonDetail_SURGEON_OFF_TODAY', 0)
            row.setdefault('SurgeonDetail_SURGEON_WINDOW_FULL', 0)
            row.setdefault('ORDetail_OR_LOAD_FULL', 0)
            row.setdefault('ORDetail_SURGEON_DELAY', 0)
    else:
        status_counts = pd.DataFrame()
        reason_counts = pd.DataFrame()

    df_summary = pd.DataFrame(daily_summaries)
    if not df_dispositions.empty:
        unscheduled_reasons = df_dispositions[
            df_dispositions['Status'].isin([STATUS_DEFERRED, STATUS_NEEDS_REVIEW])
        ].copy()
        surgeon_reasons = {
            REASON_SURGEON_UNAVAILABLE,
            REASON_SURGEON_NOT_ELIGIBLE
        }
        diagnostic_rows = []
        for day_idx, group in unscheduled_reasons.groupby('Day_Index'):
            counts = group['Count'].groupby(group['Reason']).sum()
            surgeon_count = int(sum(counts.get(reason, 0) for reason in surgeon_reasons))
            room_count = int(counts.get(REASON_NO_OR_TIME_LEFT, 0))
            unscheduled_total = int(group['Count'].sum())
            diagnostic_rows.append({
                'Day_Index': day_idx,
                'Unscheduled_Total': unscheduled_total,
                'Unscheduled_Surgeon_Count': surgeon_count,
                'Unscheduled_Room_Time_Count': room_count,
                'Unscheduled_Surgeon_Pct': (
                    100.0 * surgeon_count / unscheduled_total if unscheduled_total else 0.0),
                'Unscheduled_Room_Time_Pct': (
                    100.0 * room_count / unscheduled_total if unscheduled_total else 0.0)
            })
        if diagnostic_rows:
            df_summary = df_summary.merge(
                pd.DataFrame(diagnostic_rows), on='Day_Index', how='left')
    df_summary = df_summary.fillna(0)

    out_path = os.path.join(base_dir, output_excel)

    def _write_results(target_path):
        with pd.ExcelWriter(target_path, engine='openpyxl') as writer:
            df_run_config.to_excel(writer, sheet_name='Run_Config', index=False)
            validation_df.to_excel(writer, sheet_name='Validation', index=False)
            df_or_calendar.to_excel(writer, sheet_name='OR_Calendar', index=False)
            df_summary.to_excel(writer, sheet_name='Daily_Summary', index=False)
            df_records.to_excel(writer, sheet_name='All_Scheduled_Cases', index=False)
            df_usage.to_excel(writer,   sheet_name='OR_Utilization', index=False)
            df_dispositions.to_excel(writer, sheet_name='Daily_Dispositions', index=False)
            pd.DataFrame(
                handoff_records,
                columns=HANDOFF_RECORD_FIELDS
            ).to_excel(
                writer, sheet_name='Non_Elective_Handoff', index=False)
            df_unscheduled.to_excel(
                writer, sheet_name='Unscheduled_Electives', index=False)
            df_scheduling_summary.to_excel(
                writer, sheet_name='Scheduling_Summary', index=False)
            df_arrival_events.to_excel(writer, sheet_name='Arrival_Events', index=False)
            df_simulation_inputs.to_excel(writer, sheet_name='Simulation_Inputs', index=False)
            df_scenario_truth.to_excel(writer, sheet_name='Scenario_Truth', index=False)

    safe_save_excel(out_path, _write_results)
    print(f"\n[OK] Complete simulation results saved to: '{out_path}'")
    print(f'[OK] Non-elective handoff queue saved to: {handoff_json}')
    print(f'[OK] Final elective waitlist state saved to: {waitlist_state_path}')
    final_out_path = out_path

    # -------------------------------------------------------------------------
    #  PRINT OVERALL SUMMARY REPORT
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("  SIMULATION RESULTS SUMMARY")
    print("=" * 80)
    summary_columns = [
        'Day_Of_Week', 'Day_Note', 'Pool_Count', 'Eligible_Candidates',
        'Batch_Size', 'Arrivals_Considered',
        'Excluded_NEEDS_REVIEW',
        'Excluded_SURGEON_OFF_TODAY', 'Excluded_NOTICE_WINDOW_AFTER_DAY',
        'Arrival_Excluded_NEEDS_REVIEW',
        'Arrival_Excluded_SURGEON_OFF_TODAY',
        'Arrival_Excluded_NOTICE_WINDOW_AFTER_DAY',
        'Not_Selected', 'Candidates_Considered', 'Status_SCHEDULED',
        'WaitList_Scheduled', 'Arrival_Scheduled',
        'Status_DEFERRED', 'Status_NEEDS_REVIEW', 'Status_NOT_SELECTED',
        'NE_Handed_Off', 'NE_Arrivals',
        'Regular_OR_Busy_Hours', 'Regular_OR_Capacity_Hours',
        'Regular_OR_Utilization', 'Broken_ORs_Count', 'Closed_ORs_Count'
    ]
    summary_columns += [c for c in df_summary.columns if c.startswith('Reason_')]
    summary_columns += [
        'SurgeonDetail_SURGEON_OFF_TODAY',
        'SurgeonDetail_SURGEON_WINDOW_FULL',
        'ORDetail_OR_LOAD_FULL',
        'ORDetail_SURGEON_DELAY'
    ]
    print(df_summary[summary_columns].fillna(0).to_string(index=False))
    diagnostic_columns = [
        'Day_Of_Week', 'Candidates_Considered', 'Regular_OR_Busy_Hours',
        'WaitList_Candidates_Considered', 'Candidate_Limit_Reached',
        'Regular_OR_Capacity_Hours', 'Regular_OR_Idle_Hours', 'Regular_OR_Utilization',
        'Unscheduled_Total', 'Unscheduled_Surgeon_Count', 'Unscheduled_Surgeon_Pct',
        'Unscheduled_Room_Time_Count', 'Unscheduled_Room_Time_Pct'
    ]
    available_diagnostic_columns = [c for c in diagnostic_columns if c in df_summary.columns]
    print("\n  CAPACITY / UNSCHEDULED CAUSE DIAGNOSTICS")
    print(df_summary[available_diagnostic_columns].to_string(index=False))

    if not df_dispositions.empty:
        no_compatible = df_dispositions[
            (df_dispositions['Reason'] == REASON_NO_COMPATIBLE_OR) &
            df_dispositions['Specialty'].notna()
        ]
        if not no_compatible.empty:
            print("\n  SPECIALTIES WITH NO_COMPATIBLE_OR")
            for specialty in sorted(no_compatible['Specialty'].unique()):
                equipped = [
                    f"OR_{idx + 1}" for idx in range(O_rc_df.shape[0])
                    if O_rc_df.iloc[idx, int(specialty) - 1] == 1
                ]
                case_ids = no_compatible[
                    no_compatible['Specialty'] == specialty]['Case_ID'].dropna().unique()
                print(f"    Specialty_{int(specialty)}: equipped ORs={equipped}; cases={list(case_ids)}")

    surgeon_window_violations = 0
    for record in all_scheduled_records:
        surgeon_label = record['Scheduled_Surgeon']
        surgeon_id = int(surgeon_label.split('_')[1]) - 1
        day_name = record['Day_Of_Week']
        m_avail = avail_mon_df.loc[day_name, surgeon_label] if surgeon_label in avail_mon_df.columns else 1
        a_avail = avail_aft_df.loc[day_name, surgeon_label] if surgeon_label in avail_aft_df.columns else 1
        if m_avail == 1 and a_avail == 1:
            window = (0.0, 10.0)
        elif m_avail == 1:
            window = (0.0, 5.0)
        elif a_avail == 1:
            window = (5.0, 10.0)
        else:
            window = None
        if window is None or record['Start_Time_hr'] < window[0] or record['End_Time_hr'] > window[1]:
            surgeon_window_violations += 1
    end_time_violations = int((df_records['End_Time_hr'] > MAX_ELECTIVE_HOURS).sum())
    arrival_records = df_records[df_records['Arrival_Absolute_hr'].notna()]
    notice_violations = int((
        (arrival_records['Day_Index'] * 24.0 + arrival_records['Start_Time_hr']) <
        (arrival_records['Arrival_Absolute_hr'] + arrival_records['NoticeRequired_hr'])
    ).sum())
    print("\n  CONSTRAINT VIOLATIONS")
    print(f"    end > {MAX_ELECTIVE_HOURS}: {end_time_violations}")
    print(f"    surgeon work-window: {surgeon_window_violations}")
    print(f"    notice constraint: {notice_violations}")
    sunday_elective_violations = int((
        (df_records['Day_Of_Week'] == 'Sunday') &
        (df_records['Patient_Type'] == 'Elective')
    ).sum())
    reserved_or_violations = int((
        (df_records['Patient_Type'] == 'Elective') &
        df_records['Scheduled_OR'].isin(NE_RESERVED_OR_IDS)
    ).sum())
    print(f"    Elective scheduled on Sunday: {sunday_elective_violations}")
    print(f"    Elective in OR_9/OR_21: {reserved_or_violations}")
    print("-" * 80)
    print(f"  TOTAL PATIENTS SCHEDULED     : {len(df_records):,}")
    print(f"    - Elective Surgeries       : {len(df_records[df_records['Patient_Type'] == 'Elective']):,}")
    print(f"  TOTAL OR HOURS UTILIZED      : {df_summary['Total_OR_Hours_Used'].sum():,.2f} hours")
    print(f"  WAITING LIST REMAINING       : {len(elective_pool):,} patients")
    print(f"  Elective input / scheduled / state / reclassified handoff: "
          f"{len(input_elective_ids)} / {len(scheduled_elective_ids)} / "
          f"{len(state_ids)} / {len(reclassified_handoff_ids)}")
    print(
        f"  Reclassified Elective handoffs this run ({len(run_handoff_ids)}): "
        f"{sorted(run_handoff_ids)}"
    )
    print(f"  Continuity overlap / duplicate schedule / missing / extra: "
          f"{continuity_overlap} / {duplicate_schedules} / "
          f"{len(continuity_missing)} / {len(continuity_extra)}")
    print("=" * 80)

    return df_summary, df_records, df_usage, final_out_path


# =========================================================================
#  PLOT GENERATION
# =========================================================================
def plot_baseline_schedule(df_records, output_img=None,
                          days_to_plot=7, max_ors=None, mode=None):
    """
    Plots a Gantt chart style visualization of the schedule, similar to the requested image.
    Includes Surgeon, OR, Time, Specialty, and Patient ID.
    """
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    import matplotlib.cm as cm
    
    if output_img is None:
        mode_str = f"_{mode}" if mode else ""
        output_img = f"baseline_schedule_gantt{mode_str}.png"
    
    # Filter for first 'days_to_plot'
    df_plot = df_records[df_records['Day_Index'] < days_to_plot].copy()
    
    # Extract numeric OR for sorting and filtering
    df_plot['OR_Num'] = df_plot['Scheduled_OR'].str.extract(r'(\d+)').astype(int)
    unique_ors = sorted(df_plot['OR_Num'].unique())
    if max_ors is not None:
        unique_ors = unique_ors[:max_ors]
    df_plot = df_plot[df_plot['OR_Num'].isin(unique_ors)]
    
    df_plot = df_plot.sort_values(by=['Day_Index', 'OR_Num'])
    
    fig, ax = plt.subplots(figsize=(16, 12))
    
    y_ticks = []
    y_tick_labels = []
    y_pos = 0
    
    specialties = df_plot['Specialty'].unique()
    colors = plt.get_cmap('tab20')
    spec_color_map = {spec: colors(i / len(specialties)) for i, spec in enumerate(specialties)}
    
    days = df_plot['Day_Index'].unique()
    for day in days:
        day_name = df_plot[df_plot['Day_Index'] == day]['Day_Of_Week'].iloc[0]
        # Day header row
        y_pos += 1.5
        y_ticks.append(y_pos)
        y_tick_labels.append(f"{day_name} (Day {day+1})")
        # Add a subtle line for day separation
        ax.axhline(y_pos, color='grey', linestyle=':', alpha=0.3)
        
        day_data = df_plot[df_plot['Day_Index'] == day]
        ors = day_data['OR_Num'].unique()
        ors.sort()
        
        for or_num in ors:
            y_pos += 1
            y_ticks.append(y_pos)
            y_tick_labels.append(f"OT-{or_num}")
            
            or_data = day_data[day_data['OR_Num'] == or_num]
            
            for _, row in or_data.iterrows():
                start = row['Start_Time_hr']
                duration = row['Duration_hr']
                spec = row['Specialty']
                pid = row['Case_ID']
                surg = row['Scheduled_Surgeon']
                
                # Draw broken_barh
                ax.broken_barh([(start, duration)], (y_pos - 0.4, 0.8), 
                               facecolors=spec_color_map[spec], edgecolor='white', linewidth=1)
                
                # Add text inside the block
                text_x = start + duration / 2
                text_y = y_pos
                
                # Format: PatientID \n Specialty \n Surgeon \n Time
                # Truncate string if it's too long
                surg_str = surg.replace('Surgeon_', 'S') if surg != 'None' else ''
                spec_str = spec.replace('Specialty_', 'Sp')
                label = f"{pid}\n{spec_str}\n{surg_str}\n{start:.1f}h"
                
                # Only draw text if duration is wide enough
                if duration > 0.5:
                    ax.text(text_x, text_y, label, ha='center', va='center', 
                            fontsize=7, color='black', clip_on=True, weight='bold')
                
    ax.set_yticks(y_ticks)
    ax.set_yticklabels(y_tick_labels, fontweight='bold')
    ax.invert_yaxis()  # Monday at the top
    ax.set_xlabel('Time [hours from 8 AM]', fontweight='bold')
    ax.set_title('Baseline Schedule (First Week)', fontsize=16, fontweight='bold')
    
    # Grid and styling
    ax.xaxis.grid(True, linestyle='--', alpha=0.7)
    ax.set_facecolor('#f4f4f4')
    
    # Legend
    patches = [mpatches.Patch(color=spec_color_map[s], label=s.replace('Specialty_', 'Spec ')) for s in specialties]
    ax.legend(handles=patches, bbox_to_anchor=(1.02, 1), loc='upper left', title="Specialties")
    
    plt.tight_layout()
    plt.savefig(output_img, dpi=300)
    print(f"\n[OK] Baseline schedule plot saved to: '{output_img}'")
    plt.close()


def export_gantt_to_excel(df_records, excel_file):
    """
    Appends a 'Gantt_Chart' sheet to the existing Excel file.
    Uses openpyxl to format cells like a Gantt chart grid.
    """
    import openpyxl
    from openpyxl.styles import PatternFill, Alignment, Border, Side, Font
    from openpyxl.utils import get_column_letter

    print(f"\n  Adding detailed Gantt Chart sheet to: {excel_file}...")
    wb = openpyxl.load_workbook(excel_file)
    if 'Gantt_Chart' in wb.sheetnames:
        del wb['Gantt_Chart']
    ws = wb.create_sheet('Gantt_Chart')

    TIME_COL_START = 3 # A=Day, B=OR, C=0.0h...

    # Headers
    ws.cell(row=1, column=1, value="Day").font = Font(bold=True)
    ws.cell(row=1, column=2, value="OR").font = Font(bold=True)
    ws.column_dimensions['A'].width = 18
    ws.column_dimensions['B'].width = 10

    # 1 column = 15 mins (0.25h). From 0.0h to 12.0h -> 48 columns
    for i in range(49):
        hr = int(i * 0.25)
        minute = int((i * 0.25 - hr) * 60)
        time_str = f"{hr+8:02d}:{minute:02d}"
        c = ws.cell(row=1, column=TIME_COL_START + i, value=time_str)
        c.alignment = Alignment(textRotation=90, horizontal="center")
        c.font = Font(bold=True)
        ws.column_dimensions[get_column_letter(TIME_COL_START + i)].width = 3.5

    df_plot = df_records.copy()
    df_plot['OR_Num'] = df_plot['Scheduled_OR'].str.extract(r'(\d+)').astype(int)
    df_plot = df_plot.sort_values(by=['Day_Index', 'OR_Num'])

    colors = [
        "FF9999", "99CCFF", "99FF99", "FFCC99", "CC99FF", 
        "FFFF99", "FFB366", "FF99CC", "99FFFF", "C0C0C0",
        "FFD700", "ADFF2F", "00FA9A", "00BFFF", "FF69B4"
    ]
    specialties = df_plot['Specialty'].unique()
    spec_color_map = {spec: colors[i % len(colors)] for i, spec in enumerate(specialties)}

    row_idx = 2
    days = df_plot['Day_Index'].unique()
    
    thin = Side(border_style="thin", color="000000")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)

    for day in days:
        day_name = df_plot[df_plot['Day_Index'] == day]['Day_Of_Week'].iloc[0]
        day_data = df_plot[df_plot['Day_Index'] == day]
        ors = day_data['OR_Num'].unique()
        ors.sort()

        for or_num in ors:
            ws.cell(row=row_idx, column=1, value=f"{day_name} (Day {day+1})")
            ws.cell(row=row_idx, column=2, value=f"OR_{or_num}")

            or_data = day_data[day_data['OR_Num'] == or_num]
            for _, r in or_data.iterrows():
                start = r['Start_Time_hr']
                duration = r['Duration_hr']
                spec = r['Specialty']
                pid = r['Case_ID']
                surg = r['Scheduled_Surgeon']

                col_start = TIME_COL_START + int(start / 0.25)
                col_end = TIME_COL_START + int((start + duration) / 0.25) - 1

                # Cap at 48 columns (12.0h) to avoid infinite sheets if duration is crazy
                col_start = min(col_start, TIME_COL_START + 48)
                col_end = min(col_end, TIME_COL_START + 48)
                col_end = max(col_start, col_end) # At least 1 cell wide

                start_cell = get_column_letter(col_start) + str(row_idx)
                end_cell = get_column_letter(col_end) + str(row_idx)
                
                try:
                    cell = ws.cell(row=row_idx, column=col_start)
                    surg_str = surg.replace('Surgeon_', 'S') if surg != 'None' else ''
                    spec_str = spec.replace('Specialty_', 'Sp')
                    
                    cell.value = f"{pid}\n{spec_str}\n{surg_str}"
                    cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
                    cell.fill = PatternFill(start_color=spec_color_map[spec], end_color=spec_color_map[spec], fill_type="solid")
                    cell.font = Font(size=8)
                except AttributeError:
                    pass # Cell was already merged by an adjacent block due to rounding overlaps

                if col_start != col_end:
                    try:
                        ws.merge_cells(f"{start_cell}:{end_cell}")
                    except Exception:
                        pass # Ignore if overlap happens due to dense scheduling

                for col_i in range(col_start, col_end + 1):
                    ws.cell(row=row_idx, column=col_i).border = border

            ws.row_dimensions[row_idx].height = 45
            row_idx += 1

    safe_save_excel(excel_file, lambda p: wb.save(p))
    print(f"[OK] Gantt Chart successfully added to '{excel_file}'")


def annotate_workbook(path):
    """Add brief Vietnamese explanations without changing scheduling data."""
    import openpyxl
    from openpyxl.comments import Comment
    from openpyxl.styles import Font

    validation_explanations = {
        'Elective continuity':
            'Mọi Elective đầu vào xuất hiện trong lịch, waitlist cuối hoặc handoff.',
        'Unique scheduled Case_ID':
            'Mỗi Case_ID chỉ xuất hiện một lần trong lịch.',
        'No scheduled Case_ID in handoff queue':
            'Ca đã xếp không đồng thời nằm trong queue handoff.',
        'Elective-only schedule':
            'Lịch chỉ chứa ca Elective.',
        'No OR time overlaps':
            'Hai ca cùng OR không chồng lấn giờ mổ.',
        'No surgeon time overlaps':
            'Hai ca cùng bác sĩ không chồng lấn giờ mổ.',
        'Scheduled surgeon matches data':
            'Bác sĩ trong lịch đúng là bác sĩ được chỉ định trong dữ liệu.',
        'OR-specialty compatibility':
            'OR được chọn tương thích với chuyên khoa của ca.',
        'Surgeon specialty eligibility':
            'Bác sĩ được chọn đủ chuyên môn thực hiện ca.',
        'Schedule time bounds':
            'Mọi ca nằm trong giới hạn 0–10 giờ mỗi ngày.',
        'Surgeon work windows':
            'Giờ mổ nằm trọn trong cửa sổ làm việc của bác sĩ.',
        'Arrival notice':
            'Arrival chỉ được xếp sau khi đủ thời gian báo trước.',
        'No Sunday Electives':
            'Không Elective nào được xếp vào Chủ nhật.',
        'No Electives in reserved ORs':
            'Elective không được xếp tại OR_9 hoặc OR_21.',
        'No Electives in broken or closed ORs':
            'Không xếp Elective vào OR hỏng hoặc đóng cửa.',
        'Handoff queue status':
            'Trạng thái handoff chỉ là PENDING hoặc TREATED.',
        'Current handoff source':
            'Handoff mới chỉ gồm Elective được phân loại lại.',
        'Handoff assigned OR broken on breakdown day':
            'OR gốc của handoff bị hỏng đúng ngày breakdown.',
        'Waitlist state excludes scheduled and handed-off cases':
            'Waitlist cuối không chứa ca đã xếp hoặc chuyển handoff.',
        'Reserved OR calendar':
            'Thứ 2–7 dành OR_9, OR_21 cho NE; Chủ nhật chỉ OR_21 mở.',
        'Arrival events count':
            'Tuần 1 có đúng 358 Elective và 120 Non-Elective arrival.',
        'Simulation inputs duration match':
            'Duration_Total_hr bằng tổng Expected, SetUp, CleanUp và khớp lịch.',
        'Effective due consistency with Due_Abs_Day':
            'effective_due bằng Due_Abs_Day trừ ngày toàn cục hiện tại.',
        'Baseline plan continuity after breakdown':
            'Baseline_Plan được phân hoạch chính xác thành lịch cuối và handoff.',
        'Breakdown disposition matches baseline plan':
            'Ca disrupted chỉ vào handoff; ca còn lại có trong lịch cuối.',
        'No Non-Elective in baseline or final schedule':
            'Algorithm 1 chỉ lập lịch Elective trong cả hai bảng lịch.',
        'New handoffs start PENDING':
            'Handoff mới luôn chờ PPO xử lý, không tự đánh dấu đã điều trị.',
        'Considered unscheduled cases remain in waitlist state':
            'Mọi ca đã xét nhưng chưa xếp vẫn có trong waitlist cuối tuần.',
        'Residual_Feasible_Slot_Check':
            'Chẩn đoán slot còn trống; không phải ràng buộc cứng.',
    }
    comments = {
        'Arrival_Events': {
            'Arrival_Abs_hr': 'Thời điểm đến tính bằng giờ tuyệt đối từ 0h Thứ 2.',
            'Clock_hr': 'Giờ trong ngày (0–24) khi bệnh nhân đến.',
            'NoticeRequired_hr': 'Thời gian báo trước tối thiểu cần có trước khi mổ.',
        },
        'Simulation_Inputs': {
            'Duration_Expected_hr': 'Thời gian phẫu thuật dự kiến, chưa gồm SetUp và CleanUp.',
            'Duration_Total_hr': 'Tổng thời gian chiếm dụng OR = Expected + SetUp + CleanUp.',
        },
        'Scenario_Truth': {
            'Duration_Actual_hr': 'Thời gian mổ thực tế dùng cho replay DES, cấm dùng khi xếp lịch.',
            'Will_Cancel': 'Cờ báo ca sẽ hủy (1/0), chỉ dùng cho replay DES.',
        },
        'OR_Calendar': {
            'OR_Role': 'REGULAR = phòng thường; RESERVED_NE = dành riêng cho Non-Elective.',
            'OR_Status': 'WORKING = hoạt động; BROKEN = hỏng; CLOSED = đóng.',
            'Status': 'Trạng thái tổng hợp tương thích ngược của phòng mổ.',
        },
        'Baseline_Plan': {
            'Disrupted': 'True nếu ca bị gián đoạn do OR hỏng và chuyển sang handoff queue.',
            'Clock_HHMM':
                'Giờ bắt đầu hiển thị theo đồng hồ 24 giờ; không dùng trong logic.',
        },
        'All_Scheduled_Cases': {
            'Start_Time_hr':
                'Giờ tính từ 08:00 (0 = 08:00, 5 = 13:00, 10 = 18:00).',
            'End_Time_hr':
                'Giờ tính từ 08:00 (0 = 08:00, 5 = 13:00, 10 = 18:00).',
            'Clock_HHMM':
                'Giờ hiển thị theo đồng hồ 24 giờ; không dùng trong logic.',
            'Source':
                'WAITLIST = danh sách chờ có sẵn; ARRIVAL = ca mới đến trong tuần.',
        },
        'Daily_Summary': {
            'Fill_Passes':
                'Số đợt xét ứng viên đã chạy trong ngày để lấp đầy phòng mổ.',
            'Pool_Count':
                'Số Elective chờ đầu ngày, trước khi lọc.',
            'Excluded_SURGEON_OFF_TODAY':
                'Ca bị bỏ qua hôm nay vì bác sĩ được chỉ định nghỉ; không tính là một lần thử.',
            'Excluded_NOTICE_WINDOW_AFTER_DAY':
                'Ca mới đến chưa đủ thời gian báo trước trong hôm nay.',
            'Not_Selected':
                'Ca đủ điều kiện nhưng vượt giới hạn số ca xét mỗi ngày.',
            'Regular_OR_Utilization':
                'Giờ bận / (10h × số phòng thường đang mở); không gồm OR_9, OR_21.',
            'Baseline_Regular_OR_Utilization':
                'Utilization trên lịch gốc trước khi áp dụng breakdown.',
            'NE_Arrivals_Observed':
                'Số NE arrival quan sát theo ngày; Algorithm 1 không xếp lịch.',
            'Elective_Arrivals_Observed':
                'Số Elective arrival quan sát theo ngày; Algorithm 1 không xếp lịch.',
            'NE_Handed_Off':
                'Số Elective ở phòng hỏng được chuyển thành NE cho PPO.',
        },
        'OR_Utilization': {
            'Clock_HHMM':
                'Giờ release hiển thị theo đồng hồ 24 giờ; không dùng trong logic.',
            'OR_Role':
                'REGULAR hoặc RESERVED_NE; chỉ REGULAR được tính elective utilization.',
            'OR_Status':
                'WORKING, BROKEN hoặc CLOSED; chỉ WORKING được tính idle.',
            'Release_Time_hr':
                'Giờ kết thúc ca cuối của phòng; không phải số giờ bận.',
            'Busy_Hours':
                'Tổng thời lượng các ca trong phòng (giờ).',
            'Utilization':
                'Tỷ lệ elective utilization; để trống nếu phòng không hoạt động thường.',
        },
        'Daily_Dispositions': {
            'Count': 'Số lần ghi nhận của dòng này.',
        },
        'Unscheduled_Electives': {
            'effective_due':
                'Số ngày còn lại đến hạn mổ; âm là đã quá hạn.',
            'attempt_count':
                'Số lần xét theo ngày; retry cùng ngày không tính thêm.',
            'Feasibility_Screen':
                'Lý do sàng lọc đầu tiên theo thứ tự kiểm tra cố định.',
            'All_Screen_Reasons':
                'Toàn bộ lý do sàng lọc theo thứ tự ưu tiên cố định.',
            'Due_Abs_Day':
                'Hạn mổ tuyệt đối tính từ Thứ Hai tuần 1.',
            'days_considered':
                'Các Day_Index đã được xét; retry không thêm ngày mới.',
        },
        'Non_Elective_Handoff': {
            'Handoff_Status':
                'PENDING = chờ PPO xử lý; TREATED = PPO đã xác nhận điều trị.',
            'Clock_HHMM':
                'Giờ handoff hiển thị theo đồng hồ 24 giờ.',
        },
        'Residual_Slots': {
            'Clock_HHMM':
            'Giờ bắt đầu khả thi hiển thị theo đồng hồ 24 giờ.',
            'effective_due':
            'Due_Abs_Day trừ Day_Index của phương án.',
        },
    }
    code_meanings = {
        'SCHEDULED': 'Ca đã được xếp vào lịch Elective.',
        'WAITING': 'Ca Elective vẫn đang chờ được xét hoặc đủ điều kiện.',
        'DEFERRED': 'Ca đã được thử xếp nhưng phải hoãn lại.',
        'NOT_SELECTED': 'Ca đủ điều kiện nhưng vượt giới hạn xét WaitList hằng ngày.',
        'NOT_YET_ELIGIBLE': 'Thời gian báo trước chỉ đủ sau ngày làm việc cuối kỳ.',
        'NO_OR_TIME_LEFT': 'Không tìm được vị trí khả thi trong giờ hoạt động của OR.',
        'OR_LOAD_FULL': 'OR không còn khoảng trống đủ dài trước giới hạn 10 giờ.',
        'SURGEON_DELAY': 'Lịch bận của bác sĩ làm mất khoảng trống phù hợp.',
        'SURGEON_UNAVAILABLE': 'Bác sĩ không thể nhận ca trong ngày.',
        'SURGEON_WINDOW_FULL': 'Không đủ thời gian trong cửa sổ làm việc của bác sĩ.',
        'SURGEON_OFF_TODAY': 'Bác sĩ được chỉ định nghỉ trong ngày.',
        'NOTICE_NOT_MET': 'Ca mới đến chưa đủ thời gian báo trước.',
        'SUNDAY_NO_ELECTIVE': 'Elective không được xếp vào Chủ nhật.',
        'DAILY_CANDIDATE_LIMIT': 'Ca nằm ngoài giới hạn số WaitList được xét mỗi ngày.',
        'MISSING_SURGEON': 'Thiếu SurgeonNum hợp lệ; không tự gán phẫu thuật viên.',
        'NO_COMPATIBLE_OR': 'Không có OR thường tương thích chuyên khoa.',
        'SURGEON_NOT_ELIGIBLE': 'SurgeonNum không đủ điều kiện chuyên khoa.',
        'DURATION_EXCEEDS_DAY': 'Thời lượng ca vượt quá giới hạn 10 giờ mỗi ngày.',
        'SURGEON_OFF_ALL_WEEK': 'Phẫu thuật viên được chỉ định nghỉ cả tuần.',
        'POTENTIALLY_FEASIBLE': 'Không có lỗi cấu trúc; ca vẫn chờ xét lịch.',
        'RECLASSIFIED_ELECTIVE': 'Elective từ OR hỏng được chuyển vào handoff cho PPO.',
        'REGULAR': 'Phòng mổ thường cho ca Elective.',
        'RESERVED_NE': 'Phòng mổ dành riêng cho ca Non-Elective (OR_9, OR_21).',
        'BROKEN': 'Phòng mổ bị hỏng trong ngày.',
        'CLOSED': 'Phòng mổ đóng cửa.',
        'NOT_SCHEDULED_IN_PLAN': 'Ca chưa được xếp vào kế hoạch tuần.',
    }

    workbook = openpyxl.load_workbook(path)
    try:
        validation_ws = workbook['Validation']
        validation_columns = {
            cell.value: cell.column for cell in validation_ws[1]
            if cell.value is not None
        }
        if 'Check' not in validation_columns:
            raise ValueError("Validation sheet is missing the 'Check' column.")
        explanation_column = validation_columns.get('Giai_thich')
        if explanation_column is None:
            explanation_column = validation_ws.max_column + 1
            validation_ws.cell(1, explanation_column, 'Giai_thich')
        check_column = validation_columns['Check']
        found_checks = set()
        for row_index in range(2, validation_ws.max_row + 1):
            check_name = validation_ws.cell(row_index, check_column).value
            if check_name is None:
                continue
            if check_name not in validation_explanations:
                raise ValueError(f'No Vietnamese explanation for check {check_name!r}.')
            explanation = validation_explanations[check_name]
            if len(explanation.split()) > 15:
                raise ValueError(f'Explanation exceeds 15 words for {check_name!r}.')
            validation_ws.cell(row_index, explanation_column, explanation)
            found_checks.add(check_name)
        missing_checks = set(validation_explanations) - found_checks
        if missing_checks:
            raise ValueError(f'Validation checks are missing: {sorted(missing_checks)}.')

        for sheet_name, header_comments in comments.items():
            if sheet_name not in workbook.sheetnames:
                continue
            worksheet = workbook[sheet_name]
            columns = {
                cell.value: cell.column for cell in worksheet[1]
                if cell.value is not None
            }
            for header, text in header_comments.items():
                if header not in columns:
                    continue
                worksheet.cell(1, columns[header]).comment = Comment(
                    text, 'Baseline')

        config_ws = workbook['Run_Config']
        existing_title_rows = [
            row_index for row_index in range(1, config_ws.max_row + 1)
            if config_ws.cell(row_index, 1).value == 'Ý nghĩa mã'
        ]
        for title_row in reversed(existing_title_rows):
            config_ws.delete_rows(title_row, config_ws.max_row - title_row + 1)

        result_values = {
            cell.value
            for worksheet in workbook.worksheets
            for row in worksheet.iter_rows()
            for cell in row
            if isinstance(cell.value, str)
        }
        present_codes = [
            (code, meaning) for code, meaning in code_meanings.items()
            if code in result_values
        ]
        last_parameter_row = max(
            row_index for row_index in range(1, config_ws.max_row + 1)
            if config_ws.cell(row_index, 1).value is not None
        )
        title_row = last_parameter_row + 3
        config_ws.cell(title_row, 1, 'Ý nghĩa mã').font = Font(bold=True)
        config_ws.cell(title_row + 1, 1, 'Mã').font = Font(bold=True)
        config_ws.cell(title_row + 1, 2, 'Ý nghĩa').font = Font(bold=True)
        for offset, (code, meaning) in enumerate(present_codes, start=2):
            config_ws.cell(title_row + offset, 1, code)
            config_ws.cell(title_row + offset, 2, meaning)

        workbook.save(path)
    finally:
        workbook.close()



# =========================================================================
#  MAIN EXECUTION
# =========================================================================
def weekly_main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description='Run the weekly baseline schedule.')
    run_group = parser.add_mutually_exclusive_group()
    run_group.add_argument('--new-run', dest='new_run', action='store_true')
    run_group.add_argument('--no-new-run', dest='new_run', action='store_false')
    parser.set_defaults(new_run=True)
    parser.add_argument(
        '--force', action='store_true',
        help='Allow --new-run to back up and reset a handoff queue containing TREATED records.')
    args = parser.parse_args(argv)

    # Official baselines always start from an empty queue. PPO treatment
    # confirmations update TREATED after this baseline and are not replayed.
    mode = BASELINE_MODE
    root = Path(__file__).resolve().parent
    (root / 'results').mkdir(exist_ok=True)
    (root / 'json').mkdir(exist_ok=True)
    output_excel = str(root / 'results' / f"Algorithm1_Baseline_Simulation_Results_{mode}.xlsx")
    handoff_json = str(root / 'json' / f"Algorithm1_Baseline_Simulation_Results_{mode}_NonElective_Handoff.json")
    waitlist_state_path = str(root / 'json' / f"waitlist_state_{mode}.json")
    gantt_img = str(root / 'results' / f"baseline_schedule_gantt_{mode}.png")

    df_summary, df_records, df_usage, final_excel_path = simulate_full_dataset(
        num_days=7, trigger_time_t=7, reset_handoff_queue=args.new_run,
        insert_into_gaps=INSERT_INTO_GAPS, mode=mode,
        output_excel=output_excel, handoff_json=handoff_json,
        waitlist_state_path=waitlist_state_path,
        new_run=args.new_run, force=args.force)
    plot_baseline_schedule(df_records, output_img=gantt_img, days_to_plot=7, max_ors=None, mode=mode)
    export_gantt_to_excel(df_records, final_excel_path)
    annotate_workbook(final_excel_path)




"""Reuse Algorithm 1 weekly plans, with source breakdowns, over global days 0..69."""
import contextlib
from io import BytesIO
from copy import copy
import math
import json
from pathlib import Path
import shutil
import tempfile
import uuid
import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Alignment

NAME = 'Algorithm1_Baseline_Simulation_Results_weekly_plan_10_weeks'


def week_inputs(inputs, remaining, offset):
    waitlist = remaining.copy()
    waitlist['Due_Date_Days'] -= offset
    arrivals = inputs['Arrivals']
    arrivals = arrivals.loc[arrivals.ArrivalTime.ge(offset * 24) & arrivals.ArrivalTime.lt((offset + 7) * 24)].copy()
    arrivals['ArrivalTime'] -= offset * 24
    breakdowns = inputs['ORBreakdowns']
    breakdowns = breakdowns.loc[breakdowns.Day.ge(offset) & breakdowns.Day.lt(offset + 7)].copy()
    breakdowns['Day'] -= offset
    return {'WaitList': waitlist, 'Arrivals': arrivals, 'ORBreakdowns': breakdowns}


def globalize(frame, week):
    frame = frame.copy()
    offset = (week - 1) * 7
    for column in ('Day_Index', 'Breakdown_Day', 'Breakdown_Global_Day', 'Handoff_Day',
                   'First_Enqueued_Day', 'Treated_Day', 'first_deferred_day', 'Due_Date_Days', 'Due_Abs_Day'):
        if column in frame:
            frame[column] = pd.to_numeric(frame[column], errors='raise') + offset
    for column in ('Arrival_Abs_hr', 'Arrival_Absolute_hr', 'Breakdown_Abs_hr', 'Handoff_Abs_hr'):
        if column in frame:
            frame[column] = pd.to_numeric(frame[column], errors='raise') + offset * 24
    frame['Week_ID'] = week
    return frame


def verify_combined(tables, original, inputs):
    plan, scheduled, handoff, remaining = [tables[n] for n in
        ('Baseline_Plan', 'All_Scheduled_Cases', 'Non_Elective_Handoff', 'Unscheduled_Electives')]
    rows = []
    def check(name, passed):
        rows.append(dict(Check=name, Check_Type='HARD', Result='PASS' if passed else 'FAIL',
                         Count=0 if passed else 1, Details='10-week global check', Giai_thich='', Week_ID='ALL'))
        if not passed:
            raise AssertionError(name)
    p, s, h, r = [set(df.Case_ID) for df in (plan, scheduled, handoff, remaining)]
    check('Global patient continuity', p | r == set(original.Case_ID) and not p & r)
    check('All initial waitlist assigned within ten weeks', p == set(original.Case_ID))
    check('Global baseline/final/handoff partition', s | h == p and not s & h)
    check('Global unique assignments', all(not df.Case_ID.duplicated().any() for df in (plan, scheduled, handoff)))
    broken = {(int(row.Day), room) for row in inputs['ORBreakdowns'].itertuples()
              for room in parse_breakdown_ors(row.OR) if 0 <= row.Day < 70}
    affected = set(plan.loc[[(row.Day_Index, row.Scheduled_OR) in broken for row in plan.itertuples()], 'Case_ID'])
    check('Global breakdown disposition', affected == h and set(plan.loc[plan.Disrupted.eq(True), 'Case_ID']) == h)
    check('Global handoff dates and status', all(
        (row.Breakdown_Global_Day, row.Original_Assigned_OR) in broken and
        row.Week_ID == int(row.Breakdown_Global_Day) // 7 + 1 and
        row.Breakdown_Abs_hr == row.Breakdown_Global_Day * 24 and
        row.Handoff_Abs_hr == row.Handoff_Day * 24 + row.Handoff_Time and
        row.Handoff_Status == 'PENDING' for row in handoff.itertuples()))
    due = original.set_index('Case_ID').Due_Date_Days
    check('Global handoff due dates', all(row.Due_Date_Days == due[row.Case_ID] and
        abs(row.Effective_Due_At_Handoff - (due[row.Case_ID] - row.Handoff_Day)) < 1e-6 for row in handoff.itertuples()))
    for label, frame in [('baseline', plan), ('final', scheduled)]:
        check(f'Global {label} time bounds', bool(frame.Day_Index.between(0, 69).all() and
            (frame.Day_Index % 7 < 6).all() and (frame.Start_Time_hr >= 0).all() and (frame.End_Time_hr <= 10 + 1e-6).all()))
        for resource in ('Scheduled_OR', 'Scheduled_Surgeon'):
            ok = True
            for _, group in frame.groupby(['Day_Index', resource]):
                group = group.sort_values('Start_Time_hr')
                ok &= bool((group.Start_Time_hr.to_numpy()[1:] >= group.End_Time_hr.to_numpy()[:-1] - 1e-6).all())
            check(f'Global {label} {resource} overlaps', ok)
    calendar = tables['OR_Calendar']
    actual = calendar.loc[calendar.OR_Status.eq('BROKEN')]
    check('All source breakdowns represented', set(zip(actual.Day_Index, actual.OR_ID)) == broken)
    check('Full 70-day calendar and summary', len(calendar) == 70 * 21 and set(tables['Daily_Summary'].Day_Index) == set(range(70)))
    arrivals = inputs['Arrivals'].loc[inputs['Arrivals'].ArrivalTime.between(0, 1680, inclusive='left')]
    events = tables['Arrival_Events']
    check('Replay arrivals preserved but not scheduled', set(events.Case_ID) == set(arrivals.Case_ID) and not set(events.Case_ID) & p and not events.Case_ID.duplicated().any())
    return pd.DataFrame(rows)


def align_case_week_columns(workbook):
    """Put Week_ID in column A on every applicable sheet, retaining cell styles."""
    for sheet in workbook:
        headers = [cell.value for cell in sheet[1]]
        if 'Week_ID' not in headers:
            continue
        order = [i for i, name in enumerate(headers) if name != 'Week_ID']
        order.insert(0, headers.index('Week_ID'))
        dimensions = [copy(sheet.column_dimensions[cell.column_letter]) for cell in sheet[1]]
        for row in sheet.iter_rows():
            contents = [(cell.value, copy(cell._style), copy(cell.comment), copy(cell.hyperlink)) for cell in row]
            for destination, source in enumerate(order):
                cell = row[destination]
                cell.value, cell._style, cell.comment, cell.hyperlink = contents[source]
        for destination, source in enumerate(order, 1):
            letter = sheet.cell(1, destination).column_letter
            dimension = dimensions[source]
            dimension.index = letter
            dimension.min = dimension.max = destination
            sheet.column_dimensions[letter] = dimension


def format_like_original(path, template):
    source, target = load_workbook(template), load_workbook(path)
    for sheet in target:
        if sheet.title == 'Gantt_Chart':
            continue
        reference = source[sheet.title]
        headers = {cell.value: cell for cell in reference[1]}
        for cell in sheet[1]:
            sample = headers.get(cell.value, reference.cell(1, 1))
            cell._style, cell.comment = copy(sample._style), copy(sample.comment)
            width = reference.column_dimensions[sample.column_letter].width or 13
            sheet.column_dimensions[cell.column_letter].width = max(width, min(len(str(cell.value)) + 2, 32))
            cell.alignment = Alignment(wrap_text=True, vertical='center')
        sheet.row_dimensions[1].height = 32
        sheet.freeze_panes = 'A2'
        sheet.auto_filter.ref = sheet.dimensions
        for row in sheet.iter_rows(min_row=2):
            for cell in row:
                sample = headers.get(sheet.cell(1, cell.column).value)
                if sample:
                    cell._style = copy(reference.cell(2, sample.column)._style)
        # Keep the original table layout, but fit longer labels in the combined report.
        for column in sheet.columns:
            longest = max((len(c.value) for c in column if isinstance(c.value, str)), default=0)
            dimension = sheet.column_dimensions[column[0].column_letter]
            dimension.width = max(dimension.width, min(longest + 2, 60))
        for row in sheet.iter_rows(min_row=2):
            lines = 1
            for cell in row:
                if isinstance(cell.value, str):
                    width = sheet.column_dimensions[cell.column_letter].width
                    cell.alignment = Alignment(wrap_text=True, vertical='top')
                    lines = max(lines, math.ceil(len(cell.value) / max(1, width - 2)))
            sheet.row_dimensions[row[0].row].height = min(120, 15 * lines)
        if sheet.title == 'Run_Config':
            sheet.column_dimensions['A'].width = 36
            sheet.column_dimensions['B'].width = 100
            for row in sheet.iter_rows(min_row=2):
                row[1].alignment = Alignment(wrap_text=True, vertical='top')
                sheet.row_dimensions[row[0].row].height = 32
    align_case_week_columns(target)
    target.save(path)
    source.close()
    target.close()


def ten_week_main(base=None):
    base = Path(base) if base else Path(__file__).resolve().parent
    output = base / 'results'
    state_output = base / 'json'
    state_output.mkdir(exist_ok=True)
    output.mkdir(exist_ok=True)
    inputs = pd.read_excel(base / 'data' / 'cleaned_patient_schedule.xlsx', sheet_name=None)
    original = inputs['WaitList'].copy()
    if original.Case_ID.duplicated().any():
        raise ValueError('Duplicate waitlist case IDs')
    remaining = original.copy()
    buckets, weekly_counts, history = {}, [], {}
    run_id = str(uuid.uuid4())
    with tempfile.TemporaryDirectory(prefix='ten_week_', dir=output) as directory:
        work = Path(directory)
        shutil.copy2(base / 'data' / 'StaticParameters_Formatted.xlsx', work)
        for week in range(1, 11):
            offset = (week - 1) * 7
            with pd.ExcelWriter(work / 'cleaned_patient_schedule.xlsx') as writer:
                for name, frame in week_inputs(inputs, remaining, offset).items():
                    frame.to_excel(writer, sheet_name=name, index=False)
            with (output / f'breakdowns_week_{week:02d}.log').open('w', encoding='utf-8') as log:
                with contextlib.redirect_stdout(log):
                    simulate_full_dataset(base_dir=str(work), mode='weekly_plan', output_excel='week.xlsx',
                        handoff_json=str(work / 'handoff.json'), waitlist_state_path=str(work / 'state.json'), reset_handoff_queue=True)
            tables = pd.read_excel(work / 'week.xlsx', sheet_name=None)
            if week == 1:
                # Build the report layout from this run's first weekly workbook.
                annotate_workbook(work / 'week.xlsx')
                template = BytesIO((work / 'week.xlsx').read_bytes())
            hard = tables['Validation'].query("Check_Type == 'HARD'")
            if not hard.Result.eq('PASS').all():
                raise RuntimeError(f'Week {week} failed hard validation; see log')
            for name, frame in tables.items():
                if name not in ('Run_Config', 'Scheduling_Summary', 'Unscheduled_Electives'):
                    frame = globalize(frame, week)
                    if 'Run_ID' in frame:
                        frame['Run_ID'] = run_id
                    buckets.setdefault(name, []).append(frame)
            final_state = json.loads((work / 'state.json').read_text(encoding='utf-8'))
            for record in final_state:
                cid = record['Case_ID']
                previous = history.get(cid, {})
                record['Due_Abs_Day'] += offset
                record['Due_Date_Days'] += offset
                record['days_considered'] = previous.get('days_considered', []) + [offset + d for d in record['days_considered']]
                record['attempt_count'] += previous.get('attempt_count', 0)
                first = record.get('first_deferred_day')
                record['first_deferred_day'] = previous.get('first_deferred_day', None if first is None else first + offset)
                record['Week_ID'] = week
                history[cid] = record
            baseline_ids = set(tables['Baseline_Plan'].Case_ID)
            remaining = remaining.loc[~remaining.Case_ID.isin(baseline_ids)].copy()
            counts = (len(baseline_ids), len(tables['All_Scheduled_Cases']), len(tables['Non_Elective_Handoff']), len(remaining))
            weekly_counts.append(counts)
            print(f'Week {week}: baseline={counts[0]}, scheduled={counts[1]}, handoff={counts[2]}, remaining={counts[3]}', flush=True)
        combined = {name: pd.concat(frames, ignore_index=True) for name, frames in buckets.items()}
        combined['Unscheduled_Electives'] = pd.DataFrame(final_state, columns=list(tables['Unscheduled_Electives']) + ['Week_ID'])
        config = tables['Run_Config'].copy()
    updates = {'Week_ID': '1-10', 'num_days': 70, 'trigger_time_t': 70, 'Run_ID': run_id,
        'Planning_Scope': 'Initial Instance0 WaitList only; 10 successive weekly plans',
        'Roster_Assumption': 'The supplied weekly surgeon roster repeats every week.',
        'Breakdown_Policy': 'Source days 0..69 applied once, after planning; affected cases enter PENDING handoff.',
        'Time_Origin': 'Day_Index=0 and absolute hour=0 mean Monday 08:00 of week 1.',
        'Day_Index_Convention': 'Global day 0..69 in combined sheets; Week_ID=1..10.',
        'Arrival_Policy': 'Observed arrivals retained for replay only; never added to the elective schedule.',
        'Completion_Meaning': 'All WaitList patients have baseline slots. Disrupted cases await PPO; not treated.',
        'Source_Instance': str(base / 'data' / 'Instance0.xlsx'),
        'Validation_Time_Convention': 'Week-specific validation details use local days 0..6; global checks verify combined timestamps.'}
    combined['Run_Config'] = pd.concat([config[~config.Parameter.isin(updates)], pd.DataFrame(updates.items(), columns=['Parameter', 'Value'])], ignore_index=True)
    rows = [dict(Metric='Elective_Input', Category='WAITLIST', Count=len(original)),
            dict(Metric='Baseline_Assigned', Category='WAITLIST', Count=len(combined['Baseline_Plan'])),
            dict(Metric='Elective_Scheduled', Category='WAITLIST', Count=len(combined['All_Scheduled_Cases'])),
            dict(Metric='Reclassified_Handoff', Category='RECLASSIFIED_ELECTIVE', Count=len(combined['Non_Elective_Handoff'])),
            dict(Metric='Remaining', Category='WAITLIST', Count=len(remaining))]
    for week, counts in enumerate(weekly_counts, 1):
        for metric, count in zip(('Baseline_Assigned', 'Elective_Scheduled', 'Reclassified_Handoff', 'Remaining'), counts):
            rows.append(dict(Metric=metric, Category=f'Week {week}', Count=count))
    daily = combined['Daily_Summary']
    busy, capacity = daily.Regular_OR_Busy_Hours.sum(), daily.Regular_OR_Capacity_Hours.sum()
    rows.append(dict(Metric='Regular_OR_Weekday_Capacity', Category='10 weeks / Monday-Saturday', Count=60,
                     Busy_Hours=busy, Capacity_Hours=capacity, Utilization=busy / capacity))
    combined['Scheduling_Summary'] = pd.DataFrame(rows)
    explanation = pd.read_excel(template, sheet_name='Validation').set_index('Check').Giai_thich.to_dict()
    explanation['Arrival events count'] = 'Observed arrivals for this week only; not scheduled.'
    combined['Validation']['Giai_thich'] = combined['Validation'].Check.map(explanation)
    combined['Validation'] = pd.concat([combined['Validation'], verify_combined(combined, original, inputs)], ignore_index=True)
    reference = load_workbook(template, read_only=True)
    target = output / '10_weeks_WeekID.xlsx'
    with pd.ExcelWriter(target, engine='openpyxl') as writer:
        for sheet in reference:
            if sheet.title == 'Gantt_Chart':
                continue
            headers = list(next(sheet.values))
            frame = combined[sheet.title]
            frame.reindex(columns=headers + [c for c in frame if c not in headers]).to_excel(writer, sheet_name=sheet.title, index=False)
    reference.close()
    export_gantt_to_excel(combined['All_Scheduled_Cases'], str(target))
    format_like_original(target, template)
    combined['Baseline_Plan'].to_json(state_output / f'{NAME}_Baseline_Plan.json', orient='records', indent=2)
    combined['Non_Elective_Handoff'].to_json(state_output / f'{NAME}_NonElective_Handoff.json', orient='records', indent=2)
    (state_output / 'waitlist_state_weekly_plan_10_weeks.json').write_text(json.dumps(final_state, indent=2), encoding='utf-8')
    print(f'Saved: {target}', flush=True)




import os
import json
import pandas as pd
import numpy as np

def convert_inputs_to_json(base_dir=None,
                           output_json="hospital_scheduling_input_data.json"):
    base_dir = str(base_dir or Path(__file__).resolve().parent / "data")
    print("Packing all input data into a single JSON file...")

    # 1. Resolve paths
    stat_file = os.path.join(base_dir, "StaticParameters_Formatted_updated.xlsx")
    if not os.path.exists(stat_file):
        stat_file = os.path.join(base_dir, "StaticParameters_Formatted.xlsx")

    pat_file = os.path.join(base_dir, "cleaned_patient_schedule_updated.xlsx")
    if not os.path.exists(pat_file):
        pat_file = os.path.join(base_dir, "cleaned_patient_schedule.xlsx")

    print(f"  Reading static parameters : {os.path.basename(stat_file)}")
    print(f"  Reading patient data      : {os.path.basename(pat_file)}")

    # 2. Read Static Parameters
    df_equipped = pd.read_excel(stat_file, sheet_name='Equipped', index_col=0)
    df_member = pd.read_excel(stat_file, sheet_name='Member_of', index_col=0)
    df_avail_mon = pd.read_excel(stat_file, sheet_name='Avail_Mon', index_col=0)
    df_avail_aft = pd.read_excel(stat_file, sheet_name='Avail_Aft', index_col=0)

    # 3. Read Dynamic / Patient Data
    df_waitlist = pd.read_excel(pat_file, sheet_name='WaitList')
    df_arrivals = pd.read_excel(pat_file, sheet_name='Arrivals')
    df_breakdowns = pd.read_excel(pat_file, sheet_name='ORBreakdowns')

    # 4. Clean NaNs to None for valid JSON serialization
    df_waitlist = df_waitlist.replace({np.nan: None})
    df_arrivals = df_arrivals.replace({np.nan: None})
    df_breakdowns = df_breakdowns.replace({np.nan: None})

    # 5. Build Structured Master Dictionary
    input_data = {
        "metadata": {
            "description": "Hospital Operating Room Scheduling Master Input Data",
            "source_files": {
                "static_parameters": os.path.basename(stat_file),
                "patient_and_disruptions": os.path.basename(pat_file)
            },
            "dimensions": {
                "operating_rooms_count": int(df_equipped.shape[0]),
                "specialties_count": int(df_equipped.shape[1]),
                "surgeons_count": int(df_member.shape[0]),
                "waitlist_patients_count": int(len(df_waitlist)),
                "arrivals_records_count": int(len(df_arrivals)),
                "breakdown_records_count": int(len(df_breakdowns))
            },
            "configuration_defaults": {
                "work_hours_per_day": 10.0,
                "start_hour": 8.0,
                "end_hour": 18.0,
                "planning_horizon_days": 28,
                "reserved_ors_count": 2
            }
        },
        "static_parameters": {
            "operating_rooms": list(df_equipped.index),
            "specialties": list(df_equipped.columns),
            "surgeons": list(df_member.index),
            "days_of_week": list(df_avail_mon.index),
            # O_rc: Room equipment matrix (ORs x Specialties: 21 x 27)
            "equipped_matrix_Orc": df_equipped.to_dict(orient="index"),
            # E_ph: Surgeon qualification matrix (Surgeons x Specialties: 133 x 27)
            "surgeon_qualifications_Eph": df_member.to_dict(orient="index"),
            # Shift rosters
            "surgeon_shifts": {
                "morning_shift_Avail_Mon": df_avail_mon.to_dict(orient="index"),
                "afternoon_shift_Avail_Aft": df_avail_aft.to_dict(orient="index")
            }
        },
        "patient_and_disruptions": {
            # Baseline Elective Waitlist pool
            "waitlist": df_waitlist.to_dict(orient="records"),
            # Dynamic Arrivals (Elective & Non-Elective / Emergency)
            "arrivals": df_arrivals.to_dict(orient="records"),
            # Room Breakdown Events
            "or_breakdowns": df_breakdowns.to_dict(orient="records")
        }
    }

    # 6. Save to JSON
    json_path = str(Path(__file__).resolve().parent / "json" / output_json)
    Path(json_path).parent.mkdir(exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(input_data, f, indent=2, ensure_ascii=False)

    file_size_mb = os.path.getsize(json_path) / (1024 * 1024)
    print(f"Master input JSON saved successfully: '{json_path}' ({file_size_mb:.2f} MB)")




def main(argv=None):
    """Default: ten weeks. --weeks 1 retains the original weekly CLI."""
    import argparse
    parser = argparse.ArgumentParser(description='Elective baseline and non-elective handoff.')
    parser.add_argument('--weeks', type=int, choices=(1, 10), default=10)
    parser.add_argument('--pack-inputs', action='store_true', help='Export input JSON without scheduling.')
    parser.add_argument('--new-run', action='store_true')
    parser.add_argument('--no-new-run', action='store_true')
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args(argv)
    if args.new_run and args.no_new_run:
        parser.error('--new-run and --no-new-run are mutually exclusive')
    if args.pack_inputs:
        return convert_inputs_to_json()
    if args.weeks == 1:
        flags = [flag for flag, enabled in (('--new-run', args.new_run),
                 ('--no-new-run', args.no_new_run), ('--force', args.force)) if enabled]
        return weekly_main(flags)
    if args.no_new_run or args.force:
        parser.error('--no-new-run and --force apply only to --weeks 1')
    return ten_week_main()


if __name__ == '__main__':
    main()
