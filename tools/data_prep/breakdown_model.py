"""Audit source support before fitting the v9 breakdown model.

Exit 2 means the declared model cannot represent an observed OR. No production
parameters are written until this source/specification conflict is resolved.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def parse_ors(value):
    if pd.isna(value):
        return []
    return [int(float(part.strip())) for part in str(value).split(';')]


def main():
    target = ROOT / 'results/step2_scenario_bank/v9_P2_breakdown_source_audit.json'
    if target.exists():
        raise FileExistsError(f'Refusing to overwrite {target}')
    declared = set(range(1, 22)) - {9, 21}
    copies = json.loads((ROOT / 'results/step2_scenario_bank/v9_P1_copied_files.json').read_text(encoding='utf8'))
    # Source hashes are also recorded independently in the raw-data manifest.
    files, daily, events, conflicts = [], [], [], []
    expected_totals = [6, 3, 2, 10, 13, 8]
    for i in range(6):
        path = ROOT / f'data_raw/instances_clean/Instance{i}_clean.xlsx'
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        frame = pd.read_excel(path, sheet_name='ORBreakdowns')
        assert frame.Day.tolist() == list(range(71)), (i, 'days are not 0..70')
        assert int(frame['Number Cancelled'].sum()) == expected_totals[i]
        files.append(dict(instance=f'I{i}',sha256=digest,days=len(frame),total=expected_totals[i]))
        for row in frame.to_dict('records'):
            ids = parse_ors(row['OR'])
            assert len(ids) == int(row['Number Cancelled']), (i,row)
            assert len(ids) == len(set(ids)), (i,row)
            daily.append(dict(instance=f'I{i}',day=int(row['Day']),dow=int(row['Day'])%7,count=len(ids)))
            for or_id in ids:
                event = dict(instance=f'I{i}',day=int(row['Day']),dow=int(row['Day'])%7,
                             or_id=or_id,original_excel_row=int(row['Original_ExcelRow']))
                events.append(event)
                if or_id not in declared:
                    conflicts.append(event)
    # Verify copied-workbook provenance without opening or modifying BASE.
    encoded = json.dumps(copies)
    assert all(f['sha256'] in encoded for f in files), 'Copied source hash mismatch'
    status = dict(state='STOP' if conflicts else 'SOURCE_SUPPORT_OK',declared_n_OR=19,
                  declared_breakable_or_ids=sorted(declared),files=files,conflicts=conflicts,
                  total_events=len(events),total_days=len(daily),
                  reason='Observed OR excluded by declared model' if conflicts else None)
    pd.DataFrame(daily).to_csv(target.with_name('v9_P2_breakdown_daily.csv'),index=False)
    pd.DataFrame(events).to_csv(target.with_name('v9_P2_breakdown_events.csv'),index=False)
    target.write_text(json.dumps(status,indent=2)+'\n',encoding='utf8')
    print(json.dumps(status,indent=2))
    return 2 if conflicts else 0


if __name__ == '__main__':
    raise SystemExit(main())
