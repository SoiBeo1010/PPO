import pandas as pd
import numpy as np
import os
import sys

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

# =========================================================================
# FUNCTION 1: CLEAN & PROCESS PATIENT DATA (INSTANCE0)
# =========================================================================
def clean_and_process_patient_data(input_path, start_hour=8.0, end_hour=18.0, work_hours_per_day=10.0):
    """
    Reads the 'Arrivals' sheet from an Instance file and uses the ArrivalTime
    column to compute arrival dates and times. Elective?=1 counts cumulative
    working hours (Monday-Saturday, start_hour to end_hour); Elective?=0
    counts continuous hours, including nights and Sundays. Converted
    ArrivalTime is elapsed real hours since Monday start_hour.
    Raw_ArrivalTime preserves the source value. Clock_Time is the actual
    wall-clock hour; Calendar_Day_Index uses midnight boundaries, while
    Absolute_Day_Index retains the simulation's start_hour boundary.

    Pipeline:
      S1. Read the 'Arrivals' sheet (Excel) or CSV.
      S2. Validate and convert cumulative arrival hours by Elective?.
      S3. Sort all rows ascending by ArrivalTime.
      S4. Assign a unique Case_ID (CASE_0001, CASE_0002, …).
      S5. Compute Absolute_Day_Index and Day_Of_Week.
      S6. Compute Clock_Time as the wall-clock hour in [0, 24).

    Parameters
    ----------
    input_path        : str   – Path to the Instance file (Excel or CSV).
    start_hour        : float – Shift start hour (default 8.0 → 08:00).
    end_hour          : float – Shift end hour   (default 18.0 → 18:00).
    work_hours_per_day: float – Working hours per day (default 10.0 h).

    Returns
    -------
    pd.DataFrame: Case_ID + 4 time columns first, followed by all original columns.
    """

    # ------------------------------------------------------------------ #
    # STEP 1 – Read the 'Arrivals' sheet                                  #
    # ------------------------------------------------------------------ #
    if input_path.lower().endswith('.csv'):
        data = pd.read_csv(input_path)
    else:
        data = pd.read_excel(input_path, sheet_name='Arrivals')

    # ------------------------------------------------------------------ #
    # STEP 2 – Normalize ArrivalTime (cumulative hours, float); NaN → 0  #
    #                                                                      #
    # ArrivalTime is already in hours (e.g. 0.908, 10.016, 1564).        #
    # Do NOT multiply by work_hours_per_day — the unit is already hours.  #
    # ------------------------------------------------------------------ #
    data['ArrivalTime'] = pd.to_numeric(
        data['ArrivalTime'].astype(str).str.replace(',', '.', regex=False),
        errors='coerce'
    )
    if not (np.isfinite(data['ArrivalTime']) & data['ArrivalTime'].ge(0)).all():
        raise ValueError('ArrivalTime must contain finite, non-negative hours')
    flags = pd.to_numeric(data['Elective?'], errors='coerce')
    if not flags.isin([0, 1]).all():
        raise ValueError('Elective? must contain only 0 or 1')
    if not (0 <= start_hour < end_hour <= 24) or not np.isclose(end_hour - start_hour, work_hours_per_day):
        raise ValueError('Invalid working-hour window')
    data['Elective?'] = flags.astype(int)
    data['Raw_ArrivalTime'] = data['ArrivalTime']
    # Stable source identifiers must survive the change in arrival chronology.
    order = data['ArrivalTime'].sort_values(kind='stable').index
    data.loc[order, 'Case_ID'] = [f"CASE_{i + 1:04d}" for i in range(len(data))]
    elective = flags.eq(1)
    raw = data.loc[elective, 'Raw_ArrivalTime']
    work_day = (raw // work_hours_per_day).astype(int)
    calendar_day = (work_day // 6) * 7 + work_day % 6
    # Origin remains Monday at start_hour; skip every Sunday for elective.
    data.loc[elective, 'ArrivalTime'] = calendar_day * 24.0 + raw % work_hours_per_day

    # Add a human-readable PatientType label if a Category column exists
    if 'Category' in data.columns and 'PatientType' not in data.columns:
        patient_type_map = {1: 'Elective', 2: 'Urgent', 3: 'Emergency'}
        data['PatientType'] = data['Category'].map(patient_type_map).fillna('Unknown')

    # ------------------------------------------------------------------ #
    # STEP 3 – Sort all rows ASCENDING by ArrivalTime                    #
    # ------------------------------------------------------------------ #
    data = data.sort_values(by='ArrivalTime', ascending=True).reset_index(drop=True)

    # ------------------------------------------------------------------ #
    # STEP 4 – Assign a unique Case_ID in chronological order            #
    #          Format: CASE_0001, CASE_0002, …                           #
    # ------------------------------------------------------------------ #
    # Case_ID was assigned before conversion so existing source IDs remain stable.

    # ------------------------------------------------------------------ #
    # STEP 5 – Absolute_Day_Index and Day_Of_Week                        #
    #                                                                      #
    # ArrivalTime is absolute hours since Monday 08:00 of week 1.         #
    # e.g. ArrivalTime = 0.908 h  → Day 0  (0 // 24 = 0)                #
    #      ArrivalTime = 24.5 h   → Day 1  (24 // 24 = 1)                #
    #      ArrivalTime = 1564.08 h → Day 65 (1564 // 24 = 65)            #
    # ------------------------------------------------------------------ #
    abs_day_0 = (data['ArrivalTime'] // 24.0).astype(int)
    data['Absolute_Day_Index'] = abs_day_0

    DAYS_OF_WEEK = {
        0: 'Monday',   1: 'Tuesday',  2: 'Wednesday',
        3: 'Thursday', 4: 'Friday',   5: 'Saturday',  6: 'Sunday'
    }
    # Simulation days begin at 08:00; calendar dates change at midnight.
    wall_hours = data['ArrivalTime'] + start_hour
    data['Calendar_Day_Index'] = (wall_hours // 24.0).astype(int)
    data['Day_Of_Week'] = data['Calendar_Day_Index'].mod(7).map(DAYS_OF_WEEK)

    # ------------------------------------------------------------------ #
    # STEP 6 – Clock_Time: hours within the current day (0.0 → <24.0)   #
    #                                                                      #
    # e.g. ArrivalTime = 0.908  → Clock_Time = 0.908                    #
    #      ArrivalTime = 24.5   → Clock_Time = 0.5    (day 2)           #
    #      ArrivalTime = 35.25  → Clock_Time = 11.25  (day 2)          #
    # ------------------------------------------------------------------ #
    data['Clock_Time'] = wall_hours % 24.0

    # ------------------------------------------------------------------ #
    # Reorder columns: [Case_ID, 4 new cols, all remaining original cols] #
    # ------------------------------------------------------------------ #
    leading_cols = ['Case_ID', 'ArrivalTime', 'Absolute_Day_Index',
                    'Day_Of_Week', 'Clock_Time']
    drop_cols  = {'PatientType'}                                         # derived, not needed in output
    other_cols = [c for c in data.columns if c not in leading_cols and c not in drop_cols]
    return data[leading_cols + other_cols]


# =========================================================================
# FUNCTION 1B: CLEAN & PROCESS WAITLIST PATIENT DATA
# =========================================================================
def clean_and_process_waitlist_data(input_path):
    """
    Reads the 'WaitList' sheet from an Instance file, adds unique Case_IDs,
    calculates total surgery duration (surgery + setup + cleanup),
    and assigns recommended surgical due date indicators.

    Parameters
    ----------
    input_path : str – Path to the Instance Excel file.

    Returns
    -------
    pd.DataFrame: Cleaned WaitList DataFrame with Case_ID as first column.
    """
    data = pd.read_excel(input_path, sheet_name='WaitList')

    # Assign unique Case_ID for waitlist patients (WAIT_0001, WAIT_0002, ...)
    data['Case_ID'] = [f"WAIT_{i + 1:04d}" for i in range(len(data))]

    # Ensure numeric columns
    for col in ['Duration (Expected)', 'SetUp (hours)', 'CleanUp (hours)', 'DaysWaiting', 'DaysLeftStart']:
        if col in data.columns:
            data[col] = pd.to_numeric(data[col], errors='coerce').fillna(0.0)

    # Compute total duration in hours (surgery + setup + cleanup)
    data['Duration_Total_hr'] = (
        data['Duration (Expected)'] + data['SetUp (hours)'] + data['CleanUp (hours)']
    )

    # Due_Date is based on DaysLeftStart (smaller = sooner due date / higher urgency)
    if 'DaysLeftStart' in data.columns:
        data['Due_Date_Days'] = data['DaysLeftStart']
    else:
        # Category 1: 30 days, Category 2: 90 days, Category 3: 360 days
        cat_max = {1: 30, 2: 90, 3: 360}
        data['Due_Date_Days'] = data['Category'].map(cat_max).fillna(360) - data['DaysWaiting']

    # Mark PatientType as Elective
    data['PatientType'] = 'Elective'

    # Reorder columns: Case_ID, PatientType, Due_Date_Days, Duration_Total_hr first
    leading_cols = ['Case_ID', 'PatientType', 'Due_Date_Days', 'Duration_Total_hr']
    remaining_cols = [c for c in data.columns if c not in leading_cols]
    return data[leading_cols + remaining_cols]


# =========================================================================
# FUNCTION 2: LABEL ROWS & COLUMNS FOR ALL 4 STATICPARAMETERS SHEETS
# =========================================================================
def process_all_static_parameter_sheets(excel_path):
    """
    Reads all 4 sheets from StaticParameters.xlsx and assigns
    descriptive row/column labels with correct dimensions and orientations:
      1. Member_of: Surgeons (rows) x Specialties (cols) -> 133 x 27
      2. Equipped : Operating Rooms (rows) x Specialties (cols) -> 21 x 27 (Transposed from 27x21)
      3. Avail_Mon: Days of Week (rows) x Surgeons (cols) -> 7 x 133
      4. Avail_Aft: Days of Week (rows) x Surgeons (cols) -> 7 x 133
    """
    output_sheets = {}
    DAYS_OF_WEEK = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']

    # 1. SHEET 'MemberOf' (Surgeons x Specialties: 133 x 27)
    try:
        df_member = pd.read_excel(excel_path, sheet_name='MemberOf', header=None)
        # data_raw/StaticParameters.xlsx has a header row and an index column around the 133 x 27 matrix
        if df_member.shape == (134, 28):
            df_member = df_member.iloc[1:, 1:].astype(int)
        num_surgeons = df_member.shape[0]   # 133
        num_specs = df_member.shape[1]      # 27
        df_member.index   = [f"Surgeon_{i+1}"   for i in range(num_surgeons)]
        df_member.columns = [f"Specialty_{j+1}" for j in range(num_specs)]
        df_member.index.name   = "Surgeon_ID"
        df_member.columns.name = "Specialty_ID"
        output_sheets['Member_of'] = df_member
        print(f"  -> Processed 'Member_of': {df_member.shape} (Surgeons x Specialties)")
    except Exception as e:
        print(f"⚠️ Error processing sheet 'MemberOf': {e}")

    # 2. SHEET 'Equipped' (Operating Rooms x Specialties: 21 x 27)
    # Raw sheet is 27 rows (Specialties) x 21 columns (ORs) -> Transpose to 21 ORs x 27 Specialties
    try:
        df_equipped_raw = pd.read_excel(excel_path, sheet_name='Equipped', header=None)
        # Transpose so rows are ORs (21) and columns are Specialties (27)
        if df_equipped_raw.shape == (27, 21):
            df_equipped = df_equipped_raw.T
        else:
            df_equipped = df_equipped_raw

        df_equipped.index   = [f"OR_{i+1}"       for i in range(df_equipped.shape[0])]
        df_equipped.columns = [f"Specialty_{j+1}" for j in range(df_equipped.shape[1])]
        df_equipped.index.name   = "Operating_Room_ID"
        df_equipped.columns.name = "Specialty_ID"
        output_sheets['Equipped'] = df_equipped
        print(f"  -> Processed 'Equipped': {df_equipped.shape} (ORs x Specialties)")
    except Exception as e:
        print(f"⚠️ Error processing sheet 'Equipped': {e}")

    # 3. SHEET 'Avail_Morn' (Days of Week as rows x Surgeons as cols: 7 x 133)
    try:
        df_avail_mon = pd.read_excel(excel_path, sheet_name='Avail_Morn', header=None)
        num_days = min(len(DAYS_OF_WEEK), df_avail_mon.shape[0])
        df_avail_mon = df_avail_mon.iloc[:num_days, :]
        df_avail_mon.index   = DAYS_OF_WEEK[:num_days]
        df_avail_mon.columns = [f"Surgeon_{j+1}" for j in range(df_avail_mon.shape[1])]
        df_avail_mon.index.name   = "Day_Of_Week"
        df_avail_mon.columns.name = "Surgeon_ID"
        output_sheets['Avail_Mon'] = df_avail_mon
        print(f"  -> Processed 'Avail_Mon': {df_avail_mon.shape} (Days of Week x Surgeons)")
    except Exception as e:
        print(f"⚠️ Error processing sheet 'Avail_Morn': {e}")

    # 4. SHEET 'Avail_Aft' (Days of Week as rows x Surgeons as cols: 7 x 133)
    try:
        df_avail_aft = pd.read_excel(excel_path, sheet_name='Avail_Aft', header=None)
        num_days = min(len(DAYS_OF_WEEK), df_avail_aft.shape[0])
        df_avail_aft = df_avail_aft.iloc[:num_days, :]
        df_avail_aft.index   = DAYS_OF_WEEK[:num_days]
        df_avail_aft.columns = [f"Surgeon_{j+1}" for j in range(df_avail_aft.shape[1])]
        df_avail_aft.index.name   = "Day_Of_Week"
        df_avail_aft.columns.name = "Surgeon_ID"
        output_sheets['Avail_Aft'] = df_avail_aft
        print(f"  -> Processed 'Avail_Aft': {df_avail_aft.shape} (Days of Week x Surgeons)")
    except Exception as e:
        print(f"⚠️ Error processing sheet 'Avail_Aft': {e}")

    return output_sheets


# =========================================================================
def safe_save_excel(file_path, save_fn):
    """
    Saves an Excel file to file_path using save_fn(file_path).
    If the file is locked by Excel or WPS Office (PermissionError), it informs
    the user and waits/retries instead of creating duplicate or alternative files.
    """
    import time
    import sys
    while True:
        try:
            save_fn(file_path)
            break
        except (PermissionError, OSError):
            fname = os.path.basename(file_path)
            print(f"\n⚠️  [LOCKED] Cannot write to '{fname}' because it is open in Excel or WPS Office.")
            if sys.stdin and hasattr(sys.stdin, 'isatty') and sys.stdin.isatty():
                input(f"    👉 Please CLOSE '{fname}' in Excel and press [ENTER] to save the updated results...")
            else:
                print(f"    👉 Please close '{fname}' in Excel. Retrying in 2 seconds...")
                time.sleep(2)


# =========================================================================
# MAIN EXECUTION
# =========================================================================
if __name__ == "__main__":
    print("🚀 Starting data processing and cleaning...")
    script_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    os.makedirs(script_dir, exist_ok=True)

    # ---------------------------------------------------------------
    # 1. Process patient file – Instance0
    # ---------------------------------------------------------------
    patient_file = os.path.join(script_dir, "Instance0.xlsx")
    output_xlsx  = os.path.join(script_dir, "cleaned_patient_schedule.xlsx")

    if os.path.exists(patient_file):
        # 1A. Clean Arrivals sheet
        df_arrivals_clean = clean_and_process_patient_data(
            input_path         = patient_file,
            start_hour         = 8.0,   # Shift start: 08:00
            end_hour           = 18.0,  # Shift end:   18:00
            work_hours_per_day = 10.0   # 10 working hours per day
        )

        # 1B. Clean WaitList sheet (adds Case_ID, Duration_Total_hr, Due_Date_Days)
        df_waitlist_clean = clean_and_process_waitlist_data(patient_file)

        # 1C. Read ORBreakdowns sheet
        df_or_breakdowns = pd.read_excel(patient_file, sheet_name='ORBreakdowns')

        # Save all 3 cleaned sheets into one Excel workbook
        def _save_cleaned(p):
            with pd.ExcelWriter(p, engine='openpyxl', mode='w') as writer:
                df_arrivals_clean.to_excel(writer, sheet_name='Arrivals',      index=False)
                df_waitlist_clean.to_excel(writer, sheet_name='WaitList',      index=False)
                df_or_breakdowns.to_excel( writer, sheet_name='ORBreakdowns',  index=False)

        safe_save_excel(output_xlsx, _save_cleaned)
        print(f"✅ Excel saved (3 sheets: Arrivals, WaitList, ORBreakdowns): '{output_xlsx}'")

        # Print quick summary
        print(f"\n{'='*70}")
        print(f"  QUICK SUMMARY – INSTANCE0")
        print(f"{'='*70}")
        print(f"  Arrivals rows : {len(df_arrivals_clean):,}")
        print(f"  WaitList rows : {len(df_waitlist_clean):,}")
        print(f"  WaitList Case_IDs: {df_waitlist_clean['Case_ID'].iloc[0]} -> {df_waitlist_clean['Case_ID'].iloc[-1]}")
    else:
        print(f"❌ File not found: '{patient_file}'. Please check the path.")

    # ---------------------------------------------------------------
    # 2. Process StaticParameters file
    # ---------------------------------------------------------------
    static_file = os.path.join(script_dir, "StaticParameters.xlsx")

    if os.path.exists(static_file):
        print(f"\nProcessing StaticParameters from: '{static_file}'")
        processed_sheets = process_all_static_parameter_sheets(static_file)

        # Save all 4 labelled sheets to StaticParameters_Formatted.xlsx
        output_static_file = os.path.join(script_dir, "StaticParameters_Formatted.xlsx")

        def _save_static(p):
            with pd.ExcelWriter(p, engine='openpyxl') as writer:
                for sheet_name, df_sheet in processed_sheets.items():
                    df_sheet.to_excel(writer, sheet_name=sheet_name)

        safe_save_excel(output_static_file, _save_static)
        print(f"✅ All 4 StaticParameters sheets saved to: '{output_static_file}'")
    else:
        print(f"\n❌ File not found: '{static_file}'. Please check the path.")
