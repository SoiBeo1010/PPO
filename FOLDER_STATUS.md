# FOLDER STATUS — Bản đồ cấu trúc & Trạng thái dự án OR-PPO (V9)

> **Đọc file này đầu tiên** khi mở thư mục `PPO_newest/PPO/PPO/`.
> Cập nhật: `2026-12-16`

---

## 1. Trạng thái hiện tại của dự án

| Hạng mục | Trạng thái | Ghi chú |
|---|---|---|
| **Tối ưu Tầng 1** (đa luồng `RolloutPool`, cache `open_u`, tối ưu PPO buffer/kickstart, Kaggle runner) | **Hoàn tất** | Không đổi siêu tham số, 100% tương đương toán học |
| **Tối ưu Tầng 2** (`PlanOREnv` + Numba batch cho `Predictor` / `P_wait`) | **Hoàn tất** | `pred_compute` nhanh **3.7×** (`windows` nhanh **12.9×**), `env` nhanh **1.7×** |
| **Kiểm chứng khớp 100% trajectory** (`tools/run/verify_speedup.py`) | **ALL PASSED** | Suite A: `0.00e+00`; Suite B (1w/4w/8w): **225/225 SHA-256 khớp tuyệt đối**; Suite C2 (1w vs 4w): **SHA-256 checkpoint khớp 100%** |
| **Bộ test hồi quy (`pytest`)** | **96/96 PASS** | Toàn bộ 7 bộ test lõi + V9 + P_wait + Kickstart |
| **Theo dõi tiến độ sống (Progress Bar & Live Log)** | **Hoàn tất** | Progress bar thời gian thực + ETA + `progress.log` + `live_status.json` + tự cập nhật `curves.png` |
| **Dọn cấu trúc thư mục & tách module dài** | **Hoàn tất** | Gom toàn bộ tài liệu/backup/lịch sử cũ vào `_docs_and_archive/` (không xóa dữ liệu) |

**Tốc độ ước tính cho 1 seed đầy đủ (`P0`/`P1`/`P2`: 150 updates × 32 tuần + 7 lần val 160 tuần, đã có cache `open_u`):**
- Code gốc (1 worker): ~30–40 giờ/seed trên máy phổ thông (~12–15 giờ trên Core i9 HX).
- Bản tối ưu + 4 workers (Kaggle CPU/T4): **~2.0–3.5 giờ/seed** (vừa gọn trong 1 session 12h Kaggle).
- Bản tối ưu + 8 workers (local Legion 5 Pro, máy mát): **~1.5–2.0 giờ/seed**.

---

## 2. Cấu trúc thư mục cấp gốc (`PPO_newest/PPO/PPO/`)

```text
PPO_newest/PPO/PPO/
├── FOLDER_STATUS.md          [ĐỌC ĐẦU TIÊN] Bản đồ dự án & hướng dẫn chạy nhanh
├── run_train.py              [ENTRY CHÍNH] Chạy train nhanh trên local hoặc Kaggle
├── README.md                 Mô tả tổng quan gốc của repo
├── AGENTS.md                 Quy ước làm việc trong repo
├── requirements_lock.txt     Danh sách thư viện chuẩn
├── CHAY_G12.py               Entry G12 gốc (khóa hash theo reference.json cũ)
│
├── ot_ppo/                   [MÃ NGUỒN LÕI] Toàn bộ môi trường, dự báo P_wait, PPO
├── tools/                    [SCRIPT HỖ TRỢ] Runner, precompute, verify, đóng gói Kaggle, chuẩn bị dữ liệu
├── G12_Reactive/             [CẤU HÌNH THÍ NGHIỆM] Định nghĩa 15 job (P0..P2, S0..S8), báo cáo Improvement
│
├── data_raw/                 [DỮ LIỆU GỐC] StaticParameters.xlsx (21 OR, 133 bác sĩ, 27 chuyên khoa)
├── data_processed/           [DỮ LIỆU XỬ LÝ] Scenario bank V9 (2000 train / 160 val / 160 test), ne_params, cache open_u
├── models/                   [MÔ HÌNH SẴN] GP spot đã train (models/gp_spot/gp_spot_tau_v9.joblib)
├── results/                  [ĐẦU RA] Kết quả cũ (plan_v4/, overnight/) và kết quả chạy mới (plan_v4_fast/)
│
├── _docs_and_archive/        [LƯU TRỮ - KHÔNG CẦN ĐỌC KHI CODE] Toàn bộ docs, paper, backup, lịch sử cũ
└── .venv/                    Môi trường Python 3.12 cục bộ (không upload lên Kaggle, đã nằm trong .gitignore)
```

---

## 3. Bản đồ chi tiết bên trong `ot_ppo/`

### 3.1. `ot_ppo/config.py`
Chứa toàn bộ hằng số trung tâm của bài toán: đường dẫn dữ liệu, kích thước bài toán (`N_OR=21`, `N_SPECIALTY=27`), giờ mở cửa phòng mổ (`08:00–18:00`), phòng dự phòng (`OR 9, 21`), trọng số chi phí $U = \text{OT} + 2\cdot(\text{NE wait} + \text{move\_penalty})$, cấu hình `P_WAIT` (`32 × 16`, `H=12h`, config B: `F=24, D=202`).

### 3.2. `ot_ppo/env/` — Môi trường mô phỏng phòng mổ
| Nhóm | File | Nhiệm vụ |
|---|---|---|
| **V9 ĐANG CHẠY** | `plan_env.py` | Môi trường Gym chính `PlanOREnv` (action = chọn 1 phương án hoàn chỉnh `(r, h, m, k)`) |
| **V9 ĐANG CHẠY** | `plan_options.py` | Sinh toàn bộ phương án hợp lệ (`m1` chèn trống, `m2` đẩy cùng ngày, `m3` dời phòng/bác sĩ/ngày, `k0/k1` dời NE) và `check_plan`/`apply_plan` |
| **V9 ĐANG CHẠY** | `plan_des.py`, `des_week.py` | Bộ mô phỏng sự kiện rời rạc (DES): chạy thời gian mổ thực tế, lan truyền trễ, kéo ca NE sớm lên |
| **V9 ĐANG CHẠY** | `schedule_state.py` | Cấu trúc dữ liệu lịch mổ (`ScheduleState`, `WeekCase`, `CaseStatus`) |
| **V9 ĐANG CHẠY** | `tuple_search.py`, `or_hours.py`, `transitions.py`, `breakdowns.py` | Luật giờ mở cửa phòng, ca trực bác sĩ, hỏng phòng, tìm thời điểm bắt đầu sớm nhất `_find_G_core` |
| **V9 ĐANG CHẠY** | `observation.py` | Tạo vector `disruption` cơ bản (40 đặc trưng trạng thái hiện tại) |
| *V8 cũ (chỉ dùng cho test)* | `week_env.py`, `actions.py`, `reward_u.py`, `or_env.py`, `des.py`, `schedule.py`, `busy_ledger.py`, `reward.py` | Môi trường V8 cũ — giữ nguyên để toàn bộ bộ test hồi quy trong `ot_ppo/tests/` chạy xanh |

### 3.3. `ot_ppo/predict/` — Dự báo rủi ro tắc nghẽn tương lai (`P_wait`)
| File | Nhiệm vụ |
|---|---|
| `predictor.py` | Điều phối `Predictor(mode="pwait")`: xuất khối `block` (162 số) + 3 cột dự báo mỗi dòng `row_features` |
| `resource_index.py`, `tuple_table.py` | Chỉ mục khoảng bận theo phòng/bác sĩ, bảng thời điểm trống `SpecialtyTable`, tính `P_fit` và `dP_het` |
| `pwait/spot_windows.py` | Luật Python thuần liệt kê cửa sổ rảnh cho từng cặp `(OR, bác sĩ)` |
| `pwait/_numba_windows.py` | Kernel Numba JIT song song hóa toàn bộ bước dựng bảng chuyên khoa & duyệt cửa sổ rảnh |
| `pwait/gp_spot_model.py` | Nạp và chạy mô hình Gaussian Process (`gp_spot_tau_v9.joblib`) dự báo độ lệch thời điểm trống |
| `pwait/p_wait.py` | Cấu trúc RNG, bản đối chứng Python `simulate_specialty_reference` và API mô phỏng `P_wait` |
| `pwait/_numba_sim.py` | Kernel Numba JIT mô phỏng Monte Carlo `32 × 16` toàn bộ 27 chuyên khoa trong 1 lần gọi |
| `pwait/row_features.py` | Đặc trưng GP theo dòng cho config C (`ROW_GP_FEATURES=True`, mặc định tắt ở config B) |
| *V8 cũ* | `gp_model.py`, `tau_actual.py` | GP cũ ở mức chuyên khoa (legacy mode `"gp"`) |

### 3.4. `ot_ppo/ppo/` — Huấn luyện PPO, Song song hóa & Theo dõi
| File | Nhiệm vụ |
|---|---|
| `train.py` | Vòng lặp huấn luyện chính `run_training()` + CLI |
| `parallel.py` | `RolloutPool` persistent (`ProcessPoolExecutor`) chạy song song rollout & validation xác định 100% |
| `evaluate.py` | Đánh giá policy xác định (argmax có mask) trên tập val/test |
| `networks.py` | Mạng `Actor` (MLP chia sẻ theo dòng có mask) và `Critic` (`mean-pool + max-pool`, ~133K tham số) |
| `agent.py` | `PPOAgent`: chọn hành động, tính log-prob/entropy, PopArt value normalization, lưu/nạp checkpoint |
| `buffer.py` | `RolloutBuffer`: tính GAE và cache tensor trên device qua các epoch PPO |
| `kickstart.py` | Cơ chế dẫn đường thích nghi bằng OpenHeu (`u=1..100`) |
| `config_ppo.py` | Dataclass `PPOConfig` chứa toàn bộ siêu tham số PPO |
| `v9_run.py` | Kiểm soát nguồn dữ liệu V9, lưu/khôi phục trạng thái RNG nguyên tử, tính khoảng tin cậy 95% CI |
| `progress.py` | Thanh tiến trình ASCII thời gian thực, ghi `progress.log` và `live_status.json` |
| `schemas.py` | Định nghĩa cột cho `train_log.csv` và `val_log.csv` |
| `plotting.py` | Vẽ biểu đồ 8 khung `curves.png` |

### 3.5. `ot_ppo/inputs/`, `ot_ppo/scenario/`, `ot_ppo/policies/`, `ot_ppo/tests/`
- `inputs/`: Đọc `StaticParameters.xlsx` (`static_params.py`), lịch mổ baseline (`loader.py`), tham số ca cấp cứu (`ne_params.py`, `ne_runtime.py`, `deadlines.py`).
- `scenario/`: Nạp ngân hàng kịch bản tuần (`providers.py`, `schema.py`, `monte_carlo.py`, `sampling.py`).
- `policies/`: Heuristic đối chứng `open_plan_policy.py` (**OpenHeu** dùng trong V9) + các policy cũ.
- `tests/`: Toàn bộ bộ test tự động (`pytest`).

---

## 4. Các script trong `tools/` và `G12_Reactive/`

- **`run_train.py` (gốc) / `tools/run/kaggle_run.py`**: Script chính để chạy train trên máy local hoặc Kaggle.
- **`tools/run/precompute_open_train.py`**: Tiền tính trước 2.000 tuần `open_u` lưu vào `data_processed/open_u_train_v9k.json` (chỉ cần chạy 1 lần).
- **`tools/run/verify_speedup.py`**: Đối chứng khớp 100% trajectory với `results/_verify_baseline.json` và đo tốc độ 1w/4w/8w.
- **`tools/run/export_kaggle_bundle.py`**: Đóng gói nhanh 1 file `.zip` gọn sạch chỉ chứa code/data/model cần thiết để upload lên Kaggle.
- **`G12_Reactive/jobs_v4.py`**: Khai báo thông số 15 job (`P0`, `P1`, `P2`, `P0_noGP`, `Alt1`, `Alt2`, `S0`–`S8`).
- **`G12_Reactive/preflight.py`**: Test kiểm tra nhanh PyTorch/CUDA (2 giây).
- **`G12_Reactive/improvement.py`**: Tự động xuất bảng & hình `% cải thiện` của PPO so với OpenHeu sau mỗi đợt validation.
- *Các thư mục phụ trong `tools/`* (`data_prep/`, `baseline/`, `gp_spot/`, `gp/`, `audit/`, `smoke/`): Script tạo dữ liệu và huấn luyện GP offline trước đó (chỉ chạy lại nếu xây mới dataset/GP).

---

## 5. Nội dung đã gom vào `_docs_and_archive/`

Không có file nào bị xóa; các mục cũ ở cấp gốc chỉ được gom gọn vào `_docs_and_archive/`:
- `_docs_and_archive/guides/`: Các file hướng dẫn/tài liệu lẻ (`00_HUONG_DAN_CHAY.html`, `00_MO_TOI_TRUOC.md`, `02_KET_QUA_RA_SOAT.md`, `ASSUMPTIONS.md`, `BAT_DAU_G12.md`, PDF/DOCX).
- `_docs_and_archive/{archive, audit, backup_gp_8features, checks, Claude outputs, docs, Paper, Result report, update}/`: Tài liệu nghiên cứu, lịch sử kiểm tra và bản sao lưu cũ.

---

## 6. Lệnh chạy nhanh (từ thư mục `PPO_newest/PPO/PPO`)

### A. Tiền tính cache `open_u` (chạy 1 lần duy nhất, ~10 phút với 8 workers)
```powershell
.\.venv\Scripts\python.exe tools\run\precompute_open_train.py --workers 8
```

### B. Train trực tiếp trên máy local (6–8 workers — mát máy, tự lưu checkpoint & chạy tiếp)
```powershell
.\.venv\Scripts\python.exe run_train.py P0 --workers 8 --device cpu --auto-resume
```
*(Muốn giới hạn mỗi lần chạy 1 giờ rồi tự dừng êm: thêm `--max-hours 1.0`. Lần sau chạy lại y hệt lệnh cũ để tiếp tục.)*

### C. Theo dõi tiến độ từ cửa sổ PowerShell khác
```powershell
Get-Content -Wait "results\plan_v4_fast\P0\log\progress.log"
Get-Content "results\plan_v4_fast\P0\log\live_status.json"
```
Biểu đồ học được cập nhật tự động sau mỗi đợt val tại `results\plan_v4_fast\P0\log\curves.png`.

### D. Đóng gói sạch và chạy trên Kaggle (T4 hoặc 2× T4)
```powershell
# 1) Tạo file ZIP sạch ở máy local (tự kèm cache open_u nếu đã chạy bước A):
.\.venv\Scripts\python.exe tools\run\export_kaggle_bundle.py --output results\kaggle_bundle.zip
```
Trên Kaggle Notebook (sau khi upload & giải nén bundle):
```bash
pip install -q scikit-learn==1.9.1 numba openpyxl gymnasium

# 1 seed nhanh nhất (4 CPU workers + T4, dừng êm trước mốc 12h):
python run_train.py P0 --workers 4 --device auto --auto-resume --max-hours 11.2 --output /kaggle/working/plan_v4_fast

# Hoặc 2 seed song song trên 2x T4:
python run_train.py P0 P1 --dual-gpu --workers 4 --auto-resume --max-hours 11.2 --output /kaggle/working/plan_v4_fast
```

### E. Kiểm chứng lại 100% trajectory & chạy `pytest`
```powershell
.\.venv\Scripts\python.exe tools\run\verify_speedup.py --verify results\_verify_baseline.json --workers 1,4
.\.venv\Scripts\python.exe -m pytest ot_ppo/tests/test_plan_env.py ot_ppo/tests/test_plan_options.py ot_ppo/tests/test_P08B_p_wait.py ot_ppo/tests/test_G1_predict.py ot_ppo/tests/test_V9_ppo_training.py ot_ppo/tests/test_kickstart.py ot_ppo/tests/test_T7_train.py -q
```

> **Lưu ý G12:** `CHAY_G12.py` kiểm tra SHA-256 theo `G12_Reactive/reference.json` của bản chưa tối ưu. Để chạy bản đã tối ưu, hãy luôn dùng `run_train.py` (hoặc `G12_Reactive/jobs_v4.py --workers N --run`) và `--auto-resume` nhất quán trên cùng một bản code.
