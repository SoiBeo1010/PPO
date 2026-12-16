# `ot_ppo/predict/pwait/` – Spot GP & `P_wait` Package (Prompt 08B)

Module dự báo độ chờ `P_chờ` theo từng khung rảnh cấp chỗ `(OR, bác sĩ)`:

- `spot_windows.py`: Liệt kê mọi khung rảnh hợp lệ liên tục trong `[t, t + 12h]` tuân thủ luật 08A (`Window`, `enumerate_windows`).
- `gp_spot_model.py`: Wrapper cho GP cấp chỗ 6 đặc trưng (`GPSpotModel`, `predict_fast`, `predict_spot` kèm hệ số conformal `kappa`).
- `p_wait.py`: Mô phỏng dòng chỗ trống liên tục với ngân hàng số ngẫu nhiên cố định (`PWaitRNG`), cung cấp bản chuẩn (`simulate_specialty_reference`) và bản Numba (`simulate_specialty_fast`).

Xem tài liệu đầy đủ, công thức, luật nghiệp vụ, hướng dẫn chạy lại và các xấp xỉ tại:
- `docs/GP_P_cho/GP_P_cho_README.md`
- `docs/GP_P_cho/GP_trong_state_PPO_P_cho_ban_chot.docx`
