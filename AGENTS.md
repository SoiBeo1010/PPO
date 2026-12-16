# Hướng dẫn cho trợ lý code (đọc trước khi làm bất cứ việc gì)

Dự án G12 Capstone: xếp lịch phòng mổ (GP dự đoán + PPO). Trả lời người dùng **bằng tiếng Việt, giải thích đơn giản**.

## Bắt đầu mỗi phiên
1. Đọc `results\v9_progress.md` (đang ở giai đoạn nào).
2. Đọc `docs\v9\V9_Prompt_MASTER_Codex_D3_den_P6.md` và làm tiếp từ giai đoạn chưa XONG. Không làm lại phần đã xong.
3. `DECISIONS_v9.md` (trong `docs\v9\`) ghi các quyết định đã chốt. Không tự đổi.

## Khi gặp lỗi
1. Dừng giai đoạn đang chạy. Lưu nguyên văn lỗi (lệnh, traceback) vào `results\v9_errors.md`.
2. Tìm nguyên nhân gốc trước khi sửa: tái hiện bằng ca nhỏ nhất, nói rõ vì sao lỗi.
3. Sửa tối thiểu. Chạy lại test liên quan (`.\.venv\Scripts\python.exe -m pytest <file test> -q -p no:cacheprovider --basetemp=results\_pytest_tmp`).
4. Không được làm "cho qua": không nới ngưỡng gate, không bỏ test, không sinh số giả. Muốn đổi tiêu chí thì hỏi người dùng.
5. Nếu lỗi nằm trong phần cấm sửa (`ot_ppo\env`, `ot_ppo\predict`, `networks.py`, `rolling_replan.py`) thì DỪNG, đề xuất cách sửa, chờ người dùng đồng ý.

## An toàn
- Thư mục `Baseline schedule` chỉ đọc. Không push. Không cài thư viện mới. Không đổi phiên bản trong `.venv`.
- Không xóa hay ghi đè dữ liệu, model, kết quả đã có; cần thay thế thì đổi tên bản cũ.
- Không dùng `git add -A`, `git reset --hard`, `git clean`, `git checkout -- .`. Chỉ `git add` đúng file mình tạo hoặc sửa.
- Lệnh chạy quá 10 phút: viết script chạy tiếp được, in một lệnh PowerShell cho người dùng.
