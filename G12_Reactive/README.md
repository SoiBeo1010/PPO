# G12 Reactive
Bắt đầu tại 00_MO_TOI_TRUOC.md trong gốc repo.
- 01_KE_HOACH_TRAINING.pdf giải thích thứ tự, chia máy, cấu hình và lịch giờ.
- BAT_DAU_G12.md là giao việc cho Codex và quy tắc theo dõi lỗi.
- G12_Reactive/docs/training/PROMPT_*.md là prompt riêng từng máy, dùng cùng runner CHAY_G12.py.
- G12_Reactive/docs/G12_Reactive_Method_V7.docx là phương pháp Reactive để viết report.
- team.py và jobs_v4.py là công cụ bên trong và phục vụ chuyển riêng một giai đoạn. Hướng dẫn người nhận dùng runner ở gốc.
Runner chờ tới 09h ngày 19/12 giờ Việt Nam trước test. WAIT là đang đợi lịch. Lab dùng CUDA, mặc định chỉ train P2 đến xong. Các máy khác dùng CPU. DONE chỉ áp dụng nhiệm vụ từng vai trò. Môi trường Python phải có dependency theo reference.json. Sửa lỗi tự động cần phiên Codex còn hoạt động và quyền thích hợp.
