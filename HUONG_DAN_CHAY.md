# Hướng dẫn chạy nhanh

Cần Python 3.9+. Mở terminal trong thư mục `smart_warehouse_ai` (thư mục chứa file này).

```
python -m unittest discover -s tests -v                    # 7 test, phải ra OK
python evaluate.py --agent agent.py --seeds 10 --slip 0.2  # chấm như thầy: success=100%, reward=11.317
python run_experiments.py                                  # BFS vs value iteration, đổi slip, map ngẫu nhiên -> results/
python evaluate_extra.py                                   # 40 bản đồ bổ sung -> results/extra_maps.txt
python web/server.py                                       # giao diện web: mở http://127.0.0.1:8765 (Ctrl+C để tắt)
```

Lỗi `No module named core` / `Start directory is not importable` / `Agent not found`:
terminal đang đứng sai thư mục, chạy `cd smart_warehouse_ai` trước.

`slide_report.pdf` là bản xuất từ Canva (sửa trên Canva rồi xuất lại PDF), không tạo bằng code.

Không sửa `core/` và `web/` (đề cấm). File được chấm là `agent.py`, class `Agent`.
