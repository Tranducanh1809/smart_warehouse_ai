# Phân công nhóm

Điền họ tên và mã nhóm trước khi nộp. Bảng này chỉ ghi việc đã có trong thư mục, chưa gán tên vì người viết file không biết danh sách thành viên. Mỗi người cần đứng một hàng và có phần kiểm thử chéo.

| Thành viên | Phần đã làm | Minh chứng trong repo | Kiểm thử chéo |
|---|---|---|---|
| (họ tên 1) | Mô hình chuyển trạng thái và value iteration trong `Agent` | `agent.py`: `move_result`, `predict_outcomes`, `finite_horizon_policies` (tính trước mô hình chuyển trạng thái, nhanh ~12 lần), `Agent.reset`, `Agent.act` | Đọc `BaselineAgent` và chạy lại `python evaluate.py --agent agent.py --seeds 10 --slip 0.2` |
| (họ tên 2) | Baseline BFS và kịch bản thí nghiệm | `agent.py`: `bfs_first_action`, `BaselineAgent`; `run_experiments.py` (gồm `_random_maps`: 4 cấu hình bản đồ ngẫu nhiên × 100 episode, đo thời gian `reset()`); `results/summary.json`, `results/summary.txt` | Đọc value iteration, đối chiếu một ô trên `warehouse_a` (hàng 1, cột 0) xem vì sao BFS chọn UP còn value iteration chọn DOWN |
| (họ tên 3, nếu nhóm đủ 3) | Báo cáo và đọc số liệu | `build_report.py`, `slide_report.pdf` | Chạy `python run_experiments.py` và kiểm tra bảng trong slide khớp `results/summary.txt` |

## Việc chung

- Không sửa `core/` và `web/`. Luật di chuyển và thưởng giữ nguyên của giảng viên.
- `tests/test_environment.py` chỉ đổi một assert: bản khung cũ luôn đi `UP` nên test chờ thất bại sau 100 bước. Sau khi có agent thật, test kiểm tra episode không trượt trên `warehouse_a`, seed 0, slip 0 thì giao được hàng và quỹ đạo dài đúng số bước.
- Bản được chấm là class `Agent`. `BaselineAgent` chỉ để so sánh, không đổi tên class nộp.

## Câu mỗi người cần nói được khi vấn đáp

1. Trạng thái là `(hàng, cột, đang cầm hàng)`. Vì sao không cần nhét seed vào trạng thái.
2. BFS và value iteration khác nhau ở ô sát tường dù cùng độ dài đường.
3. Ba số trên 30 episode, slip 0,2: success rate, mean reward, mean steps, và mean steps của các episode thành công.
4. Khi tăng slip, success rate trên mẫu này chưa đổi; reward giảm và số va chạm tăng.
5. Agent vẫn chạy trên bản đồ lạ: trên bản đồ ngẫu nhiên 8×8 đến 20×20, value iteration thành công 100% và hơn BFS về reward. Chi phí `reset()` cỡ vài chục ms ở bản đồ 8×8 và vài trăm ms ở bản đồ 20×20 (tùy máy, xem `results/summary.txt`), không cần huấn luyện.
