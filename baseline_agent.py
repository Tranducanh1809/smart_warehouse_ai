"""Baseline để so sánh với Agent (value iteration) trong thí nghiệm.

KHÔNG phải bản nộp. Bộ chấm chỉ đọc class Agent trong agent.py.
TODO (nhóm tự viết): cài đặt BaselineAgent, rồi thêm vào AGENTS trong run_experiments.py.
"""

from agent import ACTIONS


class BaselineAgent:
    """TODO: baseline của nhóm (ví dụ BFS lập lại mỗi bước)."""

    def reset(self, obs):
        # TODO: đọc grid, pickup, goal từ obs.
        raise NotImplementedError

    def act(self, obs):
        # TODO: trả về một trong ACTIONS.
        raise NotImplementedError
