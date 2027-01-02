"""实时入口与离线复核共用的挑战计划。"""
import json
from pathlib import Path

from .fast_match import FastExpressionMatcher
from .session import make_plan
from .templates import load_templates


class ChallengeBank(dict):
    """保留现有 (计划, 模板字典) 接口，匹配器不占用动作键。"""

    def __init__(self, templates, matcher):
        super().__init__(templates)
        self.matcher = matcher


def load_plan(path):
    path = Path(path)
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(raw, dict) or set(raw)-{"actions", "response_limit_ms", "templates", "matcher"}:
        raise ValueError("计划仅支持 actions、response_limit_ms、templates、matcher")
    actions = raw.get("actions")
    if not isinstance(actions, list) or not actions or not all(isinstance(a, str) for a in actions):
        raise ValueError("actions 须为非空动作列表")
    limit = raw.get("response_limit_ms", 1500)
    if type(limit) is not int or limit <= 300:
        raise ValueError("response_limit_ms 应为超过 300 的整数")
    bank = {}
    if "templates" in raw:
        name = raw["templates"]
        if not isinstance(name, str) or not name.strip():
            raise ValueError("templates 应为模板库路径")
        bank = load_templates(path.parent / name)
    if "matcher" in raw:
        name = raw["matcher"]
        if not isinstance(name, str) or not name.strip():
            raise ValueError("matcher 应为 V1 模型路径")
        try:
            bank = ChallengeBank(bank, FastExpressionMatcher.load(path.parent / name))
        except (OSError, KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"无法加载 V1 匹配器 {name}，请检查路径和模型格式：{exc}") from exc
    return make_plan(actions, bank, response_limit_ms=limit), bank
