"""Reinforcement-learning components (methodology steps 05–07)."""

import json

from .. import ROOT

RL_CONFIG_PATH = ROOT / "configs" / "rl.json"


def load_rl_config(path=None) -> dict:
    return json.loads((path or RL_CONFIG_PATH).read_text())
