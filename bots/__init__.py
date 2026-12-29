"""Bot registry and Elo-based auto-matching for the web lobby and benchmarks.

If PyTorch is installed (pip install -r requirements-ml.txt), the trained PyTorch
RL and Ensemble bots are automatically registered and loaded from models/*.pt. Otherwise the
game runs cleanly with human + Random/Beginner/Heuristic/Tree players.
"""

import copy
import os
import random
import threading

from bots.base import BotPolicy, RandomBot
from bots.heuristic import HeuristicBot
from bots.ismcts_bot import ISMCTSBot
from bots.novice import NoviceBot
from bots.personalities import (
    BoldCollectorBot,
    DefensiveBlockerBot,
    SpeedRunnerBot,
)
from bots.tree_bot import TreeBot

try:
  import torch

  from ml.alphazero_bot import AlphaZeroLiteBot
  from ml.deepsets_bot import DeepSetsBot
  from ml.distill_bot import DistilledBot
  from ml.ensemble_bot import EnsembleBot
  from ml.grpo_bot import XRayGRPOBot
  from ml.policy_gradient import PolicyGradientBot
  from ml.q_learning import QLearningBot
  from ml.td_value import TDValueBot

  HAS_TORCH = True
  try:
    torch.set_num_threads(max(1, int(os.environ.get('GOFISH_TORCH_THREADS', '1'))))
  except (RuntimeError, ValueError):
    pass
  try:
    torch.set_num_interop_threads(1)
  except (RuntimeError, ValueError):
    pass
except ImportError:
  torch = None
  AlphaZeroLiteBot = None
  DeepSetsBot = None
  DistilledBot = None
  EnsembleBot = None
  PolicyGradientBot = None
  QLearningBot = None
  TDValueBot = None
  XRayGRPOBot = None
  HAS_TORCH = False

_BOT_CACHE_LOCK = threading.RLock()
_BOT_CACHE = {}

MODELS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'models'
)

RL_MODEL_PATHS = {
    'rl_td_value': os.path.join(MODELS_DIR, 'td_value_model.pt'),
    'rl_q_learning': os.path.join(MODELS_DIR, 'q_learning_model.pt'),
    'rl_deepsets': os.path.join(MODELS_DIR, 'deepsets_model.pt'),
    'rl_policy_gradient': os.path.join(MODELS_DIR, 'policy_gradient_model.pt'),
    'rl_alphazero': os.path.join(MODELS_DIR, 'alphazero_model.pt'),
    'rl_grpo_xray': os.path.join(MODELS_DIR, 'grpo_xray_model.pt'),
    'rl_distilled': os.path.join(MODELS_DIR, 'distilled_model.pt'),
}

_BASE_BOT_OPTIONS = (
    {'key': 'auto', 'label': 'Auto-Match by Elo (Recommended)'},
    {'key': 'random', 'label': 'Random Bot (Starter)'},
    {'key': 'novice', 'label': 'Beginner Bot (Very Easy)'},
    {'key': 'heuristic', 'label': 'Heuristic Bot (Easy)'},
    {'key': 'bold_collector', 'label': '🎯 Bold Collector (Aggressive)'},
    {'key': 'defensive_blocker', 'label': '🛡️ Defensive Blocker (Cautious)'},
    {'key': 'speed_runner', 'label': '⚡ Speed Runner (High Tempo)'},
    {'key': 'tree_1ply', 'label': 'Tree Bot — 1-Level (Medium)'},
    {'key': 'tree_2ply', 'label': 'Tree Bot — 2-Level (Hard)'},
    {'key': 'ismcts', 'label': '🔍 Belief Search Bot (ISMCTS)'},
)

_RL_BOT_OPTIONS = (
    {'key': 'rl_td_value', 'label': '🧠 RL Bot — TD Value (PyTorch)'},
    {'key': 'rl_q_learning', 'label': '🧠 RL Bot — Double DQN (PyTorch)'},
    {'key': 'rl_deepsets', 'label': '🧠 RL Bot — Card-Attention DeepSets (PyTorch)'},
    {'key': 'rl_policy_gradient', 'label': '🧠 RL Bot — PPO Policy Gradient (PyTorch)'},
    {'key': 'rl_grpo_xray', 'label': '🧠 RL Bot — X-Ray GRPO (PyTorch)'},
    {'key': 'rl_distilled', 'label': '🧠 RL Bot — Rollout Distilled (PyTorch)'},
    {'key': 'rl_ensemble_soft', 'label': '🧠 RL Ensemble — Soft Prob (Top-5)'},
    {'key': 'rl_ensemble_mode', 'label': '🧠 RL Ensemble — Mode Vote (Top-6)'},
    {'key': 'rl_alphazero', 'label': '🧠 RL + Tree Bot (AlphaZero-Lite)'},
)

BOT_OPTIONS = (
    _BASE_BOT_OPTIONS + _RL_BOT_OPTIONS if HAS_TORCH else _BASE_BOT_OPTIONS
)

# Starting Elo ratings for each computer tier in family.json so the leaderboard
# reflects relative bot difficulty right away.
BOT_STARTING_ELO = {
    'bot:random': 800.0,
    'bot:novice': 920.0,
    'bot:heuristic': 1020.0,
    'bot:bold_collector': 1020.0,
    'bot:defensive_blocker': 1040.0,
    'bot:speed_runner': 1070.0,
    'bot:tree_1ply': 1080.0,
    'bot:tree_2ply': 1140.0,
    'bot:ismcts': 1130.0,
    'bot:rl_td_value': 1080.0,
    'bot:rl_q_learning': 1140.0,
    'bot:rl_deepsets': 1140.0,
    'bot:rl_policy_gradient': 1120.0,
    'bot:rl_grpo_xray': 1100.0,
    'bot:rl_distilled': 1110.0,
    'bot:rl_ensemble_soft': 1170.0,
    'bot:rl_ensemble_mode': 1150.0,
    'bot:rl_alphazero': 1155.0,
}

# Elo thresholds for Auto-Match: brand-new players (1000 Elo) start with a warm-up
# game against Random Bot (1 win -> ~1008 Elo graduates to Beginner Bot!), and
# top human players (1185+) graduate into PyTorch RL Ensemble play when installed.
AUTO_MATCH_TIERS = (
    (1007.0, 'random'),
    (1035.0, 'novice'),
    (1085.0, 'heuristic'),
    (1140.0, 'tree_1ply'),
    (1185.0, 'tree_2ply'),
)


def choose_bot_for_elo(elo):
  """Picks a computer player key appropriate for the given human Elo rating."""
  rating = float(elo)
  for ceiling, bot_key in AUTO_MATCH_TIERS:
    if rating < ceiling:
      return bot_key
  return 'rl_ensemble_soft' if HAS_TORCH else 'tree_2ply'


def _set_eval_mode(bot):
  """Puts every PyTorch nn.Module attached to a bot (and nested bots) in eval mode."""
  if not HAS_TORCH or bot is None:
    return
  for attr_val in getattr(bot, '__dict__', {}).values():
    if isinstance(attr_val, torch.nn.Module):
      attr_val.eval()
  if hasattr(bot, 'members') and bot.members:
    for member in bot.members:
      _set_eval_mode(member)
  if hasattr(bot, 'value_bot') and bot.value_bot is not None:
    _set_eval_mode(bot.value_bot)


def _clone_inference_bot(bot):
  """Returns a lightweight wrapper sharing loaded weights but with fresh mutable state."""
  cloned = copy.copy(bot)
  if hasattr(cloned, 'last_thought'):
    cloned.last_thought = ''
  if hasattr(cloned, '_rng'):
    cloned._rng = random.Random()
  if hasattr(cloned, 'members') and cloned.members is not None:
    cloned.members = [_clone_inference_bot(m) for m in cloned.members]
  if hasattr(cloned, 'value_bot') and cloned.value_bot is not None:
    cloned.value_bot = _clone_inference_bot(cloned.value_bot)
  return cloned


def clear_bot_cache():
  """Clears cached inference bots (useful in tests)."""
  with _BOT_CACHE_LOCK:
    _BOT_CACHE.clear()


def _load_rl_bot(bot_key):
  if bot_key in ('rl_ensemble_soft', 'rl_ensemble_mode'):
    if not HAS_TORCH:
      raise RuntimeError(
          'PyTorch is not installed. Run: pip install -r requirements-ml.txt'
      )
    top5 = [
        create_bot(k)
        for k in (
            'rl_td_value',
            'rl_q_learning',
            'rl_grpo_xray',
            'rl_policy_gradient',
            'rl_distilled',
        )
    ]
    if bot_key == 'rl_ensemble_soft':
      return EnsembleBot(
          top5, mode='soft', name='RL Ensemble — Soft Prob (Top-5)'
      )
    return EnsembleBot(
        top5,
        mode='vote',
        name='RL Ensemble — Mode Vote (Top-5)',
    )
  if not HAS_TORCH:
    raise RuntimeError(
        'PyTorch is not installed. Run: pip install -r requirements-ml.txt'
    )
  if bot_key == 'rl_td_value':
    return TDValueBot(model_path=RL_MODEL_PATHS['rl_td_value'])
  if bot_key == 'rl_q_learning':
    return QLearningBot(model_path=RL_MODEL_PATHS['rl_q_learning'])
  if bot_key == 'rl_deepsets':
    return DeepSetsBot(model_path=RL_MODEL_PATHS['rl_deepsets'])
  if bot_key == 'rl_policy_gradient':
    return PolicyGradientBot(model_path=RL_MODEL_PATHS['rl_policy_gradient'])
  if bot_key == 'rl_grpo_xray':
    return XRayGRPOBot(model_path=RL_MODEL_PATHS['rl_grpo_xray'])
  if bot_key == 'rl_distilled':
    return DistilledBot(model_path=RL_MODEL_PATHS['rl_distilled'])
  if bot_key == 'rl_alphazero':
    return AlphaZeroLiteBot(model_path=RL_MODEL_PATHS['rl_alphazero'])
  raise ValueError(f'Unknown bot key: {bot_key}')


def create_bot(bot_key):
  """Instantiates a computer player by key (rules, tree, or cached PyTorch RL)."""
  if bot_key == 'random':
    return RandomBot()
  if bot_key == 'novice':
    return NoviceBot()
  if bot_key == 'heuristic':
    return HeuristicBot()
  if bot_key == 'bold_collector':
    return BoldCollectorBot()
  if bot_key == 'defensive_blocker':
    return DefensiveBlockerBot()
  if bot_key == 'speed_runner':
    return SpeedRunnerBot()
  if bot_key == 'tree_1ply':
    return TreeBot(depth=1)
  if bot_key == 'tree_2ply':
    return TreeBot(depth=2)
  if bot_key == 'ismcts':
    return ISMCTSBot()
  if bot_key in ('rl_ensemble_soft', 'rl_ensemble_mode') or bot_key in RL_MODEL_PATHS:
    with _BOT_CACHE_LOCK:
      cached = _BOT_CACHE.get(bot_key)
      if cached is None:
        cached = _load_rl_bot(bot_key)
        _set_eval_mode(cached)
        _BOT_CACHE[bot_key] = cached
      return _clone_inference_bot(cached)
  raise ValueError(f'Unknown bot key: {bot_key}')


__all__ = [
    'AUTO_MATCH_TIERS',
    'BOT_OPTIONS',
    'BOT_STARTING_ELO',
    'BoldCollectorBot',
    'BotPolicy',
    'DeepSetsBot',
    'DefensiveBlockerBot',
    'HAS_TORCH',
    'HeuristicBot',
    'ISMCTSBot',
    'NoviceBot',
    'PolicyGradientBot',
    'QLearningBot',
    'RL_MODEL_PATHS',
    'RandomBot',
    'SpeedRunnerBot',
    'TDValueBot',
    'TreeBot',
    'choose_bot_for_elo',
    'clear_bot_cache',
    'create_bot',
]
