"""Human-like named bot personalities for fun, varied family matches.

Personalities tune risk appetite, Shown-card aggression, and defensive blocking
on top of our clean Heuristic & Expectimax engines:
  - Bold Collector:    Chases Shown cards aggressively to build fast combos.
  - Defensive Blocker: Watches opponent Shown picks closely; refuses to feed sets.
  - Speed Runner:      Plays high-tempo 1-level lookahead chasing quick wins.
"""

from bots.heuristic import (
    WIN_SCORE,
    HeuristicBot,
    best_discard_score,
    get_unseen_mask,
    score_hand,
)
from bots.tree_bot import TreeBot


class BoldCollectorBot(HeuristicBot):
  """Aggressive Shown-pile chaser: loves grabbing visible upgrades."""

  name = '🎯 Bold Collector (Aggressive)'
  player_type = 'bot:bold_collector'

  def __init__(self):
    super().__init__(danger_weight=0.4, shown_info_cost=-1.5)

  def choose_draw(self, obs):
    legal = obs['legal_actions']
    if len(legal) == 1:
      return legal[0]
    hand6 = obs['hand_ids']
    shown_id = obs['shown_card_id']
    unseen_mask = get_unseen_mask(obs)
    current_score = score_hand(hand6, unseen_mask)
    if_take_shown = best_discard_score(
        hand6 + [shown_id], unseen_mask, forbidden_id=shown_id
    )
    if if_take_shown >= WIN_SCORE:
      self.last_thought = 'Snatched Shown — winning hand!'
      return 'S'
    if if_take_shown > current_score + 0.5:
      self.last_thought = (
          f'Bold grab from Shown ({if_take_shown:.1f} vs {current_score:.1f})!'
      )
      return 'S'
    self.last_thought = 'Passed on Shown — hunting Hidden Deck!'
    return 'T'


class DefensiveBlockerBot(HeuristicBot):
  """Cautious table watcher: heavily penalizes discarding cards opponents want."""

  name = '🛡️ Defensive Blocker (Cautious)'
  player_type = 'bot:defensive_blocker'

  def __init__(self):
    super().__init__(danger_weight=4.5, shown_info_cost=4.5)


class SpeedRunnerBot(TreeBot):
  """High-tempo 1-level lookahead bot that maximizes immediate win probability."""

  name = '⚡ Speed Runner (High Tempo)'
  player_type = 'bot:speed_runner'

  def __init__(self):
    super().__init__(depth=1, danger_weight=0.4, shown_info_cost=0.5, gamma=0.70)
    self.name = '⚡ Speed Runner (High Tempo)'
    self.player_type = 'bot:speed_runner'
