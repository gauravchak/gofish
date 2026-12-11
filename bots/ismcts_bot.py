"""Opponent-Aware Belief Search Bot (Determinized ISMCTS / 2-Player Lookahead).

Unlike 1-player Expectimax (which ignores what opponents do on their intervening
turns), ISMCTSBot models opponent beliefs and simulates the intervening turn:
  1. Builds K consistent belief worlds from strictly legal public observations:
       - Places every card opponents publicly picked from Shown into their hand.
       - Uses Bayesian belief weighting: unseen cards connecting to an opponent's
         Shown pickups are weighted 2.5x higher; cards matching their discards
         are weighted 0.4x lower.
  2. Evaluates every candidate move across the EXACT same K belief worlds
     (Common Random Numbers), explicitly simulating the next player's turn:
       - Does discarding card `c` let the opponent immediately pick `c` and WIN?
       - Does discarding `c` upgrade the opponent's hand from 1-away to ready?
       - How strong is our own expected hand after surviving the opponent's turn?
"""

import random

from bots.base import BotPolicy
from bots.heuristic import (
    SINGLE_PARTNER_MASKS,
    WIN_SCORE,
    best_discard_score,
    get_next_player_hints,
    get_unseen_mask,
    is_winning_hand_ids,
    mask_to_ids,
    pair_completers,
    score_hand,
)
from game.rules import card_label, id_to_card


class ISMCTSBot(BotPolicy):
  """Belief-Weighted Opponent-Turn Lookahead (Determinized ISMCTS) computer player."""

  name = 'Belief Search Bot (ISMCTS)'
  player_type = 'bot:ismcts'

  def __init__(self, num_worlds=16, opp_threat_weight=1.15, shown_info_cost=2.5):
    self.num_worlds = num_worlds
    self.opp_threat_weight = opp_threat_weight
    self.shown_info_cost = shown_info_cost

  def _sample_belief_worlds(self, obs, unseen_ids, next_wanted, next_discarded):
    """Samples K consistent (opp_hand6, next_deck_draw_id) belief worlds."""
    seed = (
        int(obs.get('step', 0)) * 10007
        + sum(obs['hand_ids']) * 97
        + int(obs.get('deck_remaining', 0)) * 13
        + (obs.get('shown_card_id') or 0)
    )
    rng = random.Random(seed)

    my_hand = set(obs['hand_ids'])
    discard_set = set(obs.get('discard_pile_ids', ()))
    known_opp = [
        cid for cid in next_wanted
        if cid not in my_hand and cid not in discard_set
    ][:6]
    need_opp = max(0, 6 - len(known_opp))

    # Bayesian weights for unseen cards likely held by next_player.
    weights = []
    for cid in unseen_ids:
      w = 1.0
      if any(pair_completers(cid, kw) for kw in known_opp):
        w *= 2.5
      if any(pair_completers(cid, dc) for dc in next_discarded):
        w *= 0.4
      weights.append(w)

    worlds = []
    n_unseen = len(unseen_ids)
    if n_unseen < need_opp:
      return worlds

    for _ in range(self.num_worlds):
      if need_opp == 0:
        opp_hand = list(known_opp)
        remaining = list(unseen_ids)
      else:
        # Weighted sampling without replacement via exponential race keys.
        keyed = [
            (rng.random() ** (1.0 / max(weights[i], 0.05)), unseen_ids[i])
            for i in range(n_unseen)
        ]
        keyed.sort(key=lambda item: item[0], reverse=True)
        opp_extra = [cid for _, cid in keyed[:need_opp]]
        opp_hand = known_opp + opp_extra
        remaining = [cid for _, cid in keyed[need_opp:]]

      opp_draw = remaining[0] if len(remaining) >= 1 else None
      my_next_draw = remaining[1] if len(remaining) >= 2 else None
      worlds.append((opp_hand, opp_draw, my_next_draw))
    return worlds

  def _eval_opponent_intervening_turn(
      self, discard_id, opp_hand, opp_draw, unseen_mask
  ):
    """Simulates next_player's response to our discard_id in one belief world.

    Returns (opp_wins_now, opp_gain_from_our_discard, opp_likely_took_our_card).
    """
    opp_unseen = unseen_mask
    # 1. Check if opponent picks our discard_id from Shown and wins immediately!
    opp_with_disc = opp_hand + [discard_id]
    for i in range(6):
      if is_winning_hand_ids(opp_with_disc[:i] + opp_with_disc[i + 1 :]):
        return True, 160.0, True

    base_opp = score_hand(opp_hand, opp_unseen)
    take_score = best_discard_score(
        opp_with_disc, opp_unseen, forbidden_id=discard_id
    )
    if take_score >= base_opp + 6.0:
      return False, take_score - base_opp, True

    # 2. Otherwise opponent draws from Hidden deck (`opp_draw`).
    if opp_draw is not None:
      opp_with_hidden = opp_hand + [opp_draw]
      for i in range(7):
        if is_winning_hand_ids(opp_with_hidden[:i] + opp_with_hidden[i + 1 :]):
          return True, 0.0, False
    return False, 0.0, False

  def score_discard_options(self, obs):
    """Scores every legal discard via belief-weighted 2-player lookahead."""
    hand7 = obs['hand_ids']
    legal_ids = list(obs['legal_action_ids'])
    unseen_mask = get_unseen_mask(obs)
    unseen_ids = mask_to_ids(unseen_mask)
    next_wanted, next_discarded = get_next_player_hints(obs)

    worlds = self._sample_belief_worlds(obs, unseen_ids, next_wanted, next_discarded)
    scored = []

    for cid in legal_ids:
      h_idx = hand7.index(cid)
      h6 = hand7[:h_idx] + hand7[h_idx + 1 :]
      if is_winning_hand_ids(h6):
        scored.append((cid, WIN_SCORE * 2.0))
        continue

      my_base = score_hand(h6, unseen_mask)
      if not worlds:
        scored.append((cid, my_base))
        continue

      relevant_mask = 0
      for hc in h6:
        relevant_mask |= SINGLE_PARTNER_MASKS[hc]

      total = 0.0
      for opp_hand, opp_draw, my_next_draw in worlds:
        opp_wins, opp_gain, _ = self._eval_opponent_intervening_turn(
            cid, opp_hand, opp_draw, unseen_mask
        )
        if opp_wins:
          # Huge penalty if this discard hands the opponent an instant win!
          total += my_base - self.opp_threat_weight * (
              220.0 if opp_gain > 0 else 80.0
          )
          continue

        # Simulate our own next draw if we survive the opponent's turn.
        if my_next_draw is not None and (relevant_mask & (1 << my_next_draw)):
          nxt_mask = unseen_mask ^ (1 << my_next_draw)
          my_next_val = max(
              my_base, best_discard_score(h6 + [my_next_draw], nxt_mask)
          )
        else:
          my_next_val = my_base

        total += (
            0.55 * my_base
            + 0.45 * my_next_val
            - self.opp_threat_weight * opp_gain
        )

      scored.append((cid, total / len(worlds)))

    return scored

  def choose_draw(self, obs):
    legal = obs['legal_actions']
    if len(legal) == 1:
      return legal[0]

    hand6 = obs['hand_ids']
    shown_id = obs['shown_card_id']
    unseen_mask = get_unseen_mask(obs)
    unseen_ids = mask_to_ids(unseen_mask)
    next_wanted, next_discarded = get_next_player_hints(obs)

    # Instant win from Shown?
    hand_with_shown = hand6 + [shown_id]
    for i in range(6):
      if is_winning_hand_ids(hand_with_shown[:i] + hand_with_shown[i + 1 :]):
        self.last_thought = 'Took Shown — completes a winning hand!'
        return 'S'

    worlds = self._sample_belief_worlds(obs, unseen_ids, next_wanted, next_discarded)
    if not worlds:
      val_shown = best_discard_score(
          hand_with_shown, unseen_mask, forbidden_id=shown_id
      )
      val_hidden = score_hand(hand6, unseen_mask)
    else:
      # Evaluate best discard after Taking Shown (including opponent's reply!).
      best_shown = -1e9
      for i in range(6):
        disc_id = hand_with_shown[i]
        h6 = hand_with_shown[:i] + hand_with_shown[i + 1 :]
        my_base = score_hand(h6, unseen_mask)
        w_sum = 0.0
        for opp_hand, opp_draw, _ in worlds:
          opp_wins, opp_gain, _ = self._eval_opponent_intervening_turn(
              disc_id, opp_hand, opp_draw, unseen_mask
          )
          w_sum += (
              my_base
              - (200.0 if (opp_wins and opp_gain > 0) else 0.0)
              - self.opp_threat_weight * opp_gain
          )
        cand = w_sum / len(worlds)
        if cand > best_shown:
          best_shown = cand
      val_shown = best_shown

      # Evaluate Drawing Hidden across the exact same K belief worlds!
      base_val = score_hand(hand6, unseen_mask)
      relevant_mask = 0
      for hc in hand6:
        relevant_mask |= SINGLE_PARTNER_MASKS[hc]
      h_sum = 0.0
      for _, opp_draw, my_draw in worlds:
        draw_id = my_draw if my_draw is not None else opp_draw
        if draw_id is None or not (relevant_mask & (1 << draw_id)):
          h_sum += base_val
        else:
          nxt_mask = unseen_mask ^ (1 << draw_id)
          h_sum += max(base_val, best_discard_score(hand6 + [draw_id], nxt_mask))
      val_hidden = h_sum / len(worlds)

    if val_shown - self.shown_info_cost > val_hidden:
      self.last_thought = (
          f'Took Shown (ISMCTS {val_shown:.1f} vs Hidden {val_hidden:.1f})'
      )
      return 'S'
    self.last_thought = (
        f'Drew Hidden (ISMCTS {val_hidden:.1f} vs Shown {val_shown:.1f})'
    )
    return 'T'

  def choose_discard(self, obs):
    scored = self.score_discard_options(obs)
    scored.sort(key=lambda item: item[1], reverse=True)
    best_cid, best_val = scored[0]
    card = id_to_card(best_cid)
    if best_val >= WIN_SCORE:
      self.last_thought = f'Put down {card_label(card)} — winning hand!'
    elif len(scored) >= 2:
      alt_cid, alt_val = scored[1]
      self.last_thought = (
          f'Put down {card_label(card)} (ISMCTS {best_val:.1f} vs '
          f'{card_label(id_to_card(alt_cid))} {alt_val:.1f})'
      )
    return card
