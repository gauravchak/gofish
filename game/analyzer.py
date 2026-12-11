"""Post-Game Luck-vs-Skill Deal Analyzer (Bot Replays for Completed Matches).

Once a human (or mixed) game ends, replays the exact starting deal using strong
bots in EVERY seat to answer two family-favorite questions:
  1. Starting-Hand Win Probability: If strong bots keep everyone's EXACT dealt
     6-card hands and first Shown card across N random shuffles of the hidden
     deck, what was each player's fair chance of winning from the deal?
  2. Exact-Deck Bot Replay: If our panel of strong bots plays the EXACT same
     starting hands AND exact same hidden deck order, who wins?

Combining both gives each player's Expected Deal Win Probability E[Win | Deal]
and their Skill Alpha (Actual Outcome - E[Win | Deal]) — powering Luck-Adjusted
Skill Elo ratings in family.json!
"""

import copy
import math
import random
import threading

from bots import HAS_TORCH, create_bot
from bots.heuristic import (
    VALID_SET_MASKS,
    is_winning_hand_ids,
    score_hand,
)
from game.engine import GameEngine
from game.rules import card_label, card_to_id, id_to_card, sort_cards

_VALID_SET_MASK_LIST = tuple(sorted(VALID_SET_MASKS))
_OPENING_TD_LOCK = threading.Lock()
_OPENING_TD_BOT = None


def _get_opening_td_bot():
  """Returns a cached TDValueBot instance for sub-millisecond deal checks."""
  global _OPENING_TD_BOT
  if not HAS_TORCH:
    return None
  if _OPENING_TD_BOT is None:
    with _OPENING_TD_LOCK:
      if _OPENING_TD_BOT is None:
        _OPENING_TD_BOT = create_bot('rl_td_value')
  return _OPENING_TD_BOT


def estimate_opening_win_probs(
    hands,
    shown_card,
    deck_remaining,
    starter_idx=0,
    use_torch=True,
):
  """Estimates per-seat opening win probabilities via calibrated softmax (<1 ms).

  Used to reject overly lopsided starting deals (min prob < 1/(2n)) before
  live web games start, falling back to Heuristic hand scores when PyTorch
  is not installed.
  """
  del starter_idx
  n = len(hands)
  if n <= 0:
    return []

  hand_id_lists = [sorted(card_to_id(c) for c in h) for h in hands]
  pre_wins = [is_winning_hand_ids(h_ids) for h_ids in hand_id_lists]
  if any(pre_wins):
    win_count = sum(1 for w in pre_wins if w)
    return [(1.0 / win_count) if w else 0.0 for w in pre_wins]

  shown_id = card_to_id(shown_card)
  full_mask = (1 << 52) - 1
  unseens = []
  for h_ids in hand_id_lists:
    unseen = full_mask ^ (1 << shown_id)
    for cid in h_ids:
      unseen ^= 1 << cid
    unseens.append(unseen)

  logits = None
  td_bot = _get_opening_td_bot() if use_torch else None
  if td_bot is not None:
    from ml.features import extract_afterstate_features

    feat_rows = [
        extract_afterstate_features(
            h_ids, unseen, deck_remaining, set(), set(), num_players=n
        )
        for h_ids, unseen in zip(hand_id_lists, unseens)
    ]
    preds = td_bot.net.predict_batch(feat_rows)
    logits = []
    for p in preds:
      clamped = min(max(float(p), 1e-4), 1.0 - 1e-4)
      logits.append(1.5 * math.log(clamped / (1.0 - clamped)))
  else:
    logits = [
        0.015 * score_hand(h_ids, unseen)
        for h_ids, unseen in zip(hand_id_lists, unseens)
    ]

  max_l = max(logits)
  exps = [math.exp(x - max_l) for x in logits]
  total = sum(exps)
  return [e / total for e in exps]


def _min_cards_to_win(hand_cards):
  """Returns exact minimum card replacements needed to form two valid 3-card sets."""
  if not hand_cards:
    return None
  hand_mask = 0
  for c in hand_cards:
    hand_mask |= 1 << card_to_id(c)
  best_overlap = 0
  n_sets = len(_VALID_SET_MASK_LIST)
  for i in range(n_sets):
    m1 = _VALID_SET_MASK_LIST[i]
    for j in range(i + 1, n_sets):
      m2 = _VALID_SET_MASK_LIST[j]
      if m1 & m2:
        continue
      overlap = (hand_mask & (m1 | m2)).bit_count()
      if overlap > best_overlap:
        best_overlap = overlap
        if best_overlap == 6:
          return 0
  return max(0, 6 - best_overlap)


def _make_replay_engine(players, hands, deck, shown, starter_idx=0):
  """Creates a fresh headless GameEngine initialized to an exact starting deal."""
  eng = GameEngine(logger=None, family_store=None)
  for idx, p in enumerate(players):
    eng.join_player(f'sim:{idx}', p['name'], player_type=p.get('type', 'human'))
  eng.start_match(seed=1, starter_idx=starter_idx)
  eng.hands = copy.deepcopy(hands)
  eng.deck = copy.deepcopy(deck)
  eng.shown = copy.deepcopy(shown)
  eng.turn = int(starter_idx) % len(players)
  eng.turn_number = 0
  eng.step_count = 0
  eng.phase = 'DRAW'
  eng.last_picked_shown = None
  eng.last_drawn_card = None
  eng.public_history = []
  eng.recent_moves = []
  return eng


def _play_with_bot(eng, bot):
  """Plays out a GameEngine to completion with `bot` controlling every seat."""
  while eng.winner is None:
    p = eng.turn
    obs = eng.get_observation(p)
    if eng.phase == 'DRAW':
      res = eng.draw(p, bot.choose_draw(obs))
    else:
      res = eng.discard(p, bot.choose_discard(obs), by_index=False)
    if not res['ok']:
      raise RuntimeError(f'Replay bot {bot.name} made illegal move: {res}')
  return eng.winner_idx, eng.turn_number


def _verdict_for_player(is_winner, is_draw, expected_prob, num_players):
  """Returns a fun, readable Luck-vs-Skill verdict badge for a player."""
  fair = 1.0 / max(num_players, 2)
  if is_draw:
    if expected_prob < fair - 0.12:
      return ('🛡️ Resilient Draw', 'Held a tough deal to a draw!')
    if expected_prob > fair + 0.12:
      return ('😅 Escaped Draw', 'Had the stronger cards but ended in a draw.')
    return ('🤝 Even Draw', 'Closely matched deal ended in a draw.')

  if is_winner:
    if expected_prob <= fair - 0.14:
      return ('🔥 Giant Killer!', 'Won despite getting a tough deal — pure skill!')
    if expected_prob >= fair + 0.14:
      return ('🍀 Lucky Deal', 'Got great cards and converted them cleanly.')
    return ('💪 Well Played!', 'Won a balanced deal with solid play.')

  if expected_prob >= fair + 0.14:
    return ('😬 Missed Chance', 'Strong starting cards — bots won most replays here!')
  if expected_prob <= fair - 0.14:
    return ('🛡️ Tough Cards', 'Unlucky deal — even top bots struggled in this seat!')
  return ('⚔️ Close Battle', 'Balanced deal that could have gone either way.')


def _score_trajectory_decisions(players, trajectory):
  """Uses TDValueBot V(s) to measure per-turn Play Quality & Incremental Win Prob."""
  n = len(players)
  per_seat = [
      {
          'play_quality_pct': None,
          'optimal_moves': 0,
          'total_decisions': 0,
          'incremental_wp_pct': 0.0,
          'mistake_cost_pct': 0.0,
          'biggest_mistake': '',
          'best_move': '',
      }
      for _ in range(n)
  ]
  if not trajectory or not HAS_TORCH:
    return per_seat, []

  from bots.heuristic import get_unseen_mask, is_winning_hand_ids
  from ml.features import extract_afterstate_features, get_table_context

  td_bot = create_bot('rl_td_value')
  regrets = [[] for _ in range(n)]
  gains = [[] for _ in range(n)]
  optimal = [0] * n
  max_mistake = [None] * n  # (regret, turn_num, desc)
  max_gain = [None] * n     # (gain, turn_num, desc)
  turn_log = []

  for step in trajectory:
    s = step.get('player')
    if s is None or not (0 <= s < n):
      continue
    phase = step.get('phase')
    turn_num = int(step.get('turn_number', 0)) + 1

    if phase == 'DRAW':
      legal_acts = step.get('legal_actions') or []
      shown_id = step.get('shown_card_id')
      chosen_act = step.get('action')
      if len(legal_acts) < 2 or shown_id is None or chosen_act not in ('T', 'S'):
        continue
      val_shown, val_hidden = td_bot.score_draw_options(
          step, compute_hidden_on_win=True
      )
      chosen_v = val_shown if chosen_act == 'S' else val_hidden
      best_v = max(val_shown, val_hidden)
      avg_v = 0.5 * (val_shown + val_hidden)
      regret = max(0.0, best_v - chosen_v)
      gain = chosen_v - avg_v
      regrets[s].append(regret)
      gains[s].append(gain)
      if regret <= 0.015:
        optimal[s] += 1

      shown_lbl = card_label(id_to_card(shown_id))
      if chosen_act == 'T' and val_shown >= 1.0:
        mistake_desc = (
            f'Turn {turn_num}: drew Hidden instead of picking winning Shown '
            f'{shown_lbl} (-{100.0 * regret:.0f}% win prob)'
        )
      elif chosen_act == 'T':
        mistake_desc = (
            f'Turn {turn_num}: drew Hidden instead of Shown {shown_lbl} '
            f'(-{100.0 * regret:.0f}% win prob)'
        )
      else:
        mistake_desc = (
            f'Turn {turn_num}: picked Shown {shown_lbl} instead of Hidden '
            f'(-{100.0 * regret:.0f}% win prob)'
        )
      gain_desc = (
          f'Turn {turn_num}: picked Shown {shown_lbl} (+{100.0 * gain:.0f}% vs avg)'
          if chosen_act == 'S'
          else f'Turn {turn_num}: drew Hidden (+{100.0 * gain:.0f}% vs avg)'
      )
      if max_mistake[s] is None or regret > max_mistake[s][0]:
        max_mistake[s] = (regret, turn_num, mistake_desc)
      if max_gain[s] is None or gain > max_gain[s][0]:
        max_gain[s] = (gain, turn_num, gain_desc)
      best_draw_lbl = f'Shown {shown_lbl}' if val_shown >= val_hidden else 'Hidden'
      chosen_draw_lbl = f'Shown {shown_lbl}' if chosen_act == 'S' else 'Hidden'
      turn_log.append({
          'turn': turn_num,
          'player': players[s]['name'],
          'phase': 'DRAW',
          'action': f'Draw {chosen_draw_lbl}',
          'best': best_draw_lbl,
          'regret_pct': round(100.0 * regret),
      })
      continue

    legal_ids = step.get('legal_action_ids') or []
    if phase != 'DISCARD' or len(legal_ids) < 2:
      continue

    hand7 = step['hand_ids']
    chosen_id = step.get('action_id')
    if chosen_id not in legal_ids:
      continue

    unseen_mask = get_unseen_mask(step)
    nw, nd, num_p, max_opp, recency = get_table_context(step)
    deck_rem = step.get('deck_remaining', 0)
    took_shown = step.get('last_picked_shown_id') is not None

    vals = []
    feat_rows = []
    feat_indices = []
    for idx, cid in enumerate(legal_ids):
      h_idx = hand7.index(cid)
      h6 = hand7[:h_idx] + hand7[h_idx + 1 :]
      if is_winning_hand_ids(h6):
        vals.append(1.0)
      else:
        vals.append(None)
        feat_indices.append(idx)
        feat_rows.append(
            extract_afterstate_features(
                h6,
                unseen_mask,
                deck_rem,
                nw,
                nd,
                discarded_id=cid,
                took_shown=took_shown,
                num_players=num_p,
                any_opp_shown_picks=max_opp,
                opp_pick_recency=recency,
            )
        )
    if feat_rows:
      preds = td_bot.net.predict_batch(feat_rows)
      for idx, pred in zip(feat_indices, preds):
        vals[idx] = float(pred)

    chosen_idx = legal_ids.index(chosen_id)
    chosen_v = vals[chosen_idx]
    best_v = max(vals)
    best_idx = vals.index(best_v)
    avg_v = sum(vals) / len(vals)

    regret = max(0.0, best_v - chosen_v)
    gain = chosen_v - avg_v
    regrets[s].append(regret)
    gains[s].append(gain)
    if regret <= 0.015:
      optimal[s] += 1

    turn_num = int(step.get('turn_number', 0)) + 1
    chosen_lbl = card_label(id_to_card(chosen_id))
    best_lbl = card_label(id_to_card(legal_ids[best_idx]))
    if max_mistake[s] is None or regret > max_mistake[s][0]:
      max_mistake[s] = (
          regret,
          turn_num,
          f'Turn {turn_num}: put down {chosen_lbl} instead of {best_lbl} (-{100.0 * regret:.0f}% win prob)',
      )
    if max_gain[s] is None or gain > max_gain[s][0]:
      max_gain[s] = (
          gain,
          turn_num,
          f'Turn {turn_num}: put down {chosen_lbl} (+{100.0 * gain:.0f}% vs avg)',
      )
    turn_log.append({
        'turn': turn_num,
        'player': players[s]['name'],
        'phase': 'DISCARD',
        'action': f'Put down {chosen_lbl}',
        'best': best_lbl,
        'regret_pct': round(100.0 * regret),
    })

  for s in range(n):
    total_d = len(regrets[s])
    if total_d == 0:
      continue
    mean_regret = sum(regrets[s]) / total_d
    per_seat[s] = {
        'play_quality_pct': round(100.0 * max(0.0, 1.0 - mean_regret / 0.12), 1),
        'optimal_moves': optimal[s],
        'total_decisions': total_d,
        'incremental_wp_pct': round(100.0 * sum(gains[s]), 1),
        'mistake_cost_pct': round(100.0 * sum(regrets[s]), 1),
        'biggest_mistake': (
            max_mistake[s][2]
            if max_mistake[s] is not None and max_mistake[s][0] >= 0.05
            else ''
        ),
        'best_move': (
            max_gain[s][2]
            if max_gain[s] is not None and max_gain[s][0] >= 0.05
            else ''
        ),
    }
  return per_seat, turn_log


def analyze_completed_deal(
    players,
    initial_hands,
    initial_deck,
    initial_shown,
    winner_idx,
    num_shuffles=0,
    seed=42,
    trajectory=None,
    final_hands=None,
    starter_idx=0,
):
  """Replays a finished deal with top bots on the exact deck and scores human turns.

  Returns a JSON-serializable report with exact-deck bot replay wins,
  expected win probability, Skill Alpha, turn-by-turn RL Play Quality %,
  incremental win probability gained, verdict badges, and starting hands.
  """
  n = len(players)
  if n < 2 or len(initial_hands) != n:
    raise ValueError('Invalid completed deal snapshot for analysis.')

  heur_bot = create_bot('heuristic')
  if HAS_TORCH:
    td_bot = create_bot('rl_td_value')
    exact_panel = [
        ('AlphaZero', create_bot('rl_alphazero')),
        ('Distilled', create_bot('rl_distilled')),
        ('TD Value', td_bot),
        ('Double DQN', create_bot('rl_q_learning')),
        ('X-Ray GRPO', create_bot('rl_grpo_xray')),
        ('PPO', create_bot('rl_policy_gradient')),
    ]
    shuffle_bots = [td_bot, heur_bot]
  else:
    exact_panel = [
        ('Heuristic', heur_bot),
        ('Tree 1-Level', create_bot('tree_1ply')),
    ]
    shuffle_bots = [heur_bot]

  rng = random.Random(seed)

  hand_probs = [0.0] * n
  if num_shuffles > 0:
    hand_scores = [0.0] * n
    for i in range(num_shuffles):
      shuffled_deck = copy.deepcopy(initial_deck)
      rng.shuffle(shuffled_deck)
      eng = _make_replay_engine(
          players, initial_hands, shuffled_deck, initial_shown, starter_idx=starter_idx
      )
      bot = shuffle_bots[i % len(shuffle_bots)]
      w_idx, _ = _play_with_bot(eng, bot)
      if w_idx is None:
        for s in range(n):
          hand_scores[s] += 1.0 / n
      else:
        hand_scores[w_idx] += 1.0
    hand_probs = [sc / num_shuffles for sc in hand_scores]

  # Replay the EXACT dealt hands AND exact deck order across all bots in the panel.
  exact_scores = [0.0] * n
  exact_bot_wins = [0] * n
  panel_results = []
  for label, bot in exact_panel:
    eng = _make_replay_engine(
        players, initial_hands, initial_deck, initial_shown, starter_idx=starter_idx
    )
    w_idx, turns = _play_with_bot(eng, bot)
    if w_idx is None:
      for s in range(n):
        exact_scores[s] += 1.0 / n
      winner_name = 'Draw'
    else:
      exact_scores[w_idx] += 1.0
      exact_bot_wins[w_idx] += 1
      winner_name = players[w_idx]['name']
    panel_results.append({
        'bot': label,
        'winner': winner_name,
        'winner_idx': w_idx,
        'turns': turns,
    })

  panel_len = max(len(exact_panel), 1)
  # Light Laplace smoothing avoids hard 0% / 100% spikes on 1 exact deck.
  exact_probs = [
      (exact_scores[s] + 0.15) / (panel_len + 0.15 * n) for s in range(n)
  ]

  if num_shuffles > 0:
    raw_expected = [0.60 * hand_probs[s] + 0.40 * exact_probs[s] for s in range(n)]
    tot_exp = sum(raw_expected) or 1.0
    expected_probs = [p / tot_exp for p in raw_expected]
  else:
    expected_probs = exact_probs

  decision_stats, turn_log = _score_trajectory_decisions(players, trajectory)

  is_draw = winner_idx is None
  player_reports = []
  for s, p in enumerate(players):
    is_winner = (not is_draw) and (winner_idx == s)
    actual = (1.0 / n) if is_draw else (1.0 if is_winner else 0.0)
    alpha = actual - expected_probs[s]
    badge, detail = _verdict_for_player(is_winner, is_draw, expected_probs[s], n)
    d_stat = decision_stats[s]
    if final_hands is not None and s < len(final_hands):
      final_hand_labels = [card_label(c) for c in sort_cards(final_hands[s])]
      cards_to_win = 0 if is_winner else _min_cards_to_win(final_hands[s])
    else:
      final_hand_labels = None
      cards_to_win = 0 if is_winner else None
    player_reports.append({
        'seat': s,
        'name': p['name'],
        'is_bot': str(p.get('type', 'human')).startswith('bot:'),
        'starting_hand': [card_label(c) for c in sort_cards(initial_hands[s])],
        'final_hand': final_hand_labels,
        'cards_to_win': cards_to_win,
        'actual_score': round(actual, 3),
        'won': is_winner,
        'hand_win_pct': round(100.0 * hand_probs[s], 1),
        'exact_deck_wins': exact_bot_wins[s],
        'exact_deck_total': len(exact_panel),
        'exact_deck_pct': round(100.0 * exact_probs[s], 1),
        'expected_win_prob': round(expected_probs[s], 4),
        'expected_win_pct': round(100.0 * expected_probs[s], 1),
        'skill_alpha_pct': round(100.0 * alpha, 1),
        'play_quality_pct': d_stat['play_quality_pct'],
        'optimal_moves': d_stat['optimal_moves'],
        'total_decisions': d_stat['total_decisions'],
        'incremental_wp_pct': d_stat['incremental_wp_pct'],
        'mistake_cost_pct': d_stat['mistake_cost_pct'],
        'biggest_mistake': d_stat['biggest_mistake'],
        'best_move': d_stat['best_move'],
        'verdict': badge,
        'verdict_detail': detail,
    })

  # Headline summary answering: "Was this game Luck or Skill?"
  if is_draw:
    headline = '🤝 Draw game — check who outperformed their starting cards!'
  else:
    w_rep = player_reports[winner_idx]
    fair_pct = 100.0 / n
    if w_rep['expected_win_pct'] <= fair_pct - 14.0:
      headline = (
          f"🔥 Pure Skill Upset! {w_rep['name']} won despite bots only giving "
          f"that deal a {w_rep['expected_win_pct']:.0f}% chance!"
      )
    elif w_rep['expected_win_pct'] >= fair_pct + 14.0:
      headline = (
          f"🍀 Strong Deal Converted! Bots favored {w_rep['name']}'s cards at "
          f"{w_rep['expected_win_pct']:.0f}% ({w_rep['exact_deck_wins']}/{w_rep['exact_deck_total']} "
          f"exact-deck bots also won there)."
      )
    else:
      headline = (
          f"💪 Earned Victory! It was a close deal ({w_rep['expected_win_pct']:.0f}% expected) "
          f"and {w_rep['name']} closed it out!"
      )

  avg_bot_turns = round(
      sum(r['turns'] for r in panel_results) / max(len(panel_results), 1), 1
  )

  return {
      'headline': headline,
      'starting_shown': card_label(initial_shown[-1]) if initial_shown else '?',
      'num_shuffles': num_shuffles,
      'panel_size': len(exact_panel),
      'avg_bot_turns': avg_bot_turns,
      'panel_results': panel_results,
      'players': player_reports,
      'expected_win_probs': expected_probs,
      'turn_log': turn_log[:80],
  }
