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
import random

from bots import HAS_TORCH, create_bot
from game.engine import GameEngine
from game.rules import card_label, sort_cards


def _make_replay_engine(players, hands, deck, shown):
  """Creates a fresh headless GameEngine initialized to an exact starting deal."""
  eng = GameEngine(logger=None, family_store=None)
  for idx, p in enumerate(players):
    eng.join_player(f'sim:{idx}', p['name'], player_type=p.get('type', 'human'))
  eng.start_match(seed=1)
  eng.hands = copy.deepcopy(hands)
  eng.deck = copy.deepcopy(deck)
  eng.shown = copy.deepcopy(shown)
  eng.turn = 0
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


def analyze_completed_deal(
    players,
    initial_hands,
    initial_deck,
    initial_shown,
    winner_idx,
    num_shuffles=24,
    seed=42,
):
  """Replays a finished deal with strong bots to separate Card Luck from Skill.

  Returns a JSON-serializable report with per-player starting-hand win %,
  exact-deck bot replay wins, combined expected win probability, Skill Alpha,
  verdict badges, and revealed starting hands.
  """
  n = len(players)
  if n < 2 or len(initial_hands) != n:
    raise ValueError('Invalid completed deal snapshot for analysis.')

  # Load fast strong bots for both shuffled-deck simulations & exact-deck panel.
  heur_bot = create_bot('heuristic')
  if HAS_TORCH:
    ddqn_bot = create_bot('rl_q_learning')
    exact_panel = [
        ('Double DQN', ddqn_bot),
        ('TD Value', create_bot('rl_td_value')),
        ('X-Ray GRPO', create_bot('rl_grpo_xray')),
        ('PPO', create_bot('rl_policy_gradient')),
        ('Heuristic', heur_bot),
    ]
    shuffle_bots = [ddqn_bot, heur_bot]
  else:
    exact_panel = [
        ('Heuristic', heur_bot),
        ('Tree 1-Level', create_bot('tree_1ply')),
    ]
    shuffle_bots = [heur_bot]

  rng = random.Random(seed)

  # 1. Starting-Hand Win Probability: keep exact dealt 6-card hands + Shown,
  # shuffle the hidden deck N times, and play every seat with strong bots!
  hand_scores = [0.0] * n
  total_turns_shuffle = 0
  for i in range(num_shuffles):
    shuffled_deck = copy.deepcopy(initial_deck)
    rng.shuffle(shuffled_deck)
    eng = _make_replay_engine(players, initial_hands, shuffled_deck, initial_shown)
    bot = shuffle_bots[i % len(shuffle_bots)]
    w_idx, turns = _play_with_bot(eng, bot)
    total_turns_shuffle += turns
    if w_idx is None:
      for s in range(n):
        hand_scores[s] += 1.0 / n
    else:
      hand_scores[w_idx] += 1.0

  hand_probs = [sc / max(num_shuffles, 1) for sc in hand_scores]

  # 2. Exact-Deck Bot Panel: replay the EXACT dealt hands AND exact deck order
  # across all strong bots in our panel!
  exact_scores = [0.0] * n
  exact_bot_wins = [0] * n
  panel_results = []
  for label, bot in exact_panel:
    eng = _make_replay_engine(players, initial_hands, initial_deck, initial_shown)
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

  exact_probs = [sc / max(len(exact_panel), 1) for sc in exact_scores]

  # 3. Combine Starting-Hand Luck (60%) + Exact-Deck Draw Luck (40%) into one
  # normalized Expected Win Probability E[Win | Deal] summing strictly to 1.0!
  raw_expected = [
      0.60 * hand_probs[s] + 0.40 * exact_probs[s] for s in range(n)
  ]
  tot_exp = sum(raw_expected) or 1.0
  expected_probs = [p / tot_exp for p in raw_expected]

  is_draw = winner_idx is None
  player_reports = []
  for s, p in enumerate(players):
    is_winner = (not is_draw) and (winner_idx == s)
    actual = (1.0 / n) if is_draw else (1.0 if is_winner else 0.0)
    alpha = actual - expected_probs[s]
    badge, detail = _verdict_for_player(is_winner, is_draw, expected_probs[s], n)
    player_reports.append({
        'seat': s,
        'name': p['name'],
        'is_bot': str(p.get('type', 'human')).startswith('bot:'),
        'starting_hand': [card_label(c) for c in sort_cards(initial_hands[s])],
        'actual_score': round(actual, 3),
        'won': is_winner,
        'hand_win_pct': round(100.0 * hand_probs[s], 1),
        'exact_deck_wins': exact_bot_wins[s],
        'exact_deck_total': len(exact_panel),
        'exact_deck_pct': round(100.0 * exact_probs[s], 1),
        'expected_win_prob': round(expected_probs[s], 4),
        'expected_win_pct': round(100.0 * expected_probs[s], 1),
        'skill_alpha_pct': round(100.0 * alpha, 1),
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

  return {
      'headline': headline,
      'starting_shown': card_label(initial_shown[-1]) if initial_shown else '?',
      'num_shuffles': num_shuffles,
      'panel_size': len(exact_panel),
      'avg_bot_turns': round(total_turns_shuffle / max(num_shuffles, 1), 1),
      'panel_results': panel_results,
      'players': player_reports,
      'expected_win_probs': expected_probs,
  }
