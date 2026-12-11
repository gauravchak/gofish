"""Official Two-Stage Luck-Adjusted Strategy Advantage & OCO Ranking Benchmark.

Stage 1 — Fixed Baseline Anchor (Paired Duplicate Deals):
  Measures how much EACH strategy beats our fixed Standard Baseline Pool
  (50% Heuristic Bot + 50% Tree Bot 1-Level) in EXCESS OF CARD LUCK using
  paired duplicate deals (exact same shuffled deck played from both seats!).

Stage 2 — Online Convex Optimization (OCO) Adaptive Head-to-Head Playoff:
  Solves the exact convex Bradley-Terry-Luce MLE (damped Newton-Raphson) on
  decisive duplicate sweeps, then runs Batch Sequential D-Optimal Experimental
  Design via Online Frank-Wolfe (with rank-1 Sherman-Morrison covariance
  updates, Chernoff/LUCB top-tier overlapping-CI focus, and CPU-cost
  discounting) to directly pit closely matched contenders and graph bridges
  against one another. Finally computes Max-Entropy Nash Averaging via Online
  Mirror Descent (Hedge) to verify non-transitivity / exploitability.

Saves results to models/advantage_leaderboard.json so http://localhost:7171/league
always displays the exact official Advantage + OCO Bradley-Terry Leaderboard!

Run:
  python3 -m scripts.benchmark_advantage --pairs-per-opp 1250 --oco-rounds 10
"""

import argparse
import json
import math
import multiprocessing as mp
import os
import time

import torch

from bots import MODELS_DIR, create_bot
from game import GameEngine
from ml.oco_ranking import (
    compute_nash_averaging,
    fit_bradley_terry_mle,
    select_next_matchups,
)

ADVANTAGE_LEADERBOARD_PATH = os.path.join(
    MODELS_DIR, 'advantage_leaderboard.json'
)


def _worker_eval_pairs(args):
  """Plays a chunk of paired duplicate deals in a worker process."""
  torch.set_num_threads(1)
  bot_key, opp_key, seed_start, n_pairs = args
  bot = create_bot(bot_key)
  opp = create_bot(opp_key)

  wins = losses = draws = 0
  sweeps_w = sweeps_l = splits = 0
  pair_scores = []

  for idx in range(n_pairs):
    deal_seed = seed_start + idx
    p_score = 0.0
    for swap in (0, 1):
      b0, b1 = (opp, bot) if swap else (bot, opp)
      eng = GameEngine(logger=None)
      eng.join_player('p0', b0.name, player_type=b0.player_type)
      eng.join_player('p1', b1.name, player_type=b1.player_type)
      eng.start_match(seed=deal_seed)
      while eng.winner is None:
        p = eng.turn
        obs = eng.get_observation(p)
        actor = b0 if p == 0 else b1
        if eng.phase == 'DRAW':
          eng.draw(p, actor.choose_draw(obs))
        else:
          eng.discard(p, actor.choose_discard(obs), by_index=False)
      seat = 1 if swap else 0
      if eng.winner_idx == seat:
        wins += 1
        p_score += 1.0
      elif eng.winner_idx is None:
        draws += 1
        p_score += 0.5
      else:
        losses += 1
    pair_scores.append(p_score / 2.0)
    if p_score > 1.0:
      sweeps_w += 1
    elif p_score < 1.0:
      sweeps_l += 1
    else:
      splits += 1

  return wins, losses, draws, sweeps_w, sweeps_l, splits, pair_scores


def _run_parallel_matchup(pool, bot_key, opp_key, n_pairs, seed_base, n_workers):
  """Evaluates bot_key vs opp_key over n_pairs mirror pairs across worker processes."""
  if bot_key == opp_key:
    return {
        'wins': n_pairs,
        'losses': n_pairs,
        'draws': 0,
        'sweeps_w': 0,
        'sweeps_l': 0,
        'splits': n_pairs,
        'pair_scores': [0.5] * n_pairs,
    }

  chunk = n_pairs // n_workers
  rem = n_pairs % n_workers
  tasks = []
  cur = seed_base
  for i in range(n_workers):
    cnt = chunk + (1 if i < rem else 0)
    if cnt > 0:
      tasks.append((bot_key, opp_key, cur, cnt))
      cur += cnt

  parts = pool.map(_worker_eval_pairs, tasks)
  return {
      'wins': sum(x[0] for x in parts),
      'losses': sum(x[1] for x in parts),
      'draws': sum(x[2] for x in parts),
      'sweeps_w': sum(x[3] for x in parts),
      'sweeps_l': sum(x[4] for x in parts),
      'splits': sum(x[5] for x in parts),
      'pair_scores': [s for x in parts for s in x[6]],
  }


def _merge_pair_record(pair_records, key_a, key_b, res):
  """Accumulates duplicate-deal stats into canonical (min, max) pair_records."""
  if key_a == key_b:
    return
  if key_a < key_b:
    canon = (key_a, key_b)
    sw, sl = res['sweeps_w'], res['sweeps_l']
  else:
    canon = (key_b, key_a)
    sw, sl = res['sweeps_l'], res['sweeps_w']
  sp = res['splits']
  prs = sw + sl + sp
  rec = pair_records.setdefault(
      canon, {'sweeps_w': 0, 'sweeps_l': 0, 'splits': 0, 'pairs': 0}
  )
  rec['sweeps_w'] += sw
  rec['sweeps_l'] += sl
  rec['splits'] += sp
  rec['pairs'] += prs


def _summarize_entry(bot_key, name, res_h, res_t):
  """Combines vs-Heuristic and vs-Tree1 duplicate results into Advantage metrics."""
  scores_h = res_h['pair_scores']
  scores_t = res_t['pair_scores']
  all_scores = scores_h + scores_t
  n_pairs = len(all_scores)
  games = n_pairs * 2

  mean_h = sum(scores_h) / max(len(scores_h), 1)
  mean_t = sum(scores_t) / max(len(scores_t), 1)
  mean_all = sum(all_scores) / max(n_pairs, 1)
  var_all = sum((s - mean_all) ** 2 for s in all_scores) / max(n_pairs - 1, 1)
  se_all = math.sqrt(var_all / max(n_pairs, 1))

  sweeps_w = res_h['sweeps_w'] + res_t['sweeps_w']
  sweeps_l = res_h['sweeps_l'] + res_t['sweeps_l']
  splits = res_h['splits'] + res_t['splits']
  decisive = sweeps_w + sweeps_l
  decisive_pct = (100.0 * sweeps_w / decisive) if decisive > 0 else 50.0
  excess_per_100 = 100.0 * (sweeps_w - sweeps_l) / max(n_pairs, 1)
  mcnemar_z = (sweeps_w - sweeps_l) / math.sqrt(decisive) if decisive > 0 else 0.0

  if bot_key.startswith('rl_ensemble'):
    category = 'ensemble'
  elif bot_key.startswith('rl_'):
    category = 'rl'
  elif bot_key in ('heuristic', 'tree_1ply'):
    category = 'baseline'
  elif bot_key in ('tree_2ply', 'ismcts'):
    category = 'classical'
  elif bot_key in ('bold_collector', 'defensive_blocker', 'speed_runner'):
    category = 'personality'
  else:
    category = 'starter'

  return {
      'key': bot_key,
      'name': name,
      'category': category,
      'games': games,
      'pairs': n_pairs,
      'win_pct': round(100.0 * mean_all, 2),
      'se_pct': round(100.0 * se_all, 2),
      'vs_heuristic_pct': round(100.0 * mean_h, 2),
      'vs_tree1_pct': round(100.0 * mean_t, 2),
      'sweeps_win': sweeps_w,
      'sweeps_loss': sweeps_l,
      'luck_splits': splits,
      'decisive_win_pct': round(decisive_pct, 2),
      'excess_per_100': round(excess_per_100, 2),
      'mcnemar_z': round(mcnemar_z, 2),
  }


def run_benchmark(
    pairs_per_opp=1250,
    seed=500000,
    oco_rounds=10,
    oco_matches_per_round=6,
    oco_pairs_per_match=100,
    oco_cost_exp=0.5,
):
  """Runs Stage 1 Fixed Anchor + Stage 2 Online Frank-Wolfe OCO Benchmark."""
  t0 = time.time()
  n_workers = min(12, max(2, mp.cpu_count() - 2))

  bot_keys = [
      'rl_alphazero',
      'rl_q_learning',
      'rl_deepsets',
      'rl_td_value',
      'rl_ensemble_soft',
      'rl_ensemble_mode',
      'rl_grpo_xray',
      'rl_policy_gradient',
      'rl_distilled',
      'ismcts',
      'tree_2ply',
      'speed_runner',
      'defensive_blocker',
      'bold_collector',
      'tree_1ply',
      'heuristic',
      'novice',
      'random',
  ]
  names_by_key = {k: create_bot(k).name for k in bot_keys}

  print(
      f'=== STAGE 1: Fixed Baseline Anchor ({pairs_per_opp*4:,} games/bot: '
      f'{pairs_per_opp*2:,}g vs Heuristic + {pairs_per_opp*2:,}g vs Tree 1-Level, '
      f'{n_workers} workers) ===',
      flush=True,
  )

  entries = []
  pair_records = {}
  bot_costs = {}

  with mp.Pool(processes=n_workers) as pool:
    # Compute Heuristic vs Tree1 once and mirror it cleanly!
    t_ht = time.time()
    heur_vs_t1 = _run_parallel_matchup(
        pool, 'heuristic', 'tree_1ply', pairs_per_opp, seed + 100000, n_workers
    )
    dt_ht = max(0.05, time.time() - t_ht)
    bot_costs['heuristic'] = dt_ht / max(pairs_per_opp, 1)
    bot_costs['tree_1ply'] = dt_ht / max(pairs_per_opp, 1)
    _merge_pair_record(pair_records, 'heuristic', 'tree_1ply', heur_vs_t1)

    t1_vs_heur = {
        'wins': heur_vs_t1['losses'],
        'losses': heur_vs_t1['wins'],
        'draws': heur_vs_t1['draws'],
        'sweeps_w': heur_vs_t1['sweeps_l'],
        'sweeps_l': heur_vs_t1['sweeps_w'],
        'splits': heur_vs_t1['splits'],
        'pair_scores': [1.0 - s for s in heur_vs_t1['pair_scores']],
    }
    self_tie = {
        'wins': pairs_per_opp,
        'losses': pairs_per_opp,
        'draws': 0,
        'sweeps_w': 0,
        'sweeps_l': 0,
        'splits': pairs_per_opp,
        'pair_scores': [0.5] * pairs_per_opp,
    }

    for key in bot_keys:
      tb = time.time()
      name = names_by_key[key]
      if key == 'heuristic':
        res_h, res_t = self_tie, heur_vs_t1
      elif key == 'tree_1ply':
        res_h, res_t = t1_vs_heur, self_tie
      else:
        res_h = _run_parallel_matchup(
            pool, key, 'heuristic', pairs_per_opp, seed, n_workers
        )
        res_t = _run_parallel_matchup(
            pool, key, 'tree_1ply', pairs_per_opp, seed + 100000, n_workers
        )
        _merge_pair_record(pair_records, key, 'heuristic', res_h)
        _merge_pair_record(pair_records, key, 'tree_1ply', res_t)
        bot_costs[key] = max(0.05, time.time() - tb) / max(2 * pairs_per_opp, 1)
      entry = _summarize_entry(key, name, res_h, res_t)
      entries.append(entry)
      print(
          f'  {entry["name"]:40s} | Excess: {entry["excess_per_100"]:+6.2f}/100 | '
          f'Decisive: {entry["decisive_win_pct"]:5.1f}% ({entry["sweeps_win"]}-{entry["sweeps_loss"]}) | '
          f'5k: {entry["win_pct"]:5.2f}%±{entry["se_pct"]:.2f}% | z={entry["mcnemar_z"]:+.2f} '
          f'[{time.time()-tb:.1f}s]',
          flush=True,
      )

    # Initial convex Bradley-Terry MLE after Stage 1.
    bt_before = fit_bradley_terry_mle(bot_keys, pair_records)
    log_det_before = bt_before['log_det_info']
    oco_h2h_pairs = {k: 0 for k in bot_keys}
    adaptive_matchups = {}
    adaptive_games_total = 0

    if oco_rounds > 0:
      print(
          f'\n=== STAGE 2: Online Frank-Wolfe D-Optimal + Top-Tier LUCB Playoff '
          f'({oco_rounds} rounds x {oco_matches_per_round} pairs x {oco_pairs_per_match*2}g = '
          f'{oco_rounds * oco_matches_per_round * oco_pairs_per_match * 2:,} adaptive H2H games) ===',
          flush=True,
      )
      bt_cur = bt_before
      for r_idx in range(1, oco_rounds + 1):
        tr = time.time()
        picks = select_next_matchups(
            bot_keys,
            bt_cur,
            batch_size=oco_matches_per_round,
            pairs_per_match=oco_pairs_per_match,
            costs=bot_costs,
            cost_exponent=oco_cost_exp,
            top_focus_weight=2.0,
            top_k=8,
        )
        round_tags = []
        for m_idx, pick in enumerate(picks):
          ka, kb = pick['bot_a'], pick['bot_b']
          m_seed = seed + 500000 + r_idx * 20000 + m_idx * 1000
          res = _run_parallel_matchup(
              pool, ka, kb, oco_pairs_per_match, m_seed, n_workers
          )
          _merge_pair_record(pair_records, ka, kb, res)
          _merge_pair_record(adaptive_matchups, ka, kb, res)
          oco_h2h_pairs[ka] += oco_pairs_per_match
          oco_h2h_pairs[kb] += oco_pairs_per_match
          adaptive_games_total += 2 * oco_pairs_per_match
          round_tags.append(
              f'{ka} vs {kb} ({res["sweeps_w"]}-{res["sweeps_l"]})'
          )

        bt_cur = fit_bradley_terry_mle(bot_keys, pair_records)
        order = sorted(
            range(len(bot_keys)), key=lambda i: bt_cur['elo'][i], reverse=True
        )
        top3 = ', '.join(
            f'{bot_keys[i]}:{bt_cur["elo"][i]:.1f}±{bt_cur["elo_ci95"][i]:.1f}'
            for i in order[:3]
        )
        print(
            f'  OCO Round {r_idx:2d}/{oco_rounds} | logDet(I)={bt_cur["log_det_info"]:6.2f} '
            f'| Top3: [{top3}] [{time.time()-tr:.1f}s]',
            flush=True,
        )
        print(f'    Picks: {"; ".join(round_tags)}', flush=True)

  # Final exact Bradley-Terry MLE & Nash Averaging over Stage 1 + Stage 2!
  bt_final = fit_bradley_terry_mle(bot_keys, pair_records)
  nash = compute_nash_averaging(bot_keys, bt_final)
  idx_by_key = {k: i for i, k in enumerate(bot_keys)}

  for e in entries:
    i = idx_by_key[e['key']]
    e['bt_elo'] = round(float(bt_final['elo'][i]), 1)
    e['bt_se'] = round(float(bt_final['elo_se'][i]), 1)
    e['bt_ci95'] = round(float(bt_final['elo_ci95'][i]), 1)
    e['nash_weight_pct'] = round(100.0 * float(nash['nash_mix'][i]), 1)
    e['nash_rating'] = round(float(nash['nash_ratings'][i]), 2)
    e['oco_h2h_games'] = int(oco_h2h_pairs[e['key']] * 2)

  # Rank by OCO Bradley-Terry Elo when Stage 2 ran (incorporates both Stage 1
  # baselines and direct Stage 2 H2H with provably minimal covariance).
  if oco_rounds > 0:
    entries.sort(key=lambda e: (e['bt_elo'], e['excess_per_100']), reverse=True)
  else:
    entries.sort(key=lambda e: (e['excess_per_100'], e['win_pct']), reverse=True)
  for rank, e in enumerate(entries, 1):
    e['rank'] = rank

  top_h2h = []
  for (ka, kb), rec in sorted(
      adaptive_matchups.items(),
      key=lambda kv: (kv[1]['pairs'], kv[1]['sweeps_w'] + kv[1]['sweeps_l']),
      reverse=True,
  )[:18]:
    dec = rec['sweeps_w'] + rec['sweeps_l']
    pct_a = (100.0 * rec['sweeps_w'] / dec) if dec > 0 else 50.0
    top_h2h.append({
        'bot_a': ka,
        'bot_b': kb,
        'name_a': names_by_key[ka],
        'name_b': names_by_key[kb],
        'pairs': rec['pairs'],
        'games': rec['pairs'] * 2,
        'sweeps_a': rec['sweeps_w'],
        'sweeps_b': rec['sweeps_l'],
        'splits': rec['splits'],
        'decisive_pct_a': round(pct_a, 1),
    })

  oco_summary = {
      'algorithm': (
          'Online Frank-Wolfe D-Optimal Experimental Design '
          '+ Top-Tier Chernoff/LUCB + Hedge Nash Averaging'
      ),
      'rounds': oco_rounds,
      'matches_per_round': oco_matches_per_round,
      'pairs_per_match': oco_pairs_per_match,
      'adaptive_games': adaptive_games_total,
      'log_det_before': round(log_det_before, 2),
      'log_det_after': round(bt_final['log_det_info'], 2),
      'log_det_gain': round(bt_final['log_det_info'] - log_det_before, 2),
      'nash_exploitability_pct': nash['exploitability_pct'],
      'max_nontransitivity_pct': nash['max_nontransitivity_pct'],
      'max_nontransitivity_z': nash['max_nontransitivity_z'],
      'max_nontransitivity_pair': nash['max_nontransitivity_pair'],
      'top_h2h': top_h2h,
  }

  payload = {
      'generated_at': time.strftime('%Y-%m-%d %H:%M:%S'),
      'baseline_description': (
          'Standard Baseline Pool (50% Heuristic Bot + 50% Tree Bot 1-Level)'
      ),
      'games_per_bot': pairs_per_opp * 4,
      'pairs_per_bot': pairs_per_opp * 2,
      'ranking_method': (
          'OCO Bradley-Terry Elo (Stage 1 Anchor + Stage 2 Online Frank-Wolfe)'
          if oco_rounds > 0
          else 'Fixed-Baseline Excess Advantage'
      ),
      'oco_summary': oco_summary,
      'entries': entries,
  }
  os.makedirs(MODELS_DIR, exist_ok=True)
  with open(ADVANTAGE_LEADERBOARD_PATH, 'w', encoding='utf-8') as f:
    json.dump(payload, f, indent=2)
    f.write('\n')

  print('\n=== FINAL OCO BRADLEY-TERRY + NASH LEADERBOARD ===')
  for e in entries:
    print(
        f'  #{e["rank"]:2d} {e["name"]:38s} | BT-Elo: {e["bt_elo"]:6.1f}±{e["bt_ci95"]:4.1f} '
        f'| Excess: {e["excess_per_100"]:+6.2f}/100 | Nash: {e["nash_weight_pct"]:4.1f}% '
        f'| OCO H2H: {e["oco_h2h_games"]:4d}g',
        flush=True,
    )
  print(
      f'  log det(I): {oco_summary["log_det_before"]:.2f} -> '
      f'{oco_summary["log_det_after"]:.2f} (+{oco_summary["log_det_gain"]:.2f}) '
      f'| Max Non-Transitivity: {oco_summary["max_nontransitivity_pct"]:.2f}%',
      flush=True,
  )
  print(
      f'\nSaved Official Advantage + OCO Leaderboard -> '
      f'{ADVANTAGE_LEADERBOARD_PATH} ({time.time()-t0:.1f}s)'
  )
  return payload


def main():
  parser = argparse.ArgumentParser(
      description=(
          'Generate the Two-Stage Luck-Adjusted Advantage + '
          'Online Frank-Wolfe OCO Leaderboard.'
      )
  )
  parser.add_argument('--pairs-per-opp', type=int, default=1250)
  parser.add_argument('--seed', type=int, default=500000)
  parser.add_argument('--oco-rounds', type=int, default=10)
  parser.add_argument('--oco-matches-per-round', type=int, default=6)
  parser.add_argument('--oco-pairs-per-match', type=int, default=100)
  parser.add_argument('--oco-cost-exp', type=float, default=0.5)
  args = parser.parse_args()
  run_benchmark(
      pairs_per_opp=args.pairs_per_opp,
      seed=args.seed,
      oco_rounds=args.oco_rounds,
      oco_matches_per_round=args.oco_matches_per_round,
      oco_pairs_per_match=args.oco_pairs_per_match,
      oco_cost_exp=args.oco_cost_exp,
  )


if __name__ == '__main__':
  main()
