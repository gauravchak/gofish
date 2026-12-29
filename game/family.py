"""Local family player profiles and Elo rating tracker (stored in family.json).

Why keep family.json in .gitignore?
  Because it holds your real family names and match history! Keeping it local
  means you can safely share this repo publicly on GitHub without publishing
  personal info.

How Elo works here (K = 32, starting rating = 1000):
  - Expected win probability of A vs B:
        E(A, B) = 1 / (1 + 10 ** ((R_B - R_A) / 400))
  - In a 2-player game:
        delta_A = K * (score_A - E(A, B))   where score is 1 (win), 0.5 (draw), 0 (loss)
  - In a 3- or 4-player game:
        We compare the winner against each other player (or all pairs on a draw)
        and scale by 1 / (num_players - 1) so total Elo across all players is
        always conserved (zero-sum).
"""

from datetime import datetime, timezone
import json
import os
import tempfile

DEFAULT_ELO = 1000.0
DEFAULT_K_FACTOR = 32.0
DEFAULT_MAX_PLAYERS = 32
DEFAULT_MAX_TOTAL_PLAYERS = 64


def expected_score(rating_a, rating_b):
  """Returns standard Elo expected score of player A against player B (0..1)."""
  return 1.0 / (1.0 + 10.0 ** ((rating_b - rating_a) / 400.0))


class FamilyStore:
  """Persists player profiles, win/loss/draw stats, and Elo ratings to JSON."""

  def __init__(
      self,
      path='family.json',
      initial_elo=DEFAULT_ELO,
      k_factor=DEFAULT_K_FACTOR,
      max_players=None,
      max_total_players=None,
  ):
    self.path = path
    self.initial_elo = float(initial_elo)
    self.k_factor = float(k_factor)
    self.max_players = max_players
    if max_total_players is not None:
      self.max_total_players = int(max_total_players)
    elif max_players is not None:
      self.max_total_players = max(DEFAULT_MAX_TOTAL_PLAYERS, int(max_players) * 2)
    else:
      self.max_total_players = None
    self.data = self._load()

  def _empty_data(self):
    return {
        'k_factor': self.k_factor,
        'initial_elo': self.initial_elo,
        'players': {},
        'recent_results': [],
        'analyzed_games': {},
        'recent_deal_analyses': [],
    }

  def _load(self):
    if not self.path or not os.path.exists(self.path):
      return self._empty_data()
    try:
      with open(self.path, 'r', encoding='utf-8') as f:
        loaded = json.load(f)
      if not isinstance(loaded, dict):
        return self._empty_data()
      loaded.setdefault('k_factor', self.k_factor)
      loaded.setdefault('initial_elo', self.initial_elo)
      loaded.setdefault('players', {})
      loaded.setdefault('recent_results', [])
      loaded.setdefault('analyzed_games', {})
      loaded.setdefault('recent_deal_analyses', [])
      return loaded
    except (OSError, json.JSONDecodeError):
      return self._empty_data()

  def _save(self):
    if not self.path:
      return
    parent = os.path.dirname(os.path.abspath(self.path))
    os.makedirs(parent, exist_ok=True)
    # Atomic write: write to a temp file in the same folder, then replace.
    fd, tmp_path = tempfile.mkstemp(prefix='.family_', suffix='.tmp', dir=parent)
    try:
      with os.fdopen(fd, 'w', encoding='utf-8') as f:
        json.dump(self.data, f, indent=2, ensure_ascii=False)
        f.write('\n')
      os.replace(tmp_path, self.path)
    finally:
      if os.path.exists(tmp_path):
        os.remove(tmp_path)

  def resolve_name(self, raw_name):
    """Matches existing saved names case-insensitively to prevent duplicate profiles."""
    cleaned = (raw_name or '').strip()[:24]
    if not cleaned:
      return ''
    lowered = cleaned.lower()
    for existing_name in self.data['players']:
      if existing_name.lower() == lowered:
        return existing_name
    return cleaned

  def get_elo(self, name):
    """Returns a player's current Elo rating (or initial_elo if not yet saved)."""
    canonical = self.resolve_name(name)
    if canonical and canonical in self.data['players']:
      return round(float(self.data['players'][canonical].get('elo', self.initial_elo)), 1)
    return round(self.initial_elo, 1)

  def can_add_player(self, name, player_type='human'):
    """Returns True if adding/ensuring this player is within configured caps."""
    canonical = self.resolve_name(name)
    if not canonical or canonical in self.data['players']:
      return True
    if (
        self.max_total_players is not None
        and len(self.data['players']) >= self.max_total_players
    ):
      return False
    if self.max_players is None or str(player_type).startswith('bot:'):
      return True
    human_count = sum(
        1
        for p in self.data['players'].values()
        if not str(p.get('type', 'human')).startswith('bot:')
    )
    return human_count < self.max_players

  def ensure_player(self, name, player_type='human', initial_elo=None, save=True):
    """Finds or creates a player profile and returns its canonical name."""
    canonical = self.resolve_name(name)
    if not canonical:
      return ''
    players = self.data['players']
    now = datetime.now(timezone.utc).isoformat()
    starting_elo = self.initial_elo if initial_elo is None else float(initial_elo)
    if canonical not in players:
      if not self.can_add_player(canonical, player_type=player_type):
        if (
            self.max_total_players is not None
            and len(players) >= self.max_total_players
        ):
          raise ValueError(
              f'This family room has reached the maximum of {self.max_total_players} total saved profiles.'
          )
        raise ValueError(
            f'This family room has reached the maximum of {self.max_players} saved players.'
        )
      players[canonical] = {
          'name': canonical,
          'type': player_type,
          'elo': round(starting_elo, 1),
          'skill_elo': round(starting_elo, 1),
          'analyzed_games': 0,
          'skill_alpha_sum': 0.0,
          'games': 0,
          'wins': 0,
          'losses': 0,
          'draws': 0,
          'created_at': now,
          'last_played': None,
      }
      if save:
        self._save()
    else:
      # Backfill new Luck-Adjusted Skill Elo fields cleanly on older profiles.
      prof = players[canonical]
      prof.setdefault('skill_elo', round(float(prof.get('elo', starting_elo)), 1))
      prof.setdefault('analyzed_games', 0)
      prof.setdefault('skill_alpha_sum', 0.0)
    return canonical

  def list_human_names(self):
    """Returns saved human player names sorted alphabetically for the lobby dropdown."""
    humans = [
        p['name']
        for p in self.data['players'].values()
        if not str(p.get('type', 'human')).startswith('bot:')
    ]
    return sorted(humans, key=lambda n: n.lower())

  def leaderboard(self):
    """Returns all saved players sorted by Bridge-style Skill Score descending."""
    entries = []
    for p in self.data['players'].values():
      raw_elo = round(float(p.get('elo', self.initial_elo)), 1)
      skill_elo = round(float(p.get('skill_elo', raw_elo)), 1)
      ag = int(p.get('analyzed_games', 0))
      alpha_sum = float(p.get('skill_alpha_sum', 0.0))
      excess_wins = round(alpha_sum, 2)
      avg_alpha_pct = round(100.0 * alpha_sum / ag, 1) if ag > 0 else None
      pq_games = int(p.get('play_quality_games', 0))
      pq_sum = float(p.get('play_quality_sum', 0.0))
      avg_play_quality_pct = round(pq_sum / pq_games, 1) if pq_games > 0 else None
      # Empirical-Bayes shrinkage (4-game prior) prevents 1-game luck spikes
      # from outranking consistent multi-game winners; 0-game players sit at 0.0.
      skill_score = round(100.0 * alpha_sum / (ag + 4), 1)
      entries.append({
          'name': p['name'],
          'type': p.get('type', 'human'),
          'is_bot': str(p.get('type', 'human')).startswith('bot:'),
          'elo': raw_elo,
          'skill_elo': skill_elo,
          'skill_score': skill_score,
          'excess_wins': excess_wins,
          'analyzed_games': ag,
          'avg_skill_alpha_pct': avg_alpha_pct,
          'avg_play_quality_pct': avg_play_quality_pct,
          'games': int(p.get('games', 0)),
          'wins': int(p.get('wins', 0)),
          'losses': int(p.get('losses', 0)),
          'draws': int(p.get('draws', 0)),
      })
    entries.sort(
        key=lambda e: (
            -e['skill_score'],
            -e['excess_wins'],
            -e['wins'],
            e['name'].lower(),
        )
    )
    return entries

  def record_match(self, game_id, match_players, winner_idx, save=True):
    """Updates W/L/D counts and Elo ratings after a completed match.

    Idempotent per game_id when present in recent_results.

    Args:
      game_id: Short unique match ID.
      match_players: List of dicts {'name': str, 'type': str} in seat order.
      winner_idx: Winning seat index (0..N-1), or None for a Draw.
      save: Persist immediately when True.

    Returns:
      Dict mapping player name -> rounded Elo delta (e.g., {'Alice': 16.0}).
    """
    if game_id:
      for existing in self.data.get('recent_results', []):
        if isinstance(existing, dict) and existing.get('game_id') == game_id:
          return dict(existing.get('elo_deltas', {}))

    n = len(match_players)
    if n < 2:
      return {}

    names = [
        self.ensure_player(p['name'], p.get('type', 'human'), save=False)
        for p in match_players
    ]
    players_db = self.data['players']
    old_ratings = [float(players_db[name]['elo']) for name in names]

    # Compute zero-sum pairwise Elo deltas scaled by 1 / (N - 1).
    scale = self.k_factor / (n - 1)
    seat_deltas = [0.0] * n

    if winner_idx is not None and 0 <= winner_idx < n:
      for j in range(n):
        if j == winner_idx or names[j] == names[winner_idx]:
          continue
        exp_w = expected_score(old_ratings[winner_idx], old_ratings[j])
        delta = round(scale * (1.0 - exp_w), 1)
        seat_deltas[winner_idx] += delta
        seat_deltas[j] -= delta
    else:
      # Draw: every unordered pair splits 0.5 / 0.5.
      for i in range(n):
        for j in range(i + 1, n):
          if names[i] == names[j]:
            continue
          exp_i = expected_score(old_ratings[i], old_ratings[j])
          delta = round(scale * (0.5 - exp_i), 1)
          seat_deltas[i] += delta
          seat_deltas[j] -= delta

    now = datetime.now(timezone.utc).isoformat()
    elo_deltas = {}
    for idx, name in enumerate(names):
      profile = players_db[name]
      delta = round(seat_deltas[idx], 1)
      profile['elo'] = round(float(profile['elo']) + delta, 1)
      profile['games'] = int(profile['games']) + 1
      if winner_idx is None:
        profile['draws'] = int(profile['draws']) + 1
      elif idx == winner_idx:
        profile['wins'] = int(profile['wins']) + 1
      else:
        profile['losses'] = int(profile['losses']) + 1
      profile['last_played'] = now
      elo_deltas[name] = round(elo_deltas.get(name, 0.0) + delta, 1)

    self.data['recent_results'] = (
        self.data['recent_results']
        + [{
            'game_id': game_id,
            'timestamp': now,
            'players': names,
            'winner': names[winner_idx] if winner_idx is not None else 'Draw',
            'elo_deltas': elo_deltas,
        }]
    )[-50:]

    if save:
      self._save()
    return elo_deltas

  def record_deal_analysis(
      self,
      game_id,
      match_players,
      winner_idx,
      expected_win_probs,
      play_qualities=None,
      save=True,
  ):
    """Updates Luck-Adjusted Skill Elo (strictly zero-sum!) from bot deal replays.

    How Luck-Adjusted Skill Elo works (works cleanly for 2, 3, or 4 players):
      1. Rating baseline (Plackett-Luce / Elo share):
           E_rating(i) = 10^(R_i / 400) / sum_k 10^(R_k / 400)
      2. Deal-luck offset from bot replays:
           luck_offset(i) = P_deal(i) - (1 / N)
      3. Combined luck-adjusted expected win share:
           E_adj(i) = normalize(clamp(E_rating(i) + luck_offset(i), 0.04, 0.96))
      4. Zero-sum Skill Elo update:
           delta_i = K * (actual_score_i - E_adj(i))

    Idempotent per game_id: re-running analysis on the same finished game returns
    the saved deltas without double-counting!
    """
    n = len(match_players)
    if n < 2 or len(expected_win_probs) != n:
      return {}

    analyzed_map = self.data.setdefault('analyzed_games', {})
    if game_id and game_id in analyzed_map:
      return dict(analyzed_map[game_id])

    names = [
        self.ensure_player(p['name'], p.get('type', 'human'), save=False)
        for p in match_players
    ]
    players_db = self.data['players']
    old_skill = [
        float(players_db[name].get('skill_elo', players_db[name]['elo']))
        for name in names
    ]

    # 1. Rating-based win share (reduces to standard Elo for N=2, sums to 1.0 for all N!).
    weights = [10.0 ** (r / 400.0) for r in old_skill]
    tot_w = sum(weights) or 1.0
    e_rating = [w / tot_w for w in weights]

    # 2. Shift by deal-luck offset P_deal(i) - 1/N, clamp, and re-normalize to sum to 1.0.
    fair = 1.0 / n
    raw_adj = [
        max(0.04, min(0.96, e_rating[i] + (float(expected_win_probs[i]) - fair)))
        for i in range(n)
    ]
    tot_adj = sum(raw_adj) or 1.0
    e_adj = [v / tot_adj for v in raw_adj]

    # 3. Actual outcome share (sums to 1.0): 1.0 for winner, 0.0 for losers, 1/N on Draw.
    actuals = [
        fair
        if winner_idx is None
        else (1.0 if i == winner_idx else 0.0)
        for i in range(n)
    ]

    raw_deltas = [round(self.k_factor * (actuals[i] - e_adj[i]), 1) for i in range(n)]
    # Enforce exact zero-sum to 0.1 precision by adjusting the winner (or seat 0) by residual.
    residual = round(sum(raw_deltas), 1)
    if residual != 0.0:
      anchor = winner_idx if (winner_idx is not None and 0 <= winner_idx < n) else 0
      raw_deltas[anchor] = round(raw_deltas[anchor] - residual, 1)

    skill_deltas = {}
    for idx, name in enumerate(names):
      prof = players_db[name]
      delta = raw_deltas[idx]
      prof['skill_elo'] = round(
          float(prof.get('skill_elo', prof['elo'])) + delta, 1
      )
      prof['analyzed_games'] = int(prof.get('analyzed_games', 0)) + 1
      alpha = actuals[idx] - float(expected_win_probs[idx])
      prof['skill_alpha_sum'] = round(
          float(prof.get('skill_alpha_sum', 0.0)) + alpha, 4
      )
      if play_qualities is not None and idx < len(play_qualities) and play_qualities[idx] is not None:
        prof['play_quality_games'] = int(prof.get('play_quality_games', 0)) + 1
        prof['play_quality_sum'] = round(
            float(prof.get('play_quality_sum', 0.0)) + float(play_qualities[idx]), 2
        )
      skill_deltas[name] = round(skill_deltas.get(name, 0.0) + delta, 1)

    if game_id:
      analyzed_map[game_id] = skill_deltas
      # Keep history bounded cleanly.
      if len(analyzed_map) > 100:
        oldest_key = next(iter(analyzed_map))
        del analyzed_map[oldest_key]

    if save:
      self._save()
    return skill_deltas

  def record_deal_report(self, report, max_items=5, save=True):
    """Stores up to `max_items` most recent Skill-vs-Luck deal reports."""
    if not isinstance(report, dict) or not report.get('game_id'):
      return
    history = self.data.setdefault('recent_deal_analyses', [])
    gid = report['game_id']
    history = [r for r in history if r.get('game_id') != gid]
    history.insert(0, report)
    self.data['recent_deal_analyses'] = history[:max_items]
    if save:
      self._save()

  def list_recent_deal_analyses(self, limit=5):
    """Returns up to `limit` most recent Skill-vs-Luck deal reports."""
    history = self.data.get('recent_deal_analyses', [])
    return list(history[:limit])
