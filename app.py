"""Flask web server for Two-Sets-of-3 (6-card Family Rummy) with Computer Players."""

from collections import deque
import copy
import json
import os
import random
import threading
import time
import uuid

from flask import Flask, jsonify, render_template, request

from bots import BOT_OPTIONS, BOT_STARTING_ELO, MODELS_DIR, choose_bot_for_elo, create_bot
from bots.heuristic import get_next_player_hints, get_unseen_mask, score_hand
from game import FamilyStore, GameEngine, TrajectoryLogger
from game.analyzer import analyze_completed_deal
from game.rules import card_label, card_to_id, id_to_card, sort_cards
from scripts.evaluate import compute_luck_adjusted_stats, play_match

app = Flask(__name__)

LOG_FILE = 'trajectories.jsonl'
FAMILY_FILE = 'family.json'
LEAGUE_HISTORY_FILE = os.path.join(MODELS_DIR, 'league_history.json')
ADVANTAGE_LEADERBOARD_FILE = os.path.join(
    MODELS_DIR, 'advantage_leaderboard.json'
)
BOT_SPEED_PRESETS = {'slow': 1.25, 'normal': 0.65, 'fast': 0.18}
MAX_CHAT_LEN = 160
CHAT_COOLDOWN_S = 0.8
CHAT_RELAY_TTL_S = 20.0

game_lock = threading.Lock()
trajectory_logger = TrajectoryLogger(LOG_FILE)
family_store = FamilyStore(FAMILY_FILE)
engine = GameEngine(logger=trajectory_logger, family_store=family_store)

# Maps synthetic bot IDs (e.g., 'bot:1') -> BotPolicy instance.
bot_policies = {}
bot_counter = 0
bot_worker_running = False
bot_speed_key = 'normal'
last_bot_thought = ''
last_deal_analysis = None
deal_analysis_in_flight_game_id = None

# ZERO-STORAGE EPHEMERAL CHAT RELAY (WhatsApp principle: server NEVER stores
# user chat history! Packets sit in a recipient's transient outbox only until
# their next /state poll pops & deletes them, or auto-expire after 20 seconds).
pending_chat_outbox = {}  # recipient_id -> deque(maxlen=25)
chat_epoch = uuid.uuid4().hex[:8]
chat_next_id = 0
chat_last_sent_at = {}


def _sanitize_chat_text(raw):
  """Cleans user chat text while preserving emoji/punctuation cleanly."""
  if not isinstance(raw, str):
    return ''
  cleaned = ''.join(' ' if ch in '\r\n\t' else ch for ch in raw if ord(ch) >= 32 or ch in '\r\n\t')
  return ' '.join(cleaned.split())[:MAX_CHAT_LEN]


def _purge_expired_outbox_locked(now=None):
  """Drops any expired transient chat envelopes. Caller must hold game_lock."""
  if now is None:
    now = time.monotonic()
  empty_keys = []
  for rid, q in pending_chat_outbox.items():
    while q and q[0]['expires_at'] <= now:
      q.popleft()
    if not q:
      empty_keys.append(rid)
  for rid in empty_keys:
    del pending_chat_outbox[rid]


def _relay_chat_locked(sender_id, sender_name, text, kind='text', is_bot=False):
  """Enqueues a transient chat packet ONLY for other joined human recipients.

  Never retains a shared server chat log and never queues a copy back to sender.
  Caller must hold game_lock.
  """
  global chat_next_id
  now = time.monotonic()
  _purge_expired_outbox_locked(now)
  chat_next_id += 1
  base_msg = {
      'id': chat_next_id,
      'sender': sender_name,
      'is_bot': is_bot,
      'kind': kind,
      'text': text,
      'ts': time.strftime('%H:%M'),
  }
  for p in engine.players:
    rid = p['id']
    if rid == sender_id or str(p.get('type', 'human')).startswith('bot:'):
      continue
    q = pending_chat_outbox.setdefault(rid, deque(maxlen=25))
    q.append({**base_msg, 'expires_at': now + CHAT_RELAY_TTL_S})
  return {**base_msg, 'is_self': (sender_id != 'system')}


def get_client_ip():
  # Allow ?mock_ip=x only from localhost so you can test multiple tabs on one
  # laptop without letting devices on the LAN spoof another player's IP.
  if request.remote_addr in ('127.0.0.1', '::1'):
    mock_ip = request.args.get('mock_ip')
    if mock_ip:
      return mock_ip
  return request.remote_addr


def get_json_body():
  return request.get_json(silent=True) or {}


def _bot_turn_loop():
  """Background worker that plays computer turns one paced step at a time."""
  global bot_worker_running, last_bot_thought
  try:
    while True:
      with game_lock:
        if not engine.started or engine.winner is not None:
          return
        current_idx = engine.turn
        current_player = engine.players[current_idx]
        policy = bot_policies.get(current_player['id'])
        if policy is None:
          return

        expected_game_id = engine.game_id
        expected_step = engine.step_count
        phase = engine.phase
        obs = engine.get_observation(current_idx)
        step_delay = BOT_SPEED_PRESETS.get(bot_speed_key, 0.65)

      # Pause briefly and compute the bot's decision outside game_lock so the UI
      # stays responsive and humans can clearly see each DRAW and DISCARD step.
      t0 = time.monotonic()
      action = (
          policy.choose_draw(obs)
          if phase == 'DRAW'
          else policy.choose_discard(obs)
      )
      thought = getattr(policy, 'last_thought', '')
      remaining_delay = step_delay - (time.monotonic() - t0)
      if remaining_delay > 0:
        time.sleep(remaining_delay)

      with game_lock:
        # Guard against a reset/rematch happening while the bot was thinking.
        if (
            not engine.started
            or engine.winner is not None
            or engine.game_id != expected_game_id
            or engine.step_count != expected_step
        ):
          return

        if phase == 'DRAW':
          engine.draw(current_idx, action)
        else:
          engine.discard(current_idx, action, by_index=False)
        if thought:
          last_bot_thought = f'{current_player["name"]}: {thought}'
        game_finished = engine.winner is not None
      if game_finished:
        schedule_deal_analysis_if_needed()
  finally:
    with game_lock:
      bot_worker_running = False


def schedule_bot_turn_if_needed():
  """Starts the background bot worker if it is currently a computer player's turn."""
  global bot_worker_running
  with game_lock:
    if (
        bot_worker_running
        or not engine.started
        or engine.winner is not None
        or not engine.players
    ):
      return
    current_id = engine.players[engine.turn]['id']
    if current_id not in bot_policies:
      return
    bot_worker_running = True
    thread = threading.Thread(target=_bot_turn_loop, daemon=True)
    thread.start()


def _resolve_bot_key_locked(bot_key):
  """Resolves 'auto' to a difficulty matched to the human players' current Elo."""
  if bot_key != 'auto':
    return bot_key
  human_elos = [
      family_store.get_elo(p['name'])
      for p in engine.players
      if not p['type'].startswith('bot:')
  ]
  target_elo = (
      sum(human_elos) / len(human_elos)
      if human_elos
      else family_store.initial_elo
  )
  return choose_bot_for_elo(target_elo)


def _add_bot_locked(bot_key):
  """Creates and joins a computer player. Caller must hold game_lock."""
  global bot_counter
  resolved_key = _resolve_bot_key_locked(bot_key)
  try:
    policy = create_bot(resolved_key)
  except (ValueError, RuntimeError) as err:
    return {'ok': False, 'error': str(err)}

  bot_counter += 1
  bot_id = f'bot:{bot_counter}'
  existing_names = {p['name'] for p in engine.players}
  display_name = policy.name
  if display_name in existing_names:
    display_name = f'{policy.name[:19]} #{bot_counter}'

  result = engine.join_player(
      bot_id,
      name=display_name,
      player_type=policy.player_type,
      initial_elo=BOT_STARTING_ELO.get(policy.player_type),
  )
  if result['ok']:
    bot_policies[bot_id] = policy
    result['bot_id'] = bot_id
    result['bot_key'] = resolved_key
  return result


# --- WEB ROUTES ---
@app.route('/')
def home():
  return render_template('index.html')


@app.route('/league')
def league_page():
  return render_template('league.html')


@app.route('/league_data')
def league_data():
  payload = {'available': False, 'history': [], 'advantage_leaderboard': None}
  if os.path.exists(LEAGUE_HISTORY_FILE):
    with open(LEAGUE_HISTORY_FILE, 'r', encoding='utf-8') as f:
      payload.update(json.load(f))
    payload['available'] = True
  if os.path.exists(ADVANTAGE_LEADERBOARD_FILE):
    with open(ADVANTAGE_LEADERBOARD_FILE, 'r', encoding='utf-8') as f:
      payload['advantage_leaderboard'] = json.load(f)
  payload['bot_options'] = [o for o in BOT_OPTIONS if o['key'] != 'auto']
  return jsonify(payload)


@app.route('/api/arena_match', methods=['POST'])
def api_arena_match():
  """Runs a fast headless Bot-vs-Bot matchup directly from the /league Lab UI."""
  body = get_json_body()
  key_a = body.get('bot_a', 'rl_alphazero')
  key_b = body.get('bot_b', 'heuristic')
  try:
    games = int(body.get('games', 16))
  except (TypeError, ValueError):
    games = 16
  max_games = 12 if ('tree_2ply' in (key_a, key_b)) else 40
  games = max(2, min(games, max_games))
  games -= games % 2  # Always even so every deal is played from both seats!

  try:
    bot_a = create_bot(key_a)
    bot_b = create_bot(key_b)
  except (ValueError, RuntimeError) as err:
    return jsonify({'ok': False, 'error': str(err)})

  wins_a = wins_b = draws = 0
  total_turns = 0
  a_ms, b_ms = [], []
  pair_outcomes = []
  first_w = None
  base_seed = random.randint(1, 100000)

  for i in range(games):
    swap = (i % 2 == 1)
    res = play_match(
        bot_a, bot_b, seed=base_seed + (i // 2), logger=None, swap_seats=swap
    )
    if res['winner'] == 'A':
      wins_a += 1
    elif res['winner'] == 'B':
      wins_b += 1
    else:
      draws += 1
    if not swap:
      first_w = res['winner']
    else:
      pair_outcomes.append((first_w, res['winner']))
    total_turns += res['turns']
    a_ms.extend(res['a_ms'])
    b_ms.extend(res['b_ms'])

  skill = compute_luck_adjusted_stats(pair_outcomes)
  return jsonify({
      'ok': True,
      'bot_a_name': bot_a.name,
      'bot_b_name': bot_b.name,
      'games': games,
      'wins_a': wins_a,
      'wins_b': wins_b,
      'draws': draws,
      'avg_turns': round(total_turns / games, 1),
      'avg_a_ms': round(sum(a_ms) / max(len(a_ms), 1), 2),
      'avg_b_ms': round(sum(b_ms) / max(len(b_ms), 1), 2),
      'skill': skill,
  })


@app.route('/api/random_puzzle')
def api_random_puzzle():
  """Deals a fun 6-card hand + 1 Shown card for the Interactive Bot Brain Sandbox."""
  deck = list(range(52))
  random.shuffle(deck)
  hand_ids = sorted(deck[:6])
  shown_id = deck[6]
  return jsonify({
      'ok': True,
      'hand_ids': hand_ids,
      'hand_labels': [card_label(id_to_card(c)) for c in hand_ids],
      'shown_id': shown_id,
      'shown_label': card_label(id_to_card(shown_id)),
  })


def _score_discard_options(bot, obs_disc):
  """Returns sorted list of {'card', 'pct', 'display'} for the Bot Brain bar chart."""
  legal_ids = list(obs_disc['legal_action_ids'])
  hand7 = obs_disc['hand_ids']

  # PyTorch RL Ensemble: consensus probability + vote count across members!
  if bot.player_type in ('bot:rl_ensemble_soft', 'bot:rl_ensemble_mode'):
    scored = bot.score_discard_options(obs_disc)
    n_members = len(bot.members)
    items = [
        {
            'card': card_label(id_to_card(cid)),
            'raw': prob,
            'display': f'{100*prob:.0f}% ({votes}/{n_members})',
        }
        for cid, prob, votes in scored
    ]
  # PyTorch Policy Gradient / X-Ray GRPO / Rollout Distilled: exact masked softmax probs!
  elif bot.player_type in (
      'bot:rl_policy_gradient',
      'bot:rl_grpo_xray',
      'bot:rl_distilled',
  ):
    import torch
    from ml.features import extract_all_action_features

    _, all_feats = extract_all_action_features(obs_disc)
    net = (
        bot.discard_net
        if bot.player_type == 'bot:rl_distilled'
        else bot.discard_actor
    )
    with torch.no_grad():
      logits = net(torch.tensor(all_feats, dtype=torch.float32))
      probs = torch.softmax(logits, dim=-1).tolist()
    items = [
        {'card': card_label(id_to_card(cid)), 'raw': p, 'display': f'{100*p:.0f}%'}
        for cid, p in zip(legal_ids, probs)
    ]
  # PyTorch Q-Learning: explicit Q(s, a) in (-1, 1)
  elif bot.player_type == 'bot:rl_q_learning':
    from ml.features import extract_all_action_features

    _, all_feats = extract_all_action_features(obs_disc)
    q_vals = bot.discard_net.predict_batch(all_feats)
    items = [
        {'card': card_label(id_to_card(cid)), 'raw': (q + 1.0) / 2.0, 'display': f'Q={q:+.2f}'}
        for cid, q in zip(legal_ids, q_vals)
    ]
  # PyTorch TD Value & AlphaZero-Lite: predicted win probabilities!
  elif bot.player_type in ('bot:rl_td_value', 'bot:rl_alphazero'):
    from ml.features import extract_afterstate_features

    v_net = bot.value_bot.net if bot.player_type == 'bot:rl_alphazero' else bot.net
    unseen_mask = get_unseen_mask(obs_disc)
    nw, nd = get_next_player_hints(obs_disc)
    rows = []
    for cid in legal_ids:
      idx = hand7.index(cid)
      h6 = hand7[:idx] + hand7[idx + 1 :]
      rows.append(
          extract_afterstate_features(
              h6, unseen_mask, obs_disc['deck_remaining'], nw, nd, discarded_id=cid, took_shown=True
          )
      )
    vals = v_net.predict_batch(rows)
    items = [
        {'card': card_label(id_to_card(cid)), 'raw': v, 'display': f'{100*v:.0f}% win'}
        for cid, v in zip(legal_ids, vals)
    ]
  else:
    # Heuristic / Tree / Beginner / Random: show hand score for each candidate discard.
    unseen_mask = get_unseen_mask(obs_disc)
    raw_scores = []
    for cid in legal_ids:
      idx = hand7.index(cid)
      h6 = hand7[:idx] + hand7[idx + 1 :]
      raw_scores.append(score_hand(h6, unseen_mask))
    hi = max(max(raw_scores), 1.0)
    items = [
        {'card': card_label(id_to_card(cid)), 'raw': sc / hi, 'display': f'{sc:.1f}'}
        for cid, sc in zip(legal_ids, raw_scores)
    ]

  items.sort(key=lambda x: x['raw'], reverse=True)
  top = max(max(x['raw'] for x in items), 1e-6)
  for item in items:
    item['bar_pct'] = round(100.0 * max(item['raw'], 0.0) / top, 1)
  return items


@app.route('/api/ask_bot', methods=['POST'])
def api_ask_bot():
  """Asks any computer player what it would draw & discard on a given 6-card hand."""
  body = get_json_body()
  bot_key = body.get('bot_key', 'rl_alphazero')
  hand_ids = body.get('hand_ids') or []
  shown_id = body.get('shown_id')

  if (
      not isinstance(hand_ids, list)
      or len(hand_ids) != 6
      or not isinstance(shown_id, int)
      or len(set(hand_ids + [shown_id])) != 7
      or any(not (0 <= c < 52) for c in hand_ids + [shown_id])
  ):
    return jsonify({'ok': False, 'error': 'Provide 6 unique cards + 1 unique Shown card.'})

  try:
    bot = create_bot(bot_key)
  except (ValueError, RuntimeError) as err:
    return jsonify({'ok': False, 'error': str(err)})

  # Build a clean single-turn GameEngine state to evaluate both DRAW and post-Shown DISCARD.
  sim = GameEngine(logger=None)
  sim.join_player('b0', bot.name, player_type=bot.player_type)
  sim.join_player('b1', 'Opponent', player_type='human')
  sim.start_match(seed=1)

  used = set(hand_ids + [shown_id])
  remaining = [id_to_card(c) for c in range(52) if c not in used]
  sim.hands[0] = [id_to_card(c) for c in sorted(hand_ids)]
  sim.hands[1] = remaining[:6]
  sim.deck = remaining[6:]
  sim.shown = [id_to_card(shown_id)]

  obs_draw = sim.get_observation(0)
  draw_choice = bot.choose_draw(obs_draw)
  draw_thought = bot.last_thought or (
      'Would pick Shown' if draw_choice == 'S' else 'Would draw Hidden'
  )

  # Also simulate taking Shown so kids can see how the bot ranks every discard!
  sim.draw(0, 'S')
  obs_disc = sim.get_observation(0)
  disc_card = bot.choose_discard(obs_disc)
  disc_thought = bot.last_thought or f'Would put down {card_label(disc_card)}'
  ranking = _score_discard_options(bot, obs_disc)

  return jsonify({
      'ok': True,
      'bot_name': bot.name,
      'draw_choice': draw_choice,
      'draw_label': f'Shown ({card_label(id_to_card(shown_id))})' if draw_choice == 'S' else 'Hidden Deck',
      'draw_thought': draw_thought,
      'discard_choice': card_label(disc_card),
      'discard_thought': disc_thought,
      'discard_ranking': ranking,
  })


@app.route('/join', methods=['POST'])
def join_game():
  ip = get_client_ip()
  raw_name = get_json_body().get('name', '')
  if not isinstance(raw_name, str):
    raw_name = ''
  with game_lock:
    result = engine.join_player(ip, name=raw_name, player_type='human')
  return jsonify(result)


@app.route('/add_bot', methods=['POST'])
def add_bot_route():
  bot_key = get_json_body().get('bot_key', 'auto')
  with game_lock:
    result = _add_bot_locked(bot_key)
  return jsonify(result)


@app.route('/remove_bot', methods=['POST'])
def remove_bot_route():
  bot_id = get_json_body().get('bot_id', '')
  with game_lock:
    if bot_id not in bot_policies:
      return jsonify({'ok': False, 'error': 'Bot not found.'})
    result = engine.remove_player(bot_id)
    if result['ok']:
      bot_policies.pop(bot_id, None)
  return jsonify(result)


@app.route('/quick_play', methods=['POST'])
def quick_play_route():
  """One-click solo mode: joins you, adds the chosen computer player, and starts."""
  global last_bot_thought, last_deal_analysis
  ip = get_client_ip()
  body = get_json_body()
  raw_name = body.get('name', '')
  if not isinstance(raw_name, str):
    raw_name = ''
  bot_key = body.get('bot_key', 'auto')

  with game_lock:
    if engine.started:
      return jsonify({'ok': False, 'error': 'Game already started.'})
    if engine.get_player_index(ip) is None:
      join_res = engine.join_player(ip, name=raw_name, player_type='human')
      if not join_res['ok']:
        return jsonify(join_res)
    if len(engine.players) < 2:
      bot_res = _add_bot_locked(bot_key)
      if not bot_res['ok']:
        return jsonify(bot_res)
    last_bot_thought = ''
    last_deal_analysis = None
    ok = engine.start_match()

  if ok:
    schedule_bot_turn_if_needed()
  return jsonify({'ok': ok})


@app.route('/bot_speed', methods=['POST'])
def bot_speed_route():
  global bot_speed_key
  speed = get_json_body().get('speed', 'normal')
  if speed not in BOT_SPEED_PRESETS:
    return jsonify({'ok': False, 'error': 'Invalid speed preset.'})
  with game_lock:
    bot_speed_key = speed
  return jsonify({'ok': True, 'speed': bot_speed_key})


@app.route('/start', methods=['POST'])
def start_route():
  global last_bot_thought, last_deal_analysis
  with game_lock:
    last_bot_thought = ''
    last_deal_analysis = None
    ok = engine.start_match()
  if ok:
    schedule_bot_turn_if_needed()
  return jsonify({'ok': ok})


@app.route('/rematch', methods=['POST'])
def rematch_route():
  global last_bot_thought, last_deal_analysis
  with game_lock:
    last_bot_thought = ''
    last_deal_analysis = None
    ok = engine.rematch()
    if ok:
      _relay_chat_locked('system', 'Table', '── New Deal ──', kind='system')
  if ok:
    schedule_bot_turn_if_needed()
  return jsonify({'ok': ok})


@app.route('/restart', methods=['POST'])
def restart_route():
  global last_bot_thought, last_deal_analysis, chat_epoch
  with game_lock:
    engine.reset_lobby()
    bot_policies.clear()
    last_bot_thought = ''
    last_deal_analysis = None
    pending_chat_outbox.clear()
    chat_last_sent_at.clear()
    chat_epoch = uuid.uuid4().hex[:8]
  return jsonify({'ok': True})


@app.route('/chat', methods=['POST'])
def post_chat():
  """Ephemeral message relay: forwards a message to other players without storing it."""
  ip = get_client_ip()
  body = get_json_body()
  text = _sanitize_chat_text(body.get('text', ''))
  kind = body.get('kind', 'text')
  if kind not in ('text', 'reaction'):
    kind = 'text'

  with game_lock:
    p_idx = engine.get_player_index(ip)
    if p_idx is None:
      return (
          jsonify({'ok': False, 'error': 'Join the game first to chat.'}),
          403,
      )
    player = engine.players[p_idx]
    if str(player.get('type', 'human')).startswith('bot:'):
      return (
          jsonify({'ok': False, 'error': 'Bots cannot post to player chat.'}),
          403,
      )
    if not text:
      return jsonify({'ok': False, 'error': 'Enter a message to send.'}), 400

    now = time.monotonic()
    last_t = chat_last_sent_at.get(ip, 0.0)
    if (now - last_t) < CHAT_COOLDOWN_S:
      return (
          jsonify({
              'ok': False,
              'error': 'Slow down — wait a moment before sending another message.',
          }),
          429,
      )
    chat_last_sent_at[ip] = now
    msg = _relay_chat_locked(ip, player['name'], text, kind=kind, is_bot=False)

  return jsonify({'ok': True, 'id': msg['id'], 'message': msg})


def _compute_and_record_deal_analysis(expected_game_id=None):
  """Computes Luck-vs-Skill bot replay and records Bridge-style alpha/skill."""
  global last_deal_analysis, deal_analysis_in_flight_game_id
  with game_lock:
    if not engine.started or engine.winner is None:
      return None
    if expected_game_id is not None and engine.game_id != expected_game_id:
      return None
    if (
        last_deal_analysis is not None
        and last_deal_analysis.get('game_id') == engine.game_id
    ):
      return last_deal_analysis
    if deal_analysis_in_flight_game_id == engine.game_id:
      return None

    game_id = engine.game_id
    deal_analysis_in_flight_game_id = game_id
    players = copy.deepcopy(engine.players)
    init_hands = copy.deepcopy(engine.initial_hands)
    init_deck = copy.deepcopy(engine.initial_deck)
    init_shown = copy.deepcopy(engine.initial_shown)
    winner_idx = engine.winner_idx

  try:
    report = analyze_completed_deal(
        players=players,
        initial_hands=init_hands,
        initial_deck=init_deck,
        initial_shown=init_shown,
        winner_idx=winner_idx,
        num_shuffles=24,
        seed=abs(hash(game_id)) % 1000000,
    )
    report['game_id'] = game_id

    with game_lock:
      if engine.game_id != game_id or engine.winner is None:
        return report
      skill_deltas = family_store.record_deal_analysis(
          game_id, players, winner_idx, report['expected_win_probs']
      )
      players_db = family_store.data.get('players', {})
      for rep in report['players']:
        name = rep['name']
        prof = players_db.get(name, {})
        ag = int(prof.get('analyzed_games', 0))
        alpha_sum = float(prof.get('skill_alpha_sum', 0.0))
        rep['skill_elo'] = round(
            float(prof.get('skill_elo', prof.get('elo', 1000.0))), 1
        )
        rep['skill_elo_delta'] = skill_deltas.get(name, 0.0)
        rep['excess_wins'] = round(alpha_sum, 2)
        rep['skill_score'] = round(100.0 * alpha_sum / (ag + 4), 1)
      last_deal_analysis = report
    return report
  finally:
    with game_lock:
      if deal_analysis_in_flight_game_id == game_id:
        deal_analysis_in_flight_game_id = None


def schedule_deal_analysis_if_needed():
  """Automatically runs deal analysis in the background when a human match ends."""
  with game_lock:
    if not engine.started or engine.winner is None:
      return
    if (
        last_deal_analysis is not None
        and last_deal_analysis.get('game_id') == engine.game_id
    ):
      return
    if deal_analysis_in_flight_game_id == engine.game_id:
      return
    has_human = any(
        not str(p.get('type', 'human')).startswith('bot:')
        for p in engine.players
    )
    if not has_human:
      return
    target_game_id = engine.game_id
  threading.Thread(
      target=_compute_and_record_deal_analysis,
      args=(target_game_id,),
      daemon=True,
  ).start()


@app.route('/api/analyze_deal', methods=['POST'])
def api_analyze_deal():
  """Replays the just-finished deal with strong bots in all seats (Luck vs Skill!).

  STRICT FAIRNESS GUARD: Only runs once engine.winner is not None! Computes
  per-player starting-hand win %, exact-deck bot replay wins, Skill Alpha, and
  updates Bridge-style Skill Rating in family.json (idempotent per game_id).
  """
  with game_lock:
    if not engine.started or engine.winner is None:
      return jsonify({
          'ok': False,
          'error': 'Finish the game first to analyze the deal with bots!',
      })
    target_game_id = engine.game_id
    if (
        last_deal_analysis is not None
        and last_deal_analysis.get('game_id') == target_game_id
    ):
      return jsonify({'ok': True, 'analysis': last_deal_analysis})
    in_flight = deal_analysis_in_flight_game_id == target_game_id

  if in_flight:
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
      time.sleep(0.05)
      with game_lock:
        if (
            last_deal_analysis is not None
            and last_deal_analysis.get('game_id') == target_game_id
        ):
          return jsonify({'ok': True, 'analysis': last_deal_analysis})
        if deal_analysis_in_flight_game_id != target_game_id:
          break

  report = _compute_and_record_deal_analysis(expected_game_id=target_game_id)
  if report is None:
    with game_lock:
      if (
          last_deal_analysis is not None
          and last_deal_analysis.get('game_id') == target_game_id
      ):
        return jsonify({'ok': True, 'analysis': last_deal_analysis})
    return jsonify({'ok': False, 'error': 'Deal analysis is unavailable.'})
  return jsonify({'ok': True, 'analysis': report})


@app.route('/state')
def get_state():
  ip = get_client_ip()
  with game_lock:
    state = engine.get_ui_state(ip)
    state['bot_options'] = list(BOT_OPTIONS)
    state['bot_speed'] = bot_speed_key

    # Fairness check: only expose Bot Brain thoughts and open bot hands when
    # EVERY seat is a computer player (Bot-vs-Bot Arena) or after the game ends.
    is_bot_arena = bool(
        engine.started
        and engine.players
        and all(p['type'].startswith('bot:') for p in engine.players)
    )
    state['is_bot_arena'] = is_bot_arena
    state['bot_thought'] = (
        last_bot_thought if (is_bot_arena or engine.winner is not None) else ''
    )
    state['deal_analysis'] = (
        last_deal_analysis
        if (
            engine.winner is not None
            and last_deal_analysis is not None
            and last_deal_analysis.get('game_id') == engine.game_id
        )
        else None
    )
    if is_bot_arena:
      state['arena_hands'] = [
          {
              'name': p['name'],
              'cards': [card_label(c) for c in sort_cards(engine.hands[idx])],
          }
          for idx, p in enumerate(engine.players)
      ]
    else:
      state['arena_hands'] = []

    my_p = state.get('my_player')
    now = time.monotonic()
    _purge_expired_outbox_locked(now)
    # Pop-and-delete delivery: once delivered to this client, remove from RAM!
    raw_delivered = list(pending_chat_outbox.pop(ip, ()))
    state['chat_epoch'] = chat_epoch
    state['chat_can_send'] = bool(
        my_p is not None
        and not str(engine.players[my_p].get('type', 'human')).startswith('bot:')
    )
    state['chat_new_messages'] = [
        {
            'id': m['id'],
            'sender': m['sender'],
            'is_self': False,
            'is_bot': m['is_bot'],
            'kind': m['kind'],
            'text': m['text'],
            'ts': m['ts'],
        }
        for m in raw_delivered
    ]
  return jsonify(state)


@app.route('/reorder', methods=['POST'])
def reorder_card():
  ip = get_client_ip()
  idx = get_json_body().get('index', -1)
  with game_lock:
    p = engine.get_player_index(ip)
    ok = engine.reorder_card(p, idx)
  return jsonify({'ok': ok})


@app.route('/draw', methods=['POST'])
def draw_card():
  ip = get_client_ip()
  source = get_json_body().get('source')
  with game_lock:
    p = engine.get_player_index(ip)
    result = engine.draw(p, source)
  return jsonify(result)


@app.route('/discard', methods=['POST'])
def discard_card():
  ip = get_client_ip()
  idx = get_json_body().get('index')
  with game_lock:
    p = engine.get_player_index(ip)
    result = engine.discard(p, idx, by_index=True)
    game_finished = engine.winner is not None
  if result.get('ok'):
    if game_finished:
      schedule_deal_analysis_if_needed()
    else:
      schedule_bot_turn_if_needed()
  return jsonify(result)


if __name__ == '__main__':
  # Never combine Flask's interactive debugger with host='0.0.0.0' on a LAN.
  # Set FLASK_DEBUG=1 only for local single-machine development (binds to 127.0.0.1).
  debug_mode = os.environ.get('FLASK_DEBUG') == '1'
  host = '127.0.0.1' if debug_mode else '0.0.0.0'
  app.run(host=host, port=7171, debug=debug_mode)
