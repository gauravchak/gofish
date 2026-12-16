"""Flask web server for Two-Sets-of-3 (6-card Family Rummy) with Encrypted Family Rooms."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
import copy
import json
import os
import random
import threading
import time
import uuid

from flask import Flask, jsonify, render_template, request, session

from bots import BOT_OPTIONS, BOT_STARTING_ELO, MODELS_DIR, choose_bot_for_elo, create_bot
from bots.heuristic import get_next_player_hints, get_unseen_mask, score_hand
from game import GameEngine
from game.analyzer import analyze_completed_deal, estimate_opening_win_probs
from game.crypto_store import (
    EncryptedFamilyStore,
    derive_room_credentials,
    load_or_create_secret,
    room_exists_on_disk,
    room_file_path,
    validate_passphrase,
)
from game.rules import card_label, id_to_card, sort_cards

app = Flask(__name__)

DATA_DIR = os.environ.get('GOFISH_DATA_DIR', 'data')
LEAGUE_HISTORY_FILE = os.path.join(MODELS_DIR, 'league_history.json')
ADVANTAGE_LEADERBOARD_FILE = os.path.join(
    MODELS_DIR, 'advantage_leaderboard.json'
)
BOT_SPEED_PRESETS = {'slow': 1.25, 'normal': 0.65, 'fast': 0.18}
MAX_CHAT_LEN = 160
CHAT_COOLDOWN_S = 0.8
CHAT_RELAY_TTL_S = 20.0
ROOM_IDLE_TTL_S = 1800.0
ONBOARDING_IDLE_TTL_S = 900.0
ENTER_RATE_LIMIT_MAX = 20
ENTER_RATE_LIMIT_WINDOW_S = 60.0

app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE='Lax',
    SESSION_COOKIE_SECURE=(os.environ.get('GOFISH_SECURE_COOKIES') == '1'),
)


def _init_secret_key():
  env_key = os.environ.get('GOFISH_SECRET_KEY')
  if env_key:
    return env_key.encode('utf-8')
  return load_or_create_secret(os.path.join(DATA_DIR, '.flask_secret'), 32)


def _init_server_pepper():
  env_pepper = os.environ.get('GOFISH_SERVER_PEPPER')
  if env_pepper:
    return env_pepper.encode('utf-8')
  return load_or_create_secret(os.path.join(DATA_DIR, '.server_pepper'), 32)


app.secret_key = _init_secret_key()


def _sanitize_chat_text(raw):
  """Cleans user chat text while preserving emoji/punctuation cleanly."""
  if not isinstance(raw, str):
    return ''
  cleaned = ''.join(
      ' ' if ch in '\r\n\t' else ch
      for ch in raw
      if ord(ch) >= 32 or ch in '\r\n\t'
  )
  cleaned = ' '.join(cleaned.split())
  return cleaned[:MAX_CHAT_LEN]


class RoomState:
  """Isolated in-memory state for one passphrase-protected family room."""

  def __init__(self, room_id, family_store, is_onboarding=False):
    self.room_id = room_id
    self.is_onboarding = bool(is_onboarding)
    self.deleted = False
    self.lock = threading.Lock()
    self.family_store = family_store
    self.engine = GameEngine(
        logger=None,
        family_store=family_store,
        deal_evaluator=estimate_opening_win_probs,
        max_deal_attempts=4,
    )
    self.bot_policies = {}
    self.bot_counter = 0
    self.bot_worker_running = False
    self.bot_speed_key = 'normal'
    self.last_bot_thought = ''
    self.last_deal_analysis = None
    self.deal_analysis_in_flight_game_id = None

    # ZERO-STORAGE EPHEMERAL CHAT RELAY (WhatsApp principle: server NEVER stores
    # user chat history! Packets sit in a recipient's transient outbox only until
    # their next /state poll pops & deletes them, or auto-expire after 20s).
    self.pending_chat_outbox = {}  # recipient_id -> deque(maxlen=25)
    self.chat_epoch = uuid.uuid4().hex[:8]
    self.chat_next_id = 0
    self.chat_last_sent_at = {}
    self.last_active_at = time.monotonic()

  def touch(self):
    self.last_active_at = time.monotonic()

  def purge_expired_outbox_locked(self, now):
    """Drops undelivered chat packets older than CHAT_RELAY_TTL_S. Caller holds room.lock."""
    empty_keys = []
    for rid, q in self.pending_chat_outbox.items():
      while q and q[0]['expires_at'] <= now:
        q.popleft()
      if not q:
        empty_keys.append(rid)
    for rid in empty_keys:
      del self.pending_chat_outbox[rid]

  def relay_chat_locked(
      self, sender_id, sender_name, text, kind='text', is_bot=False
  ):
    """Enqueues a transient chat packet ONLY for other joined human recipients.

    Caller must hold room.lock.
    """
    now = time.monotonic()
    self.purge_expired_outbox_locked(now)
    self.chat_next_id += 1
    base_msg = {
        'id': self.chat_next_id,
        'sender': sender_name,
        'is_bot': is_bot,
        'kind': kind,
        'text': text,
        'ts': time.strftime('%H:%M'),
    }
    for p in self.engine.players:
      rid = p['id']
      if rid == sender_id or str(p.get('type', 'human')).startswith('bot:'):
        continue
      q = self.pending_chat_outbox.setdefault(rid, deque(maxlen=25))
      q.append({**base_msg, 'expires_at': now + CHAT_RELAY_TTL_S})
    return {**base_msg, 'is_self': (sender_id != 'system')}

  def resolve_bot_key_locked(self, bot_key):
    """Resolves 'auto' to a difficulty matched to the human players' current Elo."""
    if bot_key != 'auto':
      return bot_key
    human_elos = [
        self.family_store.get_elo(p['name'])
        for p in self.engine.players
        if not p['type'].startswith('bot:')
    ]
    target_elo = (
        sum(human_elos) / len(human_elos)
        if human_elos
        else self.family_store.initial_elo
    )
    return choose_bot_for_elo(target_elo)

  def add_bot_locked(self, bot_key):
    """Creates and joins a computer player. Caller must hold room.lock."""
    resolved_key = self.resolve_bot_key_locked(bot_key)
    try:
      policy = create_bot(resolved_key)
    except (ValueError, RuntimeError) as err:
      return {'ok': False, 'error': str(err)}

    self.bot_counter += 1
    bot_id = f'bot:{self.bot_counter}'
    existing_names = {p['name'] for p in self.engine.players}
    display_name = policy.name
    if display_name in existing_names:
      display_name = f'{policy.name[:19]} #{self.bot_counter}'

    result = self.engine.join_player(
        bot_id,
        name=display_name,
        player_type=policy.player_type,
        initial_elo=BOT_STARTING_ELO.get(policy.player_type),
    )
    if result['ok']:
      self.bot_policies[bot_id] = policy
      result['bot_id'] = bot_id
      result['bot_key'] = resolved_key
    return result


class RoomManager:
  """Manages encrypted per-family rooms, idle eviction, and rate limiting."""

  def __init__(self, data_dir=DATA_DIR, pepper=None):
    self.data_dir = data_dir
    self.families_dir = os.path.join(data_dir, 'families')
    self.pepper = pepper if pepper is not None else _init_server_pepper()
    self.rooms = {}
    self.registry_lock = threading.Lock()
    self.analyze_executor = ThreadPoolExecutor(max_workers=2)
    self.enter_attempts = {}

  def check_rate_limit(self, remote_addr):
    """Limits /api/enter_room attempts per IP to protect scrypt from CPU DoS."""
    now = time.monotonic()
    key = remote_addr or 'unknown'
    with self.registry_lock:
      q = self.enter_attempts.setdefault(key, deque())
      while q and (now - q[0]) > ENTER_RATE_LIMIT_WINDOW_S:
        q.popleft()
      if len(q) >= ENTER_RATE_LIMIT_MAX:
        return False
      q.append(now)
      return True

  def enter_room(self, phrase, confirm_create=False, onboarding=False):
    """Validates phrase, unlocks an existing room or creates a new encrypted one."""
    ok, err = validate_passphrase(phrase)
    if not ok:
      return {'ok': False, 'error': err}

    room_id, enc_key = derive_room_credentials(phrase, self.pepper)
    with self.registry_lock:
      if room_id in self.rooms:
        room = self.rooms[room_id]
        room.touch()
        return {'ok': True, 'room': room, 'is_new': False}

      exists = room_exists_on_disk(self.families_dir, room_id)
      if not exists and not confirm_create:
        return {
            'ok': False,
            'needs_confirm': True,
            'error': (
                'No family room found for this phrase. Double-check your '
                'spelling or confirm to create a new family room.'
            ),
        }

      try:
        store = EncryptedFamilyStore(self.families_dir, room_id, enc_key)
      except ValueError as exc:
        return {'ok': False, 'error': str(exc)}

      if not exists:
        store._save()

      is_new = not exists
      room = RoomState(
          room_id=room_id,
          family_store=store,
          is_onboarding=bool(onboarding and is_new),
      )
      self.rooms[room_id] = room
      return {'ok': True, 'room': room, 'is_new': is_new}

  def get_room(self, room_id):
    if not room_id:
      return None
    with self.registry_lock:
      room = self.rooms.get(room_id)
      if room is not None:
        if room.deleted:
          return None
        room.touch()
      return room

  def _remove_room_file(self, room_id):
    path = room_file_path(self.families_dir, room_id)
    if os.path.exists(path):
      try:
        os.remove(path)
      except OSError:
        pass

  def delete_room(
      self, room_id, only_if_onboarding=True, allow_evicted_disk_cleanup=False
  ):
    """Deletes a room from RAM, wipes its key, and removes its encrypted file."""
    if not room_id:
      return False
    with self.registry_lock:
      room = self.rooms.get(room_id)
      if room is not None:
        if only_if_onboarding and not room.is_onboarding:
          return False
        del self.rooms[room_id]
    if room is not None:
      with room.lock:
        room.deleted = True
        room.engine.reset_lobby()
        room.bot_policies.clear()
        room.pending_chat_outbox.clear()
        room.chat_last_sent_at.clear()
        room.last_deal_analysis = None
        room.deal_analysis_in_flight_game_id = None
        room.family_store.wipe_key()
      self._remove_room_file(room_id)
      return True
    if not only_if_onboarding or allow_evicted_disk_cleanup:
      existed = room_exists_on_disk(self.families_dir, room_id)
      self._remove_room_file(room_id)
      return existed
    return False

  def evict_idle_rooms(self, max_idle_s=ROOM_IDLE_TTL_S):
    """Evicts inactive rooms from RAM and wipes their encryption keys."""
    now = time.monotonic()
    evicted = 0
    evicted_onboarding_ids = []
    with self.registry_lock:
      for rid in list(self.rooms.keys()):
        room = self.rooms[rid]
        ttl = (
            min(max_idle_s, ONBOARDING_IDLE_TTL_S)
            if room.is_onboarding
            else max_idle_s
        )
        if (now - room.last_active_at) < ttl:
          continue
        if room.bot_worker_running or room.deal_analysis_in_flight_game_id:
          continue
        del self.rooms[rid]
        with room.lock:
          room.deleted = True
          room.family_store.wipe_key()
        if room.is_onboarding:
          evicted_onboarding_ids.append(rid)
        evicted += 1
    for rid in evicted_onboarding_ids:
      self._remove_room_file(rid)
    return evicted


room_manager = RoomManager(data_dir=DATA_DIR)


def _room_reaper_loop():
  while True:
    time.sleep(60.0)
    try:
      room_manager.evict_idle_rooms()
    except Exception:
      pass


threading.Thread(target=_room_reaper_loop, daemon=True).start()


def get_device_id():
  """Returns the browser's signed session device_id (creating one if needed)."""
  did = session.get('device_id')
  if not did:
    did = uuid.uuid4().hex
    session['device_id'] = did
  return did


def _require_room():
  """Returns (room, None) if unlocked, else (None, 401 JSON response)."""
  room = room_manager.get_room(session.get('room_id'))
  if room is None:
    return None, (
        jsonify({
            'ok': False,
            'locked': True,
            'error': 'Enter your family secret phrase to continue.',
        }),
        401,
    )
  return room, None


def get_json_body():
  return request.get_json(silent=True) or {}


def _bot_turn_loop(room):
  """Background worker that plays computer turns one paced step at a time."""
  try:
    while True:
      with room.lock:
        if room.deleted or not room.engine.started or room.engine.winner is not None:
          return
        current_idx = room.engine.turn
        current_player = room.engine.players[current_idx]
        policy = room.bot_policies.get(current_player['id'])
        if policy is None:
          return

        expected_game_id = room.engine.game_id
        expected_step = room.engine.step_count
        phase = room.engine.phase
        obs = room.engine.get_observation(current_idx)
        step_delay = BOT_SPEED_PRESETS.get(room.bot_speed_key, 0.65)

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

      with room.lock:
        if (
            room.deleted
            or not room.engine.started
            or room.engine.winner is not None
            or room.engine.game_id != expected_game_id
            or room.engine.step_count != expected_step
        ):
          return

        if phase == 'DRAW':
          room.engine.draw(current_idx, action)
        else:
          room.engine.discard(current_idx, action, by_index=False)
        if thought:
          room.last_bot_thought = f'{current_player["name"]}: {thought}'
        game_finished = room.engine.winner is not None
      if game_finished and not room.deleted:
        schedule_deal_analysis_if_needed(room)
  finally:
    with room.lock:
      room.bot_worker_running = False


def schedule_bot_turn_if_needed(room):
  """Starts the background bot worker if it is currently a computer player's turn."""
  with room.lock:
    if (
        room.bot_worker_running
        or not room.engine.started
        or room.engine.winner is not None
        or not room.engine.players
    ):
      return
    current_id = room.engine.players[room.engine.turn]['id']
    if current_id not in room.bot_policies:
      return
    room.bot_worker_running = True
    threading.Thread(
        target=_bot_turn_loop, args=(room,), daemon=True
    ).start()


def _compute_and_record_deal_analysis(room, expected_game_id=None):
  """Computes Luck-vs-Skill bot replay and records Bridge-style alpha/skill."""
  game_id = None
  with room.lock:
    if room.deleted or not room.engine.started or room.engine.winner is None:
      return None
    if expected_game_id is not None and room.engine.game_id != expected_game_id:
      return None
    if (
        room.last_deal_analysis is not None
        and room.last_deal_analysis.get('game_id') == room.engine.game_id
    ):
      return room.last_deal_analysis
    if room.deal_analysis_in_flight_game_id == room.engine.game_id:
      return None

    game_id = room.engine.game_id
    room.deal_analysis_in_flight_game_id = game_id
    players = copy.deepcopy(room.engine.players)
    init_hands = copy.deepcopy(room.engine.initial_hands)
    init_deck = copy.deepcopy(room.engine.initial_deck)
    init_shown = copy.deepcopy(room.engine.initial_shown)
    final_hands = copy.deepcopy(room.engine.hands)
    trajectory = copy.deepcopy(room.engine.trajectory)
    winner_idx = room.engine.winner_idx
    starter_idx = room.engine.starter_idx
    coached_turns = list(room.engine.coached_turns)

  try:
    report = analyze_completed_deal(
        players=players,
        initial_hands=init_hands,
        initial_deck=init_deck,
        initial_shown=init_shown,
        winner_idx=winner_idx,
        num_shuffles=0,
        seed=abs(hash(game_id)) % 1000000,
        trajectory=trajectory,
        final_hands=final_hands,
        starter_idx=starter_idx,
    )
    report['game_id'] = game_id
    for idx, rep in enumerate(report.get('players', [])):
      rep['coached_turns'] = coached_turns[idx] if idx < len(coached_turns) else 0

    with room.lock:
      if (
          room.deleted
          or room.engine.game_id != game_id
          or room.engine.winner is None
      ):
        return report
      players_db = room.family_store.data.get('players', {})
      prev_skills = {}
      for rep in report['players']:
        name = rep['name']
        prof = players_db.get(name, {})
        prev_ag = int(prof.get('analyzed_games', 0))
        prev_alpha = float(prof.get('skill_alpha_sum', 0.0))
        prev_skills[name] = round(100.0 * prev_alpha / (prev_ag + 4), 1)

      play_qualities = [rep.get('play_quality_pct') for rep in report['players']]
      skill_deltas = room.family_store.record_deal_analysis(
          game_id,
          players,
          winner_idx,
          report['expected_win_probs'],
          play_qualities=play_qualities,
      )
      players_db = room.family_store.data.get('players', {})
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
        rep['skill_score_delta'] = round(
            rep['skill_score'] - prev_skills.get(name, 0.0), 1
        )
      report['winner'] = room.engine.winner
      report['played_at'] = time.strftime('%b %d, %H:%M')
      room.family_store.record_deal_report(report)
      room.last_deal_analysis = report
    return report
  finally:
    if game_id is not None:
      with room.lock:
        if room.deal_analysis_in_flight_game_id == game_id:
          room.deal_analysis_in_flight_game_id = None


def schedule_deal_analysis_if_needed(room):
  """Automatically runs deal analysis in a bounded pool when a human match ends."""
  with room.lock:
    if not room.engine.started or room.engine.winner is None:
      return
    if (
        room.last_deal_analysis is not None
        and room.last_deal_analysis.get('game_id') == room.engine.game_id
    ):
      return
    if room.deal_analysis_in_flight_game_id == room.engine.game_id:
      return
    has_human = any(
        not str(p.get('type', 'human')).startswith('bot:')
        for p in room.engine.players
    )
    if not has_human:
      return
    target_game_id = room.engine.game_id
  room_manager.analyze_executor.submit(
      _compute_and_record_deal_analysis, room, target_game_id
  )


# --- WEB ROUTES ---
@app.route('/')
def home():
  get_device_id()
  return render_template('index.html')


@app.route('/api/enter_room', methods=['POST'])
def api_enter_room():
  if not room_manager.check_rate_limit(request.remote_addr):
    return (
        jsonify({
            'ok': False,
            'error': 'Too many attempts. Wait a minute and try again.',
        }),
        429,
    )
  body = get_json_body()
  phrase = body.get('phrase', '')
  confirm_create = bool(body.get('confirm_create', False))
  onboarding = bool(body.get('onboarding', False))
  res = room_manager.enter_room(
      phrase, confirm_create=confirm_create, onboarding=onboarding
  )
  if not res['ok']:
    status = 400 if not res.get('needs_confirm') else 200
    return jsonify(res), status

  get_device_id()
  room = res['room']
  prev_onb_id = session.pop('onboarding_room_id', None)
  if prev_onb_id and prev_onb_id != room.room_id:
    room_manager.delete_room(
        prev_onb_id, only_if_onboarding=True, allow_evicted_disk_cleanup=True
    )
  session['room_id'] = room.room_id
  if res['is_new'] and room.is_onboarding:
    session['onboarding_room_id'] = room.room_id
  return jsonify({
      'ok': True,
      'room_id': room.room_id,
      'is_new': res['is_new'],
      'is_onboarding': bool(
          room.is_onboarding
          and session.get('onboarding_room_id') == room.room_id
      ),
  })


def _cleanup_session_onboarding_room():
  room_id = session.get('room_id')
  onb_id = session.get('onboarding_room_id')
  deleted = False
  if onb_id and (not room_id or onb_id == room_id):
    deleted = room_manager.delete_room(
        onb_id, only_if_onboarding=True, allow_evicted_disk_cleanup=True
    )
  session.pop('room_id', None)
  session.pop('onboarding_room_id', None)
  return deleted


@app.route('/api/leave_room', methods=['POST'])
def api_leave_room():
  deleted = False
  if session.get('onboarding_room_id') == session.get('room_id'):
    deleted = _cleanup_session_onboarding_room()
  else:
    session.pop('room_id', None)
  return jsonify({'ok': True, 'deleted': deleted})


@app.route('/api/end_onboarding', methods=['POST'])
def api_end_onboarding():
  """Deletes the temporary onboarding practice room created in this session."""
  deleted = _cleanup_session_onboarding_room()
  return jsonify({'ok': True, 'deleted': deleted})


@app.route('/api/keep_onboarding_room', methods=['POST'])
def api_keep_onboarding_room():
  """Converts the temporary onboarding practice room into a permanent room."""
  room, err = _require_room()
  if err:
    return err
  if session.get('onboarding_room_id') == room.room_id:
    with room.lock:
      room.is_onboarding = False
    session.pop('onboarding_room_id', None)
  return jsonify({'ok': True})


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
        {
            'card': card_label(id_to_card(cid)),
            'raw': p,
            'display': f'{100*p:.0f}%',
        }
        for cid, p in zip(legal_ids, probs)
    ]
  elif bot.player_type == 'bot:rl_deepsets':
    scored = bot.score_discard_options(obs_disc)
    items = [
        {
            'card': card_label(id_to_card(cid)),
            'raw': (q + 1.0) / 2.0,
            'display': f'Q={q:+.2f}',
        }
        for cid, q in scored
    ]
  elif bot.player_type == 'bot:ismcts':
    scored = bot.score_discard_options(obs_disc)
    hi = max(max(v for _, v in scored), 1.0)
    lo = min(min(v for _, v in scored), 0.0)
    span = max(hi - lo, 1.0)
    items = [
        {
            'card': card_label(id_to_card(cid)),
            'raw': (v - lo) / span,
            'display': f'{v:.1f}',
        }
        for cid, v in scored
    ]
  elif bot.player_type == 'bot:rl_q_learning':
    from ml.features import extract_all_action_features

    _, all_feats = extract_all_action_features(obs_disc)
    q_vals = bot.discard_net.predict_batch(all_feats)
    items = [
        {
            'card': card_label(id_to_card(cid)),
            'raw': (q + 1.0) / 2.0,
            'display': f'Q={q:+.2f}',
        }
        for cid, q in zip(legal_ids, q_vals)
    ]
  elif bot.player_type == 'bot:rl_alphazero' and hasattr(bot, 'score_discard_options'):
    scored = bot.score_discard_options(obs_disc)
    items = [
        {
            'card': card_label(id_to_card(cid)),
            'raw': v,
            'display': f'{100*v:.0f}% win',
        }
        for cid, v in scored
    ]
  elif bot.player_type in ('bot:rl_td_value', 'bot:rl_alphazero'):
    from ml.features import extract_afterstate_features, get_table_context

    v_net = (
        bot.value_bot.net if bot.player_type == 'bot:rl_alphazero' else bot.net
    )
    unseen_mask = get_unseen_mask(obs_disc)
    nw, nd, num_p, max_opp, recency = get_table_context(obs_disc)
    rows = []
    for cid in legal_ids:
      idx = hand7.index(cid)
      h6 = hand7[:idx] + hand7[idx + 1 :]
      rows.append(
          extract_afterstate_features(
              h6,
              unseen_mask,
              obs_disc['deck_remaining'],
              nw,
              nd,
              discarded_id=cid,
              took_shown=obs_disc.get('last_picked_shown_id') is not None,
              num_players=num_p,
              any_opp_shown_picks=max_opp,
              opp_pick_recency=recency,
          )
      )
    vals = v_net.predict_batch(rows)
    items = [
        {
            'card': card_label(id_to_card(cid)),
            'raw': v,
            'display': f'{100*v:.0f}% win',
        }
        for cid, v in zip(legal_ids, vals)
    ]
  else:
    unseen_mask = get_unseen_mask(obs_disc)
    raw_scores = []
    for cid in legal_ids:
      idx = hand7.index(cid)
      h6 = hand7[:idx] + hand7[idx + 1 :]
      raw_scores.append(score_hand(h6, unseen_mask))
    hi = max(max(raw_scores), 1.0)
    items = [
        {
            'card': card_label(id_to_card(cid)),
            'raw': sc / hi,
            'display': f'{sc:.1f}',
        }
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
    return jsonify(
        {'ok': False, 'error': 'Provide 6 unique cards + 1 unique Shown card.'}
    )

  try:
    bot = create_bot(bot_key)
  except (ValueError, RuntimeError) as err:
    return jsonify({'ok': False, 'error': str(err)})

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

  sim.draw(0, 'S')
  obs_disc = sim.get_observation(0)
  disc_card = bot.choose_discard(obs_disc)
  disc_thought = bot.last_thought or f'Would put down {card_label(disc_card)}'
  ranking = _score_discard_options(bot, obs_disc)

  return jsonify({
      'ok': True,
      'bot_name': bot.name,
      'draw_choice': draw_choice,
      'draw_label': (
          f'Shown ({card_label(id_to_card(shown_id))})'
          if draw_choice == 'S'
          else 'Hidden Deck'
      ),
      'draw_thought': draw_thought,
      'discard_choice': card_label(disc_card),
      'discard_thought': disc_thought,
      'discard_ranking': ranking,
  })


@app.route('/api/phone_a_friend', methods=['POST'])
def api_phone_a_friend():
  """Asks a bot coach for advice using ONLY the active player's fair observation."""
  room, err = _require_room()
  if err:
    return err
  did = get_device_id()
  body = get_json_body()
  bot_key = body.get('bot_key', 'rl_alphazero')
  if bot_key == 'auto':
    bot_key = 'rl_alphazero'

  try:
    bot = create_bot(bot_key)
  except (ValueError, RuntimeError) as exc:
    return jsonify({'ok': False, 'error': str(exc)}), 400

  with room.lock:
    if not room.engine.started or room.engine.winner is not None:
      return (
          jsonify({'ok': False, 'error': 'Phone a Friend is only available during a live game.'}),
          400,
      )
    p_idx = room.engine.get_player_index(did)
    if p_idx is None or room.engine.turn != p_idx:
      return (
          jsonify({'ok': False, 'error': 'You can only Phone a Friend on your own turn.'}),
          403,
      )
    phase = room.engine.phase
    obs = room.engine.get_observation(p_idx)
    if p_idx < len(room.engine.coached_turns):
      room.engine.coached_turns[p_idx] += 1
    shown_lbl = (
        card_label(room.engine.shown[-1]) if room.engine.shown else 'Empty'
    )

  if phase == 'DRAW':
    draw_choice = bot.choose_draw(obs)
    thought = getattr(bot, 'last_thought', '') or (
        f'Pick Shown ({shown_lbl})' if draw_choice == 'S' else 'Draw from Hidden Deck'
    )
    return jsonify({
        'ok': True,
        'phase': 'DRAW',
        'bot_name': bot.name,
        'draw_choice': draw_choice,
        'recommendation': (
            f'Pick Shown ({shown_lbl})'
            if draw_choice == 'S'
            else 'Draw Hidden Deck'
        ),
        'thought': thought,
    })

  disc_card = bot.choose_discard(obs)
  thought = getattr(bot, 'last_thought', '') or (
      f'Put down {card_label(disc_card)}'
  )
  ranking = _score_discard_options(bot, obs)
  return jsonify({
      'ok': True,
      'phase': 'DISCARD',
      'bot_name': bot.name,
      'recommendation': f'Put down {card_label(disc_card)}',
      'discard_choice': card_label(disc_card),
      'thought': thought,
      'discard_ranking': ranking,
  })


@app.route('/join', methods=['POST'])
def join_game():
  room, err = _require_room()
  if err:
    return err
  did = get_device_id()
  raw_name = get_json_body().get('name', '')
  if not isinstance(raw_name, str):
    raw_name = ''
  with room.lock:
    result = room.engine.join_player(did, name=raw_name, player_type='human')
  return jsonify(result)


@app.route('/leave_lobby', methods=['POST'])
def leave_lobby_route():
  room, err = _require_room()
  if err:
    return err
  did = get_device_id()
  with room.lock:
    result = room.engine.remove_player(did)
  return jsonify(result)


@app.route('/add_bot', methods=['POST'])
def add_bot_route():
  room, err = _require_room()
  if err:
    return err
  bot_key = get_json_body().get('bot_key', 'auto')
  with room.lock:
    result = room.add_bot_locked(bot_key)
  return jsonify(result)


@app.route('/remove_bot', methods=['POST'])
def remove_bot_route():
  room, err = _require_room()
  if err:
    return err
  bot_id = get_json_body().get('bot_id', '')
  with room.lock:
    if bot_id not in room.bot_policies:
      return jsonify({'ok': False, 'error': 'Bot not found.'})
    result = room.engine.remove_player(bot_id)
    if result['ok']:
      del room.bot_policies[bot_id]
  return jsonify(result)


@app.route('/quick_play', methods=['POST'])
def quick_play_route():
  """One-click solo mode: joins you, adds the chosen computer player, and starts."""
  room, err = _require_room()
  if err:
    return err
  did = get_device_id()
  body = get_json_body()
  raw_name = body.get('name', '')
  if not isinstance(raw_name, str):
    raw_name = ''
  bot_key = body.get('bot_key', 'auto')

  with room.lock:
    if room.engine.started:
      return jsonify({'ok': False, 'error': 'Game already started.'})
    if room.engine.get_player_index(did) is None:
      join_res = room.engine.join_player(did, name=raw_name, player_type='human')
      if not join_res['ok']:
        return jsonify(join_res)
    if len(room.engine.players) < 2:
      bot_res = room.add_bot_locked(bot_key)
      if not bot_res['ok']:
        return jsonify(bot_res)
    room.last_bot_thought = ''
    room.last_deal_analysis = None
    ok = room.engine.start_match()

  if ok:
    schedule_bot_turn_if_needed(room)
  return jsonify({'ok': ok})


@app.route('/bot_speed', methods=['POST'])
def bot_speed_route():
  room, err = _require_room()
  if err:
    return err
  speed = get_json_body().get('speed', 'normal')
  if speed not in BOT_SPEED_PRESETS:
    return jsonify({'ok': False, 'error': 'Invalid speed preset.'})
  with room.lock:
    room.bot_speed_key = speed
  return jsonify({'ok': True, 'speed': room.bot_speed_key})


@app.route('/start', methods=['POST'])
def start_route():
  room, err = _require_room()
  if err:
    return err
  with room.lock:
    room.last_bot_thought = ''
    room.last_deal_analysis = None
    ok = room.engine.start_match()
  if ok:
    schedule_bot_turn_if_needed(room)
  return jsonify({'ok': ok})


@app.route('/rematch', methods=['POST'])
def rematch_route():
  room, err = _require_room()
  if err:
    return err
  with room.lock:
    room.last_bot_thought = ''
    room.last_deal_analysis = None
    ok = room.engine.rematch()
    if ok:
      room.relay_chat_locked('system', 'Table', '── New Deal ──', kind='system')
  if ok:
    schedule_bot_turn_if_needed(room)
  return jsonify({'ok': ok})


@app.route('/restart', methods=['POST'])
def restart_route():
  room, err = _require_room()
  if err:
    return err
  with room.lock:
    room.engine.reset_lobby()
    room.bot_policies.clear()
    room.last_bot_thought = ''
    room.last_deal_analysis = None
    room.pending_chat_outbox.clear()
    room.chat_last_sent_at.clear()
    room.chat_epoch = uuid.uuid4().hex[:8]
  return jsonify({'ok': True})


@app.route('/chat', methods=['POST'])
def post_chat():
  """Zero-storage ephemeral chat relay: validates & queues ONLY for other humans."""
  room, err = _require_room()
  if err:
    return err
  did = get_device_id()
  body = get_json_body()
  kind = body.get('kind', 'text')
  if kind not in ('text', 'reaction'):
    kind = 'text'
  text = _sanitize_chat_text(body.get('text', ''))

  with room.lock:
    p_idx = room.engine.get_player_index(did)
    if p_idx is None:
      return (
          jsonify({'ok': False, 'error': 'Join the game first to chat.'}),
          403,
      )
    player = room.engine.players[p_idx]
    if str(player.get('type', 'human')).startswith('bot:'):
      return (
          jsonify({'ok': False, 'error': 'Bots cannot post to player chat.'}),
          403,
      )
    if not text:
      return jsonify({'ok': False, 'error': 'Enter a message to send.'}), 400

    now = time.monotonic()
    last_t = room.chat_last_sent_at.get(did, 0.0)
    if (now - last_t) < CHAT_COOLDOWN_S:
      return (
          jsonify({
              'ok': False,
              'error': (
                  'Slow down — wait a moment before sending another message.'
              ),
          }),
          429,
      )
    room.chat_last_sent_at[did] = now
    msg = room.relay_chat_locked(
        did, player['name'], text, kind=kind, is_bot=False
    )

  return jsonify({'ok': True, 'id': msg['id'], 'message': msg})


@app.route('/api/analyze_deal', methods=['POST'])
def api_analyze_deal():
  """Replays the just-finished deal with strong bots in all seats (Luck vs Skill!)."""
  room, err = _require_room()
  if err:
    return err
  with room.lock:
    if not room.engine.started or room.engine.winner is None:
      return jsonify({
          'ok': False,
          'error': 'Finish the game first to analyze the deal with bots!',
      })
    target_game_id = room.engine.game_id
    if (
        room.last_deal_analysis is not None
        and room.last_deal_analysis.get('game_id') == target_game_id
    ):
      return jsonify({'ok': True, 'analysis': room.last_deal_analysis})
    in_flight = room.deal_analysis_in_flight_game_id == target_game_id

  if in_flight:
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
      time.sleep(0.05)
      with room.lock:
        if (
            room.last_deal_analysis is not None
            and room.last_deal_analysis.get('game_id') == target_game_id
        ):
          return jsonify({'ok': True, 'analysis': room.last_deal_analysis})
        if room.deal_analysis_in_flight_game_id != target_game_id:
          break

  report = _compute_and_record_deal_analysis(
      room, expected_game_id=target_game_id
  )
  if report is None:
    with room.lock:
      if (
          room.last_deal_analysis is not None
          and room.last_deal_analysis.get('game_id') == target_game_id
      ):
        return jsonify({'ok': True, 'analysis': room.last_deal_analysis})
    return jsonify({'ok': False, 'error': 'Deal analysis is unavailable.'})
  return jsonify({'ok': True, 'analysis': report})


@app.route('/state')
def get_state():
  room, err = _require_room()
  if err:
    return err
  did = get_device_id()
  with room.lock:
    state = room.engine.get_ui_state(did)
    state['leaderboard'] = [
        e for e in state.get('leaderboard', []) if not e.get('is_bot')
    ]
    state['recent_games'] = room.family_store.list_recent_deal_analyses(limit=5)
    state['room_games_count'] = len(
        room.family_store.data.get('recent_results', [])
    )
    state['room_id'] = room.room_id
    state['is_onboarding'] = bool(
        room.is_onboarding
        and session.get('onboarding_room_id') == room.room_id
    )
    state['locked'] = False
    state['bot_options'] = list(BOT_OPTIONS)
    state['bot_speed'] = room.bot_speed_key

    is_bot_arena = bool(
        room.engine.started
        and room.engine.players
        and all(p['type'].startswith('bot:') for p in room.engine.players)
    )
    state['is_bot_arena'] = is_bot_arena
    state['bot_thought'] = (
        room.last_bot_thought
        if (is_bot_arena or room.engine.winner is not None)
        else ''
    )
    state['deal_analysis'] = (
        room.last_deal_analysis
        if (
            room.engine.winner is not None
            and room.last_deal_analysis is not None
            and room.last_deal_analysis.get('game_id') == room.engine.game_id
        )
        else None
    )
    if is_bot_arena:
      state['arena_hands'] = [
          {
              'name': p['name'],
              'cards': [
                  card_label(c) for c in sort_cards(room.engine.hands[idx])
              ],
          }
          for idx, p in enumerate(room.engine.players)
      ]
    else:
      state['arena_hands'] = []

    my_p = state.get('my_player')
    now = time.monotonic()
    room.purge_expired_outbox_locked(now)
    raw_delivered = list(room.pending_chat_outbox.pop(did, ()))
    state['chat_epoch'] = room.chat_epoch
    state['chat_can_send'] = bool(
        my_p is not None
        and not str(room.engine.players[my_p].get('type', 'human')).startswith(
            'bot:'
        )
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
  room, err = _require_room()
  if err:
    return err
  did = get_device_id()
  idx = get_json_body().get('index', -1)
  with room.lock:
    p = room.engine.get_player_index(did)
    ok = room.engine.reorder_card(p, idx)
  return jsonify({'ok': ok})


@app.route('/sort_hand', methods=['POST'])
def sort_hand_route():
  room, err = _require_room()
  if err:
    return err
  did = get_device_id()
  mode = get_json_body().get('mode', 'rank')
  if mode not in ('rank', 'suit'):
    mode = 'rank'
  with room.lock:
    p = room.engine.get_player_index(did)
    ok = room.engine.sort_hand(p, mode=mode)
  return jsonify({'ok': ok})


@app.route('/draw', methods=['POST'])
def draw_card():
  room, err = _require_room()
  if err:
    return err
  did = get_device_id()
  source = get_json_body().get('source')
  with room.lock:
    p = room.engine.get_player_index(did)
    result = room.engine.draw(p, source)
  return jsonify(result)


@app.route('/discard', methods=['POST'])
def discard_card():
  room, err = _require_room()
  if err:
    return err
  did = get_device_id()
  idx = get_json_body().get('index')
  with room.lock:
    p = room.engine.get_player_index(did)
    result = room.engine.discard(p, idx, by_index=True)
    game_finished = room.engine.winner is not None
  if result.get('ok'):
    if game_finished:
      schedule_deal_analysis_if_needed(room)
    else:
      schedule_bot_turn_if_needed(room)
  return jsonify(result)


if __name__ == '__main__':
  debug_mode = os.environ.get('FLASK_DEBUG') == '1'
  host = os.environ.get('GOFISH_HOST') or ('127.0.0.1' if debug_mode else '0.0.0.0')
  port = int(os.environ.get('GOFISH_PORT', '7171'))
  app.run(host=host, port=port, debug=debug_mode)
