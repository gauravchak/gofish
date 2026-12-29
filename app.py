"""Flask web server for Two-Sets-of-3 (6-card Family Rummy) with Encrypted Family Rooms."""

from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
import copy
from datetime import timedelta
import hmac
import json
import logging
import os
import random
import sys
import threading
import time
from urllib.parse import urlsplit
import uuid

from flask import Flask, jsonify, render_template, request, session
from werkzeug.middleware.proxy_fix import ProxyFix

from bots import BOT_OPTIONS, BOT_STARTING_ELO, MODELS_DIR, choose_bot_for_elo, create_bot
from bots.heuristic import HeuristicBot, get_next_player_hints, get_unseen_mask, score_hand
from bots.ismcts_bot import ISMCTSBot
from bots.tree_bot import TreeBot
from game import GameEngine
from game.analyzer import analyze_completed_deal, estimate_opening_win_probs
from game.crypto_store import (
    EncryptedFamilyStore,
    FirestoreRoomStorage,
    RoomDeletedError,
    SUPPORTED_STORAGE_BACKENDS,
    create_room_storage,
    derive_room_credentials,
    load_or_create_secret,
    validate_passphrase,
)
from game.family import DEFAULT_MAX_PLAYERS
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
ROOM_IDLE_TTL_S = 900.0
ONBOARDING_IDLE_TTL_S = 300.0
MIN_SECRET_BYTES = 32
ENTER_RATE_LIMIT_MAX = int(os.environ.get('GOFISH_ENTER_RATE_LIMIT', '8'))
ENTER_RATE_LIMIT_WINDOW_S = 60.0
CREATE_ROOM_RATE_LIMIT_MAX = int(os.environ.get('GOFISH_CREATE_ROOM_LIMIT', '3'))
CREATE_ROOM_RATE_LIMIT_WINDOW_S = 3600.0
GLOBAL_CREATE_ROOM_LIMIT = int(
    os.environ.get('GOFISH_GLOBAL_CREATE_ROOM_LIMIT', '20')
)
ONBOARDING_RATE_LIMIT_MAX = int(os.environ.get('GOFISH_ONBOARDING_LIMIT', '4'))
ONBOARDING_RATE_LIMIT_WINDOW_S = 3600.0
ASK_BOT_RATE_LIMIT_MAX = int(os.environ.get('GOFISH_ASK_BOT_LIMIT', '6'))
ASK_BOT_RATE_LIMIT_WINDOW_S = 60.0
ASK_BOT_HOURLY_LIMIT_MAX = int(os.environ.get('GOFISH_ASK_BOT_HOURLY_LIMIT', '30'))
ASK_BOT_HOURLY_LIMIT_WINDOW_S = 3600.0
PHONE_FRIEND_RATE_LIMIT_MAX = 6
PHONE_FRIEND_RATE_LIMIT_WINDOW_S = 60.0
PHONE_FRIEND_MAX_PER_GAME = 8
STATE_RATE_LIMIT_MAX = int(os.environ.get('GOFISH_STATE_RATE_LIMIT', '180'))
STATE_RATE_LIMIT_WINDOW_S = 60.0
MUTATION_RATE_LIMIT_MAX = 120
MUTATION_RATE_LIMIT_WINDOW_S = 60.0
MAX_ACTIVE_ROOMS_RAM = int(os.environ.get('GOFISH_MAX_ACTIVE_ROOMS', '25'))
MAX_TOTAL_ROOMS_STORAGE = int(os.environ.get('GOFISH_MAX_TOTAL_ROOMS', '500'))
MAX_PLAYERS_PER_ROOM = int(
    os.environ.get('GOFISH_MAX_PLAYERS_PER_ROOM', str(DEFAULT_MAX_PLAYERS))
)
MAX_CONCURRENT_BOT_WORKERS = int(os.environ.get('GOFISH_MAX_BOT_WORKERS', '2'))
BOT_WORKER_MAX_WALL_S = 300.0
MAX_ANALYSIS_QUEUE = 4
SCRYPT_SEMAPHORE = threading.BoundedSemaphore(2)
BOT_INFERENCE_SEMAPHORE = threading.BoundedSemaphore(2)

_IS_CLOUD_RUN = bool(os.environ.get('K_SERVICE'))
app.config.update(
    MAX_CONTENT_LENGTH=16 * 1024,
    SESSION_COOKIE_NAME='gofish_session',
    PERMANENT_SESSION_LIFETIME=timedelta(days=14),
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE='Lax',
    SESSION_COOKIE_SECURE=(
        os.environ.get('GOFISH_SECURE_COOKIES') == '1' or _IS_CLOUD_RUN
    ),
)

if os.environ.get('GOFISH_TRUST_PROXY') == '1' or _IS_CLOUD_RUN:
  app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1)


_ops_logger = logging.getLogger('gofish.ops')
_ops_logger.setLevel(logging.INFO)
_ops_logger.propagate = False
if not _ops_logger.handlers:
  _ops_handler = logging.StreamHandler(sys.stdout)
  _ops_handler.setFormatter(logging.Formatter('%(message)s'))
  _ops_logger.addHandler(_ops_handler)


def _log_event(event, **fields):
  """Emits a single-line JSON ops event without PII, secrets, or raw IPs."""
  payload = {'event': event, **fields}
  _ops_logger.info(json.dumps(payload, separators=(',', ':'), sort_keys=True))


def _require_room_for_lab():
  return os.environ.get('GOFISH_REQUIRE_ROOM_FOR_LAB', '0').strip() == '1'


def _client_ip():
  return (request.remote_addr or 'unknown').strip()[:64]


def _origin_tuple(url_str):
  """Returns normalized (scheme, hostname, effective_port) or None if invalid."""
  if not isinstance(url_str, str) or not url_str.strip():
    return None
  try:
    parts = urlsplit(url_str.strip())
  except ValueError:
    return None
  scheme = (parts.scheme or '').lower()
  hostname = (parts.hostname or '').lower()
  if not scheme or not hostname:
    return None
  port = parts.port
  if port is None:
    port = 443 if scheme == 'https' else (80 if scheme == 'http' else None)
  return (scheme, hostname, port)


def _get_create_room_code():
  return os.environ.get('GOFISH_CREATE_ROOM_CODE', '').strip()


def _verify_invite_code(provided):
  expected = _get_create_room_code()
  if not expected:
    return True
  if not isinstance(provided, str):
    return False
  return hmac.compare_digest(provided.strip(), expected)


@app.errorhandler(413)
def handle_payload_too_large(_err):
  return jsonify({'ok': False, 'error': 'Request payload too large.'}), 413


@app.before_request
def _csrf_and_json_guard():
  if request.method not in ('POST', 'PUT', 'PATCH', 'DELETE'):
    return None
  sec_fetch = request.headers.get('Sec-Fetch-Site')
  if sec_fetch and sec_fetch not in ('same-origin', 'none'):
    return (
        jsonify({'ok': False, 'error': 'Cross-origin request blocked.'}),
        403,
    )
  host_origin = _origin_tuple(request.host_url)
  origin = request.headers.get('Origin')
  if origin is not None:
    if host_origin is None or _origin_tuple(origin) != host_origin:
      return (
          jsonify({'ok': False, 'error': 'Cross-origin request blocked.'}),
          403,
      )
  else:
    referer = request.headers.get('Referer')
    if referer and (
        host_origin is None or _origin_tuple(referer) != host_origin
    ):
      return (
          jsonify({'ok': False, 'error': 'Cross-origin request blocked.'}),
          403,
      )
  if (request.content_length or 0) > 0:
    if not request.is_json:
      return jsonify({'ok': False, 'error': 'JSON Content-Type required.'}), 415
    parsed = request.get_json(silent=True)
    if not isinstance(parsed, dict):
      return (
          jsonify({'ok': False, 'error': 'JSON object body required.'}),
          400,
      )
  return None


@app.after_request
def _apply_security_headers(response):
  response.headers['X-Content-Type-Options'] = 'nosniff'
  response.headers['X-Frame-Options'] = 'DENY'
  response.headers['Referrer-Policy'] = 'no-referrer'
  response.headers['X-Robots-Tag'] = 'noindex, nofollow'
  response.headers['Permissions-Policy'] = (
      'camera=(), microphone=(), geolocation=()'
  )
  response.headers['Content-Security-Policy'] = (
      "default-src 'self'; "
      "script-src 'self'; "
      "style-src 'self' 'unsafe-inline'; "
      "img-src 'self' data:; "
      "connect-src 'self'; "
      "frame-ancestors 'none'; "
      "base-uri 'self'; "
      "form-action 'self'"
  )
  if request.is_secure:
    response.headers['Strict-Transport-Security'] = (
        'max-age=31536000; includeSubDomains'
    )
  return response


class RateLimiter:
  """Thread-safe bounded sliding-window rate limiter keyed by client IP."""

  def __init__(self, max_requests, window_s, max_keys=5000):
    self.max_requests = max(1, int(max_requests))
    self.window_s = float(window_s)
    self.max_keys = max(1, int(max_keys))
    self._lock = threading.Lock()
    self._buckets = OrderedDict()

  def _prune_bucket(self, q, now):
    cutoff = now - self.window_s
    while q and q[0] <= cutoff:
      q.popleft()

  def allow(self, key):
    now = time.monotonic()
    bucket_key = (key or 'unknown')[:64]
    with self._lock:
      q = self._buckets.get(bucket_key)
      if q is None:
        if len(self._buckets) >= self.max_keys:
          self._buckets.popitem(last=False)
        q = deque()
        self._buckets[bucket_key] = q
      else:
        self._prune_bucket(q, now)
        self._buckets.move_to_end(bucket_key)
      if len(q) >= self.max_requests:
        return False
      q.append(now)
      return True

  def __len__(self):
    with self._lock:
      return len(self._buckets)


_LEAGUE_CACHE_LOCK = threading.Lock()
_LEAGUE_CACHE = {}


def _read_json_cached(path):
  if not os.path.exists(path):
    return None
  stat = os.stat(path)
  sig = (stat.st_mtime_ns, stat.st_size)
  with _LEAGUE_CACHE_LOCK:
    cached = _LEAGUE_CACHE.get(path)
    if cached is not None and cached[0] == sig:
      return cached[1]
  with open(path, 'r', encoding='utf-8') as f:
    data = json.load(f)
  with _LEAGUE_CACHE_LOCK:
    _LEAGUE_CACHE[path] = (sig, data)
  return data


def _storage_backend_name():
  backend = os.environ.get('GOFISH_STORAGE_BACKEND', 'file').strip().lower()
  if backend not in SUPPORTED_STORAGE_BACKENDS:
    raise ValueError(
        f'Unsupported GOFISH_STORAGE_BACKEND {backend!r}; expected one of {SUPPORTED_STORAGE_BACKENDS}'
    )
  if os.environ.get('K_SERVICE') and backend != 'firestore':
    raise RuntimeError(
        'Cloud Run requires GOFISH_STORAGE_BACKEND=firestore'
    )
  return backend


def _is_firestore_backend():
  return _storage_backend_name() == 'firestore'


def _validate_secret_material(env_name, raw_val):
  if not raw_val or not raw_val.strip():
    raise RuntimeError(
        f'{env_name} must be set when GOFISH_STORAGE_BACKEND=firestore'
    )
  secret_bytes = raw_val.strip().encode('utf-8')
  if len(secret_bytes) < MIN_SECRET_BYTES:
    raise RuntimeError(
        f'{env_name} must be at least {MIN_SECRET_BYTES} bytes long'
    )
  if len(set(secret_bytes)) < 8:
    raise RuntimeError(
        f'{env_name} does not appear to have sufficient entropy'
    )
  return secret_bytes


def _init_secret_key():
  env_key = os.environ.get('GOFISH_SECRET_KEY')
  if _is_firestore_backend():
    return _validate_secret_material('GOFISH_SECRET_KEY', env_key)
  if env_key and env_key.strip():
    return env_key.strip().encode('utf-8')
  return load_or_create_secret(os.path.join(DATA_DIR, '.flask_secret'), 32)


def _init_server_pepper():
  env_pepper = os.environ.get('GOFISH_SERVER_PEPPER')
  if _is_firestore_backend():
    return _validate_secret_material('GOFISH_SERVER_PEPPER', env_pepper)
  if env_pepper and env_pepper.strip():
    return env_pepper.strip().encode('utf-8')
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
    self.phone_friend_used_steps = set()
    self.phone_friend_game_counts = {}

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
      suffix = 2
      while f'{policy.name[:19]} #{suffix}' in existing_names:
        suffix += 1
      display_name = f'{policy.name[:19]} #{suffix}'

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

  def __init__(
      self,
      data_dir=DATA_DIR,
      pepper=None,
      storage_backend=None,
      storage=None,
  ):
    self.data_dir = data_dir
    self.families_dir = os.path.join(data_dir, 'families')
    self.pepper = pepper if pepper is not None else _init_server_pepper()
    self.storage = (
        storage
        if storage is not None
        else create_room_storage(self.families_dir, backend=storage_backend)
    )
    self.rooms = {}
    self._loading_events = {}
    self.registry_lock = threading.Lock()
    self.analyze_executor = ThreadPoolExecutor(max_workers=2)
    self.analysis_pending_count = 0
    self.active_bot_workers = 0
    self.enter_limiter = RateLimiter(
        ENTER_RATE_LIMIT_MAX, ENTER_RATE_LIMIT_WINDOW_S
    )
    self.create_room_limiter = RateLimiter(
        CREATE_ROOM_RATE_LIMIT_MAX, CREATE_ROOM_RATE_LIMIT_WINDOW_S
    )
    self.global_create_room_limiter = RateLimiter(
        GLOBAL_CREATE_ROOM_LIMIT, CREATE_ROOM_RATE_LIMIT_WINDOW_S, max_keys=10
    )
    self.onboarding_limiter = RateLimiter(
        ONBOARDING_RATE_LIMIT_MAX, ONBOARDING_RATE_LIMIT_WINDOW_S
    )
    self.ask_bot_limiter = RateLimiter(
        ASK_BOT_RATE_LIMIT_MAX, ASK_BOT_RATE_LIMIT_WINDOW_S
    )
    self.ask_bot_hourly_limiter = RateLimiter(
        ASK_BOT_HOURLY_LIMIT_MAX, ASK_BOT_HOURLY_LIMIT_WINDOW_S
    )
    self.phone_friend_limiter = RateLimiter(
        PHONE_FRIEND_RATE_LIMIT_MAX, PHONE_FRIEND_RATE_LIMIT_WINDOW_S
    )
    self.state_limiter = RateLimiter(
        STATE_RATE_LIMIT_MAX, STATE_RATE_LIMIT_WINDOW_S
    )
    self.mutation_limiter = RateLimiter(
        MUTATION_RATE_LIMIT_MAX, MUTATION_RATE_LIMIT_WINDOW_S
    )

  def check_rate_limit(self, remote_addr):
    """Limits /api/enter_room attempts per IP to protect scrypt from CPU DoS."""
    return self.enter_limiter.allow(remote_addr)

  def _evict_one_idle_room(self):
    """Evicts the least-recently-used genuinely idle room without holding registry_lock for I/O."""
    now = time.monotonic()
    with self.registry_lock:
      oldest_rid = None
      oldest_room = None
      oldest_at = float('inf')
      for rid, room in self.rooms.items():
        if room.bot_worker_running or room.deal_analysis_in_flight_game_id:
          continue
        ttl = ONBOARDING_IDLE_TTL_S if room.is_onboarding else ROOM_IDLE_TTL_S
        if (now - room.last_active_at) < ttl:
          continue
        if room.last_active_at < oldest_at:
          oldest_at = room.last_active_at
          oldest_rid = rid
          oldest_room = room
    if oldest_rid is None or oldest_room is None:
      return None

    if not oldest_room.is_onboarding:
      with oldest_room.lock:
        if getattr(oldest_room.family_store, 'dirty', False):
          try:
            oldest_room.family_store.flush_if_dirty()
          except RoomDeletedError:
            pass
          except Exception:  # pylint: disable=broad-except
            return None

    with self.registry_lock:
      current = self.rooms.get(oldest_rid)
      if current is not oldest_room:
        return None
      ttl = ONBOARDING_IDLE_TTL_S if current.is_onboarding else ROOM_IDLE_TTL_S
      with current.lock:
        if (
            current.bot_worker_running
            or current.deal_analysis_in_flight_game_id
            or (time.monotonic() - current.last_active_at) < ttl
            or (
                not current.is_onboarding
                and getattr(current.family_store, 'dirty', False)
            )
        ):
          return None
        del self.rooms[oldest_rid]
        current.deleted = True
        current.family_store.wipe_key()
        return (oldest_rid, current.is_onboarding)

  def enter_room(
      self,
      phrase,
      confirm_create=False,
      onboarding=False,
      client_ip=None,
      invite_code=None,
  ):
    """Validates phrase, unlocks an existing room or creates a new encrypted one."""
    ok, err = validate_passphrase(phrase)
    if not ok:
      return {'ok': False, 'error': err, 'status': 400}

    if not SCRYPT_SEMAPHORE.acquire(timeout=0.5):
      return {
          'ok': False,
          'error': 'Server is busy. Please try again in a moment.',
          'status': 503,
      }
    try:
      room_id, enc_key = derive_room_credentials(phrase, self.pepper)
    finally:
      SCRYPT_SEMAPHORE.release()

    # Reserve room_id without holding registry_lock across storage I/O.
    my_ev = None
    deadline = time.monotonic() + 10.0
    while True:
      wait_ev = None
      with self.registry_lock:
        if room_id in self.rooms:
          room = self.rooms[room_id]
          room.touch()
          return {'ok': True, 'room': room, 'is_new': False}
        wait_ev = self._loading_events.get(room_id)
        if wait_ev is None:
          my_ev = threading.Event()
          self._loading_events[room_id] = my_ev
          break
      remaining = deadline - time.monotonic()
      if remaining <= 0 or not wait_ev.wait(timeout=remaining):
        return {
            'ok': False,
            'error': 'Room unlock timed out. Please try again.',
            'status': 503,
        }

    evicted_onboarding_rid = None
    try:
      # All storage I/O runs OUTSIDE registry_lock so slow RPCs never block other rooms.
      if hasattr(self.storage, 'read_with_version'):
        initial_blob, initial_version = self.storage.read_with_version(room_id)
      else:
        initial_blob = self.storage.read(room_id)
        initial_version = 1 if initial_blob is not None else 0
      exists = initial_blob is not None
      if not exists and not confirm_create:
        return {
            'ok': False,
            'needs_confirm': True,
            'invite_required': bool(_get_create_room_code() and not onboarding),
            'error': (
                'No family room found for this phrase. Double-check your '
                'spelling or confirm to create a new family room.'
            ),
        }

      is_new = not exists
      ephemeral_onboarding = bool(onboarding and is_new)
      if is_new:
        if ephemeral_onboarding:
          if client_ip is not None and not self.onboarding_limiter.allow(
              client_ip
          ):
            _log_event('limit_hit', kind='onboarding_rate', path='/api/enter_room')
            return {
                'ok': False,
                'error': 'Too many practice tours started recently. Try again later.',
                'status': 429,
            }
        else:
          if not _verify_invite_code(invite_code):
            _log_event('limit_hit', kind='invite_code_rejected', path='/api/enter_room')
            return {
                'ok': False,
                'error': 'A valid invite code is required to create a new family room.',
                'status': 403,
            }
          if client_ip is not None and not self.create_room_limiter.allow(
              client_ip
          ):
            _log_event('limit_hit', kind='create_room_ip_rate', path='/api/enter_room')
            return {
                'ok': False,
                'error': 'Too many new family rooms created from this connection. Try again later.',
                'status': 429,
            }
          if not self.global_create_room_limiter.allow('global'):
            _log_event('limit_hit', kind='create_room_global_rate', path='/api/enter_room')
            return {
                'ok': False,
                'error': 'Too many new family rooms created recently. Try again later.',
                'status': 429,
            }
          if self.storage.count() >= MAX_TOTAL_ROOMS_STORAGE:
            _log_event(
                'limit_hit',
                kind='max_total_rooms',
                limit=MAX_TOTAL_ROOMS_STORAGE,
                path='/api/enter_room',
            )
            return {
                'ok': False,
                'error': 'Server room capacity reached. Please try again later.',
                'status': 503,
            }

      with self.registry_lock:
        at_cap = len(self.rooms) >= MAX_ACTIVE_ROOMS_RAM
      if at_cap:
        evicted = self._evict_one_idle_room()
        if evicted is None:
          _log_event(
              'limit_hit',
              kind='max_active_rooms',
              limit=MAX_ACTIVE_ROOMS_RAM,
              path='/api/enter_room',
          )
          return {
              'ok': False,
              'error': 'Server is at active room capacity. Please try again soon.',
              'status': 503,
          }
        if evicted[1]:
          evicted_onboarding_rid = evicted[0]

      try:
        store = EncryptedFamilyStore(
            self.families_dir,
            room_id,
            enc_key,
            storage=self.storage,
            ephemeral=ephemeral_onboarding,
            max_players=MAX_PLAYERS_PER_ROOM,
            initial_blob=initial_blob,
            initial_version=initial_version,
        )
      except ValueError as exc:
        return {'ok': False, 'error': str(exc), 'status': 400}

      if is_new and not ephemeral_onboarding:
        store._save()

      room = RoomState(
          room_id=room_id,
          family_store=store,
          is_onboarding=ephemeral_onboarding,
      )
      with self.registry_lock:
        if room_id in self.rooms:
          store.wipe_key()
          existing_room = self.rooms[room_id]
          existing_room.touch()
          return {'ok': True, 'room': existing_room, 'is_new': False}
        if len(self.rooms) >= MAX_ACTIVE_ROOMS_RAM:
          store.wipe_key()
          _log_event(
              'limit_hit',
              kind='max_active_rooms',
              limit=MAX_ACTIVE_ROOMS_RAM,
              path='/api/enter_room',
          )
          return {
              'ok': False,
              'error': 'Server is at active room capacity. Please try again soon.',
              'status': 503,
          }
        self.rooms[room_id] = room
        active_count = len(self.rooms)
    finally:
      with self.registry_lock:
        if self._loading_events.get(room_id) is my_ev:
          del self._loading_events[room_id]
      if my_ev is not None:
        my_ev.set()

    if evicted_onboarding_rid:
      self._remove_room_file(evicted_onboarding_rid)
    if is_new:
      _log_event(
          'room_created',
          is_onboarding=ephemeral_onboarding,
          active_rooms=active_count,
      )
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
    self.storage.delete(room_id)

  def delete_room(
      self, room_id, only_if_onboarding=True, allow_evicted_disk_cleanup=False
  ):
    """Deletes a room from RAM, wipes its key, and removes its encrypted blob."""
    if not room_id:
      return False
    with self.registry_lock:
      room = self.rooms.get(room_id)
      if room is not None:
        if only_if_onboarding and not room.is_onboarding:
          return False
        del self.rooms[room_id]
    if room is not None:
      was_onboarding = room.is_onboarding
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
      with self.registry_lock:
        remaining = len(self.rooms)
      _log_event(
          'room_deleted',
          was_onboarding=was_onboarding,
          active_rooms=remaining,
      )
      return True
    if not only_if_onboarding or allow_evicted_disk_cleanup:
      existed = self.storage.exists(room_id)
      self._remove_room_file(room_id)
      return existed
    return False

  def evict_idle_rooms(self, max_idle_s=ROOM_IDLE_TTL_S):
    """Flushes dirty persistent rooms, then evicts inactive rooms from RAM."""
    now = time.monotonic()
    evicted = 0
    evicted_onboarding_ids = []
    candidates = []
    with self.registry_lock:
      for rid, room in self.rooms.items():
        ttl = (
            min(max_idle_s, ONBOARDING_IDLE_TTL_S)
            if room.is_onboarding
            else max_idle_s
        )
        if (now - room.last_active_at) < ttl:
          continue
        if room.bot_worker_running or room.deal_analysis_in_flight_game_id:
          continue
        candidates.append((rid, room, ttl))

    for rid, room, ttl in candidates:
      if not room.is_onboarding:
        with room.lock:
          if getattr(room.family_store, 'dirty', False):
            try:
              room.family_store.flush_if_dirty()
            except RoomDeletedError:
              pass
            except Exception:  # pylint: disable=broad-except
              # Retain dirty room and encryption key for a future retry.
              continue
      with self.registry_lock:
        if self.rooms.get(rid) is not room:
          continue
        with room.lock:
          if (
              room.bot_worker_running
              or room.deal_analysis_in_flight_game_id
              or (time.monotonic() - room.last_active_at) < ttl
              or (
                  not room.is_onboarding
                  and getattr(room.family_store, 'dirty', False)
              )
          ):
            continue
          del self.rooms[rid]
          room.deleted = True
          room.family_store.wipe_key()
        if room.is_onboarding:
          evicted_onboarding_ids.append(rid)
        evicted += 1
    for rid in evicted_onboarding_ids:
      self._remove_room_file(rid)
    return evicted


room_manager = RoomManager(data_dir=DATA_DIR)
if _is_firestore_backend() and not isinstance(
    room_manager.storage, FirestoreRoomStorage
):
  raise RuntimeError('Expected FirestoreRoomStorage when backend=firestore')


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
  data = request.get_json(silent=True)
  return data if isinstance(data, dict) else {}


def _safe_bot_fallback(obs, phase):
  legal = list(obs.get('legal_actions') or [])
  if not legal:
    return None
  if phase == 'DRAW':
    return legal[0]
  try:
    cand = HeuristicBot().choose_discard(obs)
    if cand in legal:
      return cand
  except Exception:  # pylint: disable=broad-except
    pass
  return legal[0]


def _bot_turn_loop(room, rm=None):
  """Background worker that plays computer turns one paced step at a time."""
  started_at = time.monotonic()
  owner_rm = rm if rm is not None else room_manager
  consecutive_failures = 0
  try:
    while True:
      if (time.monotonic() - started_at) > BOT_WORKER_MAX_WALL_S:
        return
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
        legal_actions = list(obs.get('legal_actions') or [])
        step_delay = BOT_SPEED_PRESETS.get(room.bot_speed_key, 0.65)

      t0 = time.monotonic()
      action = None
      thought = ''
      acquired = BOT_INFERENCE_SEMAPHORE.acquire(timeout=2.0)
      try:
        if acquired:
          try:
            action = (
                policy.choose_draw(obs)
                if phase == 'DRAW'
                else policy.choose_discard(obs)
            )
            thought = getattr(policy, 'last_thought', '')
          except Exception:  # pylint: disable=broad-except
            action = _safe_bot_fallback(obs, phase)
            thought = ''
        else:
          action = _safe_bot_fallback(obs, phase)
      finally:
        if acquired:
          BOT_INFERENCE_SEMAPHORE.release()

      if action not in legal_actions:
        action = _safe_bot_fallback(obs, phase)
      if action is None:
        return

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
          res = room.engine.draw(current_idx, action)
        else:
          res = room.engine.discard(current_idx, action, by_index=False)
        if not res.get('ok'):
          fallback = _safe_bot_fallback(obs, phase)
          if fallback is not None and fallback != action:
            res = (
                room.engine.draw(current_idx, fallback)
                if phase == 'DRAW'
                else room.engine.discard(current_idx, fallback, by_index=False)
            )
        if not res.get('ok'):
          consecutive_failures += 1
          if consecutive_failures >= 3:
            return
          continue
        consecutive_failures = 0
        if thought:
          room.last_bot_thought = f'{current_player["name"]}: {thought}'
        game_finished = room.engine.winner is not None
      if game_finished and not room.deleted:
        schedule_deal_analysis_if_needed(room)
  finally:
    with room.lock:
      room.bot_worker_running = False
    with owner_rm.registry_lock:
      owner_rm.active_bot_workers = max(0, owner_rm.active_bot_workers - 1)


def schedule_bot_turn_if_needed(room):
  """Starts the background bot worker if it is currently a computer player's turn."""
  rm = room_manager
  with room.lock:
    if (
        room.bot_worker_running
        or not room.engine.started
        or room.engine.winner is not None
        or not room.engine.players
    ):
      return False
    current_id = room.engine.players[room.engine.turn]['id']
    if current_id not in room.bot_policies:
      return False
  with rm.registry_lock:
    if rm.active_bot_workers >= MAX_CONCURRENT_BOT_WORKERS:
      return False
    with room.lock:
      if room.bot_worker_running or room.deleted:
        return False
      room.bot_worker_running = True
    rm.active_bot_workers += 1
  threading.Thread(
      target=_bot_turn_loop, args=(room, rm), daemon=True
  ).start()
  return True


def _compute_and_record_deal_analysis(
    room, expected_game_id=None, rm=None, already_reserved=False
):
  """Computes Luck-vs-Skill bot replay and records Bridge-style alpha/skill."""
  game_id = None
  with room.lock:
    if room.deleted or not room.engine.started or room.engine.winner is None:
      if already_reserved and expected_game_id is not None:
        if room.deal_analysis_in_flight_game_id == expected_game_id:
          room.deal_analysis_in_flight_game_id = None
      return None
    if expected_game_id is not None and room.engine.game_id != expected_game_id:
      if already_reserved and room.deal_analysis_in_flight_game_id == expected_game_id:
        room.deal_analysis_in_flight_game_id = None
      return None
    if (
        room.last_deal_analysis is not None
        and room.last_deal_analysis.get('game_id') == room.engine.game_id
    ):
      if already_reserved and room.deal_analysis_in_flight_game_id == room.engine.game_id:
        room.deal_analysis_in_flight_game_id = None
      return room.last_deal_analysis
    if not already_reserved and room.deal_analysis_in_flight_game_id == room.engine.game_id:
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
          save=False,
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
    if rm is not None:
      with rm.registry_lock:
        rm.analysis_pending_count = max(0, rm.analysis_pending_count - 1)


def _run_scheduled_deal_analysis(room, target_game_id, rm):
  try:
    _compute_and_record_deal_analysis(
        room, expected_game_id=target_game_id, rm=None, already_reserved=True
    )
  finally:
    with room.lock:
      if room.deal_analysis_in_flight_game_id == target_game_id:
        room.deal_analysis_in_flight_game_id = None
    with rm.registry_lock:
      rm.analysis_pending_count = max(0, rm.analysis_pending_count - 1)


def schedule_deal_analysis_if_needed(room, force=False):
  """Automatically runs deal analysis in a bounded pool when a human match ends."""
  rm = room_manager
  with room.lock:
    if not room.engine.started or room.engine.winner is None:
      return False
    if (
        room.last_deal_analysis is not None
        and room.last_deal_analysis.get('game_id') == room.engine.game_id
    ):
      return False
    if room.deal_analysis_in_flight_game_id == room.engine.game_id:
      return True
    if not force:
      has_human = any(
          not str(p.get('type', 'human')).startswith('bot:')
          for p in room.engine.players
      )
      if not has_human:
        return False
    target_game_id = room.engine.game_id
    room.deal_analysis_in_flight_game_id = target_game_id
  with rm.registry_lock:
    if rm.analysis_pending_count >= MAX_ANALYSIS_QUEUE:
      with room.lock:
        if room.deal_analysis_in_flight_game_id == target_game_id:
          room.deal_analysis_in_flight_game_id = None
      return False
    rm.analysis_pending_count += 1
  rm.analyze_executor.submit(
      _run_scheduled_deal_analysis, room, target_game_id, rm
  )
  return True


def _check_mutation_limit():
  if not room_manager.mutation_limiter.allow(_client_ip()):
    _log_event('limit_hit', kind='mutation_rate', path=request.path)
    return (
        jsonify({'ok': False, 'error': 'Too many requests. Please slow down.'}),
        429,
    )
  return None


# --- WEB ROUTES ---
@app.route('/robots.txt')
def robots_txt():
  return app.response_class(
      'User-agent: *\nDisallow: /\n', status=200, mimetype='text/plain'
  )


@app.route('/healthz')
def healthz():
  payload = {'ok': True, 'backend': _storage_backend_name()}
  if request.args.get('check_storage') == '1':
    try:
      if hasattr(room_manager.storage, 'ping'):
        room_manager.storage.ping()
    except Exception as exc:  # pylint: disable=broad-except
      return (
          jsonify({'ok': False, 'backend': payload['backend'], 'error': str(exc)}),
          503,
      )
  return jsonify(payload), 200


@app.route('/')
def home():
  get_device_id()
  return render_template('index.html')


@app.route('/api/enter_room', methods=['POST'])
def api_enter_room():
  ip = _client_ip()
  if not room_manager.check_rate_limit(ip):
    _log_event('limit_hit', kind='enter_rate', path='/api/enter_room')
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
  invite_code = body.get('invite_code')
  res = room_manager.enter_room(
      phrase,
      confirm_create=confirm_create,
      onboarding=onboarding,
      client_ip=ip,
      invite_code=invite_code,
  )
  if not res['ok']:
    status = 200 if res.get('needs_confirm') else res.pop('status', 400)
    res.pop('status', None)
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


@app.route('/api/delete_room', methods=['POST'])
def api_delete_room():
  """Deletes the current family room after re-verifying its secret phrase."""
  limited = _check_mutation_limit()
  if limited:
    return limited
  if not room_manager.check_rate_limit(_client_ip()):
    return (
        jsonify({
            'ok': False,
            'error': 'Too many attempts. Wait a minute and try again.',
        }),
        429,
    )
  room, err = _require_room()
  if err:
    return err
  body = get_json_body()
  if body.get('confirm') is not True:
    return (
        jsonify({
            'ok': False,
            'error': 'Explicit confirmation is required to delete this room.',
        }),
        400,
    )
  phrase = body.get('phrase', '')
  ok, msg = validate_passphrase(phrase)
  if not ok:
    return jsonify({'ok': False, 'error': msg}), 400
  if not SCRYPT_SEMAPHORE.acquire(timeout=0.5):
    return (
        jsonify({
            'ok': False,
            'error': 'Server is busy. Please try again in a moment.',
        }),
        503,
    )
  try:
    derived_id, _ = derive_room_credentials(phrase, room_manager.pepper)
  finally:
    SCRYPT_SEMAPHORE.release()
  if not hmac.compare_digest(derived_id, room.room_id):
    return (
        jsonify({
            'ok': False,
            'error': 'Secret phrase does not match this family room.',
        }),
        403,
    )
  deleted = room_manager.delete_room(
      room.room_id, only_if_onboarding=False, allow_evicted_disk_cleanup=True
  )
  session.pop('room_id', None)
  session.pop('onboarding_room_id', None)
  return jsonify({'ok': True, 'deleted': bool(deleted)})


@app.route('/api/keep_onboarding_room', methods=['POST'])
def api_keep_onboarding_room():
  """Converts the temporary onboarding practice room into a permanent room."""
  room, err = _require_room()
  if err:
    return err
  if session.get('onboarding_room_id') == room.room_id:
    body = get_json_body()
    if not _verify_invite_code(body.get('invite_code')):
      return (
          jsonify({
              'ok': False,
              'error': 'A valid invite code is required to save a new family room.',
          }),
          403,
      )
    if not room_manager.create_room_limiter.allow(_client_ip()):
      _log_event('limit_hit', kind='create_room_ip_rate', path='/api/keep_onboarding_room')
      return (
          jsonify({
              'ok': False,
              'error': 'Too many new family rooms created from this connection. Try again later.',
          }),
          429,
      )
    if not room_manager.global_create_room_limiter.allow('global'):
      _log_event('limit_hit', kind='create_room_global_rate', path='/api/keep_onboarding_room')
      return (
          jsonify({
              'ok': False,
              'error': 'Too many new family rooms created recently. Try again later.',
          }),
          429,
      )
    if room_manager.storage.count() >= MAX_TOTAL_ROOMS_STORAGE:
      _log_event(
          'limit_hit',
          kind='max_total_rooms',
          limit=MAX_TOTAL_ROOMS_STORAGE,
          path='/api/keep_onboarding_room',
      )
      return (
          jsonify({
              'ok': False,
              'error': 'Server room capacity reached. Please try again later.',
          }),
          503,
      )
    with room.lock:
      room.family_store.make_persistent()
      room.is_onboarding = False
    session.pop('onboarding_room_id', None)
    with room_manager.registry_lock:
      active_count = len(room_manager.rooms)
    _log_event('room_kept', active_rooms=active_count)
  return jsonify({'ok': True})


@app.route('/league')
def league_page():
  return render_template('league.html')


@app.route('/league_data')
def league_data():
  payload = {'available': False, 'history': [], 'advantage_leaderboard': None}
  hist = _read_json_cached(LEAGUE_HISTORY_FILE)
  if hist is not None:
    payload.update(hist)
    payload['available'] = True
  adv = _read_json_cached(ADVANTAGE_LEADERBOARD_FILE)
  if adv is not None:
    payload['advantage_leaderboard'] = adv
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
  if _require_room_for_lab():
    _, err = _require_room()
    if err:
      _log_event('limit_hit', kind='lab_room_required', path='/api/ask_bot')
      return (
          jsonify({
              'ok': False,
              'locked': True,
              'error': 'Enter your family secret phrase to use the Bot Brain sandbox.',
          }),
          401,
      )
  ip = _client_ip()
  if not room_manager.ask_bot_limiter.allow(
      ip
  ) or not room_manager.ask_bot_hourly_limiter.allow(ip):
    _log_event('limit_hit', kind='ask_bot_rate', path='/api/ask_bot')
    return (
        jsonify({
            'ok': False,
            'error': 'Bot Brain rate limit reached. Wait a bit and try again.',
        }),
        429,
    )
  body = get_json_body()
  bot_key = body.get('bot_key', 'rl_alphazero')
  if not isinstance(bot_key, str):
    return jsonify({'ok': False, 'error': 'Invalid bot key.'}), 400
  hand_ids = body.get('hand_ids')
  shown_id = body.get('shown_id')

  if (
      not isinstance(hand_ids, list)
      or len(hand_ids) != 6
      or type(shown_id) is not int
      or not (0 <= shown_id < 52)
      or any(type(c) is not int or not (0 <= c < 52) for c in hand_ids)
      or len(set(hand_ids + [shown_id])) != 7
  ):
    return (
        jsonify({
            'ok': False,
            'error': 'Provide 6 unique cards + 1 unique Shown card.',
        }),
        400,
    )

  if not BOT_INFERENCE_SEMAPHORE.acquire(timeout=0.5):
    _log_event('limit_hit', kind='inference_busy', path='/api/ask_bot')
    return (
        jsonify({
            'ok': False,
            'error': 'Bot Brain is busy right now. Try again in a moment.',
        }),
        429,
    )
  try:
    try:
      if bot_key == 'tree_2ply':
        bot = TreeBot(depth=2, branch_sample=6)
      elif bot_key == 'ismcts':
        bot = ISMCTSBot(num_worlds=8)
      else:
        bot = create_bot(bot_key)
    except (ValueError, RuntimeError) as err:
      return jsonify({'ok': False, 'error': str(err)}), 400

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
  finally:
    BOT_INFERENCE_SEMAPHORE.release()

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
  if not room_manager.phone_friend_limiter.allow(_client_ip()):
    return (
        jsonify({
            'ok': False,
            'error': 'Coach rate limit reached. Wait a minute and try again.',
        }),
        429,
    )
  did = get_device_id()
  body = get_json_body()
  bot_key = body.get('bot_key', 'rl_alphazero')
  if not isinstance(bot_key, str):
    return jsonify({'ok': False, 'error': 'Invalid bot key.'}), 400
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
    gid = room.engine.game_id
    step = room.engine.step_count
    # Prune tracking entries from older games in this room.
    room.phone_friend_used_steps = {
        k for k in room.phone_friend_used_steps if k[1] == gid
    }
    room.phone_friend_game_counts = {
        k: v for k, v in room.phone_friend_game_counts.items() if k[1] == gid
    }
    step_key = (did, gid, step)
    if step_key in room.phone_friend_used_steps:
      return (
          jsonify({
              'ok': False,
              'error': 'Coach already advised you on this step.',
          }),
          429,
      )
    count_key = (did, gid)
    used_count = room.phone_friend_game_counts.get(count_key, 0)
    if used_count >= PHONE_FRIEND_MAX_PER_GAME:
      return (
          jsonify({
              'ok': False,
              'error': f'Maximum of {PHONE_FRIEND_MAX_PER_GAME} coach tips reached for this game.',
          }),
          429,
      )

  if not BOT_INFERENCE_SEMAPHORE.acquire(timeout=0.5):
    _log_event('limit_hit', kind='inference_busy', path='/api/phone_a_friend')
    return (
        jsonify({
            'ok': False,
            'error': 'Coach is busy right now. Try again in a moment.',
        }),
        429,
    )
  try:
    with room.lock:
      if (
          not room.engine.started
          or room.engine.winner is not None
          or room.engine.game_id != gid
          or room.engine.step_count != step
      ):
        return (
            jsonify({'ok': False, 'error': 'Game state changed; try again.'}),
            409,
        )
      p_idx = room.engine.get_player_index(did)
      if p_idx is None or room.engine.turn != p_idx:
        return (
            jsonify({'ok': False, 'error': 'You can only Phone a Friend on your own turn.'}),
            403,
        )
      if step_key in room.phone_friend_used_steps:
        return (
            jsonify({
                'ok': False,
                'error': 'Coach already advised you on this step.',
            }),
            429,
        )
      used_count = room.phone_friend_game_counts.get(count_key, 0)
      if used_count >= PHONE_FRIEND_MAX_PER_GAME:
        return (
            jsonify({
                'ok': False,
                'error': f'Maximum of {PHONE_FRIEND_MAX_PER_GAME} coach tips reached for this game.',
            }),
            429,
        )
      phase = room.engine.phase
      obs = room.engine.get_observation(p_idx)
      room.phone_friend_used_steps.add(step_key)
      room.phone_friend_game_counts[count_key] = used_count + 1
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
  finally:
    BOT_INFERENCE_SEMAPHORE.release()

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
  limited = _check_mutation_limit()
  if limited:
    return limited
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
  limited = _check_mutation_limit()
  if limited:
    return limited
  room, err = _require_room()
  if err:
    return err
  did = get_device_id()
  with room.lock:
    result = room.engine.remove_player(did)
  return jsonify(result)


@app.route('/add_bot', methods=['POST'])
def add_bot_route():
  limited = _check_mutation_limit()
  if limited:
    return limited
  room, err = _require_room()
  if err:
    return err
  bot_key = get_json_body().get('bot_key', 'auto')
  if not isinstance(bot_key, str):
    return jsonify({'ok': False, 'error': 'Invalid bot key.'}), 400
  with room.lock:
    result = room.add_bot_locked(bot_key)
  return jsonify(result)


@app.route('/remove_bot', methods=['POST'])
def remove_bot_route():
  limited = _check_mutation_limit()
  if limited:
    return limited
  room, err = _require_room()
  if err:
    return err
  bot_id = get_json_body().get('bot_id', '')
  if not isinstance(bot_id, str):
    return jsonify({'ok': False, 'error': 'Invalid bot id.'}), 400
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
  limited = _check_mutation_limit()
  if limited:
    return limited
  room, err = _require_room()
  if err:
    return err
  did = get_device_id()
  body = get_json_body()
  raw_name = body.get('name', '')
  if not isinstance(raw_name, str):
    raw_name = ''
  bot_key = body.get('bot_key', 'auto')
  if not isinstance(bot_key, str):
    return jsonify({'ok': False, 'error': 'Invalid bot key.'}), 400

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
  limited = _check_mutation_limit()
  if limited:
    return limited
  room, err = _require_room()
  if err:
    return err
  speed = get_json_body().get('speed', 'normal')
  if not isinstance(speed, str) or speed not in BOT_SPEED_PRESETS:
    return jsonify({'ok': False, 'error': 'Invalid speed preset.'}), 400
  with room.lock:
    is_bot_arena = bool(
        room.engine.players
        and all(p['type'].startswith('bot:') for p in room.engine.players)
    )
    if speed == 'fast' and is_bot_arena:
      return (
          jsonify({
              'ok': False,
              'error': 'Fast speed is disabled for all-bot arena matches.',
          }),
          400,
      )
    room.bot_speed_key = speed
  return jsonify({'ok': True, 'speed': room.bot_speed_key})


@app.route('/start', methods=['POST'])
def start_route():
  limited = _check_mutation_limit()
  if limited:
    return limited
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
  limited = _check_mutation_limit()
  if limited:
    return limited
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
  limited = _check_mutation_limit()
  if limited:
    return limited
  room, err = _require_room()
  if err:
    return err
  with room.lock:
    room.engine.reset_lobby()
    room.bot_policies.clear()
    room.last_bot_thought = ''
    room.last_deal_analysis = None
    room.phone_friend_used_steps.clear()
    room.phone_friend_game_counts.clear()
    room.pending_chat_outbox.clear()
    room.chat_last_sent_at.clear()
    room.chat_epoch = uuid.uuid4().hex[:8]
  return jsonify({'ok': True})


@app.route('/chat', methods=['POST'])
def post_chat():
  """Zero-storage ephemeral chat relay: validates & queues ONLY for other humans."""
  limited = _check_mutation_limit()
  if limited:
    return limited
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
    if len(room.chat_last_sent_at) > 32:
      room.chat_last_sent_at = {
          k: t for k, t in room.chat_last_sent_at.items() if (now - t) <= 60.0
      }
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
  """Queues post-game bot replay asynchronously (Luck vs Skill!)."""
  limited = _check_mutation_limit()
  if limited:
    return limited
  room, err = _require_room()
  if err:
    return err
  with room.lock:
    if not room.engine.started or room.engine.winner is None:
      return (
          jsonify({
              'ok': False,
              'error': 'Finish the game first to analyze the deal with bots!',
          }),
          400,
      )
    target_game_id = room.engine.game_id
    if (
        room.last_deal_analysis is not None
        and room.last_deal_analysis.get('game_id') == target_game_id
    ):
      return jsonify({'ok': True, 'analysis': room.last_deal_analysis})
    if room.deal_analysis_in_flight_game_id == target_game_id:
      return jsonify({'ok': True, 'pending': True}), 202

  if not schedule_deal_analysis_if_needed(room, force=True):
    _log_event('limit_hit', kind='analysis_queue_full', path='/api/analyze_deal')
    return (
        jsonify({
            'ok': False,
            'error': 'Deal analysis queue is full. Please try again shortly.',
        }),
        503,
    )
  return jsonify({'ok': True, 'pending': True}), 202


@app.route('/state')
def get_state():
  if not room_manager.state_limiter.allow(_client_ip()):
    _log_event('limit_hit', kind='state_rate', path='/state')
    return (
        jsonify({'ok': False, 'error': 'Too many state requests. Slow down.'}),
        429,
    )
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
  limited = _check_mutation_limit()
  if limited:
    return limited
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
  limited = _check_mutation_limit()
  if limited:
    return limited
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
  limited = _check_mutation_limit()
  if limited:
    return limited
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
  limited = _check_mutation_limit()
  if limited:
    return limited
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
  port = int(os.environ.get('PORT', os.environ.get('GOFISH_PORT', '7171')))
  app.run(host=host, port=port, debug=debug_mode)
