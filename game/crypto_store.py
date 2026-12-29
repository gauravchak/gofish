"""Passphrase key derivation and AES-256-GCM encrypted per-family storage.

Each family room is identified by a 20+ character secret phrase:
- `room_id`: HMAC-SHA256(server_pepper, "room:" + normalized_phrase)[:32]
  Used as the opaque filename (`<room_id>.json.enc`) and in-memory room key.
- `enc_key`: scrypt(normalized_phrase, salt="gofish-enc:" + room_id, dklen=32)
  Used only in RAM while the room is active to encrypt/decrypt family state
  at rest with AES-256-GCM. Never written to disk.
"""

import copy
import hashlib
import hmac
import json
import os
import tempfile
import threading
import time
import zlib

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from game.family import DEFAULT_ELO, DEFAULT_K_FACTOR, FamilyStore

MIN_PASSPHRASE_LEN = 20
MAX_PASSPHRASE_LEN = 128
_RAW_PASSPHRASE_MAX_LEN = 512
MIN_UNIQUE_CHARS = 6
_FILE_MAGIC = b'GF1\x00'
_FILE_MAGIC_V2 = b'GF2\x00'
_NONCE_LEN = 12
_COUNT_CACHE_TTL_S = 30.0
MAX_ROOM_PLAINTEXT_BYTES = 256 * 1024
MAX_ROOM_BLOB_BYTES = 128 * 1024
SUPPORTED_STORAGE_BACKENDS = ('file', 'firestore')
_UNSET = object()
_TRANSIENT_ERROR_NAMES = (
    'ServiceUnavailable',
    'DeadlineExceeded',
    'InternalServerError',
    'Aborted',
    'TooManyRequests',
)
_SAVE_RETRY_BACKOFFS_S = (0.05, 0.15)


class StorageConflictError(RuntimeError):
  """Raised when an optimistic-concurrency write detects a stale version."""


class RoomDeletedError(RuntimeError):
  """Raised when a stale writer detects its room was deleted remotely."""


def normalize_passphrase(phrase):
  """Trims outer whitespace and collapses internal whitespace runs."""
  if not isinstance(phrase, str):
    return ''
  return ' '.join(phrase.strip().split())


def validate_passphrase(phrase):
  """Validates that a family secret phrase meets length & diversity bounds."""
  if not isinstance(phrase, str):
    return (
        False,
        f'Enter a family secret phrase of at least {MIN_PASSPHRASE_LEN} characters.',
    )
  if len(phrase) > _RAW_PASSPHRASE_MAX_LEN:
    return (
        False,
        f'Family secret phrase must be at most {MAX_PASSPHRASE_LEN} characters.',
    )
  norm = normalize_passphrase(phrase)
  if len(norm) < MIN_PASSPHRASE_LEN:
    return (
        False,
        f'Enter a family secret phrase of at least {MIN_PASSPHRASE_LEN} characters.',
    )
  if len(norm) > MAX_PASSPHRASE_LEN:
    return (
        False,
        f'Family secret phrase must be at most {MAX_PASSPHRASE_LEN} characters.',
    )
  if len(set(norm)) < MIN_UNIQUE_CHARS:
    return (
        False,
        f'Use a stronger phrase with at least {MIN_UNIQUE_CHARS} different characters.',
    )
  return True, ''


def derive_room_credentials(phrase, pepper):
  """Derives independent opaque `room_id` and 256-bit `enc_key` from phrase."""
  norm = normalize_passphrase(phrase)
  norm_bytes = norm.encode('utf-8')
  room_id = hmac.new(
      pepper, b'room:' + norm_bytes, hashlib.sha256
  ).hexdigest()[:32]
  salt = b'gofish-enc:' + room_id.encode('ascii')
  enc_key = hashlib.scrypt(
      norm_bytes, salt=salt, n=16384, r=8, p=1, dklen=32
  )
  return room_id, enc_key


def load_or_create_secret(path, num_bytes=32):
  """Loads a local secret file or creates one with 0600 permissions."""
  if os.path.exists(path):
    with open(path, 'rb') as f:
      data = f.read()
    if len(data) >= num_bytes:
      return data
  parent = os.path.dirname(path)
  if parent:
    os.makedirs(parent, exist_ok=True)
  secret = os.urandom(num_bytes)
  fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
  with os.fdopen(fd, 'wb') as f:
    f.write(secret)
    f.flush()
    os.fsync(f.fileno())
  return secret


def room_file_path(data_dir, room_id):
  """Returns the encrypted JSON file path for a given opaque room_id."""
  return os.path.join(data_dir, f'{room_id}.json.enc')


def room_exists_on_disk(data_dir, room_id):
  """Returns True if an encrypted family file already exists for `room_id`."""
  return os.path.exists(room_file_path(data_dir, room_id))


class FileRoomStorage:
  """Local filesystem blob backend storing `<room_id>.json.enc` files."""

  def __init__(self, families_dir):
    self.families_dir = families_dir

  def path_for(self, room_id):
    return room_file_path(self.families_dir, room_id)

  def exists(self, room_id):
    return os.path.exists(self.path_for(room_id))

  def read_with_version(self, room_id):
    path = self.path_for(room_id)
    if not os.path.exists(path):
      return None, 0
    with open(path, 'rb') as f:
      raw = f.read()
    try:
      ver = os.stat(path).st_mtime_ns
    except OSError:
      ver = 1
    return raw, ver

  def read(self, room_id):
    raw, _ = self.read_with_version(room_id)
    return raw

  def write(self, room_id, payload, expected_version=None):
    os.makedirs(self.families_dir, exist_ok=True)
    target_path = self.path_for(room_id)
    if expected_version is not None:
      current_ver = 0
      if os.path.exists(target_path):
        try:
          current_ver = os.stat(target_path).st_mtime_ns
        except OSError:
          current_ver = 0
      if current_ver != expected_version:
        raise StorageConflictError('Room file modified concurrently')
    tmp_path = None
    try:
      with tempfile.NamedTemporaryFile(
          mode='wb',
          dir=self.families_dir,
          prefix=f'.{room_id}_',
          suffix='.tmp',
          delete=False,
      ) as tmp:
        tmp.write(payload)
        tmp.flush()
        os.fsync(tmp.fileno())
        tmp_path = tmp.name
      try:
        os.chmod(tmp_path, 0o600)
      except OSError:
        pass
      os.replace(tmp_path, target_path)
    finally:
      if tmp_path and os.path.exists(tmp_path):
        try:
          os.remove(tmp_path)
        except OSError:
          pass
    try:
      return os.stat(target_path).st_mtime_ns
    except OSError:
      return 1

  def ping(self):
    os.makedirs(self.families_dir, exist_ok=True)
    return True

  def delete(self, room_id):
    path = self.path_for(room_id)
    if os.path.exists(path):
      try:
        os.remove(path)
      except OSError:
        pass

  def count(self):
    if not os.path.isdir(self.families_dir):
      return 0
    try:
      return sum(
          1 for name in os.listdir(self.families_dir) if name.endswith('.json.enc')
      )
    except OSError:
      return 0


class FirestoreRoomStorage:
  """Cloud Firestore blob backend storing opaque encrypted `GF2\\x00` blobs."""

  def __init__(self, collection_name='gofish_families', client=None):
    self.collection_name = collection_name
    self._client = client
    self._count_lock = threading.Lock()
    self._cached_count = None
    self._cached_count_at = 0.0
    self._ut_lock = threading.Lock()
    self._last_update_times = {}

  def _collection(self):
    if self._client is None:
      from google.cloud import firestore  # pylint: disable=import-outside-toplevel

      self._client = firestore.Client()
    return self._client.collection(self.collection_name)

  def exists(self, room_id):
    snap = self._collection().document(room_id).get()
    return bool(snap.exists)

  def read_with_version(self, room_id):
    snap = self._collection().document(room_id).get()
    if not snap.exists:
      with self._ut_lock:
        self._last_update_times.pop(room_id, None)
      return None, 0
    update_time = getattr(snap, 'update_time', None)
    if update_time is not None:
      with self._ut_lock:
        self._last_update_times[room_id] = update_time
    data = snap.to_dict() or {}
    blob = data.get('blob')
    raw = bytes(blob) if blob is not None else None
    try:
      ver = int(data.get('version', 1))
    except (TypeError, ValueError):
      ver = 1
    return raw, ver

  def read(self, room_id):
    raw, _ = self.read_with_version(room_id)
    return raw

  def write(self, room_id, payload, expected_version=None):
    next_version = (
        int(expected_version) + 1 if expected_version is not None else 1
    )
    doc = {
        'blob': bytes(payload),
        'version': next_version,
        'updated_at': time.time(),
    }
    doc_ref = self._collection().document(room_id)
    write_result = None
    if expected_version is None:
      write_result = doc_ref.set(doc)
    elif expected_version == 0 and hasattr(doc_ref, 'create'):
      try:
        write_result = doc_ref.create(doc)
      except StorageConflictError:
        raise
      except Exception as exc:
        if type(exc).__name__ == 'AlreadyExists':
          raise StorageConflictError(
              'Room document already exists'
          ) from exc
        raise
    else:
      with self._ut_lock:
        last_ut = self._last_update_times.get(room_id)
      used_precondition = False
      if last_ut is not None:
        try:
          from google.cloud import firestore  # pylint: disable=import-outside-toplevel

          write_opt = firestore.WriteOption(last_update_time=last_ut)
          write_result = doc_ref.set(doc, option=write_opt)
          used_precondition = True
        except ImportError:
          pass
        except StorageConflictError:
          raise
        except Exception as exc:
          if type(exc).__name__ == 'FailedPrecondition':
            raise StorageConflictError(
                'Room document modified concurrently'
            ) from exc
          raise
      if not used_precondition:
        try:
          write_result = doc_ref.set(doc, expected_version=expected_version)
        except TypeError:
          write_result = doc_ref.set(doc)

    new_ut = getattr(write_result, 'update_time', None)
    if new_ut is not None:
      with self._ut_lock:
        self._last_update_times[room_id] = new_ut
    with self._count_lock:
      self._cached_count = None
      self._cached_count_at = 0.0
    return next_version

  def delete(self, room_id):
    self._collection().document(room_id).delete()
    with self._ut_lock:
      self._last_update_times.pop(room_id, None)
    with self._count_lock:
      self._cached_count = None
      self._cached_count_at = 0.0

  def ping(self):
    self._collection().document('__healthcheck__').get()
    return True

  def count(self):
    now = time.monotonic()
    with self._count_lock:
      if (
          self._cached_count is not None
          and (now - self._cached_count_at) < _COUNT_CACHE_TTL_S
      ):
        return self._cached_count
    col = self._collection()
    try:
      agg = col.count().get()
      total = int(agg[0][0].value)
    except Exception:  # pylint: disable=broad-except
      total = sum(1 for _ in col.list_documents())
    with self._count_lock:
      self._cached_count = total
      self._cached_count_at = now
    return total


def create_room_storage(families_dir, backend=None):
  """Creates the configured room storage backend ('file' or 'firestore')."""
  raw_backend = (
      backend if backend is not None else os.environ.get('GOFISH_STORAGE_BACKEND', 'file')
  )
  chosen = str(raw_backend).strip().lower()
  if chosen not in SUPPORTED_STORAGE_BACKENDS:
    raise ValueError(
        f'Unsupported storage backend {chosen!r}; expected one of {SUPPORTED_STORAGE_BACKENDS}'
    )
  if os.environ.get('K_SERVICE') and chosen != 'firestore':
    raise RuntimeError(
        'Cloud Run requires GOFISH_STORAGE_BACKEND=firestore'
    )
  if chosen == 'firestore':
    collection_name = os.environ.get('GOFISH_FIRESTORE_COLLECTION', 'gofish_families').strip()
    return FirestoreRoomStorage(collection_name=collection_name or 'gofish_families')
  return FileRoomStorage(families_dir)


def _is_transient_storage_error(exc):
  if isinstance(exc, (OSError, TimeoutError, ConnectionError)):
    return True
  return type(exc).__name__ in _TRANSIENT_ERROR_NAMES


class EncryptedFamilyStore(FamilyStore):
  """FamilyStore backed by AES-256-GCM encrypted JSON blobs per room."""

  def __init__(
      self,
      data_dir,
      room_id,
      enc_key,
      initial_elo=DEFAULT_ELO,
      k_factor=DEFAULT_K_FACTOR,
      storage=None,
      ephemeral=False,
      max_players=None,
      initial_blob=_UNSET,
      initial_version=None,
  ):
    if not isinstance(enc_key, (bytes, bytearray)) or len(enc_key) != 32:
      raise ValueError('enc_key must be 32 bytes for AES-256-GCM')
    self.data_dir = data_dir
    self.room_id = room_id
    self._enc_key = bytearray(enc_key)
    self.storage = storage if storage is not None else FileRoomStorage(data_dir)
    self.ephemeral = bool(ephemeral)
    self._initial_blob = initial_blob
    self._version = int(initial_version) if initial_version is not None else 0
    self._pending_ops = []
    self.deleted_remotely = False
    self.dirty = False
    self.last_save_error = None
    path = room_file_path(data_dir, room_id) if data_dir else None
    super().__init__(
        path=path,
        initial_elo=initial_elo,
        k_factor=k_factor,
        max_players=max_players,
    )

  def _decrypt_blob(self, raw):
    if self._enc_key is None:
      raise RuntimeError('Encryption key has been wiped')
    if len(raw) <= len(_FILE_MAGIC) + _NONCE_LEN or raw[:4] not in (
        _FILE_MAGIC,
        _FILE_MAGIC_V2,
    ):
      raise ValueError('Corrupted encrypted family file header')
    magic = raw[:4]
    nonce = raw[4 : 4 + _NONCE_LEN]
    ciphertext = raw[4 + _NONCE_LEN :]
    aad = self.room_id.encode('ascii')
    try:
      decrypted = AESGCM(bytes(self._enc_key)).decrypt(nonce, ciphertext, aad)
    except InvalidTag as exc:
      raise ValueError('Invalid passphrase key or tampered family file') from exc
    if magic == _FILE_MAGIC_V2:
      decomp = zlib.decompressobj()
      try:
        chunk = decomp.decompress(decrypted, MAX_ROOM_PLAINTEXT_BYTES + 1)
        if len(chunk) > MAX_ROOM_PLAINTEXT_BYTES or decomp.unconsumed_tail:
          raise ValueError('Encrypted family payload exceeds maximum size')
        if not decomp.eof or decomp.unused_data:
          raise ValueError('Corrupted or trailing compressed family payload')
        tail = decomp.flush()
        if len(chunk) + len(tail) > MAX_ROOM_PLAINTEXT_BYTES:
          raise ValueError('Encrypted family payload exceeds maximum size')
        plaintext = chunk + tail
      except zlib.error as exc:
        raise ValueError('Corrupted compressed family payload') from exc
    else:
      if len(decrypted) > MAX_ROOM_PLAINTEXT_BYTES:
        raise ValueError('Encrypted family payload exceeds maximum size')
      plaintext = decrypted
    loaded = json.loads(plaintext.decode('utf-8'))
    if not isinstance(loaded, dict):
      return self._empty_data()
    loaded.setdefault('k_factor', self.k_factor)
    loaded.setdefault('initial_elo', self.initial_elo)
    loaded.setdefault('players', {})
    loaded.setdefault('recent_results', [])
    loaded.setdefault('analyzed_games', {})
    loaded.setdefault('recent_deal_analyses', [])
    return loaded

  def _load(self):
    if self.ephemeral:
      self._version = 0
      return self._empty_data()
    if self._initial_blob is not _UNSET:
      raw = self._initial_blob
      self._initial_blob = _UNSET
    else:
      if hasattr(self.storage, 'read_with_version'):
        raw, ver = self.storage.read_with_version(self.room_id)
        self._version = int(ver or 0)
      else:
        raw = self.storage.read(self.room_id)
        self._version = 1 if raw is not None else 0
    if raw is None:
      return self._empty_data()
    return self._decrypt_blob(raw)

  def _build_bounded_payload(self, source_data):
    aad = self.room_id.encode('ascii')
    candidate = copy.deepcopy(source_data)

    def _encode_and_pack(data_obj):
      plaintext = json.dumps(
          data_obj, separators=(',', ':'), sort_keys=True
      ).encode('utf-8')
      if len(plaintext) > MAX_ROOM_PLAINTEXT_BYTES:
        return None
      compressed = zlib.compress(plaintext, level=6)
      nonce = os.urandom(_NONCE_LEN)
      ciphertext = AESGCM(bytes(self._enc_key)).encrypt(nonce, compressed, aad)
      payload = _FILE_MAGIC_V2 + nonce + ciphertext
      return payload if len(payload) <= MAX_ROOM_BLOB_BYTES else None

    payload = _encode_and_pack(candidate)
    if payload is not None:
      return payload, candidate

    analyses = candidate.get('recent_deal_analyses')
    if isinstance(analyses, list):
      # Strip per-turn logs from oldest to newest first.
      for entry in reversed(analyses):
        if isinstance(entry, dict) and 'turn_log' in entry:
          del entry['turn_log']
          payload = _encode_and_pack(candidate)
          if payload is not None:
            return payload, candidate
      # Next drop oldest deal analysis reports.
      while analyses:
        analyses.pop()
        payload = _encode_and_pack(candidate)
        if payload is not None:
          return payload, candidate

    results = candidate.get('recent_results')
    if isinstance(results, list) and len(results) > 20:
      candidate['recent_results'] = results[-20:]
      payload = _encode_and_pack(candidate)
      if payload is not None:
        return payload, candidate

    raise ValueError('Family room state exceeds maximum allowed size')

  def _merge_remote_data(self, remote_data):
    if not isinstance(remote_data, dict):
      return
    merged_players = copy.deepcopy(remote_data.get('players', {}))
    for name, local_prof in self.data.get('players', {}).items():
      if name not in merged_players:
        merged_players[name] = copy.deepcopy(local_prof)
      else:
        rem = merged_players[name]
        local_rank = (
            int(local_prof.get('games', 0)),
            int(local_prof.get('analyzed_games', 0)),
        )
        rem_rank = (
            int(rem.get('games', 0)),
            int(rem.get('analyzed_games', 0)),
        )
        if local_rank >= rem_rank:
          merged_players[name] = copy.deepcopy(local_prof)
    self.data['players'] = merged_players

    seen_res = set()
    merged_results = []
    for item in list(remote_data.get('recent_results', [])) + list(
        self.data.get('recent_results', [])
    ):
      gid = item.get('game_id') if isinstance(item, dict) else None
      if gid and gid in seen_res:
        continue
      if gid:
        seen_res.add(gid)
      merged_results.append(item)
    self.data['recent_results'] = merged_results[-50:]

    merged_analyzed = dict(remote_data.get('analyzed_games', {}))
    merged_analyzed.update(self.data.get('analyzed_games', {}))
    while len(merged_analyzed) > 100:
      del merged_analyzed[next(iter(merged_analyzed))]
    self.data['analyzed_games'] = merged_analyzed

    seen_rep = set()
    merged_reports = []
    for rep in list(self.data.get('recent_deal_analyses', [])) + list(
        remote_data.get('recent_deal_analyses', [])
    ):
      gid = rep.get('game_id') if isinstance(rep, dict) else None
      if gid and gid in seen_rep:
        continue
      if gid:
        seen_rep.add(gid)
      merged_reports.append(rep)
    self.data['recent_deal_analyses'] = merged_reports[:5]

  def ensure_player(self, name, player_type='human', initial_elo=None, save=True):
    canonical = self.resolve_name(name)
    was_present = bool(canonical and canonical in self.data.get('players', {}))
    result = super().ensure_player(
        name, player_type=player_type, initial_elo=initial_elo, save=False
    )
    if result and not was_present:
      self._pending_ops.append(
          ('ensure_player', result, player_type, initial_elo)
      )
      if save:
        self._save()
    return result

  def record_match(self, game_id, match_players, winner_idx, save=True):
    already = bool(
        game_id
        and any(
            isinstance(r, dict) and r.get('game_id') == game_id
            for r in self.data.get('recent_results', [])
        )
    )
    if not already and len(match_players) >= 2:
      self._pending_ops.append((
          'record_match',
          game_id,
          copy.deepcopy(match_players),
          winner_idx,
      ))
    deltas = super().record_match(
        game_id, match_players, winner_idx, save=False
    )
    if not already and len(match_players) >= 2 and save:
      self._save()
    return deltas

  def record_deal_analysis(
      self,
      game_id,
      match_players,
      winner_idx,
      expected_win_probs,
      play_qualities=None,
      save=True,
  ):
    already = bool(
        game_id and game_id in self.data.get('analyzed_games', {})
    )
    if (
        not already
        and len(match_players) >= 2
        and len(expected_win_probs) == len(match_players)
    ):
      self._pending_ops.append((
          'record_deal_analysis',
          game_id,
          copy.deepcopy(match_players),
          winner_idx,
          list(expected_win_probs),
          copy.deepcopy(play_qualities),
      ))
    deltas = super().record_deal_analysis(
        game_id,
        match_players,
        winner_idx,
        expected_win_probs,
        play_qualities=play_qualities,
        save=False,
    )
    if (
        not already
        and len(match_players) >= 2
        and len(expected_win_probs) == len(match_players)
        and save
    ):
      self._save()
    return deltas

  def record_deal_report(self, report, max_items=5, save=True):
    if isinstance(report, dict) and report.get('game_id'):
      self._pending_ops.append(
          ('record_deal_report', copy.deepcopy(report), max_items)
      )
    super().record_deal_report(report, max_items=max_items, save=False)
    if isinstance(report, dict) and report.get('game_id') and save:
      self._save()

  def _replay_pending_ops_on(self, base_data):
    """Replays queued logical operations idempotently onto remote state."""
    self.data = copy.deepcopy(base_data)
    for op in self._pending_ops:
      kind = op[0]
      if kind == 'ensure_player':
        _, name, player_type, initial_elo = op
        try:
          super().ensure_player(
              name, player_type=player_type, initial_elo=initial_elo, save=False
          )
        except ValueError:
          pass
      elif kind == 'record_match':
        _, game_id, match_players, winner_idx = op
        super().record_match(game_id, match_players, winner_idx, save=False)
      elif kind == 'record_deal_analysis':
        _, game_id, match_players, winner_idx, probs, quals = op
        super().record_deal_analysis(
            game_id,
            match_players,
            winner_idx,
            probs,
            play_qualities=quals,
            save=False,
        )
      elif kind == 'record_deal_report':
        _, report, max_items = op
        super().record_deal_report(report, max_items=max_items, save=False)

  def _save(self):
    if self.ephemeral:
      return
    if self._enc_key is None:
      raise RuntimeError('Encryption key has been wiped')
    if self.deleted_remotely:
      raise RoomDeletedError(
          'Family room was deleted remotely; refusing to recreate.'
      )

    conflict_retries = 0
    transient_attempt = 0
    while True:
      payload, committed_data = self._build_bounded_payload(self.data)
      try:
        try:
          new_ver = self.storage.write(
              self.room_id, payload, expected_version=self._version
          )
        except TypeError:
          new_ver = self.storage.write(self.room_id, payload)
        self.data = committed_data
        self._version = int(new_ver) if new_ver is not None else self._version + 1
        self._pending_ops.clear()
        self.dirty = False
        self.last_save_error = None
        return
      except StorageConflictError as exc:
        conflict_retries += 1
        if conflict_retries > 2:
          self.dirty = True
          self.last_save_error = str(exc)
          raise
        if hasattr(self.storage, 'read_with_version'):
          remote_blob, remote_ver = self.storage.read_with_version(self.room_id)
        else:
          remote_blob = self.storage.read(self.room_id)
          remote_ver = self._version + 1
        if remote_blob is None:
          if self._version > 0:
            self.deleted_remotely = True
            self.dirty = False
            self._pending_ops.clear()
            self.last_save_error = 'Family room was deleted'
            raise RoomDeletedError(
                'Family room was deleted remotely; refusing to recreate.'
            ) from exc
          self._version = 0
          continue
        remote_data = self._decrypt_blob(remote_blob)
        if self._pending_ops:
          self._replay_pending_ops_on(remote_data)
        else:
          self._merge_remote_data(remote_data)
        self._version = int(remote_ver or 0)
      except Exception as exc:
        if _is_transient_storage_error(exc) and transient_attempt < len(
            _SAVE_RETRY_BACKOFFS_S
        ):
          time.sleep(_SAVE_RETRY_BACKOFFS_S[transient_attempt])
          transient_attempt += 1
          continue
        self.dirty = True
        self.last_save_error = str(exc)
        raise

  def flush_if_dirty(self):
    """Attempts to persist unsaved in-memory mutations if dirty."""
    if self.dirty and not self.ephemeral and self._enc_key is not None:
      self._save()
      return True
    return False

  def make_persistent(self):
    """Promotes an ephemeral RAM-only room into persistent encrypted storage."""
    self.ephemeral = False
    self._save()

  def wipe_key(self):
    """Zeros the in-memory encryption key when evicting an idle room."""
    if self._enc_key is not None:
      for i in range(len(self._enc_key)):
        self._enc_key[i] = 0
      self._enc_key = None
