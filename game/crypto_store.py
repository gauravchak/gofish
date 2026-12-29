"""Passphrase key derivation and AES-256-GCM encrypted per-family storage.

Each family room is identified by a 20+ character secret phrase:
- `room_id`: HMAC-SHA256(server_pepper, "room:" + normalized_phrase)[:32]
  Used as the opaque filename (`<room_id>.json.enc`) and in-memory room key.
- `enc_key`: scrypt(normalized_phrase, salt="gofish-enc:" + room_id, dklen=32)
  Used only in RAM while the room is active to encrypt/decrypt family state
  at rest with AES-256-GCM. Never written to disk.
"""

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

  def read(self, room_id):
    path = self.path_for(room_id)
    if not os.path.exists(path):
      return None
    with open(path, 'rb') as f:
      return f.read()

  def write(self, room_id, payload):
    os.makedirs(self.families_dir, exist_ok=True)
    target_path = self.path_for(room_id)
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
  """Cloud Firestore blob backend storing opaque zero-knowledge `GF1\\x00` blobs."""

  def __init__(self, collection_name='gofish_families', client=None):
    self.collection_name = collection_name
    self._client = client
    self._count_lock = threading.Lock()
    self._cached_count = None
    self._cached_count_at = 0.0

  def _collection(self):
    if self._client is None:
      from google.cloud import firestore  # pylint: disable=import-outside-toplevel

      self._client = firestore.Client()
    return self._client.collection(self.collection_name)

  def exists(self, room_id):
    snap = self._collection().document(room_id).get()
    return bool(snap.exists)

  def read(self, room_id):
    snap = self._collection().document(room_id).get()
    if not snap.exists:
      return None
    data = snap.to_dict() or {}
    blob = data.get('blob')
    return bytes(blob) if blob is not None else None

  def write(self, room_id, payload):
    self._collection().document(room_id).set({
        'blob': bytes(payload),
        'updated_at': time.time(),
    })
    with self._count_lock:
      self._cached_count = None
      self._cached_count_at = 0.0

  def delete(self, room_id):
    self._collection().document(room_id).delete()
    with self._count_lock:
      self._cached_count = None
      self._cached_count_at = 0.0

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
  chosen = (backend or os.environ.get('GOFISH_STORAGE_BACKEND', 'file')).strip().lower()
  if chosen == 'firestore':
    collection_name = os.environ.get('GOFISH_FIRESTORE_COLLECTION', 'gofish_families').strip()
    return FirestoreRoomStorage(collection_name=collection_name or 'gofish_families')
  return FileRoomStorage(families_dir)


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
  ):
    if not isinstance(enc_key, (bytes, bytearray)) or len(enc_key) != 32:
      raise ValueError('enc_key must be 32 bytes for AES-256-GCM')
    self.data_dir = data_dir
    self.room_id = room_id
    self._enc_key = bytearray(enc_key)
    self.storage = storage if storage is not None else FileRoomStorage(data_dir)
    self.ephemeral = bool(ephemeral)
    path = room_file_path(data_dir, room_id) if data_dir else None
    super().__init__(
        path=path,
        initial_elo=initial_elo,
        k_factor=k_factor,
        max_players=max_players,
    )

  def _load(self):
    if self.ephemeral:
      return self._empty_data()
    raw = self.storage.read(self.room_id)
    if raw is None:
      return self._empty_data()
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
        plaintext = decomp.decompress(decrypted, MAX_ROOM_PLAINTEXT_BYTES + 1)
        if len(plaintext) > MAX_ROOM_PLAINTEXT_BYTES or decomp.unconsumed_tail:
          raise ValueError('Encrypted family payload exceeds maximum size')
        plaintext += decomp.flush(
            MAX_ROOM_PLAINTEXT_BYTES + 1 - len(plaintext)
        )
        if len(plaintext) > MAX_ROOM_PLAINTEXT_BYTES:
          raise ValueError('Encrypted family payload exceeds maximum size')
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

  def _build_bounded_payload(self):
    aad = self.room_id.encode('ascii')

    def _encode_and_pack():
      plaintext = json.dumps(
          self.data, separators=(',', ':'), sort_keys=True
      ).encode('utf-8')
      if len(plaintext) > MAX_ROOM_PLAINTEXT_BYTES:
        return None
      compressed = zlib.compress(plaintext, level=6)
      nonce = os.urandom(_NONCE_LEN)
      ciphertext = AESGCM(bytes(self._enc_key)).encrypt(nonce, compressed, aad)
      payload = _FILE_MAGIC_V2 + nonce + ciphertext
      return payload if len(payload) <= MAX_ROOM_BLOB_BYTES else None

    payload = _encode_and_pack()
    if payload is not None:
      return payload

    analyses = self.data.get('recent_deal_analyses')
    if isinstance(analyses, list):
      # Strip per-turn logs from oldest to newest first.
      for entry in reversed(analyses):
        if isinstance(entry, dict) and 'turn_log' in entry:
          del entry['turn_log']
          payload = _encode_and_pack()
          if payload is not None:
            return payload
      # Next drop oldest deal analysis reports.
      while analyses:
        analyses.pop()
        payload = _encode_and_pack()
        if payload is not None:
          return payload

    results = self.data.get('recent_results')
    if isinstance(results, list) and len(results) > 20:
      self.data['recent_results'] = results[-20:]
      payload = _encode_and_pack()
      if payload is not None:
        return payload

    raise ValueError('Family room state exceeds maximum allowed size')

  def _save(self):
    if self.ephemeral:
      return
    if self._enc_key is None:
      raise RuntimeError('Encryption key has been wiped')
    payload = self._build_bounded_payload()
    self.storage.write(self.room_id, payload)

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
