# Cloud Run & Firestore Deployment Guide

This document summarizes the production architecture, required secrets, and anti-abuse limits for hosting **Two-Sets-of-3 (6-Card Family Rummy)** on Google Cloud Run with Cloud Firestore.

## Architecture Overview

- **Single-process Cloud Run service:** Live room state (`RoomManager.rooms`), background bot workers, ephemeral chat outboxes, and the deal-analysis executor live in RAM inside one process. Deploy with:
  - `--max-instances=1` (mandatory)
  - `--no-cpu-throttling` (so background bot turns and post-game analysis finish promptly)
  - `--memory=1Gi` and `--cpu=1`
  - Health probe: `GET /healthz` (returns `200 {"ok": true}`, unauthenticated, unthrottled)
  - Gunicorn command (in `Dockerfile`): `gunicorn --workers 1 --threads 8 --timeout 30 --bind 0.0.0.0:${PORT:-8080} app:app` (do **not** use `--preload`).
- **Zero-knowledge Firestore storage:** When `GOFISH_STORAGE_BACKEND=firestore`, `FirestoreRoomStorage` stores **only** opaque binary blobs in the `gofish_families` collection (configurable via `GOFISH_FIRESTORE_COLLECTION`):
  - Document ID: opaque `room_id = HMAC-SHA256(GOFISH_SERVER_PEPPER, "room:" + normalized_phrase)[:32]`
  - Document fields: `blob` (`b"GF2\x00" + 12-byte nonce + AES-256-GCM(zlib(compact_json))`) and `updated_at` (Unix timestamp). Roughly 8× smaller than pretty-printed JSON; legacy `GF1\x00` blobs remain read-compatible.
  - Size & write efficiency: `MAX_ROOM_PLAINTEXT_BYTES` (`256 KB`) and `MAX_ROOM_BLOB_BYTES` (`128 KB`) automatically strip `turn_log` / trim oldest `recent_deal_analyses` before encrypting, and bounded `zlib` decompression prevents zip-bomb expansion after authentication. `FirestoreRoomStorage.write()` and `.delete()` perform zero extra pre-reads (`_cached_count` is invalidated).
  - Plaintext family names, Elo ratings, and match histories never leave RAM unencrypted.
  - Onboarding tour rooms run **purely in RAM** (`ephemeral=True`) and only write to Firestore if the user explicitly chooses to keep the room via `POST /api/keep_onboarding_room`.
- **CPU-only PyTorch & cached inference:** `Dockerfile` installs the CPU PyTorch wheel (`https://download.pytorch.org/whl/cpu`) and pins `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, and `GOFISH_TORCH_THREADS=1`. `bots.create_bot()` caches loaded model weights once per process in eval mode and clones lightweight per-call wrappers.

## Required Environment Variables / Secret Manager Secrets

| Variable | Required | Description |
| --- | --- | --- |
| `GOFISH_SECRET_KEY` | **Yes** (Secret Manager) | Random 32+ byte secret used to sign Flask session cookies. **Startup fails fast (`RuntimeError`) if missing in Firestore mode.** |
| `GOFISH_SERVER_PEPPER` | **Yes** (Secret Manager) | Random 32+ byte server pepper used to derive `room_id` and `scrypt` salt. **Losing or rotating this permanently orphans existing encrypted rooms. Startup fails fast (`RuntimeError`) if missing in Firestore mode.** |
| `GOFISH_STORAGE_BACKEND` | Yes | Set to `firestore` on Cloud Run (`file` is the local default). |
| `GOFISH_FIRESTORE_COLLECTION` | No | Firestore collection name (default: `gofish_families`). |
| `GOFISH_CREATE_ROOM_CODE` | No | Optional invite code required to create new persistent family rooms (checked with `hmac.compare_digest`). |
| `GOFISH_SECURE_COOKIES` | Auto on Cloud Run | Forces `Secure` session cookies (`1` in `Dockerfile`, auto-enabled when `K_SERVICE` is set). |
| `GOFISH_TRUST_PROXY` | Auto on Cloud Run | Enables `ProxyFix(x_for=1, x_proto=1, x_host=1)` so rate limiting uses the real client IP (`1` in `Dockerfile`, auto-enabled when `K_SERVICE` is set). |

## Anti-Abuse Limits & Throttles

All limits are bounded in memory (`OrderedDict` LRU buckets, `max_keys=5000`) and return HTTP `429` / `503` / `403` JSON errors:

| Limit | Default | Env Override | Notes |
| --- | --- | --- | --- |
| Room unlock / enter attempts | `8` / 60s / IP | `GOFISH_ENTER_RATE_LIMIT` | Runs before `scrypt` |
| Persistent room creations | `3` / 3600s / IP | `GOFISH_CREATE_ROOM_LIMIT` | Also checked on `keep_onboarding_room` |
| Onboarding tour rooms | `4` / 3600s / IP | `GOFISH_ONBOARDING_LIMIT` | RAM-only until kept |
| `/api/ask_bot` burst | `6` / 60s / IP | `GOFISH_ASK_BOT_LIMIT` | Strictly validates 6+1 int card IDs (`400`) |
| `/api/ask_bot` hourly | `30` / 3600s / IP | `GOFISH_ASK_BOT_HOURLY_LIMIT` | Caps search depth (`TreeBot` sample=6, `ISMCTS` worlds=8) |
| `/api/phone_a_friend` | `6` / 60s / IP | — | Max 1 tip per `(game_id, step)` and 8 tips/game per player |
| `GET /state` polling | `180` / 60s / IP | `GOFISH_STATE_RATE_LIMIT` | Frontend pauses polling when locked or tab hidden |
| Room mutation routes | `120` / 60s / IP | — | Shared across gameplay & lobby POST routes |
| Active rooms in RAM | `100` | `GOFISH_MAX_ACTIVE_ROOMS` | Evicts oldest idle room before returning `503` |
| Total rooms in storage | `500` | `GOFISH_MAX_TOTAL_ROOMS` | Cached Firestore count (30s TTL) |
| Saved human players / room | `32` | `GOFISH_MAX_PLAYERS_PER_ROOM` | Prevents unbounded profile growth |
| Total saved profiles / room (incl. bots) | `64` | — | `DEFAULT_MAX_TOTAL_PLAYERS`; lobby bots use lowest-unused `#2..#4` suffixes and do not trigger disk/Firestore writes until a match finishes |
| Encrypted room blob cap | `256 KB` plaintext / `128 KB` blob | — | `GF2\x00` compact JSON + `zlib`; auto-trims oldest `recent_deal_analyses` if exceeded |
| Concurrent bot workers | `6` | `GOFISH_MAX_BOT_WORKERS` | 300s max wall-clock per worker; `'fast'` disabled for all-bot arenas |
| `scrypt` concurrency | `2` | — | `BoundedSemaphore(2)`, 0.5s timeout -> `503` |
| Bot inference concurrency | `2` | — | `BoundedSemaphore(2)`, 0.5s timeout -> `429` |
| Deal analysis queue | `4` | — | Strictly async (`202 pending` -> `200 cached`) |
| Max request payload | `16 KB` | — | Flask `MAX_CONTENT_LENGTH` (`413`) |
| Passphrase length | `20..128` chars | — | Rejects >512 raw chars before whitespace splitting |
| Idle room TTL | `900s` (onboarding: `300s`) | — | Keys wiped from RAM on eviction |

## Security Controls

- **CSRF & JSON guard (`before_request`):** Mutating requests reject mismatched `Sec-Fetch-Site`, `Origin`, or `Referer` (`403`) and non-JSON bodies with `Content-Length > 0` (`415`).
- **Response headers (`after_request`):** `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, `Permissions-Policy`, strict `Content-Security-Policy`, and `Strict-Transport-Security` on HTTPS.
- **Privacy:** Human `device_id` values are masked (`null`) in `GET /state` `players[]`; only bot IDs are exposed for lobby management.
