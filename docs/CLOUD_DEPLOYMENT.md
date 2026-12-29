# Cloud Run & Firestore Deployment Guide

This document summarizes the production architecture, required secrets, anti-abuse controls, and safe deployment checklist for hosting **Two-Sets-of-3 (6-Card Family Rummy)** on Google Cloud Run with Cloud Firestore.

## Architecture & Cost Profile

- **Scale-to-zero single-instance Cloud Run (`--min=0 --max=1`):**
  - Target cost: **~\$0–\$3/month** for small family/friends usage (stays mostly within GCP free tier; ~3–5s cold start after 15 min idle).
  - Live game state, bot policies, chat outboxes, and the analysis queue live in RAM inside **one** process (`gunicorn --workers 1 --threads 8 --timeout 30`, **no `--preload`**).
  - **Trade-off disclosure:** Cloud Run can occasionally restart or replace an instance (and `--max=1` should be set at the **service** level, avoiding traffic splitting). A restart ends an in-progress hand, while all completed match histories, player profiles, and Elo ratings remain safely encrypted in Firestore.
  - Flags: `--min=0 --max=1 --concurrency=8 --cpu=1 --memory=1Gi --no-cpu-throttling --timeout=30`
  - Health probes: `GET /healthz` (fast liveness) and `GET /healthz?check_storage=1` (verifies Firestore read access; returns `503` on failure).
- **Passphrase-protected, application-decrypted Firestore storage:**
  - Not cryptographic zero-knowledge against a compromised app server (the server derives the key in RAM during active play), **but** Firestore-only dumps and IAM admins without the phrase see only opaque blobs.
  - Document ID: `room_id = HMAC-SHA256(GOFISH_SERVER_PEPPER, "room:" + normalized_phrase)[:32]`
  - Document fields: `blob` (`b"GF2\x00" + 12-byte nonce + AES-256-GCM(zlib(compact_json))`), integer `version` (optimistic concurrency), and `updated_at`.
  - Cold unlocks perform **1** Firestore read (`read_with_version`); post-game deal analysis combines Elo + report into **1** write; `write()`/`delete()` perform **0** extra pre-reads.
  - Hard size bounds: `MAX_ROOM_PLAINTEXT_BYTES = 256 KB`, `MAX_ROOM_BLOB_BYTES = 128 KB`. Trimming works on a **copy** before saving (`turn_log` oldest-to-newest → oldest deal analyses → `recent_results` to 20) and commits only after write success.
  - `GF2\x00` decryption authenticates AES-GCM **first**, then enforces bounded `zlib` decompression plus `decomp.eof` and `not decomp.unused_data`. Legacy `GF1\x00` blobs remain read-compatible.
  - Optimistic concurrency: writes check `expected_version` / `last_update_time`, reload + **replay queued idempotent operations** (`ensure_player`, `record_match`, `record_deal_analysis`, `record_deal_report`) on `StorageConflictError` so concurrent updates to the same player profile never lose wins/losses/Elo, retry transient errors with backoff (preserving `dirty=True`), and refuse to recreate a remotely deleted room (`RoomDeletedError`).
  - Lock-free storage I/O & dirty-safe eviction: `RoomManager.enter_room()` uses per-room loading events so Firestore RPCs never hold `registry_lock`. `evict_idle_rooms()` flushes dirty persistent rooms before wiping keys, retaining any room whose flush fails.
  - Onboarding tour rooms run **purely in RAM** (`ephemeral=True`) unless explicitly kept via `POST /api/keep_onboarding_room`.
  - Persistent rooms can be permanently deleted by re-entering their exact secret phrase via `POST /api/delete_room` (UI: `🗑 Delete` button in the family room bar).
- **66-bit generated passphrases:**
  - [static/wordlist.js](../static/wordlist.js) contains 2,048 distinct family-friendly lowercase ASCII words.
  - [static/app.js](../static/app.js) selects 6 independent words (`2048^6` = **66 bits** of entropy) via rejection-sampled `window.crypto.getRandomValues()` only — fails closed if Web Crypto is unavailable (no `Math.random()` or hardcoded fallback).
- **Strict CSP (no inline scripts):**
  - All JS lives in `static/wordlist.js`, `static/app.js`, and `static/league.js` with `addEventListener` bindings, allowing `script-src 'self'` (no `'unsafe-inline'`, no `'unsafe-eval'`).
- **Deterministic CPU-only PyTorch:**
  - `Dockerfile` installs `torch==2.15.0` explicitly from `--index-url https://download.pytorch.org/whl/cpu`, pins `requirements.txt` / `requirements-cloud.txt`, sets `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `GOFISH_TORCH_THREADS=1`, and calls `torch.set_num_interop_threads(1)`.
  - Background bot workers share `BOT_INFERENCE_SEMAPHORE`, validate returned actions against `legal_actions`, and fall back to a legal move (`HeuristicBot` for discard) on error/exception so games never stall.

## Required Environment Variables & Secrets

- Unknown `GOFISH_STORAGE_BACKEND` values fail fast (`ValueError`). On Cloud Run (`K_SERVICE` set), only `firestore` is permitted.
- In Firestore mode, `GOFISH_SECRET_KEY` and `GOFISH_SERVER_PEPPER` **must** be present, `>= 32` bytes, and pass a basic distinct-byte sanity check (`RuntimeError` at startup otherwise; always generate with `openssl rand -hex 32`).

| Variable | Required | Description |
| --- | --- | --- |
| `GOFISH_SECRET_KEY` | **Yes** (Secret Manager) | Random 32-byte hex (`openssl rand -hex 32`) signing Flask session cookies (`gofish_session`). |
| `GOFISH_SERVER_PEPPER` | **Yes** (Secret Manager) | Random 32-byte hex (`openssl rand -hex 32`) deriving `room_id`. **Never rotate casually — back up independently of Firestore; losing it orphans existing rooms.** |
| `GOFISH_CREATE_ROOM_CODE` | Recommended (Secret Manager) | Invite code required to create new persistent rooms (`hmac.compare_digest`). |
| `GOFISH_STORAGE_BACKEND` | Yes | `firestore` on Cloud Run (`file` for local dev only). |
| `GOFISH_FIRESTORE_COLLECTION` | No | Firestore collection name (default: `gofish_families`). |
| `GOFISH_MAX_ACTIVE_ROOMS` | No | `5` in `Dockerfile` (idle-only eviction; returns `503` if all rooms are active). |
| `GOFISH_MAX_TOTAL_ROOMS` | No | `20` in `Dockerfile` (initial beta cap on stored persistent rooms). |
| `GOFISH_REQUIRE_ROOM_FOR_LAB` | No | `1` in `Dockerfile` (requires an unlocked room for `POST /api/ask_bot`; `/league` page remains public). |
| `GOFISH_MAX_BOT_WORKERS` | No | `1` in `Dockerfile` (coordinates with `BOT_INFERENCE_SEMAPHORE(2)`). |
| `GOFISH_GLOBAL_CREATE_ROOM_LIMIT` | No | Per-instance cross-IP persistent-room creations/hr (default: `20`; resets on scale-to-zero/restart — `GOFISH_CREATE_ROOM_CODE` is the durable gate). |

## Anti-Abuse & Security Controls

- **ProxyFix:** `ProxyFix(app.wsgi_app, x_for=1, x_proto=1)` (`x_host` intentionally untrusted). Verify actual `X-Forwarded-For` headers in staging.
- **CSRF & JSON guard:** Exact parsed-origin check for `Origin` and `Referer` (scheme + hostname + effective port), `Sec-Fetch-Site` check, `415` on non-JSON POST bodies, `400` on non-object JSON payloads, and `413` over `16 KB`.
- **Rate limits (bounded LRU `max_keys=5000`):** enter `8/min/IP`, create `3/hr/IP` + `20/hr` global, onboarding `4/hr/IP`, `/api/ask_bot` `6/min` + `30/hr/IP`, `/api/phone_a_friend` `6/min/IP` (`1`/step, `8`/game, quota committed only after semaphore acquired), `/state` `180/min/IP`, mutations `120/min/IP`.
- **Caps:** `20` stored rooms (`GOFISH_MAX_TOTAL_ROOMS`), `5` active RAM rooms (`GOFISH_MAX_ACTIVE_ROOMS`), `32` human players / `64` total profiles per room, `300s` bot worker wall-clock, `'fast'` disabled for all-bot arenas, async deal analysis queue `4` with atomic reservation.
- **Discovery & structured logging:** `GET /robots.txt` returns `Disallow: /`, every response includes `X-Robots-Tag: noindex, nofollow`, and `gofish.ops` emits single-line JSON logs to stdout (`jsonPayload.event="limit_hit" | "room_created" | "room_kept" | "room_deleted"`) with no passphrases, player names, room IDs, session IDs, or raw IPs (normal `/state` polls are never logged).

## Deployment Commands Checklist

```bash
export PROJECT_ID="your-project-id"
export REGION="us-central1"
export SA="gofish-runtime"
export SA_EMAIL="${SA}@${PROJECT_ID}.iam.gserviceaccount.com"

# 1. Enable APIs
gcloud services enable run.googleapis.com artifactregistry.googleapis.com \
  cloudbuild.googleapis.com firestore.googleapis.com secretmanager.googleapis.com

# 2. Firestore Native + deletion protection + PITR
gcloud firestore databases create --location="$REGION" --type=firestore-native --database="(default)"
gcloud firestore databases update --database="(default)" --delete-protection --enable-pitr

# 3. Dedicated least-privilege runtime SA
gcloud iam service-accounts create "$SA" --display-name="GoFish Cloud Run runtime"
gcloud projects add-iam-policy-binding "$PROJECT_ID" \
  --member="serviceAccount:${SA_EMAIL}" --role="roles/datastore.user"

# 4. Secrets (pin versions!)
for s in gofish-secret-key gofish-server-pepper gofish-create-room-code; do
  gcloud secrets create "$s" --replication-policy=automatic
done
openssl rand -hex 32 | gcloud secrets versions add gofish-secret-key --data-file=-
openssl rand -hex 32 | gcloud secrets versions add gofish-server-pepper --data-file=-
openssl rand -hex 24 | gcloud secrets versions add gofish-create-room-code --data-file=-
for s in gofish-secret-key gofish-server-pepper gofish-create-room-code; do
  gcloud secrets add-iam-policy-binding "$s" \
    --member="serviceAccount:${SA_EMAIL}" --role="roles/secretmanager.secretAccessor"
done

# 5. Build & deploy (scale-to-zero --min=0 --max=1)
gcloud artifacts repositories create gofish --repository-format=docker --location="$REGION"
export IMAGE="${REGION}-docker.pkg.dev/${PROJECT_ID}/gofish/gofish:$(git rev-parse --short HEAD)"
gcloud builds submit --tag "$IMAGE" .
gcloud run deploy gofish \
  --image="$IMAGE" --region="$REGION" --service-account="$SA_EMAIL" \
  --allow-unauthenticated --cpu=1 --memory=1Gi --concurrency=8 \
  --min=0 --max=1 --no-cpu-throttling --timeout=30 --port=8080 \
  --set-env-vars="GOFISH_STORAGE_BACKEND=firestore,GOFISH_FIRESTORE_COLLECTION=gofish_families,GOFISH_SECURE_COOKIES=1,GOFISH_TRUST_PROXY=1,GOFISH_MAX_ACTIVE_ROOMS=5,GOFISH_MAX_TOTAL_ROOMS=20,GOFISH_MAX_BOT_WORKERS=1,GOFISH_TORCH_THREADS=1,GOFISH_REQUIRE_ROOM_FOR_LAB=1" \
  --set-secrets="GOFISH_SECRET_KEY=gofish-secret-key:1,GOFISH_SERVER_PEPPER=gofish-server-pepper:1,GOFISH_CREATE_ROOM_CODE=gofish-create-room-code:1"
```

### Post-Deploy Operational Checklist

- Set **deny-all** Firestore Security Rules for direct client access (`allow read, write: if false;`) — the Python server client uses IAM.
- Configure **daily Firestore backups** (14-day retention) and test restoring + decrypting using backed-up `GOFISH_SERVER_PEPPER`.
- Set a **\$25 monthly billing budget alert** (50% / 90% / 100%). Note: alerts notify but do not automatically cap spend.
- Verify `GET /healthz?check_storage=1` returns `200`, test `X-Forwarded-For` resolution, and verify a room persists across a revision restart.
