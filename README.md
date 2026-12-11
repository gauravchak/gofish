# gofish (Two-Sets-of-3 Family Rummy)

A mobile-first multiplayer family card game — and a hands-on learning project for students to see how a real **Flask + JavaScript web app**, **encrypted family rooms**, and **classical + PyTorch Reinforcement Learning (RL) bots** are built from scratch.

---

## What Is This?

1. **A Fun Family Card Game:** Play 2–4 player **Two-Sets-of-3** on phones, tablets, or laptops — with **Phone a Friend** bot coaching, **WhatsApp-style zero-server-storage chat**, **automatic post-game Skill vs. Luck replays**, **Turn-by-Turn Play Quality %**, **Buried Discard Pile inspection**, and **Rank/Suit hand sorting**.
2. **A Teaching Journey for Students:**
   - **[How to Build Web Apps (Flask + JavaScript Guide)](docs/WEB_APP_GUIDE.md)** — Learn how Flask routes, `div id="..."` DOM updates (switching tap-to-reorder vs. tap-to-discard on your turn), cookies, and Playwright E2E tests work.
   - **[How the Bots Think (Non-ML, PyTorch RL Theory, & Ensembles)](docs/BOTS.md)** — Inverted-pyramid guide covering Classical bots, 3 human-like Personalities, Belief Search (ISMCTS), 7 PyTorch RL architectures (30/34-dim TD, Double DQN, PPO, X-Ray GRPO, Distillation, AlphaZero-Lite, Card-Attention DeepSets), and Top-5 Ensembles.
   - **[How We Rank 18 Bots (Duplicate Deals, Online Frank-Wolfe OCO, & Nash Averaging)](docs/RANKING.md)** — Approachable ML engineering deep dive into convex Bradley-Terry MLE, sequential D-Optimal experimental design, Sherman-Morrison batching, and Hedge Nash Averaging.

---

## The Card Game (Two-Sets-of-3)

- **Players:** 2 to 4 players (any mix of humans and computer players).
- **Hand size:** Each player holds **6 cards**.
- **Goal:** Be the first player whose 6 cards form **two sets of 3**:
  - **Three of a kind:** 3 cards of the same rank (e.g., `9♥ 9♦ 9♠`)
  - **Suited sequence:** 3 consecutive cards of the same suit (e.g., `A♣ 2♣ 3♣`, `4♥ 5♥ 6♥`, or `Q♠ K♠ A♠`; wrap-around `K-A-2` does not count)
- **On your turn:**
  1. **Draw** 1 card from either the **Hidden Deck** (`T`) or the face-up **Shown Pile** (`S`).
  2. **Discard** 1 card from your 7 cards onto the Shown Pile.
     - *House rule:* If you picked from the **Shown Pile**, you cannot put that exact same card right back down on the same turn.
- **Game end:** If your remaining 6 cards form two valid sets of 3, you win! If the Hidden Deck runs out (or the 160-turn safety limit is reached) first, the game is a draw.

---

## Quick Start: Play with Your Family

**What you need:** One computer (Mac, Windows, or Linux) with **Python 3.10+** installed, plus any phones, tablets, or laptops on the same Wi-Fi.

### 1. Download & Install
```bash
git clone https://github.com/gauravchak/gofish.git
cd gofish
python3 -m venv .venv
source .venv/bin/activate        # On Windows (PowerShell): .venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -r requirements-ml.txt   # Optional: enables PyTorch RL bots & Play Quality %
```
*(Without `requirements-ml.txt`, the game still runs cleanly with humans + Random/Beginner/Heuristic/Tree bots.)*

### 2. Start the Server
```bash
python3 app.py
```
*(Press `Ctrl+C` in this terminal window to stop the server.)*

To bind strictly to a specific Ethernet/LAN IP (e.g., when a Mac is connected to both LAN and Wi-Fi):
```bash
GOFISH_HOST="$(ipconfig getifaddr en0)" python3 app.py
```

### 3. Enter Your Family Room & Play!
1. Open `http://localhost:7171` on your laptop — or `http://<YOUR-LOCAL-IP>:7171` (e.g., `http://192.168.1.42:7171`) on each family member's phone.
   - *Find local IP:* **macOS** `ipconfig getifaddr en0` · **Windows** `ipconfig` · **Linux** `hostname -I`.
2. **Enter a shared 20+ character Family Secret Phrase** (for example, `"Two roads diverged in a yellow wood"`).
   - Every family member who enters that phrase shares the same private **Skill Leaderboard**, **Last 5 Games** history, and live table — all encrypted on disk (`AES-256-GCM`) in `data/families/`.
3. **Play Solo or Together:**
   - **Solo:** Enter your name, leave **Auto-Match by Elo** selected, and tap **Quick Play Solo**.
   - **Family:** Each person enters their name and taps **Join Game**, then hit **Start Game**.
   - **Mid-game visitors** automatically enter **Observer Mode** (without seeing anyone's cards), and tapping **Stop** returns everyone to the Family Home.
4. **Learn as You Play:**
   - **📞 Phone a Friend:** Available on your turn to ask any bot coach for its recommended draw or ranked discard options (coached games are tagged `📞 Coached` in the post-game summary).
   - **Hand Tools & Table Memory:** Tap **Sort Rank** / **Sort Suit** to organize your cards, watch valid 3-card sets auto-highlight in green, toggle **2-tap discard** for extra safety, or expand the **Buried Discard Pile** to check dead cards.
   - **Post-Game Skill, Play Quality %, & Turn-by-Turn Replay:** Automatically replays the exact deck across RL bots, grades your turn-by-turn **Play Quality %** and **Incremental Win Prob**, and saves a collapsible **Turn-by-Turn Replay** in your **Last 5 Games** drawer.
   - **🧪 `/league` Lab:** Visit `http://localhost:7171/league` to inspect the Two-Stage OCO Bradley-Terry & 5,000-game Advantage Leaderboard across all **18 bots** (led by **RL Ensemble Soft Prob** at **1031.0 BT-Elo / +3.24 excess per 100 deals, $z=+2.75$**), Ask-a-Bot sandbox, and RL Training Progression.

---

## Configuration (Optional Environment Variables)

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `GOFISH_HOST` | `0.0.0.0` (`127.0.0.1` in debug) | Bind address (e.g., your Ethernet/LAN IP) |
| `GOFISH_PORT` | `7171` | HTTP port |
| `GOFISH_DATA_DIR` | `data` | Directory for `.flask_secret`, `.server_pepper`, and encrypted `families/` |
| `GOFISH_SECRET_KEY` | Auto-generated file | Flask session cookie signing secret |
| `GOFISH_SERVER_PEPPER` | Auto-generated file | HMAC pepper for opaque room IDs |
| `GOFISH_SECURE_COOKIES` | `0` | Set to `1` when serving behind HTTPS |
| `FLASK_DEBUG` | `0` | Set to `1` for local Flask debug mode |

---

## Project Structure

```text
gofish/
├── app.py                  # Multi-room Flask server, cookie identity, & bot worker
├── docs/
│   ├── WEB_APP_GUIDE.md    # Student guide: Flask, JS DOM updates, & Playwright
│   ├── BOTS.md             # Inverted-pyramid guide to Classical, RL, Personalities & Ensembles
│   └── RANKING.md          # ML engineering guide: Duplicate Deals, OCO Frank-Wolfe & Nash Averaging
├── templates/
│   ├── index.html          # Passphrase gate, mobile Game/Chat tabs, & Leaderboard UI
│   └── league.html         # Live Bot Lab, OCO Bradley-Terry Leaderboard & Training Progression (/league)
├── game/
│   ├── rules.py            # Pure card math: 0..51 card IDs, valid sets, win checking
│   ├── engine.py           # Headless GameEngine (used by web UI, bots, and tests)
│   ├── analyzer.py         # Exact-deck bot panel + RL turn-by-turn Play Quality %
│   ├── crypto_store.py     # scrypt key derivation + AES-256-GCM encrypted family files
│   ├── family.py           # Skill Leaderboard, Elo, & Last 5 Games persistence
│   └── logger.py           # JSONL / .jsonl.gz trajectory logger (schema v2)
├── bots/                   # Classical bots (Random, Novice, Heuristic, 1-/2-Ply Tree, ISMCTS, 3 Personalities)
├── ml/                     # 30/34-dim PyTorch RL bots (TD, DDQN, DeepSets, PPO, GRPO, Distill, AlphaZero, Ensembles) + OCO ranking
├── animations/             # 5 ManimCommunity Python scripts to render RL & OCO ranking videos
├── models/                 # Pre-trained 100K-game PyTorch checkpoints (models/*.pt) & OCO leaderboard JSON
├── scripts/                # Headless evaluation, 2P/3P/4P RL league training, & Two-Stage OCO benchmark
└── tests/                  # 52 unit, Flask API, OCO math, & Playwright browser E2E tests
```

---

## Training & Benchmarking Bots

```bash
# Head-to-head paired duplicate-deal match between any two bots
python3 -m scripts.evaluate --bot-a rl_ensemble_soft --bot-b tree_2ply --games 60

# Train TD Value, Double DQN, DeepSets, PPO, & AlphaZero-Lite (2P/3P/4P curriculum, 100,000 games)
python3 -m scripts.league --generations 10 --games-per-gen 10000

# Train X-Ray GRPO (duplicate deals) & Rollout Teacher Distillation
python3 -m scripts.train_variance_reduced --grpo-batches 10 --games-per-batch 10000 --distill-iters 3 --distill-states 600 --distill-worlds 16

# Recompute the Two-Stage Official Advantage + Online Frank-Wolfe OCO Leaderboard for /league
python3 -m scripts.benchmark_advantage --pairs-per-opp 1250 --oco-rounds 10
```

### Render Animated RL Explainer Videos (Optional — ManimCommunity)
All animation scripts live in `animations/` and use zero-LaTeX Pango rendering (rendered MP4s go to gitignored `media/`):
```bash
# macOS prerequisites: brew install ffmpeg cairo pango pkgconf
pip install -r requirements-viz.txt
python3 -m animations.render_all --quality medium   # 720p30 MP4s in media/videos/
```

---

## Running Tests (Including Playwright Browser E2E)

```bash
python3 -m unittest discover -s tests -v
```

*(If running Playwright browser tests in `tests/test_e2e_playwright.py`, install `playwright` and run `playwright install chromium` first.)*
