# How the Computer Players Think (From Rules to PyTorch RL & Ensembles)

> **The big idea:** Every computer player in this repo — from a coin-flipping starter bot to an AlphaZero-style neural search bot — plugs into the exact same two-method interface in [`bots/base.py`](../bots/base.py): `choose_draw(obs)` and `choose_discard(obs)`. That lets you start simple, benchmark fairly, and swap in stronger AI without changing a single line of the game engine.

---

## 1. Non-ML (Classical AI) Bots (`bots/`)

Classical bots use hand-crafted card math and game-tree search instead of learned neural weights. They require zero training data and run cleanly even without PyTorch installed.

### Random Bot — Starter (`bots/base.py`)
**Lead:** Picks uniformly at random among legal moves, giving brand-new players a stress-free warm-up game.

- **How it works:** Calls `random.choice(obs['legal_actions'])` on both `DRAW` and `DISCARD`.
- **Role:** Baseline `800` Elo anchor for **Auto-Match by Elo** and RL benchmarks.

### Beginner Bot — Very Easy (`bots/novice.py`)
**Lead:** Mimics a human playing their first few hands — spots obvious winning cards, protects finished sets most of the time, and otherwise plays casually.

- **How it works:** Always takes `Shown` (`'S'`) if it immediately wins the game, notices a first-set-completing Shown card only 20% of the time (`take_set_prob = 0.20`), protects complete 3-card sets 60% of the time (`keep_set_prob = 0.60`), and otherwise discards casually at random without tracking pairs or dead cards.
- **Role:** Smooth stepping stone (`920` Elo) between Random and Heuristic play.

### Heuristic Bot — Easy (`bots/heuristic.py`)
**Lead:** Evaluates every 6-card hand mathematically by counting live winning outs across all 100 valid 3-card sets in a 52-card deck.

- **How it works:**
  - A 52-card deck has exactly **100 valid 3-card sets** (52 three-of-a-kinds + 48 suited sequences).
  - Any 6-card hand can be split into two 3-card groups in only **10 ways** (`C(6,3) / 2`).
  - `score_hand()` checks all 10 splits, counts how many **unseen cards** (not in your hand or buried in the discard pile) complete each group, and tracks what the next player picked from `Shown` so it avoids feeding them helpful cards.
- **Trade-off:** Instant (`0-ply`, no lookahead), `1020` Elo — strong fundamentals, but blind to multi-turn probabilities.

### Tree Bot — 1-Level & 2-Level Expectimax (`bots/tree_bot.py`)
**Lead:** Looks 1 or 2 turns into the future using **Expectimax** search, averaging over every unseen card that could be drawn from the Hidden Deck.

- **How it works:**
  - **1-Level (`tree_1ply`, `1080` Elo):** On `DRAW`, compares the exact value of taking `Shown` (deterministic) against the average best-discard value across every unseen card in the deck (chance node). On `DISCARD`, scores each candidate 6-card hand by simulating next turn's draw.
  - **2-Level (`tree_2ply`, `1140` Elo):** Expands the top candidate moves a second full turn ahead (`Draw 1 → Discard 1 → Draw 2 → Discard 2`) with discount factor `gamma = 0.85` so faster wins always score higher.
- **Trade-off:** Very strong without any ML, but 2-ply search is much slower (~15–40 ms/move) than a forward pass through a small neural network.

---

## 2. Machine Learning (PyTorch RL) Bots (`ml/`)

All RL bots share a compact **24-feature suit-invariant encoder** in [`ml/features.py`](../ml/features.py) and lightweight PyTorch MLPs (`CardMLP` in [`ml/nn.py`](../ml/nn.py), hidden width `64`, saved safely as `weights_only=True` checkpoints in [`models/`](../models/)).

> **Why suit-invariant features?** `9♥ 9♦ 9♠` has the exact same strategic value as `9♣ 9♦ 9♠`. Instead of feeding a neural network 52 raw card IDs (which would force it to re-learn the same lesson 4× per suit), `ml/features.py` encodes structural counts (`complete_sets`, `one_away_groups`, `total_live_outs`, `deck_fraction`) plus **opponent memory & defense** (`opp_danger_exact`, `opp_shown_pair_synergy`, `safe_discard_score`). Every `DRAW`/`DISCARD` action adds 4 action-specific features (`AFTERSTATE_DIM = 24`, `ACTION_DIM = 28`).

---

### 1. TD Value Bot — Live Target-Network TD Blend (`ml/td_value.py`)

**Lead:** Learns a calibrated **state value function** $V(s) \in (0, 1)$ estimating the probability of winning from any 6-card afterstate, trained off-policy from a 50,000-transition Experience Replay buffer using live Target-Network Temporal-Difference bootstrapping (inspired by *TD-Gammon*).

- **The RL Theory (Why Bootstrapping Centered at `0.5` Fits Card Games):**
  - Waiting until the end of a 15-turn match to reward or punish Turn 1 (*Monte Carlo*) is extremely noisy because 14 random draws happened in between.
  - **TD bootstrapping** nudges Turn $t$'s prediction $V(s_t)$ toward Turn $t+1$'s live target-network prediction $V_{\text{target}}(s_{t+1})$, blended with discounted Monte-Carlo return ($\gamma = 0.96, \lambda = 0.35$):
    $$v_{\text{boot}} = 0.5 + \gamma\big(V_{\text{target}}(s_{t+1}) - 0.5\big), \qquad y_t = (1 - \lambda)\,v_{\text{boot}} + \lambda\,G_t^{\text{MC}}$$
  - **Why center discounting around `0.5`?** Because `0.5` is a neutral 50/50 win probability — discounting pulls uncertain early-game states smoothly toward `0.5` rather than `0.0` (certain loss)!
- **How It Works in This Repo (`ml/td_value.py`):**
  - **Architecture:** One `CardMLP(24, 64, output='sigmoid')` predicting $V(s) \in (0, 1)$, paired with a Polyak-averaged target network (`target_tau = 0.005`) so replay targets never go stale.
  - **Loss & Training:** Minimizes `F.binary_cross_entropy(V(s_t), y_t)` with `Adam` and Boltzmann exploration during self-play.
  - **At Play Time:** On `DISCARD`, evaluates `predict_batch()` over all 6–7 legal resulting 6-card hands (`afterstates`) and picks the highest $V(s')$. On `DRAW`, compares taking `Shown` (deterministic) against drawing `Hidden` (checking all exact 1-turn winning outs first, then batch-evaluating sampled unseen cards).
- **Special Role in This App (Why a `-1.12` Standalone Bot Powers Play Quality % & #1 Soft Ensemble):**
  - Because `TDValueBot` is trained with BCE directly on `0/1` outcomes, its $V(s)$ is **probability-calibrated** — making `best_v - chosen_v` ideal for catching 10–50% human blunders in post-game **Play Quality %** ([`game/analyzer.py`](../game/analyzer.py)) and contributing decorrelated win-prob margins to our #1 **Soft Ensemble**.
- **Trade-off:** Clean and interpretable (`V(s)` = win probability), though standalone greedy play (`-1.12 / 100`) trails action-value `Double DQN` on close tactical decisions.

---

### 2. Double DQN Bot — Action-Value Q-Learning (`ml/q_learning.py`)

**Lead:** Learns explicit **action values** $Q(s, a) \in (-1, 1)$ for every legal `DRAW` and `DISCARD` move, letting the bot pick moves in **~0.2 ms** with zero draw simulation.

- **The RL Theory (Fixing DQN Overestimation Bias):**
  - Standard Q-learning tries to satisfy the Bellman equation:
    $$y_t = r_t + \gamma \max_{a'} Q(s_{t+1}, a')$$
  - **The classic DQN bug:** Because `max` uses the *same* noisy network to both **pick** the best action and **estimate** its value, random upward noise gets selected repeatedly, causing systematic *overestimation bias*.
  - **Double DQN** decouples those two jobs:
    $$a^* = \arg\max_{a'} Q_{\text{online}}(s_{t+1}, a'), \qquad y_t = r_t + \gamma Q_{\text{target}}(s_{t+1}, a^*)$$
    If the online network accidentally overestimates a weak move, the independent target network keeps its score honest.
- **How It Works in This Repo (`ml/q_learning.py`):**
  - **Two Specialized Heads:** Separate `draw_net` and `discard_net` (`CardMLP(28, 64, output='tanh')`), each paired with a slow Polyak-averaged target copy (`target_tau = 0.005`).
  - **Experience Replay ([`ml/replay.py`](../ml/replay.py)):** Stores pre-extracted feature tuples `(phase, feats, next_phase, next_all_feats, term_reward, mc_ret)` in a 50,000-entry replay buffer and samples shuffled mini-batches so consecutive turns from one game don't correlate gradient updates.
  - **MC-Blended Targets & 2-Tier Discount (`mc_blend = 0.15`):** Blends the 1-step Double DQN Bellman target with `15%` discounted end-of-game Monte-Carlo return (using `step_gamma = 0.99` within a turn from `DRAW → DISCARD` and `gamma = 0.95` across turns), trained with `F.smooth_l1_loss` (Huber loss).
- **Trade-off:** Blazing fast (`~0.2 ms/move`) and our **#2 overall bot (+2.24 / 100 deals, McNemar $z = +2.04$, $p < 0.05$)** — beating even 2-ply `TreeBot` (~25 ms) because its neural net learns non-linear tempo vs. opponent-defense trade-offs directly from 2-player play.

---

### 3. PPO Policy Gradient Bot — Batched Actor-Critic (`ml/policy_gradient.py`)

**Lead:** Learns a **stochastic policy** $\pi_\theta(a \mid s)$ directly — outputting a probability distribution over legal moves — stabilized with **Proximal Policy Optimization (PPO)** and **Generalized Advantage Estimation (GAE)**.

- **The RL Theory (Why Vanilla Policy Gradient Oscillates & How PPO Fixes It):**
  - Instead of learning $Q$-values and taking `argmax`, Policy Gradient directly increases the log-probability $\log \pi_\theta(a_t \mid s_t)$ of moves that led to better-than-expected outcomes (*Advantage* $A_t = G_t - V(s_t)$).
  - **Two pitfalls of naive Policy Gradient (REINFORCE / 1-game A2C):**
    1. A single lucky/unlucky deal creates huge gradient noise.
    2. One overly large policy step can collapse $\pi_\theta$ onto bad habits it never recovers from.
  - **PPO solves both** with a **clipped surrogate objective**:
    $$L^{\text{CLIP}}(\theta) = \mathbb{E}\Big[\min\big(r_t(\theta) A_t,\; \text{clip}(r_t(\theta), 1 - \epsilon, 1 + \epsilon) A_t\big)\Big], \quad r_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)}$$
    With `clip_eps = 0.20`, no single update can change an action's probability by more than ±20%.
- **How It Works in This Repo (`ml/policy_gradient.py`):**
  - **Action-Independent Critic Baseline:** `_pre_action_state_feats()` ensures the Critic $V_\phi(s_t)$ **never** sees which action $a_t$ was picked — a critical RL rule so the baseline $V(s_t)$ remains unbiased!
  - **Rollout Batching + GAE (`gamma = 0.95`, `gae_lam = 0.90`):** Collects `64` full games per batch (`ppo_batch_episodes = 64`, `ppo_epochs = 3`), normalizes GAE advantages across the entire batch, and adds a small entropy bonus (`entropy_coef = 0.003`) to keep exploring.
  - **Masked `Categorical`:** Computes logits over only legal actions (2 for `DRAW`, 6–7 for `DISCARD`) so illegal discards always receive probability `0`.
- **Trade-off:** Smooth, principled policy learning (**#6 overall, `+1.16 / 100 deals`**) with natural mixed strategies and instant `~0.2 ms/move` inference.

---

### 4. X-Ray GRPO Bot — Omniscient Critic + Duplicate-Deal GRPO (`ml/grpo_bot.py`)

**Lead:** Solves card-game luck noise using two modern RL breakthroughs — an **Omniscient "X-Ray" Critic** (inspired by Suphx Mahjong AI) and **Duplicate-Deal Group Relative Policy Optimization (GRPO)** (inspired by DeepSeek-R1) — while keeping the deployed bot 100% fair.

- **The RL Theory (Disambiguating Luck from Skill During Training):**
  - In imperfect-information card games, even a perfect Critic $V(s_t)$ that only sees your own 6 cards cannot tell whether you lost because you blundered or because your opponent was secretly dealt two sets of 3!
  - **Trick 1 — Asymmetric Actor-Critic ("X-Ray" Critic, `48` dims):**
    - Think of it like a basketball coach reviewing full-court game film *after* the match: at **play time**, the `48`-dim `xray_critic` is **discarded completely** — the deployed Actor (`draw_actor`, `discard_actor`) only accepts your legal `28`-dim `obs`, making peeking architecturally impossible.
    - During **training only**, `xray_critic` sees **both** players' `24`-dim hands (`48` dims total). When the opponent holds an unbeatable hand, `xray_critic` predicts $V \approx -0.80$, reducing unfair blame on the Actor.
  - **Trick 2 — Duplicate-Deal Mirror Blending ([`scripts/train_variance_reduced.py`](../scripts/train_variance_reduced.py)):**
    - Every training deck is played **twice with seats swapped** (mirror deals), blending `65%` individual X-Ray GAE with `35%` mirror-pair net score (`mirror_weight = 0.35`, `shaped_rew = 0.65 * raw_rew + 0.35 * mirror_net`). That dampens 1–1 luck splits while boosting 2–0 skill sweeps.
- **How It Works in This Repo (`ml/grpo_bot.py`):**
  - Combines PPO clipped surrogate updates (`clip_eps = 0.20`, `gamma = 0.95`, `gae_lam = 0.92`) with the `48`-dim `xray_critic` and paired mirror rollouts.
- **Honest Empirical-ML Lesson:** Even sophisticated variance-reduction ideas don't automatically outscore simpler baselines on every benchmark — solo `X-Ray GRPO` finished at **`-0.68 / 100`** (trained against a narrower fixed opponent pool without Hall-of-Fame sparring), yet its distinct training signal still adds valuable diversity to our **#1 Soft Ensemble (`+2.96 / 100`)**!

---

### 5. Rollout Distilled Bot — Expert Iteration / Policy Distillation (`ml/distill_bot.py`)

**Lead:** Uses a slow, strong **Monte-Carlo Rollout Teacher** offline to compute true move expected values, then distills that wisdom into a **0.2 ms PyTorch Student** — the same *Expert Iteration* paradigm used to distill reasoning LLMs into fast models.

- **The RL Theory (Why Distill Search into a Fast Network?):**
  - Multi-world Monte-Carlo rollouts are far more accurate than a raw 1-step neural net, but way too slow to run on every move during live play.
  - **Expert Iteration / Distillation** turns search time into training time:
    1. **Freeze** real game positions using *only* legally visible cards (`obs`).
    2. **Sample $K$ valid random worlds** for the unseen deck and opponent's unknown cards (respecting every card the opponent publicly picked from `Shown`!).
    3. **Common Random Numbers (CRN):** Test every legal candidate action against the **exact same $K$ worlds** so card luck cancels out when comparing Move A vs. Move B!
    4. **Soft-Target Cross-Entropy:** Convert the teacher's win-rate EVs into a sharp target distribution $\pi_{\text{teacher}} = \text{softmax}(\text{EV} / \tau)$ and train `CardMLP` to imitate it.
    5. **Iterate:** Plug the trained Student back in as the rollout player for the next generation!
- **How It Works in This Repo (`ml/distill_bot.py`):**
  - `evaluate_state_with_rollouts()` defaults to `num_worlds = 12` (the shipped checkpoint was distilled with `--distill-iters 3 --distill-states 600 --distill-worlds 16`, keeping its best Iter-2 checkpoint at 1,200 teacher states); the Student stores `draw_net` and `discard_net` (`CardMLP(28, 64, output='linear')`) and runs in `<1 ms` at play time.
- **Trade-off:** Beats baseline (**#7 overall, `+0.68 / 100 deals`**) with instant `~0.2 ms/move` inference; the teacher rollout step is CPU-intensive offline, but players never wait for it in the browser.

---

### 6. AlphaZero-Lite Bot — Policy Prior + Value Net + Expectimax (`ml/alphazero_bot.py`)

**Lead:** Combines a **learned Policy prior**, a **learned Value network**, and **1-level Expectimax tree search** in a self-improving loop — ranking #3 overall (**+1.68 / 100 deals** excess advantage over baseline) in our 5,000-game benchmark.

- **The RL Theory (Search + Neural Intuition):**
  - Pure neural policies (`PPO`, `DDQN`) can miss a 1-turn tactical trap; pure brute-force tree search (`TreeBot`) wastes time evaluating bad moves with a hand-coded heuristic.
  - **AlphaZero** unites both:
    1. **Value + Policy Prior Pruning** ranks candidate discards via `0.90 * V(s') + 0.10 * P(a | s)` and narrows `DISCARD` search to the **top-3 candidates** (`top_k_discards = 3` at eval; `2` during fast self-play). *(On `DRAW`, `choose_draw` uses pure tree values directly so a noisy prior never overrides exact lookahead.)*
    2. **Expectimax Lookahead** simulates `Shown` (deterministic) and `Hidden` (checking all exact 1-turn winning draws + `draw_sample = 12` unseen non-winning draws at eval) one full turn ahead, preserving learned opponent defense via `defense_delta = imm_val - base_val`.
    3. **Value Network $V(s)$** evaluates leaf states cleanly in `(0, 1)`.
    4. **Self-Play Policy Improvement:** Search produces a stronger move distribution $\pi_{\text{search}} = \text{softmax}(Q_{\text{search}} / \tau)$; the Policy networks train via Cross-Entropy toward $\pi_{\text{search}}$, while the Value network trains strictly on unbiased game outcomes + live target-net TD (never optimistic 1-player lookahead values).
- **How It Works in This Repo (`ml/alphazero_bot.py`):**
  - Wraps a `TDValueBot` (`value_bot`) plus `draw_policy` and `discard_policy` (`CardMLP(28, 64)`), making it both accurate and fast enough (~2–4 ms/move) for live play and **Phone a Friend** coaching.
- **Trade-off:** Strong search-backed play that beats `Tree 2-Level` at ~8× lower latency, though slower (~3 ms/move) than pure feed-forward `Double DQN` (~0.2 ms/move).

---

## 3. Ensemble Bots (`ml/ensemble_bot.py`)

**Lead:** Combines multiple distinct RL architectures into a single "council of experts" so individual model blind spots and approximation errors cancel out.

- **Why Ensembles Work in RL:**
  - `TDValueBot` (value bootstrapping), `QLearningBot` (Bellman Q-values), `PolicyGradientBot` (PPO actor), `XRayGRPOBot` (asymmetric X-Ray actor), and `DistilledBot` (Monte-Carlo rollout student) were trained with **different objectives and inductive biases**.
  - On tricky edge-case hands where one neural network slightly misjudges a rare run/pair trade-off, the other architectures usually disagree — so aggregating their judgments reduces variance without any additional training!
- **Two Ensemble Modes in This Repo (`ml/ensemble_bot.py` & `bots/__init__.py`):**
  1. **Soft Probability Ensemble (`rl_ensemble_soft`, 4 fast RL members, #1 Overall Champion):**
     - Combines **`Double DQN` + `TD Value` + `X-Ray GRPO` + `PPO`** (the 4 diverse non-search PyTorch RL architectures — intentionally excluding slow search bots so inference stays ~1 ms).
     - Converts each member's legal-action scores/logits into a normalized probability distribution (using calibrated softmax — including `TDValueBot.score_draw_options()` on `DRAW`) and averages them (`sum(p_i) / k`), picking the highest consensus probability. Leads our 5,000-game Advantage Leaderboard at **+2.96 / 100 deals** (`54.5%` decisive win rate, McNemar `z = +2.59`, $p < 0.01$).
  2. **Mode / Majority Vote Ensemble (`rl_ensemble_mode`, 5 fast RL members):**
     - Adds **`Rollout Distilled`** as the 5th voter. Each member casts **one vote** for its #1 legal action (`argmax`), and the action with the most votes wins (using soft consensus probability as a tiebreaker).
- **Why Does Soft Ensemble (`+2.96`) Beat Every Individual Member — Even Including `-1.12` TD Value & `-0.68` GRPO?**
  - **Error decorrelation:** Because Q-learning, value bootstrapping, PPO, and X-Ray GRPO learn from different loss functions, they rarely blunder on the *same* hand.
  - **Confidence preservation (why Soft `+2.96` crushes Mode Vote `+1.32`):** Under Soft Averaging, two models with strong `82/18` conviction cleanly outvote two unsure `48/52` coin flips — whereas hard majority voting throws those confidence margins away!
- **In the `/league` Bot Brain Sandbox:** Selecting an Ensemble bot shows both the consensus probability bar and the exact vote split (e.g., `68% (4/5)`).

---

## How to Read the 5,000-Game Benchmark (Duplicate Deals)

In card games, raw win rate looks tiny (`51.45%` for our #1 bot vs. a strong `50% Heuristic + 50% Tree 1-Level` baseline) because **card luck dominates ~67% of all deals**:

- Every strategy plays **2,500 paired duplicate deals (5,000 games)** — the exact same shuffled deck played twice with seats swapped.
- On **~67% of pairs** (e.g., `1,684 / 2,500` for Soft Ensemble), both bots split **1–1 (Luck Split)** because one starting hand was simply stronger.
- Only the remaining **~33% Decisive Deals** (2–0 skill sweeps won vs. 0–2 lost) measure pure strategy:
  - **Excess / 100 Deals:** $100 \times (\text{Sweeps Won} - \text{Sweeps Lost}) / 2500$.
  - **Decisive Win%:** $\text{Sweeps Won} / (\text{Sweeps Won} + \text{Sweeps Lost})$.
  - **McNemar $z$-score:** $(\text{Sweeps Won} - \text{Sweeps Lost}) / \sqrt{\text{Decisive}}$. Values above **`+1.96`** are statistically significant at $p < 0.05$ (**Soft Ensemble `+2.59`** and **Double DQN `+2.04`** both clear significance!).
- *Note on checkpoints:* `scripts/league.py` uses **King-of-the-Hill promotion** across 100,000 games (keeping each bot's highest-Elo checkpoint), while `BOT_STARTING_ELO` in `bots/__init__.py` only sets initial lobby display Elos.

---

## Quick Comparison Table (100K-Game Training Run, 5,000-Game Benchmark)

| Tier / Bot | Category | Core Idea | 5k Excess / 100 | Decisive Win% | McNemar $z$ | Speed / Move |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Ensemble Soft (`rl_ensemble_soft`)** | Ensemble | Soft prob consensus across Top-4 RL bots | **+2.96** | **54.5%** | **+2.59** | ~1 ms |
| **Double DQN (`rl_q_learning`)** | PyTorch RL | $Q(s,a)$ + online/target split + replay | **+2.24** | **53.7%** | **+2.04** | ~0.2 ms |
| **AlphaZero-Lite (`rl_alphazero`)** | RL + Search | Policy prior + $V(s)$ + top-3 Expectimax | **+1.68** | **52.5%** | +1.46 | ~3 ms |
| **Tree 2-Ply (`tree_2ply`)** | Non-ML | 2-turn Expectimax (`gamma=0.85`, exact wins) | +1.44 | 52.3% | +1.29 | ~25 ms |
| **Ensemble Mode (`rl_ensemble_mode`)** | Ensemble | Majority vote across Top-5 RL bots | +1.32 | 52.0% | +1.15 | ~1 ms |
| **PPO (`rl_policy_gradient`)** | PyTorch RL | Clipped policy ratio + batched GAE critic | +1.16 | 51.7% | +1.00 | ~0.2 ms |
| **Distilled (`rl_distilled`)** | PyTorch RL | CRN Monte-Carlo teacher → fast student | +0.68 | 51.0% | +0.58 | ~0.2 ms |
| **Tree 1-Ply (`tree_1ply`)** | Baseline | 1-turn Expectimax over unseen draws | +0.16 | 50.5% | +0.20 | ~3 ms |
| **Heuristic (`heuristic`)** | Baseline | 100 sets + 10 splits + shown-pick defense | -0.16 | 49.5% | -0.20 | <0.2 ms |
| **X-Ray GRPO (`rl_grpo_xray`)** | PyTorch RL | 48-dim X-Ray critic + mirror duplicate deals | -0.68 | 48.9% | -0.60 | ~0.2 ms |
| **TD Value (`rl_td_value`)** | PyTorch RL | $V(s) \in (0,1)$ via TD($\lambda$) + target net | -1.12 | 48.3% | -0.97 | ~1 ms |
| **Beginner (`novice`)** | Starter | Spots immediate wins, casual play | -90.16 | 0.3% | -47.33 | <0.1 ms |
| **Random (`random`)** | Starter | Uniform random legal move | -99.88 | 0.0% | -49.97 | <0.1 ms |

---

## Try Them Yourself (No Browser Needed)

```bash
# Pit any two bots head-to-head on duplicated deals
python3 -m scripts.evaluate --bot-a rl_ensemble_soft --bot-b tree_2ply --games 60

# Train TD Value, Double DQN, PPO, & AlphaZero-Lite (100,000 games)
python3 -m scripts.league --generations 10 --games-per-gen 10000

# Train X-Ray GRPO & Rollout Teacher Distillation
python3 -m scripts.train_variance_reduced --grpo-batches 10 --games-per-batch 10000 --distill-iters 3 --distill-states 600 --distill-worlds 16

# Recompute the 5,000-game Strategy Advantage Leaderboard
python3 -m scripts.benchmark_advantage --pairs-per-opp 1250

# Render animated ManimCommunity explainer videos for all RL bots (zero LaTeX required):
# pip install -r requirements-viz.txt
python3 -m animations.render_all --quality medium

# Inspect live Bot Brain probabilities, Arena, & Training Progression in browser:
# Start python3 app.py and visit http://localhost:7171/league
```

---

## Animated RL Explainers (`animations/`, ManimCommunity)

Want to *watch* how these algorithms work visually? The `animations/` directory contains 4 modular [ManimCommunity](https://github.com/ManimCommunity/manim/) scripts (pure Pango text + Unicode math — zero LaTeX install needed):

1. [`animations/scene_01_features.py`](../animations/scene_01_features.py) (`SuitInvariantFeaturesScene`) — Suit symmetry, 10-way hand splits, live vs. buried outs, fair opponent memory (`opp_danger_exact`), and `CardMLP(28→64→64→1)`.
2. [`animations/scene_02_td_and_ddqn.py`](../animations/scene_02_td_and_ddqn.py) (`ValueAndDDQNScene`) — Monte Carlo noise vs. `0.5`-centered Target-Net TD bootstrapping, batched afterstate scoring, and Double DQN's overestimation fix (**#2, `+2.24/100`**).
3. [`animations/scene_03_ppo_and_grpo.py`](../animations/scene_03_ppo_and_grpo.py) (`PolicyGradientAndXRayGRPOScene`) — PPO's `[0.8, 1.2]` clipping wall, X-Ray Critic fairness proof (48-dim training vs. blind 28-dim inference + `0.35` mirror blend), and 16-world CRN Rollout Distillation.
4. [`animations/scene_04_alphazero_and_ensemble.py`](../animations/scene_04_alphazero_and_ensemble.py) (`AlphaZeroAndEnsembleScene`) — AlphaZero-Lite (`0.90·V + 0.10·P`), solving the **TD Value Paradox** (Soft Prob `+2.96` vs. Mode Vote `+1.32`), duplicate-deal luck splits, and the 5,000-game leaderboard finale.

---

## Student Challenges

1. **Build a Defensive Bot:** Subclass `BotPolicy` in `bots/` with a high `danger_weight` (e.g., `4.0`) and test it against `heuristic` with `scripts.evaluate`. Does blocking opponents beat building your own sets faster?
2. **Add a New Feature:** Add a 25th feature to `ml/features.py` (such as counting cards that belong to *two* different proto-sets at once) and see whether retraining `Double DQN` improves its 5,000-game Excess Advantage.
3. **Train a 3-Player Specialist:** Modify `scripts/league.py` to include 3-player training matches and track whether opponent-memory features help in multi-way family tables.
