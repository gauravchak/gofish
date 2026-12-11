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

- **How it works:** Always takes `Shown` (`'S'`) if it immediately wins the game, occasionally breaks a pair by mistake, and avoids complex card counting.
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

> **Why suit-invariant features?** `9♥ 9♦ 9♠` has the exact same strategic value as `9♣ 9♦ 9♠`. Instead of feeding a neural network 52 raw card IDs (which would force it to re-learn the same lesson 4× per suit), `ml/features.py` encodes structural counts (`complete_sets`, `one_away_groups`, `live_outs`, `deck_remaining`) plus **opponent memory & defense** (`opp_danger_exact`, `opp_shown_pair_synergy`, `safe_discard_score`). Every `DRAW`/`DISCARD` action adds 4 action-specific features (`AFTERSTATE_DIM = 24`, `ACTION_DIM = 28`).

---

### 1. TD Value Bot — Live Target-Network TD($\lambda$) (`ml/td_value.py`)

**Lead:** Learns a single **state value function** $V(s) \in (0, 1)$ estimating the probability of winning from any 6-card afterstate, trained online via Temporal-Difference learning — the same core algorithm behind world-champion backgammon AI (*TD-Gammon*).

- **The RL Theory (Why TD($\lambda$) Fits Card Games):**
  - In a card game, waiting until the end of a 15-turn match to reward or punish Turn 1 (*Monte Carlo*) is extremely noisy because 14 random draws happened in between.
  - **TD learning** fixes this by *bootstrapping*: instead of comparing Turn 1's prediction $V(s_1)$ only to the final `0 / 1` win outcome, it nudges $V(s_1)$ toward Turn 2's prediction $V(s_2)$, which is nudged toward $V(s_3)$, and so on.
  - The $\lambda \in [0, 1]$ parameter (*eligibility trace*) smoothly blends 1-step bootstrapping ($\lambda = 0$) with full-game Monte-Carlo returns ($\lambda = 1$):
    $$G_t^\lambda = (1 - \lambda)\sum_{n=1}^{\infty} \lambda^{n-1} G_t^{(n)}$$
- **How It Works in This Repo (`ml/td_value.py`):**
  - **Architecture:** One `CardMLP(24, 64, output='sigmoid')` predicting $V(s) \in (0, 1)$, paired with a frozen/slow target network to prevent feedback loops while bootstrapping.
  - **Loss & Training:** Minimizes `F.binary_cross_entropy(V(s_t), target_t)` with `Adam` and Boltzmann exploration during self-play.
  - **At Play Time:** On `DISCARD`, evaluates `predict_batch()` over all 6–7 legal resulting 6-card hands (`afterstates`) and picks the highest $V(s')$. On `DRAW`, compares taking `Shown` (deterministic) against drawing `Hidden` (averaging over sampled relevant unseen cards + brick count).
- **Special Role in This App:** Because $V(s)$ outputs a calibrated win probability, `TDValueBot` also powers our post-game **Turn-by-Turn Play Quality %**, **Incremental Win Prob**, and **Biggest Mistake** attribution in [`game/analyzer.py`](../game/analyzer.py).
- **Trade-off:** Clean, interpretable (`V(s)` = win probability), and fast on `DISCARD`, though `DRAW` still simulates a sample of unseen cards.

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
  - **Experience Replay ([`ml/replay.py`](../ml/replay.py)):** Stores transitions `(obs, action, reward, next_obs, done)` in a replay buffer and samples shuffled mini-batches so consecutive turns from one game don't correlate gradient updates.
  - **MC-Blended Targets (`mc_blend = 0.15`):** Blends the 1-step Double DQN Bellman target with `15%` discounted end-of-game Monte-Carlo return (`gamma = 0.95`) so `+1 / -1` terminal signals propagate back to Turn 1 quickly, trained with `F.smooth_l1_loss` (Huber loss).
- **Trade-off:** Blazing fast (`~0.2 ms/move`, `1100` Elo) because it needs zero lookahead at inference time, though off-policy Q-values are less calibrated as raw win probabilities than `TDValueBot`.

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
  - **Rollout Batching + GAE (`gamma = 0.95`, `gae_lam = 0.90`):** Collects ~32–64 full games (~600+ decisions) per batch, normalizes GAE advantages across the entire batch, and adds a small entropy bonus (`entropy_coef = 0.003`) to keep exploring.
  - **Masked `Categorical`:** Computes logits over only legal actions (2 for `DRAW`, 6–7 for `DISCARD`) so illegal discards always receive probability `0`.
- **Trade-off:** Smooth, principled policy learning (`1100` Elo) with natural mixed strategies, though standard single-game PPO still experiences card-luck variance before batch averaging.

---

### 4. X-Ray GRPO Bot — Omniscient Critic + Duplicate-Deal GRPO (`ml/grpo_bot.py`)

**Lead:** Solves card-game luck noise using two modern RL breakthroughs — an **Omniscient "X-Ray" Critic** (inspired by Suphx Mahjong AI) and **Duplicate-Deal Group Relative Policy Optimization (GRPO)** (inspired by DeepSeek-R1) — while keeping the deployed bot 100% fair.

- **The RL Theory (Disambiguating Luck from Skill During Training):**
  - In imperfect-information card games, even a perfect Critic $V(s_t)$ that only sees your own 6 cards cannot tell whether you lost because you blundered or because your opponent was secretly dealt two sets of 3!
  - **Trick 1 — Asymmetric Actor-Critic ("X-Ray" Critic, `48` dims):**
    - At **play time**, the deployed Actor (`draw_actor`, `discard_actor`) only sees your legal `28`-dim `obs` — **zero peeking**.
    - During **training only**, `xray_critic` sees **both** players' `24`-dim hands (`48` dims total). When the opponent holds an unbeatable hand, `xray_critic` predicts $V \approx -0.80$, so the advantage $A_t = R - V_{\text{xray}}$ is near `0` and the Actor isn't unfairly punished for losing!
  - **Trick 2 — Duplicate-Deal GRPO ([`scripts/train_variance_reduced.py`](../scripts/train_variance_reduced.py)):**
    - Every training deck is played **twice with seats swapped** (mirror deals).
    - Pure deal luck (`+1` in Seat 0, `-1` in Seat 1) sums to `0` across the mirror pair, whereas true skill wins (`+1` in *both* seats) receive full gradient!
- **How It Works in This Repo (`ml/grpo_bot.py`):**
  - Combines PPO clipped surrogate updates (`clip_eps = 0.20`, `gamma = 0.95`, `gae_lam = 0.92`) with the `48`-dim `xray_critic` and paired mirror rollouts.
- **Trade-off:** Dramatically cleaner credit assignment than standard PPO (`1140` Elo), at the cost of a slightly more complex training loop (not usable on raw single-player logs without full deal state).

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
  - `evaluate_state_with_rollouts()` runs `num_worlds = 16` CRN worlds per legal move; the Student stores `draw_net` and `discard_net` (`CardMLP(28, 64, output='linear')`) and runs in `<1 ms` at play time.
- **Trade-off:** Reaches `1150` Elo with instant inference speed; the teacher rollout step is CPU-intensive offline, but players never wait for it in the browser.

---

### 6. AlphaZero-Lite Bot — Policy Prior + Value Net + Expectimax (`ml/alphazero_bot.py`)

**Lead:** Combines a **learned Policy prior**, a **learned Value network**, and **1-level Expectimax tree search** in a self-improving loop — ranking #3 overall (**+1.68 / 100 deals** excess advantage over baseline) in our 5,000-game benchmark.

- **The RL Theory (Search + Neural Intuition):**
  - Pure neural policies (`PPO`, `DDQN`) can miss a 1-turn tactical trap; pure brute-force tree search (`TreeBot`) wastes time evaluating bad moves with a hand-coded heuristic.
  - **AlphaZero** unites both:
    1. **Policy Prior $P(a \mid s)$** narrows `DISCARD` search to only the **top-3 candidate discards** (`top_k_discards = 3`).
    2. **Expectimax Lookahead** simulates `Shown` (deterministic) and `Hidden` (checking all exact 1-turn winning draws + `draw_sample = 12` unseen non-winning draws) one full turn ahead.
    3. **Value Network $V(s)$** evaluates leaf states cleanly in `(0, 1)`.
    4. **Self-Play Policy Improvement:** Search produces a stronger move distribution $\pi_{\text{search}} = \text{softmax}(Q_{\text{search}} / \tau)$ (`search_temp = 0.08`); the Policy networks train via Cross-Entropy toward $\pi_{\text{search}}$, while the Value network trains strictly on unbiased game outcomes + live target-net TD (never optimistic 1-player lookahead values).
- **How It Works in This Repo (`ml/alphazero_bot.py`):**
  - Wraps a `TDValueBot` (`value_bot`) plus `draw_policy` and `discard_policy` (`CardMLP(28, 64)`), making it both accurate and fast enough (~2–4 ms/move) for live play and **Phone a Friend** coaching.
- **Trade-off:** Strong search-backed play that beats `Tree 2-Level` at ~8× lower latency, though slower (~3 ms/move) than pure feed-forward `Double DQN` (~0.2 ms/move).

---

## 3. Ensemble Bots (`ml/ensemble_bot.py`)

**Lead:** Combines multiple distinct RL architectures into a single "council of experts" so individual model blind spots and approximation errors cancel out.

- **Why Ensembles Work in RL:**
  - `TDValueBot` (value bootstrapping), `QLearningBot` (Bellman Q-values), `PolicyGradientBot` (PPO actor), `XRayGRPOBot` (asymmetric X-Ray actor), and `DistilledBot` (Monte-Carlo rollout student) were trained with **different objectives and inductive biases**.
  - On tricky edge-case hands where one neural network slightly misjudges a rare run/pair trade-off, the other architectures usually disagree — so aggregating their judgments reduces variance without any additional training!
- **Two Ensemble Modes in This Repo (`ml/ensemble_bot.py`):**
  1. **Soft Probability Ensemble (`rl_ensemble_soft`, Top-4, #1 Overall Champion):**
     - Converts each member's legal-action scores/logits into a normalized probability distribution (using calibrated softmax — including `TDValueBot.score_draw_options()` on `DRAW`) and averages them (`sum(p_i) / k`), picking the highest consensus probability. Leads our 5,000-game Advantage Leaderboard at **+2.96 / 100 deals** (`54.5%` decisive win rate, McNemar `z = +2.59`, $p < 0.01$).
  2. **Mode / Majority Vote Ensemble (`rl_ensemble_mode`, Top-5):**
     - Each member casts **one vote** for its #1 legal action (`argmax`), and the action with the most votes wins (using soft consensus probability as a tiebreaker).
- **In the `/league` Bot Brain Sandbox:** Selecting an Ensemble bot shows both the consensus probability bar and the exact vote split (e.g., `68% (4/5)`).

---

## Quick Comparison Table (100K-Game Training, 5,000-Game Benchmark)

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
python3 -m scripts.train_variance_reduced --grpo-batches 10 --games-per-batch 10000

# Recompute the 5,000-game Strategy Advantage Leaderboard
python3 -m scripts.benchmark_advantage --pairs-per-opp 1250

# Inspect live Bot Brain probabilities, Arena, & Training Progression in browser:
# Start python3 app.py and visit http://localhost:7171/league
```

---

## Student Challenges

1. **Build a Defensive Bot:** Subclass `BotPolicy` in `bots/` with a high `danger_weight` (e.g., `4.0`) and test it against `heuristic` with `scripts.evaluate`. Does blocking opponents beat building your own sets faster?
2. **Add a New Feature:** Add a 25th feature to `ml/features.py` (such as counting cards that belong to *two* different proto-sets at once) and see whether retraining `Double DQN` improves its 5,000-game Excess Advantage.
3. **Train a 3-Player Specialist:** Modify `scripts/league.py` to include 3-player training matches and track whether opponent-memory features help in multi-way family tables.
