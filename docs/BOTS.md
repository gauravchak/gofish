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

All RL bots share a compact **24-feature suit-invariant encoder** in [`ml/features.py`](../ml/features.py) (hand structure, live outs, deck remaining, and opponent memory features like `opp_danger_exact` and `safe_discard_score`) and small PyTorch MLPs (`CardMLP` in [`ml/nn.py`](../ml/nn.py)) saved safely as `weights_only=True` checkpoints in [`models/`](../models/).

> **Why suit-invariant features?** `9♥ 9♦ 9♠` has the exact same strategic value as `9♣ 9♦ 9♠`. Encoding structural counts instead of raw 52-card one-hot IDs lets a tiny neural network generalize 100× faster.

### 1. TD Value Bot — TD($\lambda$) (`ml/td_value.py`)
**Lead:** Learns a **state value function** $V(s) \in (0, 1)$ estimating your probability of winning from any 6-card afterstate, trained online like TD-Gammon.

- **Theory:** Instead of waiting until the end of a game to update every move, **Temporal-Difference learning ($\text{TD}(\lambda)$)** bootstraps each turn's prediction toward the next turn's value estimate (via a stabilized target network) blended with the final `0 / 1` win outcome, minimizing binary cross-entropy.
- **In this app:** Also powers our **Turn-by-Turn Play Quality %** and **Biggest Mistake** attribution in [`game/analyzer.py`](../game/analyzer.py) because $V(s)$ directly measures win probability!

### 2. Double DQN Bot (`ml/q_learning.py`)
**Lead:** Learns explicit **action values** $Q(s, a) \in (-1, 1)$ for every legal `DRAW` and `DISCARD` choice, picking moves in **~0.2 ms** with zero draw simulation.

- **Theory:** Standard Q-learning can overestimate noisy Q-values when taking `max` over actions. **Double DQN** decouples selection from evaluation: the **online network** picks the best next action `argmax`, while a slow **Polyak-averaged target network** (`tau = 0.005`) evaluates its value, trained with `smooth_l1_loss` and an experience replay buffer ([`ml/replay.py`](../ml/replay.py)).

### 3. PPO Policy Gradient Bot (`ml/policy_gradient.py`)
**Lead:** Learns a **stochastic policy** $\pi_\theta(a \mid s)$ directly — outputting probabilities over legal moves rather than value scores.

- **Theory:** **Proximal Policy Optimization (PPO)** collects batches of 64 games, computes **Generalized Advantage Estimation (GAE)** ($A_t = \delta_t + \gamma \lambda A_{t+1}$) using a learned critic $V_\phi(s)$, and updates the actor using a **clipped surrogate objective** so a single noisy batch never destabilizes the policy. Masked `torch.distributions.Categorical` ensures illegal discards always get zero probability.

### 4. X-Ray GRPO Bot (`ml/grpo_bot.py`)
**Lead:** Solves card-game credit assignment noise by training with an **omniscient X-Ray critic** and **Duplicate-Deal Group Relative Policy Optimization (GRPO)** — while keeping the deployed player 100% fair.

- **Theory:** In card games, a brilliant move can still lose to a lucky deck order. During *training only*, X-Ray GRPO replays the **exact same deal** multiple times (`G` rollouts per deal) and compares each trajectory's outcome against the group's average outcome (just like Duplicate Bridge!), plus an omniscient critic that sees all hands during training to reduce gradient variance. At *play time*, the deployed actor only receives the fair 24-feature observation.

### 5. Rollout Distilled Bot (`ml/distill_bot.py`)
**Lead:** Uses **Expert Iteration / Policy Distillation** — a slow, strong lookahead teacher plays offline to generate high-quality move targets, and a fast neural student learns to imitate it in `<1 ms`.

- **Theory:** Search + neural evaluation is accurate but slow; a pure policy network is fast but harder to train from sparse rewards. Distillation bridges the gap: the student trains via cross-entropy / KL-divergence against the teacher's action probabilities, achieving `1150` Elo at instant inference speed.

### 6. AlphaZero-Lite Bot (`ml/alphazero_bot.py`)
**Lead:** Combines a **learned Policy prior**, a **learned Value network**, and **1-level Expectimax lookahead** — our strongest individual bot (`1160` Elo).

- **Theory:** Instead of relying purely on intuition (policy/value networks) or purely on brute-force rules (`TreeBot`), AlphaZero-Lite uses the policy network to focus on promising moves and the value network to evaluate leaf states after simulating unseen draws.

---

## 3. Ensemble Bots (`ml/ensemble_bot.py`)

**Lead:** Combines multiple distinct RL architectures into one "council of experts" so individual blind spots cancel out.

- **Why Ensembles work:** A TD Value net, a Double DQN, a PPO actor, an X-Ray GRPO actor, and a Distilled student each make different small errors on rare card combinations. Averaging across models reduces variance without extra training.
- **Two Ensemble Modes:**
  1. **Soft Probability Ensemble (`rl_ensemble_soft`, Top-4):** Converts each member's scores into a legal-action probability distribution and averages the probabilities (`sum(p_i) / k`), picking the move with highest consensus probability.
  2. **Mode / Majority Vote Ensemble (`rl_ensemble_mode`, Top-5):** Each member casts one vote for its #1 legal action, and the move with the most votes wins (breaking ties by soft probability).

---

## Try Them Yourself (No Browser Needed)

```bash
# Pit any two bots head-to-head on duplicated deals
python3 -m scripts.evaluate --bot-a rl_alphazero --bot-b tree_2ply --games 60

# Inspect live Bot Brain probabilities, Arena, & Training Progression in browser:
# Start python3 app.py and visit http://localhost:7171/league
```
