"""Online Convex Optimization (OCO) Ranking & Adaptive Experimental Design.

Provides provably optimal sequential matchmaking and rating estimation for
paired duplicate-deal bot tournaments:

1. Exact Convex Bradley-Terry-Luce (BTL) MLE via damped Newton-Raphson:
     min_theta  sum_{i<j} [n_ij log(1 + exp(theta_i - theta_j)) - w_ij (theta_i - theta_j)]
                + (l2 / 2) ||theta||_2^2
   Fitted on decisive duplicate sweeps (2-0 vs 0-2), where each decisive deal
   is an independent Bernoulli trial free of seat-swap correlation.

2. Batch Sequential D-Optimal Experimental Design via Online Frank-Wolfe:
   Locally maximizes log det(I(theta_hat; w)) where I(theta_hat; w) is the
   expected Fisher Information graph Laplacian weighted by q_ij * p_ij * (1 - p_ij).
   Pure unweighted D-optimal batching via exact rank-1 Sherman-Morrison updates
   achieves a (1 - 1/e) submodular approximation; in practice we add two
   pragmatic tilts: a Chernoff-inspired overlapping-CI focus on top contenders
   and median-normalized CPU-cost discounting.

3. Approximate Nash Averaging via Online Mirror Descent (Hedge):
   Computes an O(sqrt((log K)/T))-approximate Nash equilibrium mixture of the
   K x K antisymmetric payoff matrix (inspired by Balduzzi et al., ICML 2018;
   coincides with Max-Entropy Nash when the equilibrium is unique or
   clone-symmetric) and flags statistically significant non-transitivity.
"""

import math
import numpy as np


ELO_SCALE = 400.0 / math.log(10.0)


def _sigmoid(x):
  x = np.clip(x, -30.0, 30.0)
  return 1.0 / (1.0 + np.exp(-x))


def fit_bradley_terry_mle(
    bot_keys,
    pair_records,
    l2=1e-3,
    anchor_keys=('heuristic', 'tree_1ply'),
    max_iter=60,
    tol=1e-9,
):
  """Solves the exact convex Bradley-Terry MLE via damped Newton-Raphson.

  Args:
    bot_keys: Ordered list of K bot keys.
    pair_records: Dict mapping (i_key, j_key) -> dict with 'sweeps_w',
      'sweeps_l', 'splits', 'pairs'. Both orientations are handled safely.
    l2: Small ridge penalty ensuring strict convexity & unique global optimum
      even on disconnected or undefeated subgraphs.
    anchor_keys: Keys whose mean theta defines Elo 1000.0 (falls back to
      global mean if absent).
    max_iter: Maximum Newton steps.
    tol: Convergence tolerance on ||grad||_inf.

  Returns:
    Dict with:
      - theta: np.ndarray (K,) centered at anchor mean = 0
      - elo: np.ndarray (K,) = 1000 + ELO_SCALE * theta
      - elo_se: np.ndarray (K,) standard error of (elo_i - elo_anchor)
      - elo_ci95: np.ndarray (K,) = 1.96 * elo_se
      - cov: np.ndarray (K, K) = H^{-1} (inverse observed Fisher matrix)
      - hessian: np.ndarray (K, K) observed Fisher Information Matrix (+ l2*I)
      - log_det_info: float log det(H) - log(l2) of the regularized observed
        Fisher matrix (removes the arbitrary ridge nullspace offset along 1)
      - decisive_rates: np.ndarray (K, K) empirical-Bayes decisive sweep rate q_ij
      - total_pairs_matrix: np.ndarray (K, K) total duplicate pairs per matchup
      - sweeps_matrix: np.ndarray (K, K) wins[i, j] = decisive 2-0 sweeps by i over j
  """
  k = len(bot_keys)
  idx = {key: i for i, key in enumerate(bot_keys)}

  sweeps = np.zeros((k, k), dtype=np.float64)
  total_pairs = np.zeros((k, k), dtype=np.float64)

  for (ka, kb), rec in pair_records.items():
    if ka not in idx or kb not in idx or ka == kb:
      continue
    i, j = idx[ka], idx[kb]
    sw = float(rec.get('sweeps_w', 0))
    sl = float(rec.get('sweeps_l', 0))
    prs = float(rec.get('pairs', sw + sl + rec.get('splits', 0)))
    sweeps[i, j] += sw
    sweeps[j, i] += sl
    total_pairs[i, j] += prs
    total_pairs[j, i] += prs

  n_dec = sweeps + sweeps.T

  # Empirical-Bayes shrinkage estimate of decisive rate q_ij for each pair.
  # Use median of observed pair decisive rates so blowout pairs (q ~ 0.99)
  # don't inflate the prior for unplayed close matchups (q ~ 0.30).
  iu = np.triu_indices(k, 1)
  obs_mask = total_pairs[iu] > 0
  if np.any(obs_mask):
    obs_qs = n_dec[iu][obs_mask] / total_pairs[iu][obs_mask]
    global_q = float(np.median(obs_qs))
  else:
    global_q = 0.30
  global_q = float(np.clip(global_q, 0.05, 0.80))
  prior_n = 8.0
  decisive_rates = (n_dec + prior_n * global_q) / (total_pairs + prior_n)
  np.fill_diagonal(decisive_rates, 0.0)

  theta = np.zeros(k, dtype=np.float64)

  def _loss_grad_hess(th):
    diff = th[:, None] - th[None, :]
    p = _sigmoid(diff)
    # Sum upper triangle only to avoid double-counting pairs.
    iu = np.triu_indices(k, 1)
    n_u = n_dec[iu]
    w_u = sweeps[iu]
    d_u = diff[iu]
    # Numerically stable softplus: log(1 + exp(d)) = max(d, 0) + log(1 + exp(-|d|))
    softplus = np.maximum(d_u, 0.0) + np.log1p(np.exp(-np.abs(d_u)))
    loss = float(np.sum(n_u * softplus - w_u * d_u) + 0.5 * l2 * np.dot(th, th))

    # Gradient: g_i = sum_{j!=i} (n_ij * p_ij - w_ij) + l2 * th_i
    grad = np.sum(n_dec * p - sweeps, axis=1) + l2 * th

    # Hessian (weighted graph Laplacian + l2*I):
    v = n_dec * p * (1.0 - p)
    np.fill_diagonal(v, 0.0)
    hess = -v
    np.fill_diagonal(hess, np.sum(v, axis=1) + l2)
    return loss, grad, hess

  for _ in range(max_iter):
    loss, grad, hess = _loss_grad_hess(theta)
    if float(np.max(np.abs(grad))) < tol:
      break
    try:
      step = np.linalg.solve(hess, grad)
    except np.linalg.LinAlgError:
      step = np.linalg.lstsq(hess + 1e-6 * np.eye(k), grad, rcond=None)[0]

    # Backtracking Armijo line search for guaranteed monotonic descent.
    alpha = 1.0
    slope = float(np.dot(grad, step))
    while alpha > 1e-6:
      cand = theta - alpha * step
      cand_loss, _, _ = _loss_grad_hess(cand)
      if cand_loss <= loss - 1e-4 * alpha * max(slope, 0.0):
        theta = cand
        break
      alpha *= 0.5
    else:
      theta = theta - alpha * step

  _, _, hess = _loss_grad_hess(theta)
  try:
    cov = np.linalg.inv(hess)
  except np.linalg.LinAlgError:
    cov = np.linalg.pinv(hess + 1e-6 * np.eye(k))

  # Anchor vector a defines the zero point (Elo = 1000.0).
  anchor_idxs = [idx[a] for a in anchor_keys if a in idx]
  a_vec = np.zeros(k, dtype=np.float64)
  if anchor_idxs:
    for ai in anchor_idxs:
      a_vec[ai] = 1.0 / len(anchor_idxs)
  else:
    a_vec[:] = 1.0 / max(k, 1)

  theta_anchored = theta - float(np.dot(a_vec, theta))
  elo = 1000.0 + ELO_SCALE * theta_anchored

  # Exact SE of (theta_i - a^T theta) = sqrt((e_i - a)^T Cov (e_i - a))
  elo_se = np.zeros(k, dtype=np.float64)
  for i in range(k):
    d = -a_vec.copy()
    d[i] += 1.0
    var_i = max(0.0, float(d @ cov @ d))
    elo_se[i] = ELO_SCALE * math.sqrt(var_i)

  sign, logdet = np.linalg.slogdet(hess)
  nullspace_offset = math.log(max(l2, 1e-12))
  log_det_info = float(logdet - nullspace_offset) if sign > 0 else 0.0

  return {
      'theta': theta_anchored,
      'elo': elo,
      'elo_se': elo_se,
      'elo_ci95': 1.96 * elo_se,
      'cov': cov,
      'hessian': hess,
      'log_det_info': log_det_info,
      'decisive_rates': decisive_rates,
      'total_pairs_matrix': total_pairs,
      'sweeps_matrix': sweeps,
  }


def select_next_matchups(
    bot_keys,
    bt_fit,
    batch_size=6,
    pairs_per_match=100,
    costs=None,
    cost_exponent=0.5,
    top_focus_weight=2.0,
    top_k=8,
    exclude_keys=None,
):
  """Batch Sequential D-Optimal Frank-Wolfe + Top-Tier Overlapping-CI selector.

  Maximizes the exact D-optimal marginal information gain:
      Delta_D(i, j) = q_ij * p_ij * (1 - p_ij) * (e_i - e_j)^T Sigma (e_i - e_j)
  multiplied by a smooth Chernoff/LUCB overlapping-CI focus factor on top
  contenders and gently discounted by wall-clock cost (c_i + c_j)^cost_exponent.

  Uses exact rank-1 Sherman-Morrison covariance updates between selections so
  every batch maximizes submodular log-det information gain without duplicating
  redundant matchups.

  Returns:
    List of dicts: [{'bot_a', 'bot_b', 'score', 'd_opt_gain', 'p_hat', 'gap_z'}]
  """
  k = len(bot_keys)
  theta = bt_fit['theta']
  cov = bt_fit['cov'].copy()
  q_mat = bt_fit['decisive_rates']
  excluded = set(exclude_keys or ())

  if costs is None:
    cost_vec = np.ones(k, dtype=np.float64)
  else:
    cost_vec = np.array(
        [max(1e-3, float(costs.get(bk, 1.0))) for bk in bot_keys],
        dtype=np.float64,
    )
    med_cost = float(np.median(cost_vec))
    if med_cost > 0:
      cost_vec = cost_vec / med_cost

  # Rank bots by current MLE to identify top-tier contenders for Chernoff focus.
  rank_order = np.argsort(-theta)
  rank_of = np.empty(k, dtype=np.int64)
  for r, bi in enumerate(rank_order):
    rank_of[bi] = r

  selected = []
  chosen_in_batch = set()

  for _ in range(batch_size):
    best_score = -1.0
    best_pair = None
    best_meta = None

    for i in range(k):
      if bot_keys[i] in excluded:
        continue
      for j in range(i + 1, k):
        if bot_keys[j] in excluded:
          continue
        if (i, j) in chosen_in_batch:
          continue

        p_ij = float(_sigmoid(theta[i] - theta[j]))
        v_ij = float(q_mat[i, j]) * p_ij * (1.0 - p_ij)

        # (e_i - e_j)^T Sigma (e_i - e_j)
        var_gap = max(1e-12, float(cov[i, i] + cov[j, j] - 2.0 * cov[i, j]))
        d_opt_gain = v_ij * var_gap

        # Chernoff / LUCB overlapping-CI focus on top contenders.
        gap_z = abs(float(theta[i] - theta[j])) / math.sqrt(var_gap)
        both_top = (rank_of[i] < top_k) and (rank_of[j] < top_k)
        one_top = (rank_of[i] < top_k) or (rank_of[j] < top_k)
        if both_top:
          tier_mult = 1.0
        elif one_top:
          tier_mult = 0.35
        else:
          tier_mult = 0.0
        overlap_boost = 1.0 + top_focus_weight * tier_mult * math.exp(
            -0.5 * min(gap_z, 8.0) ** 2
        )

        # Cost-aware scaling (Fisher info per CPU-second).
        pair_cost = max(0.25, 0.5 * (float(cost_vec[i]) + float(cost_vec[j])))
        score = (d_opt_gain * overlap_boost) / (pair_cost ** cost_exponent)

        if score > best_score:
          best_score = score
          best_pair = (i, j)
          best_meta = (d_opt_gain, p_ij, gap_z, v_ij)

    if best_pair is None:
      break

    i, j = best_pair
    d_opt_gain, p_ij, gap_z, v_ij = best_meta
    chosen_in_batch.add((i, j))
    selected.append({
        'bot_a': bot_keys[i],
        'bot_b': bot_keys[j],
        'score': round(best_score, 6),
        'd_opt_gain': round(d_opt_gain, 6),
        'p_hat': round(p_ij, 4),
        'gap_z': round(gap_z, 2),
    })

    # Exact rank-1 Sherman-Morrison update:
    # H_new = H + a * d d^T  =>  Cov_new = Cov - (a * (Cov d)(Cov d)^T) / (1 + a * d^T Cov d)
    a = float(pairs_per_match) * v_ij
    if a > 0:
      cov_d = cov[:, i] - cov[:, j]
      denom = 1.0 + a * float(cov_d[i] - cov_d[j])
      if denom > 1e-12:
        cov -= (a / denom) * np.outer(cov_d, cov_d)

  return selected


def compute_nash_averaging(
    bot_keys,
    bt_fit,
    iters=2500,
    min_direct_decisive=30,
):
  """Computes Approximate Nash Averaging via Online Mirror Descent (Hedge).

  Constructs the K x K antisymmetric meta-game payoff matrix M_ij in [-0.5, 0.5]
  (using direct empirical decisive win rate where well-sampled, smoothly shrunk
  toward the Bradley-Terry estimate otherwise), then runs Online Mirror Descent
  (Exponentiated Gradient / Hedge) to find an O(sqrt((log K)/T))-approximate
  Nash equilibrium mixture p* (coincides with Max-Entropy Nash when unique or
  clone-symmetric).

  Also reports a Non-Transitivity diagnostic ranked by standardized z-score
  (|p_emp - p_BT| / SE_BT) so binomial sampling noise isn't misread as a cycle.
  """
  k = len(bot_keys)
  theta = bt_fit['theta']
  sweeps = bt_fit['sweeps_matrix']
  n_dec = sweeps + sweeps.T

  # Build antisymmetric payoff matrix M (expected decisive-sweep edge in [-0.5, 0.5]).
  diff = theta[:, None] - theta[None, :]
  p_bt = _sigmoid(diff)

  # Empirical-Bayes blend of direct H2H and transitive BTL (prior weight = 10 sweeps).
  prior_w = 10.0
  p_blend = (sweeps + prior_w * p_bt) / (n_dec + prior_w)
  np.fill_diagonal(p_blend, 0.5)
  payoff = p_blend - 0.5
  # Enforce exact antisymmetry M = -M^T.
  payoff = 0.5 * (payoff - payoff.T)

  # Online Mirror Descent (Hedge / Multiplicative Weights) with anytime step size.
  # Freund-Schapire averages iterates w^(1)..w^(T) BEFORE each update.
  w = np.full(k, 1.0 / k, dtype=np.float64)
  w_sum = np.zeros(k, dtype=np.float64)
  log_k = math.log(max(k, 2))

  for t in range(1, iters + 1):
    w_sum += w
    eta = math.sqrt(log_k / t)
    u = payoff @ w
    u_shifted = eta * (u - float(np.max(u)))
    w = w * np.exp(u_shifted)
    w /= float(np.sum(w))

  nash_mix = w_sum / float(iters)
  # Nash rating in percentage points of decisive-sweep edge vs. the Nash mixture.
  nash_ratings = 100.0 * (payoff @ nash_mix)
  exploitability = float(np.max(payoff @ nash_mix))

  # Standardized non-transitivity check on well-sampled direct matchups.
  max_cycle_z = 0.0
  max_cycle_residual = 0.0
  max_cycle_pair = None
  for i in range(k):
    for j in range(i + 1, k):
      if n_dec[i, j] >= min_direct_decisive:
        p_emp = float(sweeps[i, j] / n_dec[i, j])
        p_mod = float(p_bt[i, j])
        res = abs(p_emp - p_mod)
        se = math.sqrt(max(1e-6, p_mod * (1.0 - p_mod)) / float(n_dec[i, j]))
        z_cyc = res / se
        if z_cyc > max_cycle_z:
          max_cycle_z = z_cyc
          max_cycle_residual = res
          max_cycle_pair = (
              bot_keys[i],
              bot_keys[j],
              round(100.0 * p_emp, 1),
              round(100.0 * p_mod, 1),
              int(n_dec[i, j]),
              round(z_cyc, 2),
          )

  return {
      'nash_mix': nash_mix,
      'nash_ratings': nash_ratings,
      'exploitability_pct': round(100.0 * exploitability, 3),
      'max_nontransitivity_pct': round(100.0 * max_cycle_residual, 2),
      'max_nontransitivity_z': round(max_cycle_z, 2),
      'max_nontransitivity_pair': max_cycle_pair,
  }
