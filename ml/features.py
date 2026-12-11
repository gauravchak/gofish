"""Shared, suit-invariant feature extractors for all PyTorch RL algorithms.

Every feature is computed strictly from information legally visible to the
acting player (hand, discard pile, public_history, deck_remaining).

Why suit-invariant features?
  - Suits (♥, ♦, ♣, ♠) are completely symmetric in Two-Sets-of-3.
  - Compressing a 6-card hand + table context into 24 afterstate numbers (28
    with action deltas) lets all RL models learn strong strategy within a few
    thousand games (instead of needing hundreds of thousands on raw 52-bit vectors).
"""

from bots.heuristic import (
    SINGLE_PARTNER_MASKS,
    SIX_CARD_PARTITIONS,
    VALID_SET_MASKS,
    get_next_player_hints,
    get_unseen_mask,
    pair_completers,
)

AFTERSTATE_FEATURE_NAMES = (
    'bias',
    'is_win',
    'complete_sets',
    'has_one_complete_set',
    'one_away_groups',
    'total_live_outs',
    'min_group_live_outs',
    'max_group_live_outs',
    'has_super_wait',
    'dead_proto_groups',
    'single_flexibility',
    'deck_fraction',
    'discard_helps_next',
    'discard_matches_next_discard',
    'opp_shown_picks',
    'took_shown',
    'cross_partition_win_outs',
    'is_ready_hand',
    'hand_connectedness',
    # Opponent Memory & Table Defense features
    'opp_danger_exact',
    'opp_shown_pair_synergy',
    'dead_cards_fraction',
    'safe_discard_score',
    'second_group_live_outs',
    # Richer Hand Structure & Multiplayer (3-4P) Awareness features
    'multi_use_cards',
    'rank_centrality',
    'all_live_completers',
    'num_players_norm',
    'any_opp_shown_picks',
    'opp_pick_recency',
)

ACTION_FEATURE_NAMES = AFTERSTATE_FEATURE_NAMES + (
    'is_draw_phase',
    'action_is_take_shown',
    'delta_complete_sets',
    'delta_live_outs',
)

AFTERSTATE_DIM = len(AFTERSTATE_FEATURE_NAMES)
ACTION_DIM = len(ACTION_FEATURE_NAMES)
CARD_FEAT_DIM = 10
GLOBAL_FEAT_DIM = 10

# Suited-run connectivity by rank_idx (0=A..12=K): A, 2, K sit in 2 runs; 3..Q in 3 runs.
_RANK_RUN_WEIGHT = (
    2.0 / 3.0,  # A (A-2-3, Q-K-A)
    2.0 / 3.0,  # 2 (A-2-3, 2-3-4)
    1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,  # 3..Q
    2.0 / 3.0,  # K (J-Q-K, Q-K-A)
)


def get_table_context(obs):
  """Single-pass extraction of next-player hints + 3-/4-player table pressure."""
  me = obs['player']
  num_players = int(obs.get('num_players', 2))
  next_player = (me + 1) % max(num_players, 2)
  cur_turn = int(obs.get('turn_number', 0))

  opp_wanted = {}
  next_discarded = set()
  next_last_pick_turn = None

  for event in obs.get('public_history', ()):
    p = event['player']
    if p == me:
      continue
    cid = event.get('card_id')
    if cid is None:
      continue
    if event['phase'] == 'DRAW' and event.get('source') == 'S':
      opp_wanted.setdefault(p, set()).add(cid)
      if p == next_player:
        next_last_pick_turn = int(event.get('turn_number', cur_turn))
    elif event['phase'] == 'DISCARD':
      if p in opp_wanted:
        opp_wanted[p].discard(cid)
      if p == next_player:
        next_discarded.add(cid)

  next_wanted = opp_wanted.get(next_player, set())
  max_opp_picks = max((len(s) for s in opp_wanted.values()), default=0)
  if next_last_pick_turn is None or not next_wanted:
    pick_recency = 0.0
  else:
    turns_ago = max(0, cur_turn - next_last_pick_turn)
    pick_recency = 1.0 / (1.0 + 0.35 * turns_ago)

  return next_wanted, next_discarded, num_players, max_opp_picks, pick_recency


def _group_stats(a, b, c, unseen_mask):
  """Returns (is_complete, is_one_away, live_outs, is_dead_proto, single_flex)."""
  triple_mask = (1 << a) | (1 << b) | (1 << c)
  if triple_mask in VALID_SET_MASKS:
    return 1, 0, 0, 0, 0.0

  raw_outs = (
      pair_completers(a, b) | pair_completers(a, c) | pair_completers(b, c)
  )
  live_outs = (raw_outs & unseen_mask).bit_count()
  if live_outs > 0:
    return 0, 1, live_outs, 0, 0.0

  if raw_outs:
    return 0, 0, 0, 1, 0.0

  flex = (
      (SINGLE_PARTNER_MASKS[a] & unseen_mask).bit_count()
      + (SINGLE_PARTNER_MASKS[b] & unseen_mask).bit_count()
      + (SINGLE_PARTNER_MASKS[c] & unseen_mask).bit_count()
  )
  return 0, 0, 0, 0, float(flex)


def analyze_hand6(hand6_ids, unseen_mask):
  """Finds the strongest 2x3 partition AND cross-partition winning outs of a 6-card hand."""
  best_rank = (-1, -1, -1, -1.0)
  best_stats = None
  # Distinct unseen cards across ALL 10 partitions that would immediately win!
  win_outs_mask = 0

  for g1, g2 in SIX_CARD_PARTITIONS:
    a1, b1, c1_id = hand6_ids[g1[0]], hand6_ids[g1[1]], hand6_ids[g1[2]]
    a2, b2, c2_id = hand6_ids[g2[0]], hand6_ids[g2[1]], hand6_ids[g2[2]]
    c1, o1, l1, d1, f1 = _group_stats(a1, b1, c1_id, unseen_mask)
    c2, o2, l2, d2, f2 = _group_stats(a2, b2, c2_id, unseen_mask)

    # If one group is already complete, any live out for the other group is a WINNING out!
    if c1 == 1 and c2 == 0 and o2 == 1:
      win_outs_mask |= (
          pair_completers(a2, b2)
          | pair_completers(a2, c2_id)
          | pair_completers(b2, c2_id)
      ) & unseen_mask
    elif c2 == 1 and c1 == 0 and o1 == 1:
      win_outs_mask |= (
          pair_completers(a1, b1)
          | pair_completers(a1, c1_id)
          | pair_completers(b1, c1_id)
      ) & unseen_mask

    complete = c1 + c2
    one_away = o1 + o2
    total_live = l1 + l2
    flex = f1 + f2
    rank = (complete, one_away, total_live, flex - 2.0 * (d1 + d2))
    if rank > best_rank:
      best_rank = rank
      best_stats = (
          complete,
          one_away,
          total_live,
          min(l1, l2) if (c1 == 0 and c2 == 0) else max(l1, l2),
          max(l1, l2),
          d1 + d2,
          flex,
      )

  # Count live pairs, multi-use bridge cards, rank centrality, and all live completers.
  live_pairs = 0
  partner_counts = [0] * 6
  all_completers_mask = 0
  for i in range(6):
    ci = hand6_ids[i]
    for j in range(i + 1, 6):
      comp = pair_completers(ci, hand6_ids[j]) & unseen_mask
      if comp:
        live_pairs += 1
        partner_counts[i] += 1
        partner_counts[j] += 1
        all_completers_mask |= comp

  multi_use = sum(1 for c in partner_counts if c >= 2)
  rank_centrality = sum(_RANK_RUN_WEIGHT[cid % 13] for cid in hand6_ids) / 6.0

  return best_stats + (
      win_outs_mask.bit_count(),
      live_pairs,
      multi_use,
      rank_centrality,
      all_completers_mask.bit_count(),
  )


def extract_afterstate_features(
    hand6_ids,
    unseen_mask,
    deck_remaining,
    next_wanted,
    next_discarded,
    discarded_id=None,
    took_shown=False,
    num_players=2,
    any_opp_shown_picks=None,
    opp_pick_recency=0.0,
):
  """Builds the 30-element normalized feature vector for a 6-card afterstate."""
  (
      complete,
      one_away,
      total_live,
      min_live,
      max_live,
      dead_proto,
      flex,
      win_outs,
      live_pairs,
      multi_use,
      rank_centrality,
      all_live_completers,
  ) = analyze_hand6(hand6_ids, unseen_mask)

  helps_next = 0
  matches_next_disc = 0
  opp_danger_exact = 0.0
  opp_shown_synergy = 0
  wanted_list = list(next_wanted)

  # Measure how synergistic the next opponent's publicly picked Shown cards are!
  nw_len = len(wanted_list)
  for i in range(nw_len):
    for j in range(i + 1, nw_len):
      completers = pair_completers(wanted_list[i], wanted_list[j])
      if completers:
        opp_shown_synergy += 1
        if discarded_id is not None and (completers & (1 << discarded_id)):
          # CRITICAL DEFENSE: this discard completes a known 2-card proto-set for opponent!
          opp_danger_exact = 1.0

  if discarded_id is not None:
    for wid in wanted_list:
      if pair_completers(discarded_id, wid):
        helps_next += 1
    for did in next_discarded:
      if pair_completers(discarded_id, did):
        matches_next_disc += 1

  # Safe discard: doesn't connect with any opponent Shown pickup, bonus if matching
  # cards the opponent already threw away.
  if discarded_id is None:
    safe_discard = 0.5
  elif opp_danger_exact > 0.0:
    safe_discard = 0.0
  elif helps_next == 0 and matches_next_disc > 0:
    safe_discard = 1.0
  elif helps_next == 0:
    safe_discard = 0.7
  else:
    safe_discard = 0.2

  # Fraction of the 52-card deck already permanently seen/dead (excluding our 6 cards).
  unseen_count = unseen_mask.bit_count()
  dead_cards_frac = max(0.0, min(1.0, (46 - unseen_count) / 40.0))

  # Live outs specifically for our weaker (second) group when we have 0 complete sets,
  # or for our remaining incomplete group when we have 1 complete set.
  second_group_outs = min_live if complete == 0 else max_live
  max_opp_picks = nw_len if any_opp_shown_picks is None else any_opp_shown_picks
  num_players_norm = max(0.0, min(1.0, (int(num_players) - 2) / 2.0))

  return [
      1.0,                                     # bias
      1.0 if complete == 2 else 0.0,           # is_win
      complete / 2.0,                          # complete_sets
      1.0 if complete >= 1 else 0.0,           # has_one_complete_set
      one_away / 2.0,                          # one_away_groups
      min(total_live, 10) / 10.0,              # total_live_outs
      min(min_live, 4) / 4.0,                  # min_group_live_outs
      min(max_live, 4) / 4.0,                  # max_group_live_outs
      1.0 if max_live >= 3 else 0.0,           # has_super_wait
      dead_proto / 2.0,                        # dead_proto_groups
      min(flex, 30.0) / 30.0,                  # single_flexibility
      min(deck_remaining, 40) / 40.0,          # deck_fraction
      min(helps_next, 2) / 2.0,                # discard_helps_next
      min(matches_next_disc, 2) / 2.0,         # discard_matches_next_discard
      min(nw_len, 3) / 3.0,                    # opp_shown_picks
      1.0 if took_shown else 0.0,              # took_shown
      min(win_outs, 8) / 8.0,                  # cross_partition_win_outs
      1.0 if win_outs >= 1 else 0.0,           # is_ready_hand (1 draw from winning!)
      min(live_pairs, 6) / 6.0,                # hand_connectedness
      opp_danger_exact,                        # opp_danger_exact
      min(opp_shown_synergy, 3) / 3.0,         # opp_shown_pair_synergy
      dead_cards_frac,                         # dead_cards_fraction
      safe_discard,                            # safe_discard_score
      min(second_group_outs, 4) / 4.0,         # second_group_live_outs
      multi_use / 6.0,                         # multi_use_cards
      rank_centrality,                         # rank_centrality
      min(all_live_completers, 12) / 12.0,     # all_live_completers
      num_players_norm,                        # num_players_norm
      min(max_opp_picks, 3) / 3.0,             # any_opp_shown_picks
      float(opp_pick_recency),                 # opp_pick_recency
  ]


def extract_state_features(obs):
  """Builds the 30-element feature vector for the player's current observation."""
  unseen_mask = get_unseen_mask(obs)
  next_wanted, next_discarded, num_players, max_opp_picks, pick_recency = (
      get_table_context(obs)
  )
  hand_ids = obs['hand_ids']

  if len(hand_ids) == 6:
    return extract_afterstate_features(
        hand_ids,
        unseen_mask,
        obs['deck_remaining'],
        next_wanted,
        next_discarded,
        discarded_id=None,
        took_shown=False,
        num_players=num_players,
        any_opp_shown_picks=max_opp_picks,
        opp_pick_recency=pick_recency,
    )

  # During DISCARD (7 cards in hand), summarize the best legal 6-card hand.
  legal_ids = set(obs['legal_action_ids'])
  best_vec = None
  best_key = (-1.0, -1.0, -1.0)
  took_shown = obs.get('last_picked_shown_id') is not None
  for i, cid in enumerate(hand_ids):
    if cid not in legal_ids:
      continue
    h6 = hand_ids[:i] + hand_ids[i + 1 :]
    vec = extract_afterstate_features(
        h6,
        unseen_mask,
        obs['deck_remaining'],
        next_wanted,
        next_discarded,
        discarded_id=cid,
        took_shown=took_shown,
        num_players=num_players,
        any_opp_shown_picks=max_opp_picks,
        opp_pick_recency=pick_recency,
    )
    key = (vec[2], vec[4], vec[5])
    if key > best_key:
      best_key = key
      best_vec = vec
  return best_vec


def extract_action_features(
    obs,
    action,
    unseen_mask=None,
    next_wanted=None,
    next_discarded=None,
    num_players=None,
    max_opp_picks=None,
    pick_recency=None,
):
  """Builds the 34-element (state, action) feature vector for RL bots.

  Works cleanly for BOTH phases:
    - DRAW: action is 'S' or 'T'
    - DISCARD: action is card_id (int)
  """
  if unseen_mask is None:
    unseen_mask = get_unseen_mask(obs)
  if (
      next_wanted is None
      or next_discarded is None
      or num_players is None
      or max_opp_picks is None
      or pick_recency is None
  ):
    next_wanted, next_discarded, num_players, max_opp_picks, pick_recency = (
        get_table_context(obs)
    )
  deck_rem = obs['deck_remaining']

  if obs['phase'] == 'DRAW':
    hand6 = obs['hand_ids']
    base_vec = extract_afterstate_features(
        hand6,
        unseen_mask,
        deck_rem,
        next_wanted,
        next_discarded,
        num_players=num_players,
        any_opp_shown_picks=max_opp_picks,
        opp_pick_recency=pick_recency,
    )
    if action == 'T':
      return base_vec + [1.0, 0.0, 0.0, 0.0]

    # Action == 'S': evaluate best legal 6-card hand we'd get by taking Shown.
    shown_id = obs['shown_card_id']
    hand7 = hand6 + [shown_id]
    best_vec = None
    best_key = (-1.0,) * 6
    for i in range(6):  # Index 6 is shown_id (forbidden to re-discard this turn)
      h6 = hand7[:i] + hand7[i + 1 :]
      vec = extract_afterstate_features(
          h6,
          unseen_mask,
          deck_rem,
          next_wanted,
          next_discarded,
          discarded_id=hand7[i],
          took_shown=True,
          num_players=num_players,
          any_opp_shown_picks=max_opp_picks,
          opp_pick_recency=pick_recency,
      )
      key = (vec[1], vec[2], vec[17], vec[16], vec[4] + vec[5], vec[22])
      if key > best_key:
        best_key = key
        best_vec = vec

    delta_sets = best_vec[2] - base_vec[2]
    delta_outs = best_vec[5] - base_vec[5]
    return best_vec + [1.0, 1.0, delta_sets, delta_outs]

  # DISCARD phase: action is a card_id (int)
  cid = action if isinstance(action, int) else None
  hand7 = obs['hand_ids']
  idx = hand7.index(cid)
  h6 = hand7[:idx] + hand7[idx + 1 :]
  took_shown = obs.get('last_picked_shown_id') is not None
  after_vec = extract_afterstate_features(
      h6,
      unseen_mask,
      deck_rem,
      next_wanted,
      next_discarded,
      discarded_id=cid,
      took_shown=took_shown,
      num_players=num_players,
      any_opp_shown_picks=max_opp_picks,
      opp_pick_recency=pick_recency,
  )
  return after_vec + [0.0, 1.0 if took_shown else 0.0, 0.0, 0.0]


def extract_all_action_features(obs):
  """Computes (actions, feature_vectors) once per step without re-scanning public_history."""
  unseen_mask = get_unseen_mask(obs)
  next_wanted, next_discarded, num_players, max_opp_picks, pick_recency = (
      get_table_context(obs)
  )
  actions = (
      list(obs['legal_actions'])
      if obs['phase'] == 'DRAW'
      else list(obs['legal_action_ids'])
  )
  feats = [
      extract_action_features(
          obs,
          act,
          unseen_mask=unseen_mask,
          next_wanted=next_wanted,
          next_discarded=next_discarded,
          num_players=num_players,
          max_opp_picks=max_opp_picks,
          pick_recency=pick_recency,
      )
      for act in actions
  ]
  return actions, feats


def _encode_card_set(hand6_ids, unseen_mask, next_wanted, next_discarded):
  """Encodes each card in a 6-card hand into a 10-dim permutation-equivariant vector."""
  in_complete = [0.0] * 6
  for i in range(6):
    for j in range(i + 1, 6):
      for k in range(j + 1, 6):
        m = (1 << hand6_ids[i]) | (1 << hand6_ids[j]) | (1 << hand6_ids[k])
        if m in VALID_SET_MASKS:
          in_complete[i] = 1.0
          in_complete[j] = 1.0
          in_complete[k] = 1.0

  rows = []
  for i, cid in enumerate(hand6_ids):
    rank_idx = cid % 13
    suit_idx = cid // 13
    same_rank = 0
    suited_adj = 0
    live_comp_mask = 0
    for j, other in enumerate(hand6_ids):
      if i == j:
        continue
      if (other % 13) == rank_idx:
        same_rank += 1
      if (other // 13) == suit_idx:
        dr = abs((other % 13) - rank_idx)
        if dr in (1, 2, 11, 12):
          suited_adj += 1
      live_comp_mask |= pair_completers(cid, other) & unseen_mask

    helps_opp = 1.0 if any(pair_completers(cid, w) for w in next_wanted) else 0.0
    matches_opp_disc = (
        1.0 if any(pair_completers(cid, d) for d in next_discarded) else 0.0
    )
    live_flex = (SINGLE_PARTNER_MASKS[cid] & unseen_mask).bit_count() / 7.0
    rows.append([
        rank_idx / 12.0,
        1.0 if rank_idx == 0 else 0.0,
        _RANK_RUN_WEIGHT[rank_idx],
        min(same_rank, 3) / 3.0,
        min(suited_adj, 3) / 3.0,
        min(live_comp_mask.bit_count(), 6) / 6.0,
        in_complete[i],
        live_flex,
        helps_opp,
        matches_opp_disc,
    ])
  return rows


def extract_deepsets_all_actions(obs):
  """Returns (actions, card_sets[K][6][10], globals[K][10]) for DeepSetsBot."""
  unseen_mask = get_unseen_mask(obs)
  next_wanted, next_discarded, num_players, max_opp_picks, pick_recency = (
      get_table_context(obs)
  )
  actions, scalar_feats = extract_all_action_features(obs)
  deck_rem = obs['deck_remaining']
  hand = obs['hand_ids']
  card_sets = []
  global_vecs = []

  if obs['phase'] == 'DRAW':
    shown_id = obs['shown_card_id']
    for act, sf in zip(actions, scalar_feats):
      if act == 'T':
        h6 = hand
      else:
        hand7 = hand + [shown_id]
        best_h6 = hand7[1:]
        best_key = (-1.0,) * 5
        for i in range(6):
          cand = hand7[:i] + hand7[i + 1 :]
          c, o, tl, _, _, _, _, wo, _, _, _, _ = analyze_hand6(cand, unseen_mask)
          key = (1.0 if c == 2 else 0.0, c, 1.0 if wo >= 1 else 0.0, wo, o + tl)
          if key > best_key:
            best_key = key
            best_h6 = cand
        h6 = best_h6
      card_sets.append(_encode_card_set(h6, unseen_mask, next_wanted, next_discarded))
      global_vecs.append([
          sf[1],   # is_win
          sf[2],   # complete_sets
          sf[16],  # cross_partition_win_outs
          sf[11],  # deck_fraction
          sf[19],  # opp_danger_exact
          sf[22],  # safe_discard_score
          sf[27],  # num_players_norm
          sf[28],  # any_opp_shown_picks
          sf[29],  # opp_pick_recency
          sf[31],  # action_is_take_shown
      ])
  else:
    for cid, sf in zip(actions, scalar_feats):
      idx = hand.index(cid)
      h6 = hand[:idx] + hand[idx + 1 :]
      card_sets.append(_encode_card_set(h6, unseen_mask, next_wanted, next_discarded))
      global_vecs.append([
          sf[1],   # is_win
          sf[2],   # complete_sets
          sf[16],  # cross_partition_win_outs
          sf[11],  # deck_fraction
          sf[19],  # opp_danger_exact
          sf[22],  # safe_discard_score
          sf[27],  # num_players_norm
          sf[28],  # any_opp_shown_picks
          sf[29],  # opp_pick_recency
          sf[31],  # action_is_take_shown
      ])

  return actions, card_sets, global_vecs
