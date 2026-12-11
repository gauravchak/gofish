"""Model 8: Permutation-Equivariant Card-Attention (DeepSets) Double DQN Bot.

Instead of compressing a 6-card hand into hand-crafted scalar counts alone,
encodes EVERY card individually into a 10-dim feature vector, applies a shared
Per-Card MLP + Attention Pooling (invariant to card order!), concatenates global
table context (deck, multiplayer pressure, opponent defense), and predicts
action Q-values in (-1, 1) via Double DQN + Experience Replay!
"""

import copy
import os
import random

import torch
import torch.nn as nn
import torch.nn.functional as F

from bots.base import BotPolicy
from bots.heuristic import is_winning_hand_ids
from game.rules import card_label, id_to_card
from ml.features import (
    CARD_FEAT_DIM,
    GLOBAL_FEAT_DIM,
    extract_deepsets_all_actions,
)
from ml.nn import load_checkpoint, save_checkpoint


class CardAttentionNet(nn.Module):
  """DeepSets + Attention Pooling network over 6 per-card vectors + global context."""

  def __init__(
      self,
      card_dim=CARD_FEAT_DIM,
      global_dim=GLOBAL_FEAT_DIM,
      embed_dim=48,
      head_dim=64,
  ):
    super().__init__()
    self.card_dim = card_dim
    self.global_dim = global_dim
    self.embed_dim = embed_dim
    self.head_dim = head_dim

    self.card_encoder = nn.Sequential(
        nn.Linear(card_dim, embed_dim),
        nn.SiLU(),
        nn.Linear(embed_dim, embed_dim),
        nn.SiLU(),
    )
    self.attn_score = nn.Linear(embed_dim, 1)
    self.head = nn.Sequential(
        nn.Linear(2 * embed_dim + global_dim, head_dim),
        nn.Tanh(),
        nn.Linear(head_dim, head_dim),
        nn.Tanh(),
        nn.Linear(head_dim, 1),
    )

  def forward(self, card_x, global_x):
    """card_x: [..., 6, card_dim], global_x: [..., global_dim] -> [...] in (-1, 1)."""
    h = self.card_encoder(card_x)  # [..., 6, E]
    weights = torch.softmax(self.attn_score(h), dim=-2)  # [..., 6, 1]
    attn_pool = (weights * h).sum(dim=-2)  # [..., E]
    mean_pool = h.mean(dim=-2)  # [..., E]
    combined = torch.cat([attn_pool, mean_pool, global_x], dim=-1)
    return torch.tanh(self.head(combined).squeeze(-1))

  @torch.no_grad()
  def predict_batch(self, card_sets, global_vecs):
    if not card_sets:
      return []
    cx = torch.tensor(card_sets, dtype=torch.float32)
    gx = torch.tensor(global_vecs, dtype=torch.float32)
    return self.forward(cx, gx).tolist()


class DeepSetsBot(BotPolicy):
  """PyTorch RL Bot: Permutation-Invariant Card-Attention (DeepSets) Double DQN."""

  name = 'RL Bot — Card-Attention DeepSets (PyTorch)'
  player_type = 'bot:rl_deepsets'

  def __init__(
      self,
      model_path=None,
      embed_dim=48,
      head_dim=64,
      gamma=0.95,
      target_tau=0.005,
      mc_blend=0.15,
      lr=0.0012,
      seed=707,
  ):
    self.gamma = gamma
    self.target_tau = target_tau
    self.mc_blend = mc_blend
    self.epsilon = 0.0
    self.explore_temp = 0.0
    self._rng = random.Random(seed)
    self.metadata = {}

    loaded = False
    if model_path and os.path.exists(model_path):
      ckpt = load_checkpoint(model_path)
      cfg = ckpt.get('config', {})
      if (
          cfg.get('card_dim') == CARD_FEAT_DIM
          and cfg.get('global_dim') == GLOBAL_FEAT_DIM
          and 'draw_state' in ckpt
          and 'discard_state' in ckpt
      ):
        self.draw_net = CardAttentionNet(
            cfg['card_dim'], cfg['global_dim'], cfg['embed_dim'], cfg['head_dim']
        )
        self.discard_net = CardAttentionNet(
            cfg['card_dim'], cfg['global_dim'], cfg['embed_dim'], cfg['head_dim']
        )
        self.draw_net.load_state_dict(ckpt['draw_state'])
        self.discard_net.load_state_dict(ckpt['discard_state'])
        self.metadata = ckpt.get('metadata', {})
        loaded = True

    if not loaded:
      torch.manual_seed(seed)
      self.draw_net = CardAttentionNet(
          CARD_FEAT_DIM, GLOBAL_FEAT_DIM, embed_dim, head_dim
      )
      self.discard_net = CardAttentionNet(
          CARD_FEAT_DIM, GLOBAL_FEAT_DIM, embed_dim, head_dim
      )

    self.target_draw_net = copy.deepcopy(self.draw_net)
    self.target_discard_net = copy.deepcopy(self.discard_net)
    self.optimizer = torch.optim.Adam(
        list(self.draw_net.parameters()) + list(self.discard_net.parameters()),
        lr=lr,
        weight_decay=1e-4,
    )

  def set_lr(self, lr):
    for g in self.optimizer.param_groups:
      g['lr'] = lr

  @torch.no_grad()
  def _soft_update_targets(self):
    for pt, po in zip(self.target_draw_net.parameters(), self.draw_net.parameters()):
      pt.lerp_(po, self.target_tau)
    for pt, po in zip(
        self.target_discard_net.parameters(), self.discard_net.parameters()
    ):
      pt.lerp_(po, self.target_tau)

  def choose_draw(self, obs, return_record=False):
    legal, card_sets, globals_list = extract_deepsets_all_actions(obs)
    if len(legal) == 1:
      rec = {
          'phase': 'DRAW',
          'cards': card_sets[0],
          'glob': globals_list[0],
          'all_cards': card_sets,
          'all_globs': globals_list,
      }
      return (legal[0], rec) if return_record else legal[0]

    hand6 = obs['hand_ids']
    shown_id = obs['shown_card_id']
    hand7 = hand6 + [shown_id]
    for i in range(6):
      if is_winning_hand_ids(hand7[:i] + hand7[i + 1 :]):
        s_idx = legal.index('S')
        self.last_thought = 'Took Shown — completes a winning hand!'
        rec = {
            'phase': 'DRAW',
            'cards': card_sets[s_idx],
            'glob': globals_list[s_idx],
            'all_cards': card_sets,
            'all_globs': globals_list,
        }
        return ('S', rec) if return_record else 'S'

    if self.epsilon > 0.0 and self._rng.random() < self.epsilon:
      chosen_idx = self._rng.randrange(len(legal))
    else:
      q_vals = self.draw_net.predict_batch(card_sets, globals_list)
      chosen_idx = max(range(len(q_vals)), key=lambda i: q_vals[i])
      if len(legal) == 2:
        other = 1 - chosen_idx
        self.last_thought = (
            f'Chose {"Shown" if legal[chosen_idx] == "S" else "Hidden"} '
            f'(DeepSets Q={q_vals[chosen_idx]:+.2f} vs {q_vals[other]:+.2f})'
        )

    rec = {
        'phase': 'DRAW',
        'cards': card_sets[chosen_idx],
        'glob': globals_list[chosen_idx],
        'all_cards': card_sets,
        'all_globs': globals_list,
    }
    return (legal[chosen_idx], rec) if return_record else legal[chosen_idx]

  def choose_discard(self, obs, return_record=False):
    hand7 = obs['hand_ids']
    legal_ids, card_sets, globals_list = extract_deepsets_all_actions(obs)

    for idx, cid in enumerate(legal_ids):
      h_idx = hand7.index(cid)
      if is_winning_hand_ids(hand7[:h_idx] + hand7[h_idx + 1 :]):
        card = id_to_card(cid)
        self.last_thought = f'Put down {card_label(card)} — winning hand!'
        rec = {
            'phase': 'DISCARD',
            'cards': card_sets[idx],
            'glob': globals_list[idx],
            'all_cards': card_sets,
            'all_globs': globals_list,
        }
        return (card, rec) if return_record else card

    if self.epsilon > 0.0 and self._rng.random() < self.epsilon:
      chosen_idx = self._rng.randrange(len(legal_ids))
    else:
      q_vals = self.discard_net.predict_batch(card_sets, globals_list)
      if self.explore_temp > 0.0 and len(q_vals) > 1:
        probs = torch.softmax(
            torch.tensor(q_vals, dtype=torch.float32) / self.explore_temp, dim=-1
        ).tolist()
        r = self._rng.random()
        acc = 0.0
        chosen_idx = len(q_vals) - 1
        for idx, p in enumerate(probs):
          acc += p
          if r <= acc:
            chosen_idx = idx
            break
      else:
        ranked = sorted(range(len(q_vals)), key=lambda i: q_vals[i], reverse=True)
        chosen_idx = ranked[0]
        if len(ranked) >= 2:
          alt = ranked[1]
          self.last_thought = (
              f'Put down {card_label(id_to_card(legal_ids[chosen_idx]))} '
              f'(DeepSets Q={q_vals[chosen_idx]:+.2f} vs '
              f'{card_label(id_to_card(legal_ids[alt]))} {q_vals[alt]:+.2f})'
          )

    card = id_to_card(legal_ids[chosen_idx])
    rec = {
        'phase': 'DISCARD',
        'cards': card_sets[chosen_idx],
        'glob': globals_list[chosen_idx],
        'all_cards': card_sets,
        'all_globs': globals_list,
    }
    return (card, rec) if return_record else card

  def score_discard_options(self, obs):
    """Returns [(card_id, q_val), ...] for Bot Brain Sandbox & Phone a Friend."""
    legal_ids, card_sets, globals_list = extract_deepsets_all_actions(obs)
    q_vals = self.discard_net.predict_batch(card_sets, globals_list)
    return [(cid, float(q)) for cid, q in zip(legal_ids, q_vals)]

  def build_replay_transitions(self, transitions, reward):
    n = len(transitions)
    if n == 0:
      return []
    mc_returns = [0.0] * n
    mc_returns[-1] = float(reward)
    for idx in range(n - 2, -1, -1):
      step_gamma = 0.99 if transitions[idx]['phase'] == 'DRAW' else self.gamma
      mc_returns[idx] = step_gamma * mc_returns[idx + 1]

    items = []
    for idx, step in enumerate(transitions):
      if idx == n - 1:
        items.append((
            step['phase'],
            step['cards'],
            step['glob'],
            None,
            None,
            None,
            float(reward),
            mc_returns[idx],
        ))
      else:
        nxt = transitions[idx + 1]
        items.append((
            step['phase'],
            step['cards'],
            step['glob'],
            nxt['phase'],
            nxt['all_cards'],
            nxt['all_globs'],
            None,
            mc_returns[idx],
        ))
    return items

  def train_batch(self, batch, lr=None):
    if not batch:
      return 0.0
    if lr is not None:
      self.set_lr(lr)

    draw_c, draw_g, draw_y = [], [], []
    disc_c, disc_g, disc_y = [], [], []

    with torch.no_grad():
      for (
          phase,
          cards,
          glob,
          nxt_phase,
          nxt_cards,
          nxt_globs,
          term_rew,
          mc_ret,
      ) in batch:
        if term_rew is not None:
          target = term_rew
        else:
          online = self.draw_net if nxt_phase == 'DRAW' else self.discard_net
          target_net = (
              self.target_draw_net
              if nxt_phase == 'DRAW'
              else self.target_discard_net
          )
          nc = torch.tensor(nxt_cards, dtype=torch.float32)
          ng = torch.tensor(nxt_globs, dtype=torch.float32)
          best_idx = int(torch.argmax(online(nc, ng)).item())
          ddqn_q = float(target_net(nc, ng)[best_idx].item())
          step_gamma = 0.99 if phase == 'DRAW' else self.gamma
          boot = step_gamma * ddqn_q
          target = max(
              -1.0,
              min(1.0, (1.0 - self.mc_blend) * boot + self.mc_blend * mc_ret),
          )

        if phase == 'DRAW':
          draw_c.append(cards)
          draw_g.append(glob)
          draw_y.append(target)
        else:
          disc_c.append(cards)
          disc_g.append(glob)
          disc_y.append(target)

    loss = torch.tensor(0.0)
    if draw_c:
      preds = self.draw_net(
          torch.tensor(draw_c, dtype=torch.float32),
          torch.tensor(draw_g, dtype=torch.float32),
      )
      loss = loss + F.smooth_l1_loss(preds, torch.tensor(draw_y, dtype=torch.float32))
    if disc_c:
      preds = self.discard_net(
          torch.tensor(disc_c, dtype=torch.float32),
          torch.tensor(disc_g, dtype=torch.float32),
      )
      loss = loss + F.smooth_l1_loss(preds, torch.tensor(disc_y, dtype=torch.float32))

    self.optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(
        list(self.draw_net.parameters()) + list(self.discard_net.parameters()),
        2.0,
    )
    self.optimizer.step()
    self._soft_update_targets()
    return float(loss.item())

  def clone_frozen(self, label=None):
    snap = DeepSetsBot(
        embed_dim=self.draw_net.embed_dim, head_dim=self.draw_net.head_dim
    )
    snap.draw_net.load_state_dict(self.draw_net.state_dict())
    snap.discard_net.load_state_dict(self.discard_net.state_dict())
    snap.target_draw_net.load_state_dict(self.draw_net.state_dict())
    snap.target_discard_net.load_state_dict(self.discard_net.state_dict())
    snap.epsilon = 0.0
    if label:
      snap.name = label
    return snap

  def save(self, path, metadata=None):
    self.metadata = metadata or self.metadata
    save_checkpoint(
        path,
        {
            'config': {
                'card_dim': self.draw_net.card_dim,
                'global_dim': self.draw_net.global_dim,
                'embed_dim': self.draw_net.embed_dim,
                'head_dim': self.draw_net.head_dim,
            },
            'draw_state': self.draw_net.state_dict(),
            'discard_state': self.discard_net.state_dict(),
            'metadata': self.metadata,
        },
    )
