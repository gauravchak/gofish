"""Scene 5: Provably Optimal Bot Ranking via Online Convex Optimization.

Explains how GoFish ranks 18 bots under heavy card-luck variance:
  Act 1 — Paired Duplicate Deals & Decisive-Sweep Variance Cancellation
  Act 2 — Why Star Graphs & Path Graphs Fail vs. D-Optimal Experimental Design
  Act 3 — Fisher Information Curve p(1-p) & Online Frank-Wolfe Shrinking CIs
  Act 4 — Rock-Paper-Scissors Non-Transitivity & Hedge Nash Averaging

Zero-LaTeX ManimCommunity script using shared Family Rummy theme helpers.
"""

import math
import numpy as np
from manim import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    Arrow,
    Axes,
    Circle,
    Create,
    CurvedArrow,
    DashedLine,
    Dot,
    FadeIn,
    FadeOut,
    FadeTransform,
    GrowFromCenter,
    LaggedStart,
    Line,
    RoundedRectangle,
    Text,
    VGroup,
)

from animations.theme import (
    CORAL,
    FONT_MAIN,
    FONT_MONO,
    GOLD,
    ICE,
    MINT,
    PANEL_BORDER,
    PANEL_DARK,
    ROSE,
    SKY,
    VIOLET,
    WHITE,
    FeltScene,
    make_callout,
    make_header,
    make_panel,
    make_pill,
)


def _node_dot(pos, label, color, radius=0.22):
  c = Circle(
      radius=radius,
      fill_color=color,
      fill_opacity=1.0,
      stroke_color=WHITE,
      stroke_width=1.6,
  )
  c.move_to(pos)
  t = Text(label, font=FONT_MAIN, font_size=12, weight='BOLD', color=PANEL_DARK)
  if t.width > radius * 1.75:
    t.scale_to_fit_width(radius * 1.75)
  t.move_to(c.get_center())
  return VGroup(c, t)


def _edge(p1, p2, color=ICE, width=2.2, opacity=0.8, dashed=False):
  if dashed:
    return DashedLine(
        p1, p2, stroke_color=color, stroke_width=width, stroke_opacity=opacity
    )
  return Line(
      p1, p2, stroke_color=color, stroke_width=width, stroke_opacity=opacity
  )


class OCORankingScene(FeltScene):
  """Visual explainer of Duplicate Deals, Online Frank-Wolfe D-Opt, and Nash Averaging."""

  def construct(self):
    self._act1_duplicate_deals()
    self._act2_graph_topologies()
    self._act3_fisher_and_frank_wolfe()
    self._act4_nash_averaging()

  # ------------------------------------------------------------------
  # ACT 1: Paired Duplicate Deals & Variance Cancellation
  # ------------------------------------------------------------------
  def _act1_duplicate_deals(self):
    header = make_header(
        'Optimal Bot Ranking via Online Convex Optimization',
        'Act 1: Paired Duplicate Deals Cancel Seat & Card-Luck Variance',
    )
    self.play(FadeIn(header, shift=DOWN * 0.2), run_time=0.8)

    left_box = make_panel(5.4, 1.85, 'Game 1 — Deck Seed #42', border_color=SKY)
    left_box.move_to([-3.3, 1.35, 0])
    g1_txt = VGroup(
        Text('Seat 0: Bot A   vs   Seat 1: Bot B', font=FONT_MAIN, font_size=18, color=WHITE),
        Text('Lucky starting hand in Seat 0  →  Bot A wins', font=FONT_MAIN, font_size=16, color=MINT),
    ).arrange(DOWN, buff=0.18).move_to(left_box.get_center() + DOWN * 0.16)

    right_box = make_panel(5.4, 1.85, 'Game 2 — Exact Same Deck (Seats Swapped)', border_color=GOLD)
    right_box.move_to([3.3, 1.35, 0])
    g2_txt = VGroup(
        Text('Seat 0: Bot B   vs   Seat 1: Bot A', font=FONT_MAIN, font_size=18, color=WHITE),
        Text('Exact same cards swapped  →  who wins now?', font=FONT_MAIN, font_size=16, color=GOLD),
    ).arrange(DOWN, buff=0.18).move_to(right_box.get_center() + DOWN * 0.16)

    swap_arrow = Arrow([-0.45, 1.35, 0], [0.45, 1.35, 0], color=GOLD, buff=0.05)

    self.play(
        FadeIn(left_box),
        FadeIn(g1_txt),
        Create(swap_arrow),
        FadeIn(right_box),
        FadeIn(g2_txt),
        run_time=1.0,
    )
    self.wait(1.0)

    # 5 paired deals reflecting ~68% empirical close-bot split rate (3 splits, 2 sweeps)
    deal_specs = [
        ('Deal #1', '1 – 1', 'Luck Split', False),
        ('Deal #2', '2 – 0', 'Bot A Sweep!', True),
        ('Deal #3', '1 – 1', 'Luck Split', False),
        ('Deal #4', '1 – 1', 'Luck Split', False),
        ('Deal #5', '2 – 0', 'Bot A Sweep!', True),
    ]
    deal_cards = VGroup()
    xs = [-4.8, -2.4, 0.0, 2.4, 4.8]
    for x, (title, score, tag, is_decisive) in zip(xs, deal_specs):
      col = MINT if is_decisive else ICE
      rect = RoundedRectangle(
          width=2.1,
          height=1.95,
          corner_radius=0.14,
          fill_color=PANEL_DARK,
          fill_opacity=0.92,
          stroke_color=col,
          stroke_width=3.0 if is_decisive else 1.6,
      )
      rect.move_to([x, -1.15, 0])
      t1 = Text(title, font=FONT_MONO, font_size=15, color=ICE)
      t2 = Text(score, font=FONT_MAIN, font_size=30, weight='BOLD', color=col)
      t3 = Text(tag, font=FONT_MAIN, font_size=15, weight='BOLD', color=col)
      inner = VGroup(t1, t2, t3).arrange(DOWN, buff=0.16).move_to(rect.get_center())
      deal_cards.add(VGroup(rect, inner))

    self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.2) for c in deal_cards], lag_ratio=0.14), run_time=1.2)
    self.wait(0.8)

    dim_anims = [deal_cards[i].animate.set_opacity(0.26) for i in (0, 2, 3)]
    callout = make_callout(
        '~68% of close deals split 1–1 (q ≈ 0.32): pairing cuts sample size by 1/(2q) ≈ 1.6×–2.5× & decorrelates BTL.',
        border_color=MINT,
    )
    self.play(
        *dim_anims,
        deal_cards[1].animate.scale(1.08),
        deal_cards[4].animate.scale(1.08),
        FadeIn(callout, shift=UP * 0.15),
        run_time=1.0,
    )
    self.wait(2.8)

    self.play(
        FadeOut(VGroup(header, left_box, g1_txt, right_box, g2_txt, swap_arrow, deal_cards, callout)),
        run_time=0.7,
    )

  # ------------------------------------------------------------------
  # ACT 2: Star Graph vs Path Graph vs D-Optimal OCO Graph
  # ------------------------------------------------------------------
  def _act2_graph_topologies(self):
    header = make_header(
        'Which Bots Should Play Each Other?',
        'Act 2: Why Neither Star Graphs Nor Path Graphs Are Optimal',
    )
    self.play(FadeIn(header, shift=DOWN * 0.2), run_time=0.7)

    p_star = make_panel(4.1, 4.35, 'Star Graph (vs. Anchor)', border_color=CORAL)
    p_path = make_panel(4.1, 4.35, 'Path Graph (Nearest Only)', border_color=GOLD)
    p_dopt = make_panel(4.1, 4.35, 'D-Optimal OCO Graph', border_color=MINT)
    p_star.move_to([-4.45, -0.25, 0])
    p_path.move_to([0.0, -0.25, 0])
    p_dopt.move_to([4.45, -0.25, 0])

    self.play(FadeIn(p_star), FadeIn(p_path), FadeIn(p_dopt), run_time=0.7)

    # ---- Left Panel: Star Graph ----
    cx, cy = -4.45, -0.05
    anchor_pos = np.array([cx, cy, 0.0])
    ring_specs = [
        ('T1', MINT, 90),
        ('T2', SKY, 25),
        ('T3', VIOLET, -35),
        ('Low', ROSE, -145),
        ('Rnd', CORAL, 155),
    ]
    star_edges = VGroup()
    star_nodes = VGroup()
    for lbl, col, deg in ring_specs:
      rad = math.radians(deg)
      pt = anchor_pos + np.array([1.28 * math.cos(rad), 1.12 * math.sin(rad), 0.0])
      is_blowout = lbl in ('Low', 'Rnd')
      star_edges.add(
          _edge(
              anchor_pos,
              pt,
              color=CORAL if is_blowout else ICE,
              width=2.0,
              opacity=0.55 if is_blowout else 0.85,
              dashed=is_blowout,
          )
      )
      star_nodes.add(_node_dot(pt, lbl, col))
    star_nodes.add(_node_dot(anchor_pos, 'Base', GOLD, radius=0.26))
    star_note = VGroup(
        Text('• Blowout edges waste games', font=FONT_MAIN, font_size=14, color=ROSE),
        Text('• T1 vs T2: 2 hops (4× budget)', font=FONT_MAIN, font_size=14, color=ICE),
    ).arrange(DOWN, aligned_edge=LEFT, buff=0.08).move_to([-4.45, -1.92, 0])

    # ---- Center Panel: Path Graph ----
    path_specs = [
        ('T1', MINT, [-1.45, 0.42, 0]),
        ('T2', SKY, [-0.58, 0.14, 0]),
        ('T3', VIOLET, [0.25, -0.14, 0]),
        ('Base', GOLD, [-0.58, -0.62, 0]),
        ('Low', ROSE, [0.35, -0.94, 0]),
        ('Rnd', CORAL, [1.38, -1.20, 0]),
    ]
    path_edges = VGroup()
    path_nodes = VGroup()
    path_pts = [np.array(pos) for _, _, pos in path_specs]
    for i in range(len(path_pts) - 1):
      path_edges.add(_edge(path_pts[i], path_pts[i + 1], color=GOLD, width=2.8))
    for lbl, col, pos in path_specs:
      path_nodes.add(_node_dot(np.array(pos), lbl, col))
    # High clear upward arc safely above T1..T3!
    drift_arrow = CurvedArrow(
        path_pts[0] + UP * 0.32,
        path_pts[-1] + UP * 0.34,
        angle=-0.95,
        color=ROSE,
        stroke_width=2.2,
    )
    drift_lbl = Text('Elo drift (λ₂ ~ 1/K²)', font=FONT_MONO, font_size=13, color=ROSE)
    drift_lbl.move_to([0.42, 1.04, 0])
    path_note = VGroup(
        Text('• Close pairs, high local info', font=FONT_MAIN, font_size=14, color=GOLD),
        Text('• Series errors drift globally', font=FONT_MAIN, font_size=14, color=ROSE),
    ).arrange(DOWN, aligned_edge=LEFT, buff=0.08).move_to([0.0, -1.92, 0])

    # ---- Right Panel: D-Optimal Graph ----
    dx = 4.45
    dopt_specs = [
        ('T1', MINT, [dx - 0.85, 0.85, 0]),
        ('T2', SKY, [dx + 0.85, 0.85, 0]),
        ('T3', VIOLET, [dx, 0.12, 0]),
        ('Base', GOLD, [dx - 0.95, -0.58, 0]),
        ('Low', ROSE, [dx + 0.95, -0.58, 0]),
        ('Rnd', CORAL, [dx, -1.15, 0]),
    ]
    dopt_pts = {lbl: np.array(pos) for lbl, _, pos in dopt_specs}
    dopt_edges = VGroup()
    for a, b in (('T1', 'T2'), ('T1', 'T3'), ('T2', 'T3')):
      dopt_edges.add(_edge(dopt_pts[a], dopt_pts[b], color=MINT, width=3.8, opacity=0.95))
    for a, b in (('T1', 'Base'), ('T2', 'Low'), ('T3', 'Base'), ('Base', 'Low')):
      dopt_edges.add(_edge(dopt_pts[a], dopt_pts[b], color=GOLD, width=2.2, opacity=0.85))
    dopt_edges.add(_edge(dopt_pts['Low'], dopt_pts['Rnd'], color=ICE, width=1.6, opacity=0.6))
    dopt_nodes = VGroup(*[_node_dot(np.array(pos), lbl, col) for lbl, col, pos in dopt_specs])
    dopt_note = VGroup(
        Text('• Dense mesh on close top rivals', font=FONT_MAIN, font_size=14, color=MINT),
        Text('• Shortcut bridges stop Elo drift', font=FONT_MAIN, font_size=14, color=GOLD),
    ).arrange(DOWN, aligned_edge=LEFT, buff=0.08).move_to([dx, -1.92, 0])

    self.play(Create(star_edges), FadeIn(star_nodes), FadeIn(star_note), run_time=1.0)
    self.wait(0.7)
    self.play(
        Create(path_edges),
        FadeIn(path_nodes),
        Create(drift_arrow),
        FadeIn(drift_lbl),
        FadeIn(path_note),
        run_time=1.0,
    )
    self.wait(0.7)
    self.play(Create(dopt_edges), FadeIn(dopt_nodes), FadeIn(dopt_note), run_time=1.1)

    callout = make_callout(
        'Optimal design minimizes −log det(I(w)) on the Fisher Laplacian I(w): top-tier mesh + shortcut bridges.',
        border_color=MINT,
    )
    self.play(FadeIn(callout, shift=UP * 0.15), run_time=0.7)
    self.wait(3.0)

    self.play(
        FadeOut(
            VGroup(
                header,
                p_star,
                p_path,
                p_dopt,
                star_edges,
                star_nodes,
                star_note,
                path_edges,
                path_nodes,
                drift_arrow,
                drift_lbl,
                path_note,
                dopt_edges,
                dopt_nodes,
                dopt_note,
                callout,
            )
        ),
        run_time=0.7,
    )

  # ------------------------------------------------------------------
  # ACT 3: Fisher Curve p(1-p) & Online Frank-Wolfe Shrinking CIs
  # ------------------------------------------------------------------
  def _act3_fisher_and_frank_wolfe(self):
    header = make_header(
        'Online Frank-Wolfe D-Optimal Matchmaking',
        'Act 3: Maximize Fisher Information per CPU-Second (Skill θᵢ → pᵢⱼ = σ(θᵢ−θⱼ))',
    )
    self.play(FadeIn(header, shift=DOWN * 0.2), run_time=0.7)

    # Left panel: Fisher Information curve v(p) = p(1 - p)
    left_panel = make_panel(5.7, 4.55, 'Fisher Info Curve: v(p) = p(1 − p)', border_color=SKY)
    left_panel.move_to([-3.55, -0.25, 0])

    axes = Axes(
        x_range=[0.0, 1.0, 0.25],
        y_range=[0.0, 0.30, 0.1],
        x_length=4.5,
        y_length=2.45,
        tips=False,
        axis_config={'color': ICE, 'stroke_width': 1.8},
    )
    axes.move_to([-3.55, -0.25, 0])
    curve = axes.plot(lambda p: p * (1.0 - p), x_range=[0.01, 0.99], color=SKY, stroke_width=3.5)

    x_lbl_0 = Text('0%', font=FONT_MONO, font_size=13, color=ICE).next_to(axes.c2p(0, 0), DOWN, buff=0.12)
    x_lbl_5 = Text('50%', font=FONT_MONO, font_size=13, color=MINT).next_to(axes.c2p(0.5, 0), DOWN, buff=0.12)
    x_lbl_1 = Text('100%', font=FONT_MONO, font_size=13, color=ICE).next_to(axes.c2p(1.0, 0), DOWN, buff=0.12)
    x_title = Text('Predicted Sweep Prob  pᵢⱼ = σ(θᵢ − θⱼ)', font=FONT_MAIN, font_size=14, color=ICE)
    x_title.next_to(axes, DOWN, buff=0.40)

    peak_dot = Dot(axes.c2p(0.5, 0.25), color=MINT, radius=0.09)
    peak_lbl = Text('Max Info: 0.25\n(50/50 rivals)', font=FONT_MAIN, font_size=14, weight='BOLD', color=MINT)
    peak_lbl.next_to(peak_dot, UP, buff=0.12)

    tail_dot = Dot(axes.c2p(0.95, 0.0475), color=CORAL, radius=0.09)
    tail_lbl = Text('0.048 (5.3× less info!)\nRL vs Novice', font=FONT_MAIN, font_size=13, color=ROSE)
    tail_lbl.move_to(axes.c2p(0.54, 0.085))
    tail_ptr = Arrow(
        tail_lbl.get_right() + RIGHT * 0.04,
        tail_dot.get_left() + LEFT * 0.04,
        color=CORAL,
        buff=0.05,
        stroke_width=2.0,
        max_tip_length_to_length_ratio=0.18,
    )

    # Right panel: Illustrative Simulation of Shrinking 95% Elo CIs
    right_panel = make_panel(6.55, 4.55, 'Illustrative Simulation: Shrinking 95% CIs', border_color=GOLD)
    right_panel.move_to([3.1, -0.25, 0])

    formula = make_pill(
        'argmax  qᵢⱼ·p(1−p) · (eᵢ−eⱼ)ᵀ Σ (eᵢ−eⱼ) · boost_CI / cost⁰·⁵',
        fill_color='#1b4332',
        text_color=GOLD,
        font_size=13,
        pad_x=0.18,
        pad_y=0.09,
    )
    if formula.width > 6.15:
      formula.scale_to_fit_width(6.15)
    formula.move_to([3.1, 1.15, 0])

    self.play(
        FadeIn(left_panel),
        Create(axes),
        Create(curve),
        FadeIn(VGroup(x_lbl_0, x_lbl_5, x_lbl_1, x_title)),
        FadeIn(right_panel),
        FadeIn(formula),
        run_time=1.1,
    )
    self.play(
        GrowFromCenter(peak_dot),
        FadeIn(peak_lbl),
        GrowFromCenter(tail_dot),
        Create(tail_ptr),
        FadeIn(tail_lbl),
        run_time=0.8,
    )

    def _make_ci_block(round_label, logdet_val, items, footer_txt, footer_col=GOLD, highlight_rows=None):
      grp = VGroup()
      status = Text(
          f'{round_label}   |   log det(I) = {logdet_val:.1f}',
          font=FONT_MONO,
          font_size=13,
          color=MINT,
      )
      if status.width > 6.05:
        status.scale_to_fit_width(6.05)
      status.move_to([3.1, 0.58, 0])
      grp.add(status)

      # Elo scale [970, 1080] -> x in [1.90, 5.85]
      def _ex(elo):
        t = (elo - 970.0) / 110.0
        return 1.90 + t * 3.95

      base_x = _ex(1000.0)
      ref_line = DashedLine([base_x, 0.30, 0], [base_x, -1.85, 0], stroke_color=ICE, stroke_opacity=0.35, stroke_width=1.4)
      ref_lbl = Text('1000', font=FONT_MONO, font_size=11, color=ICE)
      ref_lbl.next_to([base_x, -1.85, 0], DOWN, buff=0.04)
      grp.add(ref_line, ref_lbl)

      ys = [0.08, -0.50, -1.08, -1.66]
      for (name, elo, ci, col), y in zip(items, ys):
        lbl = Text(name, font=FONT_MAIN, font_size=14, weight='BOLD', color=col)
        lbl.move_to([0.95, y, 0]).align_to([1.68, y, 0], RIGHT)
        x_mid = _ex(elo)
        x_lo = _ex(max(970.0, elo - ci))
        x_hi = _ex(min(1080.0, elo + ci))
        bar = Line([x_lo, y, 0], [x_hi, y, 0], stroke_color=col, stroke_width=4.5)
        cap_l = Line([x_lo, y - 0.10, 0], [x_lo, y + 0.10, 0], stroke_color=col, stroke_width=2.5)
        cap_r = Line([x_hi, y - 0.10, 0], [x_hi, y + 0.10, 0], stroke_color=col, stroke_width=2.5)
        dot = Dot([x_mid, y, 0], color=WHITE, radius=0.065)
        val = Text(f'{elo:.0f}±{ci:.0f}', font=FONT_MONO, font_size=12, color=ICE)
        val.next_to(cap_r, RIGHT, buff=0.09)
        if val.get_right()[0] > 6.24:
          val.next_to(cap_l, LEFT, buff=0.08)
        grp.add(lbl, bar, cap_l, cap_r, dot, val)

      if highlight_rows is not None:
        i0, i1 = highlight_rows
        brace = Line([0.22, ys[i0], 0], [0.22, ys[i1], 0], stroke_color=GOLD, stroke_width=3.5)
        grp.add(brace)

      ptxt = Text(footer_txt, font=FONT_MONO, font_size=13, color=footer_col)
      if ptxt.width > 6.05:
        ptxt.scale_to_fit_width(6.05)
      ptxt.move_to([3.1, -2.22, 0])
      grp.add(ptxt)
      return grp

    stage0 = _make_ci_block(
        'Stage 1 Anchor (0 OCO rounds)',
        72.4,
        [
            ('AlphaZero', 1038, 22, GOLD),
            ('DeepSets', 1032, 23, MINT),
            ('DDQN', 1024, 21, SKY),
            ('Heuristic', 1000, 9, ICE),
        ],
        'Pick: AlphaZero vs DeepSets (CIs overlap!)',
        footer_col=GOLD,
        highlight_rows=(0, 1),
    )
    stage1 = _make_ci_block(
        'OCO Round 5 (Sherman-Morrison)',
        84.6,
        [
            ('AlphaZero', 1044, 13, GOLD),
            ('DeepSets', 1028, 13, MINT),
            ('DDQN', 1023, 14, SKY),
            ('Heuristic', 1000, 7, ICE),
        ],
        'Pick: DeepSets vs DDQN (tighten #2 vs #3)',
        footer_col=GOLD,
        highlight_rows=(1, 2),
    )
    stage2 = _make_ci_block(
        'OCO Round 10 (Converged!)',
        93.2,
        [
            ('AlphaZero', 1046, 9, GOLD),
            ('DeepSets', 1030, 9, MINT),
            ('DDQN', 1019, 9, SKY),
            ('Heuristic', 1000, 6, ICE),
        ],
        'Top-3 95% CIs separated — ranking certified!',
        footer_col=MINT,
        highlight_rows=None,
    )

    self.play(FadeIn(stage0), run_time=0.9)
    self.wait(2.2)
    self.play(FadeTransform(stage0, stage1), run_time=1.0)
    self.wait(2.2)
    self.play(FadeTransform(stage1, stage2), run_time=1.0)

    callout = make_callout(
        'Pure D-opt Sherman-Morrison gives (1 − 1/e) submodular gain; CI-boost & cost tilt focus CPU on #1.',
        border_color=GOLD,
    )
    self.play(FadeIn(callout, shift=UP * 0.15), run_time=0.7)
    self.wait(2.8)

    self.play(
        FadeOut(
            VGroup(
                header,
                left_panel,
                axes,
                curve,
                x_lbl_0,
                x_lbl_5,
                x_lbl_1,
                x_title,
                peak_dot,
                peak_lbl,
                tail_dot,
                tail_ptr,
                tail_lbl,
                right_panel,
                formula,
                stage2,
                callout,
            )
        ),
        run_time=0.7,
    )

  # ------------------------------------------------------------------
  # ACT 4: Non-Transitivity & Approximate Nash Averaging via Hedge
  # ------------------------------------------------------------------
  def _act4_nash_averaging(self):
    header = make_header(
        'Guarding Against Rock-Paper-Scissors Cycles',
        'Act 4: Approximate Nash Averaging via Online Mirror Descent (Hedge)',
    )
    self.play(FadeIn(header, shift=DOWN * 0.2), run_time=0.7)

    # Left Panel: Rock-Paper-Scissors Cycle
    left_p = make_panel(5.6, 4.35, 'When Transitive Elo Breaks', border_color=CORAL)
    left_p.move_to([-3.5, -0.25, 0])

    pA = np.array([-3.5, 0.85, 0.0])
    pB = np.array([-4.95, -1.05, 0.0])
    pC = np.array([-2.05, -1.05, 0.0])
    nA = _node_dot(pA, 'Bot A', GOLD, radius=0.38)
    nB = _node_dot(pB, 'Bot B', SKY, radius=0.38)
    nC = _node_dot(pC, 'Bot C', VIOLET, radius=0.38)

    a_ab = CurvedArrow(pA + LEFT * 0.35 + DOWN * 0.18, pB + UP * 0.38 + RIGHT * 0.12, angle=0.22, color=MINT, stroke_width=2.8)
    a_bc = CurvedArrow(pB + RIGHT * 0.42, pC + LEFT * 0.42, angle=0.20, color=MINT, stroke_width=2.8)
    a_ca = CurvedArrow(pC + UP * 0.38 + LEFT * 0.12, pA + RIGHT * 0.35 + DOWN * 0.18, angle=0.22, color=MINT, stroke_width=2.8)

    l_ab = Text('beats\n(80%)', font=FONT_MONO, font_size=13, color=MINT).move_to([-4.95, 0.12, 0])
    l_bc = Text('80%', font=FONT_MONO, font_size=14, color=MINT).move_to([-3.5, -1.55, 0])
    l_ca = Text('80%', font=FONT_MONO, font_size=14, color=MINT).move_to([-2.22, 0.08, 0])

    elo_fail = make_pill(
        'Transitive Elo: all tied at 1000.0!',
        fill_color='#5c1f24',
        text_color=ROSE,
        font_size=15,
    )
    elo_fail.move_to([-3.5, -2.02, 0])

    left_group = VGroup(left_p, nA, nB, nC, a_ab, a_bc, a_ca, l_ab, l_bc, l_ca, elo_fail)

    # Right Panel: Hedge / Online Mirror Descent convergence
    right_p = make_panel(6.5, 4.35, 'Hedge (OMD): p⁽ᵗ⁺¹⁾ ∝ p⁽ᵗ⁾ exp(η M p⁽ᵗ⁾)', border_color=MINT)
    right_p.move_to([3.15, -0.25, 0])

    def _make_nash_bars(title_str, weights, colors, names):
      grp = VGroup()
      ttl = Text(title_str, font=FONT_MONO, font_size=14, color=GOLD)
      if ttl.width > 6.0:
        ttl.scale_to_fit_width(6.0)
      ttl.move_to([3.15, 1.15, 0])
      grp.add(ttl)
      ys = [0.40, -0.35, -1.10]
      for name, w, col, y in zip(names, weights, colors, ys):
        lbl = Text(name, font=FONT_MAIN, font_size=15, weight='BOLD', color=col)
        lbl.move_to([0.92, y, 0]).align_to([1.72, y, 0], RIGHT)
        track = RoundedRectangle(
            width=3.25,
            height=0.38,
            corner_radius=0.08,
            fill_color='#18392e',
            fill_opacity=0.95,
            stroke_color=PANEL_BORDER,
            stroke_width=1.2,
        )
        track.move_to([3.52, y, 0])
        fill_w = max(0.08, 3.21 * w)
        bar = RoundedRectangle(
            width=fill_w,
            height=0.34,
            corner_radius=0.07,
            fill_color=col,
            fill_opacity=0.92,
            stroke_width=0,
        )
        bar.move_to(track.get_center()).align_to(track, LEFT).shift(RIGHT * 0.02)
        val = Text(f'{100*w:4.1f}%', font=FONT_MONO, font_size=15, weight='BOLD', color=WHITE)
        val.next_to(track, RIGHT, buff=0.14)
        grp.add(lbl, track, bar, val)
      return grp

    bars_t0 = _make_nash_bars(
        'Iter t = 1 (Illustrative Skewed Start)',
        [0.62, 0.23, 0.15],
        [GOLD, SKY, VIOLET],
        ['Bot A', 'Bot B', 'Bot C'],
    )
    bars_t1 = _make_nash_bars(
        'Iter t = 2500 — Approximate Nash Equilibrium',
        [0.333, 0.333, 0.334],
        [GOLD, SKY, VIOLET],
        ['Bot A', 'Bot B', 'Bot C'],
    )
    bars_champ = _make_nash_bars(
        'Transitive Meta: #1 Dominates (Illustrative)',
        [0.95, 0.04, 0.01],
        [GOLD, MINT, SKY],
        ['#1 Champ', '#2 Rival', '#3 Rival'],
    )
    regret_note = Text(
        'O(√(T log K)) no-regret · standardized z-score flags true cycles',
        font=FONT_MAIN,
        font_size=13,
        color=ICE,
    )
    if regret_note.width > 6.1:
      regret_note.scale_to_fit_width(6.1)
    regret_note.move_to([3.15, -1.96, 0])

    self.play(
        FadeIn(left_p),
        FadeIn(VGroup(nA, nB, nC)),
        Create(a_ab),
        Create(a_bc),
        Create(a_ca),
        FadeIn(VGroup(l_ab, l_bc, l_ca)),
        FadeIn(right_p),
        FadeIn(bars_t0),
        FadeIn(regret_note),
        run_time=1.2,
    )
    self.play(FadeIn(elo_fail), run_time=0.6)
    self.wait(1.3)
    self.play(FadeTransform(bars_t0, bars_t1), run_time=1.1)
    self.wait(2.2)
    # Dim the cyclic left panel when showing the transitive dominant-champion contrast!
    self.play(
        left_group.animate.set_opacity(0.28),
        FadeTransform(bars_t1, bars_champ),
        run_time=1.1,
    )

    callout = make_callout(
        'GoFish /league combines Fixed-Baseline Advantage + OCO Bradley-Terry Elo (±95% CI) + Hedge Nash %.',
        border_color=MINT,
    )
    self.play(FadeIn(callout, shift=UP * 0.15), run_time=0.7)
    self.wait(2.8)
