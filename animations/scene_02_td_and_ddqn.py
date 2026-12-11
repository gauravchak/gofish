"""Scene 2: Value-Based Reinforcement Learning — TD(lambda) & Double DQN.

Visualizes:
  1. Why Monte Carlo credit assignment is noisy in card games and how TD(lambda)
     bootstrapping smooths learning from Turn 1 to Win.
  2. How TDValueBot scores all candidate 6-card afterstates in one PyTorch batch
     and powers Post-Game Play Quality %.
  3. How Double DQN decouples action selection (Online Net) from evaluation
     (Slow Target Net) to eliminate max-overestimation bias.
"""

from manim import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    Arrow,
    Circle,
    Create,
    CurvedArrow,
    DashedLine,
    FadeIn,
    FadeOut,
    FadeTransform,
    Indicate,
    Text,
    VGroup,
)

from animations.theme import (
    CORAL,
    CRIMSON,
    FONT_MAIN,
    FONT_MONO,
    GOLD,
    ICE,
    MINT,
    ROSE,
    SKY,
    TEAL,
    WHITE,
    FeltScene,
    make_bar_row,
    make_callout,
    make_card,
    make_header,
    make_panel,
    make_pill,
)


class ValueAndDDQNScene(FeltScene):
  """Explains ml/td_value.py (TD(lambda) V(s)) and ml/q_learning.py (Double DQN)."""

  def construct(self):
    header = make_header(
        'Value-Based RL: TD(λ) & Double DQN',
        'Learning Win Probability V(s) and Action Values Q(s, a) from 100K Games',
    )
    self.play(FadeIn(header, shift=DOWN * 0.2), run_time=0.9)

    # --- ACT 1: Monte Carlo vs TD(lambda) Bootstrapping ---
    step_specs = [
        ('Turn 1', 'V = 0.36', ICE),
        ('Turn 2', 'V = 0.51', SKY),
        ('Turn 3', 'V = 0.67', TEAL),
        ('Turn 4', 'V = 0.88', MINT),
        ('WIN!', 'R = 1.00', GOLD),
    ]
    nodes = VGroup()
    xs = [-5.0, -2.5, 0.0, 2.5, 5.0]
    for x, (lbl, val, col) in zip(xs, step_specs):
      c = Circle(radius=0.66, fill_color=col, fill_opacity=0.22, stroke_color=col, stroke_width=3.0)
      c.move_to([x, 0.55, 0])
      t1 = Text(lbl, font=FONT_MAIN, font_size=17, weight='BOLD', color=WHITE).move_to(c.get_center() + UP * 0.16)
      t2 = Text(val, font=FONT_MONO, font_size=14, color=col).move_to(c.get_center() + DOWN * 0.18)
      nodes.add(VGroup(c, t1, t2))

    fwd_arrows = VGroup(*[
        Arrow(nodes[i].get_right(), nodes[i + 1].get_left(), color=ICE, buff=0.08, stroke_width=2.5)
        for i in range(4)
    ])

    self.play(FadeIn(nodes, lag_ratio=0.12), Create(fwd_arrows), run_time=1.0)

    # Noisy Monte Carlo arrow jumping all the way back from WIN to Turn 1
    mc_arc = CurvedArrow(
        nodes[4].get_top() + UP * 0.06,
        nodes[0].get_top() + UP * 0.06,
        angle=0.42,
        color=ROSE,
        stroke_width=3.0,
    )
    mc_lbl = Text('Monte Carlo: waits for final 0/1 outcome (noisy across random draws!)', font=FONT_MAIN, font_size=17, color=ROSE)
    mc_lbl.next_to(mc_arc, UP, buff=0.08)

    callout1 = make_callout(
        'Problem: In card games, Turn 1 can be brilliant yet still lose to unlucky draws on Turn 8.',
        border_color=ROSE,
    )
    self.play(Create(mc_arc), FadeIn(mc_lbl), FadeIn(callout1), run_time=1.0)
    self.wait(1.4)

    # TD(lambda) bootstrapping step-by-step arrows underneath
    td_arcs = VGroup(*[
        CurvedArrow(
            nodes[i + 1].get_bottom() + DOWN * 0.08,
            nodes[i].get_bottom() + DOWN * 0.08,
            angle=-0.55,
            color=GOLD,
            stroke_width=3.2,
        )
        for i in range(4)
    ])
    td_lbl = Text(
        'Target-Net TD Blend (centered at 0.5):  0.65·[0.5 + γ(V_target − 0.5)] + 0.35·MC',
        font=FONT_MAIN,
        font_size=17,
        weight='BOLD',
        color=GOLD,
    )
    td_lbl.move_to([0, -1.45, 0])

    callout2 = make_callout(
        'Centering at 0.5 pulls uncertain early turns toward 50/50 — calibrated V(s) powers Play Quality %!',
        border_color=GOLD,
    )
    self.play(
        mc_arc.animate.set_opacity(0.22),
        mc_lbl.animate.set_opacity(0.28),
        Create(td_arcs, lag_ratio=0.15),
        FadeIn(td_lbl),
        FadeTransform(callout1, callout2),
        run_time=1.2,
    )
    self.wait(1.8)

    # --- ACT 2: Batched Afterstate Scoring on DISCARD ---
    self.play(
        FadeOut(VGroup(nodes, fwd_arrows, mc_arc, mc_lbl, td_arcs, td_lbl)),
        run_time=0.6,
    )

    hand7 = VGroup(*[make_card(c, 0.70, 0.98) for c in ['9♥', '9♦', '9♠', '4♣', '5♣', '2♠', 'K♦']]).arrange(RIGHT, buff=0.10)
    hand7.move_to([-3.6, 0.65, 0])
    h7_lbl = Text('7 Cards in Hand (DISCARD Phase)', font=FONT_MAIN, font_size=18, weight='BOLD', color=ICE)
    h7_lbl.next_to(hand7, UP, buff=0.24)

    batch_note = make_pill('1 Batched CardMLP Forward Pass', fill_color=TEAL, font_size=16)
    batch_note.next_to(hand7, DOWN, buff=0.35)

    bar_panel = make_panel(5.6, 3.7, title='Predicted Win Prob V(afterstate)', border_color=GOLD)
    bar_panel.move_to([3.45, 0.25, 0])

    bars = VGroup(
        make_bar_row('Drop K♦', 0.86, '64% win', bar_color=MINT, max_bar_w=2.4, label_w=1.3),
        make_bar_row('Drop 2♠', 0.81, '61% win', bar_color=TEAL, max_bar_w=2.4, label_w=1.3),
        make_bar_row('Drop 5♣', 0.44, '34% win', bar_color=SKY, max_bar_w=2.4, label_w=1.3),
        make_bar_row('Drop 4♣', 0.42, '33% win', bar_color=SKY, max_bar_w=2.4, label_w=1.3),
        make_bar_row('Drop 9♠', 0.20, '16% win', bar_color=CORAL, max_bar_w=2.4, label_w=1.3),
    ).arrange(DOWN, aligned_edge=LEFT, buff=0.24)
    bars.move_to(bar_panel[0].get_center() + DOWN * 0.16)

    arr_eval = Arrow(
        [hand7.get_right()[0] + 0.12, 0.45, 0],
        [bar_panel.get_left()[0] - 0.10, 0.45, 0],
        color=GOLD,
        stroke_width=3.8,
        buff=0,
    )

    callout3 = make_callout(
        'On DRAW, TDValueBot also checks every exact 1-card winning out before averaging unseen draws.',
        border_color=TEAL,
    )
    self.play(
        FadeIn(h7_lbl), FadeIn(hand7, lag_ratio=0.06), FadeIn(batch_note),
        Create(arr_eval), FadeIn(bar_panel), FadeIn(bars, lag_ratio=0.12),
        FadeTransform(callout2, callout3),
        run_time=1.1,
    )
    self.play(Indicate(bars[0], color=MINT, scale_factor=1.06), Indicate(hand7[6], color=GOLD, scale_factor=1.12), run_time=0.8)
    self.wait(1.4)

    # --- ACT 3: Double DQN vs Standard DQN ---
    self.play(
        FadeOut(VGroup(h7_lbl, hand7, batch_note, arr_eval, bar_panel, bars)),
        run_time=0.6,
    )

    left_p = make_panel(5.7, 3.85, title='Standard DQN Bug (Overestimation)', border_color=CORAL)
    left_p.move_to([-3.3, 0.2, 0])
    l_lines = VGroup(
        Text('y = r + γ · max Q(s′, a′)', font=FONT_MONO, font_size=18, weight='BOLD', color=ROSE),
        Text('Same noisy network both:', font=FONT_MAIN, font_size=18, color=WHITE),
        Text('1. Picks the best next action', font=FONT_MAIN, font_size=17, color=ICE),
        Text('2. Scores that exact action', font=FONT_MAIN, font_size=17, color=ICE),
        Text('→ Upward noise gets amplified!', font=FONT_MAIN, font_size=18, weight='BOLD', color=CORAL),
    ).arrange(DOWN, aligned_edge=LEFT, buff=0.22)
    l_lines.move_to(left_p[0].get_center() + DOWN * 0.14)

    right_p = make_panel(6.1, 3.85, title='Double DQN Fix (Our #2 Bot!)', border_color=MINT)
    right_p.move_to([3.2, 0.2, 0])
    r_lines = VGroup(
        Text('a* = argmax Q_online(s′, a′)', font=FONT_MONO, font_size=17, weight='BOLD', color=SKY),
        Text('y  = r + γ · Q_target(s′, a*)', font=FONT_MONO, font_size=17, weight='BOLD', color=MINT),
        Text('• Decoupled Online & Target nets (τ = 0.005)', font=FONT_MAIN, font_size=16, color=WHITE),
        Text('• 50K Experience Replay + 15% MC blend', font=FONT_MAIN, font_size=16, color=ICE),
        Text('• 0.2 ms/move  →  1028.6 BT-Elo (61% Nash!)', font=FONT_MONO, font_size=15, weight='BOLD', color=GOLD),
    ).arrange(DOWN, aligned_edge=LEFT, buff=0.22)
    r_lines.move_to(right_p[0].get_center() + DOWN * 0.14)

    callout4 = make_callout(
        'Double DQN needs zero draw simulation at play time — 0.2 ms/move & statistically beats baseline!',
        border_color=MINT,
    )
    self.play(
        FadeIn(left_p), FadeIn(l_lines, lag_ratio=0.1),
        FadeIn(right_p), FadeIn(r_lines, lag_ratio=0.1),
        FadeTransform(callout3, callout4),
        run_time=1.2,
    )
    self.wait(2.2)
