"""Scene 3: Policy Optimization (PPO), X-Ray GRPO Fairness, & CRN Distillation.

Visualizes:
  1. PPO's clipped surrogate objective (clip_eps = 0.20) keeping policy updates
     inside [0.8, 1.2] with an action-independent Critic baseline.
  2. Asymmetric Actor-Critic ("X-Ray" Critic): 60-dim omniscient critic during
     training only vs. 100% blind 34-dim Actor at play time + duplicate-deal
     mirror shaping (mirror_weight = 0.35).
  3. Common Random Numbers (CRN) Rollout Teacher Distillation: testing every
     candidate move on the EXACT same 16 sampled worlds so card luck cancels.
"""

from manim import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    Arrow,
    Axes,
    Create,
    DashedLine,
    Dot,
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
    VIOLET,
    WHITE,
    FeltScene,
    make_callout,
    make_card,
    make_header,
    make_panel,
    make_pill,
)


class PolicyGradientAndXRayGRPOScene(FeltScene):
  """Explains ml/policy_gradient.py, ml/grpo_bot.py, and ml/distill_bot.py."""

  def construct(self):
    header = make_header(
        'Policy RL: PPO, X-Ray GRPO & Rollout Distillation',
        'Stabilizing Gradients & Canceling Card-Game Luck Variance',
    )
    self.play(FadeIn(header, shift=DOWN * 0.2), run_time=0.9)

    # --- ACT 1: PPO Clipped Surrogate Objective ---
    axes = Axes(
        x_range=[0.4, 1.6, 0.2],
        y_range=[0.4, 1.5, 0.3],
        x_length=5.6,
        y_length=3.3,
        axis_config={'color': ICE, 'include_tip': True},
    )
    axes.move_to([-2.9, 0.15, 0])

    x_lbl = Text('Policy Ratio  r(θ) = π_new / π_old', font=FONT_MONO, font_size=15, color=ICE)
    x_lbl.next_to(axes.x_axis, DOWN, buff=0.2)
    y_lbl = Text('L_clip  (A > 0)', font=FONT_MONO, font_size=15, color=GOLD)
    y_lbl.next_to(axes.y_axis, UP, buff=0.12)

    # Unclipped line y = x (dashed rose) vs clipped plateau at x = 1.2 (bright mint)
    unclipped = axes.plot(lambda x: x, x_range=[0.45, 1.48], color=ROSE, stroke_width=2.4)
    clipped_left = axes.plot(lambda x: x, x_range=[0.45, 1.2], color=MINT, stroke_width=4.2)
    clipped_flat = axes.plot(lambda x: 1.2, x_range=[1.2, 1.52], color=MINT, stroke_width=4.2)

    wall_l = DashedLine(axes.c2p(0.8, 0.4), axes.c2p(0.8, 1.45), color=GOLD, stroke_width=2.0)
    wall_r = DashedLine(axes.c2p(1.2, 0.4), axes.c2p(1.2, 1.45), color=GOLD, stroke_width=2.0)
    tag_l = Text('1 − ε (0.8)', font=FONT_MONO, font_size=13, color=GOLD).next_to(wall_l, UP, buff=0.06)
    tag_r = Text('1 + ε (1.2)', font=FONT_MONO, font_size=13, color=GOLD).next_to(wall_r, UP, buff=0.06)
    flat_lbl = Text('Clipped flat!', font=FONT_MAIN, font_size=16, weight='BOLD', color=MINT)
    flat_lbl.next_to(axes.c2p(1.36, 1.2), UP, buff=0.14)

    ppo_panel = make_panel(5.5, 3.85, title='PPO in ml/policy_gradient.py', border_color=TEAL)
    ppo_panel.move_to([3.5, 0.2, 0])
    ppo_lines = VGroup(
        Text('• Batched 64-game rollouts (GAE λ=0.90)', font=FONT_MAIN, font_size=16, color=WHITE),
        Text('• Masked Categorical over legal cards', font=FONT_MAIN, font_size=16, color=ICE),
        Text('• Critic sees pre-action state ONLY', font=FONT_MAIN, font_size=16, color=GOLD),
        Text('  (unbiased baseline V(s_t))', font=FONT_MONO, font_size=14, color=ICE),
        Text('• Clipping stops noisy deals from', font=FONT_MAIN, font_size=16, color=MINT),
        Text('  collapsing the policy (+2.60/100, z=+2.19!)', font=FONT_MONO, font_size=14, weight='BOLD', color=MINT),
    ).arrange(DOWN, aligned_edge=LEFT, buff=0.16)
    ppo_lines.move_to(ppo_panel[0].get_center() + DOWN * 0.15)

    callout1 = make_callout(
        'PPO limits each update to ±20% (ε = 0.20) so one lucky deal never ruins learned card strategy.',
        border_color=MINT,
    )
    self.play(
        Create(axes), FadeIn(x_lbl), FadeIn(y_lbl),
        Create(wall_l), Create(wall_r), FadeIn(tag_l), FadeIn(tag_r),
        Create(unclipped), Create(clipped_left), Create(clipped_flat), FadeIn(flat_lbl),
        FadeIn(ppo_panel), FadeIn(ppo_lines, lag_ratio=0.08),
        FadeIn(callout1),
        run_time=1.3,
    )
    self.wait(1.8)

    # --- ACT 2: X-Ray Critic Fairness Proof (Training vs Inference) ---
    self.play(
        FadeOut(VGroup(
            axes, x_lbl, y_lbl, wall_l, wall_r, tag_l, tag_r,
            unclipped, clipped_left, clipped_flat, flat_lbl, ppo_panel, ppo_lines,
        )),
        run_time=0.6,
    )

    train_box = make_panel(5.9, 4.0, title='TRAINING ONLY: 60-Dim X-Ray Critic', border_color=VIOLET)
    train_box.move_to([-3.3, 0.25, 0])
    t_body = VGroup(
        Text('Sees BOTH hands (30 + 30 = 60 dims)', font=FONT_MONO, font_size=15, weight='BOLD', color=VIOLET),
        Text('Opponent secretly dealt 2 sets?  V_xray ≈ −0.80', font=FONT_MAIN, font_size=16, color=ROSE),
        Text('→ Advantage A = (−1.0) − (−0.80) ≈ −0.20', font=FONT_MONO, font_size=14, color=MINT),
        Text('Actor is NOT unfairly blamed for bad luck!', font=FONT_MAIN, font_size=16, color=WHITE),
        Text('+ Duplicate-Deal Mirror Blend (weight = 0.35):', font=FONT_MAIN, font_size=15, weight='BOLD', color=GOLD),
        Text('   1–1 luck split dampened; 2–0 sweep boosted!', font=FONT_MAIN, font_size=15, color=ICE),
    ).arrange(DOWN, aligned_edge=LEFT, buff=0.18)
    t_body.move_to(train_box[0].get_center() + DOWN * 0.16)

    play_box = make_panel(5.7, 4.0, title='AT PLAY TIME: 100% Fair Blind Actor', border_color=MINT)
    play_box.move_to([3.3, 0.25, 0])
    p_body = VGroup(
        make_pill('X-Ray Critic DISCARDED!', fill_color=CRIMSON, font_size=16),
        Text('Actor receives ONLY your 34 legal dims', font=FONT_MONO, font_size=15, weight='BOLD', color=MINT),
        Text('• Zero peeking at opponent or hidden deck', font=FONT_MAIN, font_size=16, color=WHITE),
        Text('• Like a coach reviewing game film after', font=FONT_MAIN, font_size=16, color=ICE),
        Text('• Beats baseline (+0.84 / 100) AND adds', font=FONT_MAIN, font_size=15, color=GOLD),
        Text('  diverse signal to our #1 Soft Ensemble!', font=FONT_MAIN, font_size=15, color=GOLD),
    ).arrange(DOWN, aligned_edge=LEFT, buff=0.18)
    p_body.move_to(play_box[0].get_center() + DOWN * 0.16)

    sep_arr = Arrow(train_box.get_right() + RIGHT * 0.08, play_box.get_left() + LEFT * 0.08, color=GOLD, stroke_width=3.5)

    callout2 = make_callout(
        'Asymmetric Actor-Critic (Suphx/DeepSeek-style): omniscient critic trains a 100% fair player!',
        border_color=VIOLET,
    )
    self.play(
        FadeIn(train_box), FadeIn(t_body, lag_ratio=0.08),
        Create(sep_arr),
        FadeIn(play_box), FadeIn(p_body, lag_ratio=0.08),
        FadeTransform(callout1, callout2),
        run_time=1.3,
    )
    self.play(Indicate(p_body[0], color=GOLD, scale_factor=1.08), run_time=0.7)
    self.wait(1.6)

    # --- ACT 3: Common Random Numbers (CRN) Rollout Distillation ---
    self.play(
        FadeOut(VGroup(train_box, t_body, sep_arr, play_box, p_body)),
        run_time=0.6,
    )

    state_p = make_panel(3.3, 3.3, title='1. Freeze Fair Board', border_color=ICE)
    state_p.move_to([-4.6, 0.25, 0])
    mini_cards = VGroup(make_card('9♥', 0.62, 0.86), make_card('9♦', 0.62, 0.86), make_card('4♣', 0.62, 0.86)).arrange(RIGHT, buff=0.08)
    mini_cards.move_to(state_p[0].get_center() + UP * 0.2)
    s_note = Text('Legal obs ONLY\n(tracks opp Shown)', font=FONT_MAIN, font_size=15, color=ICE)
    s_note.next_to(mini_cards, DOWN, buff=0.22)

    crn_p = make_panel(4.4, 3.3, title='2. Same 16 CRN Worlds', border_color=GOLD)
    crn_p.move_to([0.0, 0.25, 0])
    crn_lines = VGroup(
        Text('Move A: [W₁, W₂, …, W₁₆] → 62%', font=FONT_MONO, font_size=14, color=MINT),
        Text('Move B: [W₁, W₂, …, W₁₆] → 55%', font=FONT_MONO, font_size=14, color=SKY),
        Text('Move C: [W₁, W₂, …, W₁₆] → 38%', font=FONT_MONO, font_size=14, color=CORAL),
        Text('Same decks cancel luck noise!', font=FONT_MAIN, font_size=15, weight='BOLD', color=GOLD),
    ).arrange(DOWN, aligned_edge=LEFT, buff=0.22)
    crn_lines.move_to(crn_p[0].get_center() + DOWN * 0.14)

    stu_p = make_panel(3.5, 3.3, title='3. 0.2 ms Student', border_color=MINT)
    stu_p.move_to([4.6, 0.25, 0])
    stu_lines = VGroup(
        Text('π_teacher = softmax(EV/τ)', font=FONT_MONO, font_size=13, color=GOLD),
        Text('Soft Cross-Entropy loss', font=FONT_MAIN, font_size=15, color=WHITE),
        Text('Expert Iteration (×3)', font=FONT_MAIN, font_size=15, color=ICE),
        make_pill('+0.20 / 100  (<1 ms)', fill_color=TEAL, font_size=15),
    ).arrange(DOWN, buff=0.22)
    stu_lines.move_to(stu_p[0].get_center() + DOWN * 0.14)

    a1 = Arrow(state_p.get_right() + RIGHT * 0.05, crn_p.get_left() + LEFT * 0.05, color=GOLD, stroke_width=3.2)
    a2 = Arrow(crn_p.get_right() + RIGHT * 0.05, stu_p.get_left() + LEFT * 0.05, color=MINT, stroke_width=3.2)

    callout3 = make_callout(
        'Rollout Distillation turns slow offline Monte-Carlo search into an instant 0.2 ms PyTorch bot!',
        border_color=MINT,
    )
    self.play(
        FadeIn(state_p), FadeIn(mini_cards), FadeIn(s_note),
        Create(a1), FadeIn(crn_p), FadeIn(crn_lines, lag_ratio=0.1),
        Create(a2), FadeIn(stu_p), FadeIn(stu_lines, lag_ratio=0.1),
        FadeTransform(callout2, callout3),
        run_time=1.3,
    )
    self.wait(2.2)
