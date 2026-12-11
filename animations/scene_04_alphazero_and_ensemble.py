"""Scene 4: AlphaZero-Lite, Solving the TD Value Paradox (Ensembles), & 5K Benchmark.

Visualizes:
  1. AlphaZero-Lite: 0.90*V + 0.10*P top-3 pruning -> 1-ply Expectimax +
     opponent-turn survival risk -> Policy Cross-Entropy loop (#5, 1018.1 BT-Elo).
  2. Top-5 Ensemble Council: how 5 diverse 30/34-dim RL architectures combine via
     Soft Probability Averaging to reach #1 (1031.0 BT-Elo, +3.24/100, z = +2.75)
     — beating Mode Vote (+1.92) by keeping confidence margins intact!
  3. Duplicate-Deal Luck Cancellation (65% Luck Splits vs 35% Decisive Deals) &
     the Official Two-Stage OCO & 5,000-Game Strategy Advantage Leaderboard finale.
"""

from manim import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    Arrow,
    Create,
    FadeIn,
    FadeOut,
    FadeTransform,
    Indicate,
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
    TEAL,
    VIOLET,
    WHITE,
    FeltScene,
    make_bar_row,
    make_callout,
    make_header,
    make_panel,
    make_pill,
)


class AlphaZeroAndEnsembleScene(FeltScene):
  """Explains ml/alphazero_bot.py, ml/ensemble_bot.py, and the 5K leaderboard."""

  def construct(self):
    header = make_header(
        'AlphaZero-Lite, Ensembles & The 5,000-Game Leaderboard',
        'Why Neural Search & A Council of 5 Diverse RL Bots Crown #1',
    )
    self.play(FadeIn(header, shift=DOWN * 0.2), run_time=0.9)

    # --- ACT 1: AlphaZero-Lite (Search + Neural Intuition) ---
    b1 = make_panel(3.5, 3.2, title='1. Prune to Top-3', border_color=SKY)
    b1.move_to([-4.55, 0.25, 0])
    b1_txt = VGroup(
        Text('Score 7 discards:', font=FONT_MAIN, font_size=16, color=WHITE),
        Text('0.90·V(s) + 0.10·P(a|s)', font=FONT_MONO, font_size=14, weight='BOLD', color=SKY),
        Text('Expand only top-3', font=FONT_MAIN, font_size=16, color=ICE),
        Text('candidates (~3 ms)', font=FONT_MONO, font_size=15, color=GOLD),
    ).arrange(DOWN, buff=0.2)
    b1_txt.move_to(b1[0].get_center() + DOWN * 0.14)

    b2 = make_panel(4.1, 3.2, title='2. 1-Ply Expectimax', border_color=GOLD)
    b2.move_to([0.0, 0.25, 0])
    b2_txt = VGroup(
        Text('• Check ALL exact 1-turn wins', font=FONT_MAIN, font_size=15, color=MINT),
        Text('• Sample 12 unseen draws', font=FONT_MAIN, font_size=15, color=WHITE),
        Text('• Score leaves with V(s)', font=FONT_MAIN, font_size=15, color=ICE),
        Text('+ defense_delta (imm − base)', font=FONT_MONO, font_size=13, weight='BOLD', color=GOLD),
    ).arrange(DOWN, aligned_edge=LEFT, buff=0.2)
    b2_txt.move_to(b2[0].get_center() + DOWN * 0.14)

    b3 = make_panel(3.5, 3.2, title='3. Self-Play Loop', border_color=MINT)
    b3.move_to([4.55, 0.25, 0])
    b3_txt = VGroup(
        Text('Policy → CE(π_search)', font=FONT_MONO, font_size=14, color=MINT),
        Text('Value → true outcomes', font=FONT_MONO, font_size=14, color=SKY),
        Text('(never biased lookahead!)', font=FONT_MAIN, font_size=14, color=ICE),
        make_pill('#5: 1018.1 BT-Elo', fill_color=TEAL, font_size=15),
    ).arrange(DOWN, buff=0.2)
    b3_txt.move_to(b3[0].get_center() + DOWN * 0.14)

    arr12 = Arrow(b1.get_right() + RIGHT * 0.05, b2.get_left() + LEFT * 0.05, color=GOLD, stroke_width=3.2)
    arr23 = Arrow(b2.get_right() + RIGHT * 0.05, b3.get_left() + LEFT * 0.05, color=MINT, stroke_width=3.2)

    callout1 = make_callout(
        'AlphaZero-Lite (+opp-turn risk) beats Tree 2-Level (1018.1 vs 1016.0 BT-Elo) while running 5.4× faster!',
        border_color=GOLD,
    )
    self.play(
        FadeIn(b1), FadeIn(b1_txt),
        Create(arr12), FadeIn(b2), FadeIn(b2_txt),
        Create(arr23), FadeIn(b3), FadeIn(b3_txt),
        FadeIn(callout1),
        run_time=1.3,
    )
    self.wait(1.8)

    # --- ACT 2: Solving the TD Value Paradox (Soft Prob vs Mode Vote) ---
    self.play(
        FadeOut(VGroup(b1, b1_txt, arr12, b2, b2_txt, arr23, b3, b3_txt)),
        run_time=0.6,
    )

    council_p = make_panel(7.4, 4.1, title='Council of 5 Diverse RL Bots (Discard: 2♠ vs 8♦)', border_color=GOLD)
    council_p.move_to([-2.65, 0.25, 0])

    # Illustrative example showing WHY Soft Prob (+3.24) beats Mode Vote (+1.92)
    rows = VGroup(
        Text('Double DQN (+2.08): 2♠ 82% | 8♦ 18%  → Strong 2♠', font=FONT_MONO, font_size=14, color=MINT),
        Text('PPO        (+2.60): 2♠ 76% | 8♦ 24%  → Strong 2♠', font=FONT_MONO, font_size=14, color=SKY),
        Text('TD Value   (+1.44): 2♠ 47% | 8♦ 53%  → Coin flip 8♦', font=FONT_MONO, font_size=14, color=ICE),
        Text('X-Ray GRPO (+0.84): 2♠ 48% | 8♦ 52%  → Coin flip 8♦', font=FONT_MONO, font_size=14, color=ICE),
        Text('Distilled  (+0.20): 2♠ 49% | 8♦ 51%  → Coin flip 8♦', font=FONT_MONO, font_size=14, color=ICE),
    ).arrange(DOWN, aligned_edge=LEFT, buff=0.26)
    if rows.width > 6.85:
      rows.scale_to_fit_width(6.85)
    rows.move_to(council_p[0].get_center() + DOWN * 0.18)

    comp_p = make_panel(4.8, 4.1, title='Soft Prob vs Mode Vote', border_color=MINT)
    comp_p.move_to([3.85, 0.25, 0])

    soft_blk = VGroup(
        make_pill('Soft Prob (#1: +3.24/100)', fill_color=TEAL, font_size=16),
        Text('Avg 2♠ = 60%  vs  8♦ = 40%', font=FONT_MONO, font_size=15, weight='BOLD', color=MINT),
        Text('Keeps confidence margins!', font=FONT_MAIN, font_size=15, color=WHITE),
    ).arrange(DOWN, buff=0.12)

    vote_blk = VGroup(
        make_pill('Mode Vote (#3: +1.92/100)', fill_color='#457b9d', font_size=16),
        Text('Votes: 2♠ (2)  vs  8♦ (3)', font=FONT_MONO, font_size=15, color=GOLD),
        Text('Discards confidence info', font=FONT_MAIN, font_size=15, color=ICE),
    ).arrange(DOWN, buff=0.12)

    comp_body = VGroup(soft_blk, vote_blk).arrange(DOWN, buff=0.4)
    comp_body.move_to(comp_p[0].get_center() + DOWN * 0.14)

    callout2 = make_callout(
        'Top-5 Soft Averaging beats every individual bot (+3.24/100, z=+2.75) by keeping confidence margins!',
        border_color=MINT,
    )
    self.play(
        FadeIn(council_p), FadeIn(rows, lag_ratio=0.14),
        FadeIn(comp_p), FadeIn(comp_body, lag_ratio=0.14),
        FadeTransform(callout1, callout2),
        run_time=1.3,
    )
    self.play(Indicate(soft_blk, color=GOLD, scale_factor=1.06), run_time=0.8)
    self.wait(1.7)

    # --- ACT 3: Duplicate-Deal Luck Splits + Official 5,000-Game Leaderboard ---
    self.play(FadeOut(VGroup(council_p, rows, comp_p, comp_body)), run_time=0.6)

    # Left: Duplicate Deal Split explainer (67% luck splits vs 33% decisive skill)
    dup_p = make_panel(4.5, 4.2, title='Why Duplicate Deals?', border_color=SKY)
    dup_p.move_to([-4.3, 0.25, 0])
    dup_lines = VGroup(
        Text('2,500 mirror pairs = 5,000 games', font=FONT_MONO, font_size=13, color=GOLD),
        Text('Same shuffled deck, seats swapped:', font=FONT_MAIN, font_size=15, color=WHITE),
        make_pill('65% Luck Splits (1–1)', fill_color='#4b5c56', font_size=15),
        Text('Cards decided both seats', font=FONT_MAIN, font_size=14, color=ICE),
        make_pill('35% Decisive Skill (2–0 / 0–2)', fill_color=TEAL, font_size=15),
        Text('Soft Ensemble: 474–393 (54.7%)', font=FONT_MONO, font_size=14, weight='BOLD', color=MINT),
        Text('McNemar z = +2.75 (p < 0.006!)', font=FONT_MONO, font_size=14, weight='BOLD', color=GOLD),
    ).arrange(DOWN, buff=0.16)
    dup_lines.move_to(dup_p[0].get_center() + DOWN * 0.14)

    # Right: Official Two-Stage OCO & 5,000-Game Advantage Leaderboard (real JSON!)
    lb_p = make_panel(7.8, 4.2, title='Official 5,000-Game Excess Advantage / 100 Deals', border_color=GOLD)
    lb_p.move_to([2.3, 0.25, 0])

    # Real numbers from models/advantage_leaderboard.json (30/34-dim 100K run)
    entries = [
        ('#1 Soft Ensemble', 3.24, '+3.24  z=+2.75', MINT),
        ('#2 Double DQN', 2.08, '+2.08  61%Nash', TEAL),
        ('#3 Mode Ensemble', 1.92, '+1.92  23%Nash', SKY),
        ('#4 PPO Gradient', 2.60, '+2.60  z=+2.19', VIOLET),
        ('#5 AlphaZero-Lite', 1.20, '+1.20  1018Elo', GOLD),
        ('#6 Tree 2-Level', 1.44, '+1.44  1016Elo', ICE),
        ('#7 TD Value', 1.44, '+1.44  1012Elo', ICE),
    ]
    lb_rows = VGroup(*[
        make_bar_row(name, val / 3.4, tag, bar_color=col, max_bar_w=2.55, label_w=2.15)
        for name, val, tag, col in entries
    ]).arrange(DOWN, aligned_edge=LEFT, buff=0.17)
    lb_rows.move_to(lb_p[0].get_center() + DOWN * 0.16)

    callout3 = make_callout(
        'Explore live matchups & Ask-a-Bot rankings anytime at http://localhost:7171/league!',
        border_color=GOLD,
    )
    self.play(
        FadeIn(dup_p), FadeIn(dup_lines, lag_ratio=0.08),
        FadeIn(lb_p), FadeIn(lb_rows, lag_ratio=0.1),
        FadeTransform(callout2, callout3),
        run_time=1.4,
    )
    self.play(Indicate(lb_rows[0], color=GOLD, scale_factor=1.05), run_time=0.9)
    self.wait(2.4)
