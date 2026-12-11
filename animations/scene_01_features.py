"""Scene 1: Suit-Invariant Feature Engineering & CardMLP Architecture.

Explains how ml/features.py compresses a 6-card hand, live unseen outs, and
opponent memory into 30 afterstate features (+4 action deltas = 34 dims) so
tiny PyTorch MLPs learn Two-Sets-of-3 without wasting capacity on suit symmetry.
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
    SurroundingRectangle,
    Text,
    VGroup,
    Write,
)

from animations.theme import (
    CORAL,
    CRIMSON,
    FONT_MAIN,
    FONT_MONO,
    GOLD,
    ICE,
    MINT,
    PANEL_DARK,
    ROSE,
    SKY,
    TEAL,
    WHITE,
    FeltScene,
    make_callout,
    make_card,
    make_header,
    make_mlp_diagram,
    make_panel,
    make_pill,
)


class SuitInvariantFeaturesScene(FeltScene):
  """Visual tour of ml/features.py (30 afterstate / 34 action dims) -> CardMLP."""

  def construct(self):
    # --- ACT 1: Title & Why Suit Symmetry Matters ---
    header = make_header(
        'How GoFish RL Bots See Your Hand',
        'From 52 Raw Cards  →  30 Suit-Invariant & 3P/4P Features (+4 Action = 34 dims)',
    )
    self.play(FadeIn(header, shift=DOWN * 0.2), run_time=0.9)

    hand_labels = ['9♥', '9♦', '9♠', '4♣', '5♣', '2♠']
    hand_cards = VGroup(*[make_card(lbl) for lbl in hand_labels]).arrange(RIGHT, buff=0.22)
    hand_cards.move_to([0, 1.05, 0])
    hand_lbl = Text('Your 6-Card Hand', font=FONT_MAIN, font_size=20, color=ICE)
    hand_lbl.next_to(hand_cards, UP, buff=0.22)

    self.play(FadeIn(hand_lbl), FadeIn(hand_cards, lag_ratio=0.12), run_time=1.0)

    # Suit symmetry demonstration below
    left_run = VGroup(make_card('4♣', 0.8, 1.12), make_card('5♣', 0.8, 1.12), make_card('6♣', 0.8, 1.12)).arrange(RIGHT, buff=0.12)
    eq_txt = Text('≡', font=FONT_MAIN, font_size=40, weight='BOLD', color=GOLD)
    right_run = VGroup(make_card('4♥', 0.8, 1.12), make_card('5♥', 0.8, 1.12), make_card('6♥', 0.8, 1.12)).arrange(RIGHT, buff=0.12)
    sym_grp = VGroup(left_run, eq_txt, right_run).arrange(RIGHT, buff=0.35)
    sym_grp.move_to([0, -1.0, 0])

    callout1 = make_callout(
        'Suits are symmetric: 52 raw card IDs force a neural net to re-learn every rule 4×!',
        border_color=GOLD,
    )
    self.play(FadeIn(sym_grp, shift=UP * 0.2), FadeIn(callout1), run_time=0.9)
    self.wait(1.6)

    # --- ACT 2: 10-Way Partition & Live Unseen Outs ---
    self.play(FadeOut(sym_grp), FadeOut(hand_lbl), run_time=0.5)

    g1 = VGroup(hand_cards[0], hand_cards[1], hand_cards[2])
    g2 = VGroup(hand_cards[3], hand_cards[4], hand_cards[5])
    self.play(
        g1.animate.arrange(RIGHT, buff=0.18).move_to([-3.2, 1.0, 0]),
        g2.animate.arrange(RIGHT, buff=0.18).move_to([3.0, 1.0, 0]),
        run_time=0.8,
    )

    g1_box = SurroundingRectangle(g1, color=MINT, corner_radius=0.14, buff=0.16, stroke_width=2.5)
    g2_box = SurroundingRectangle(g2, color=GOLD, corner_radius=0.14, buff=0.16, stroke_width=2.5)
    g1_tag = make_pill('Complete Set (0 away)', fill_color=TEAL, font_size=16)
    g1_tag.next_to(g1_box, DOWN, buff=0.18)
    g2_tag = make_pill('1 Card Away (Open Run)', fill_color='#8a6914', text_color=WHITE, font_size=16)
    g2_tag.next_to(g2_box, DOWN, buff=0.18)

    part_note = Text('C(6, 3) / 2 = 10 possible 3+3 splits', font=FONT_MONO, font_size=18, color=ICE)
    part_note.move_to([0, 2.2, 0])

    self.play(
        FadeIn(part_note),
        Create(g1_box), Create(g2_box),
        FadeIn(g1_tag), FadeIn(g2_tag),
        run_time=0.9,
    )

    # Show live vs dead outs for 4♣-5♣
    out_live = make_card('3♣', 0.78, 1.08, border_color=MINT)
    live_lbl = Text('Live in Deck ✓', font=FONT_MAIN, font_size=16, weight='BOLD', color=MINT)
    live_col = VGroup(out_live, live_lbl).arrange(DOWN, buff=0.1)

    out_dead = make_card('6♣', 0.78, 1.08, border_color=ROSE)
    out_dead.set_opacity(0.45)
    dead_lbl = Text('Buried Discard ✗', font=FONT_MAIN, font_size=16, weight='BOLD', color=ROSE)
    dead_col = VGroup(out_dead, dead_lbl).arrange(DOWN, buff=0.1)

    outs_row = VGroup(live_col, dead_col).arrange(RIGHT, buff=0.75)
    outs_row.move_to([2.9, -1.45, 0])

    stat_box = make_panel(4.8, 1.65, title='Extracted Hand Counts', border_color=TEAL)
    stat_box.move_to([-3.0, -1.45, 0])
    stat_lines = VGroup(
        Text('complete_sets = 1 / 2', font=FONT_MONO, font_size=16, color=MINT),
        Text('win_outs (unseen) = 1  (3♣ only!)', font=FONT_MONO, font_size=16, color=GOLD),
        Text('is_ready_hand = 1.0', font=FONT_MONO, font_size=16, color=ICE),
    ).arrange(DOWN, aligned_edge=LEFT, buff=0.12)
    stat_lines.move_to(stat_box[0].get_center() + DOWN * 0.16)

    callout2 = make_callout(
        'Live card counting checks all 100 valid sets & excludes buried discards from outs.',
        border_color=MINT,
    )
    self.play(
        FadeIn(outs_row, shift=UP * 0.2),
        FadeIn(stat_box), FadeIn(stat_lines),
        FadeTransform(callout1, callout2),
        run_time=1.0,
    )
    self.wait(2.0)

    # --- ACT 3: Opponent Memory & Exact Defense ---
    self.play(
        FadeOut(VGroup(hand_cards, g1_box, g2_box, g1_tag, g2_tag, part_note, outs_row, stat_box, stat_lines)),
        run_time=0.6,
    )

    opp_panel = make_panel(5.6, 3.6, title='Next Opponent Public Picks (Shown)', border_color=CORAL)
    opp_panel.move_to([-3.3, 0.2, 0])
    opp_cards = VGroup(make_card('7♥', 0.9, 1.25), make_card('7♦', 0.9, 1.25)).arrange(RIGHT, buff=0.25)
    opp_cards.move_to(opp_panel[0].get_center() + UP * 0.25)
    opp_note = Text('opp_shown_pair_synergy = 1\n(Needs 7♣ or 7♠ for 7-7-7!)', font=FONT_MAIN, font_size=17, color=ROSE)
    opp_note.next_to(opp_cards, DOWN, buff=0.28)

    dec_panel = make_panel(5.8, 3.6, title='Your Discard Defense Check', border_color=GOLD)
    dec_panel.move_to([3.3, 0.2, 0])

    bad_card = make_card('7♣', 0.78, 1.08, border_color=CRIMSON)
    bad_txt = VGroup(
        Text('Discard 7♣  →  DANGER!', font=FONT_MAIN, font_size=18, weight='BOLD', color=ROSE),
        Text('opp_danger_exact = 1.0  |  safe = 0.0', font=FONT_MONO, font_size=14, color=ICE),
    ).arrange(DOWN, aligned_edge=LEFT, buff=0.06)
    bad_row = VGroup(bad_card, bad_txt).arrange(RIGHT, buff=0.25)

    good_card = make_card('2♠', 0.78, 1.08, border_color=MINT)
    good_txt = VGroup(
        Text('Discard 2♠  →  SAFE ✓', font=FONT_MAIN, font_size=18, weight='BOLD', color=MINT),
        Text('opp_danger_exact = 0.0  |  safe = 1.0', font=FONT_MONO, font_size=14, color=ICE),
    ).arrange(DOWN, aligned_edge=LEFT, buff=0.06)
    good_row = VGroup(good_card, good_txt).arrange(RIGHT, buff=0.25)

    dec_rows = VGroup(bad_row, good_row).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
    dec_rows.move_to(dec_panel[0].get_center() + DOWN * 0.12)

    callout3 = make_callout(
        'Strictly fair memory: bots track ONLY public Shown picks — never hidden hands!',
        border_color=CORAL,
    )
    self.play(
        FadeIn(opp_panel), FadeIn(opp_cards), FadeIn(opp_note),
        FadeIn(dec_panel), FadeIn(dec_rows),
        FadeTransform(callout2, callout3),
        run_time=1.0,
    )
    self.play(Indicate(bad_card, color=CRIMSON, scale_factor=1.12), run_time=0.7)
    self.play(Indicate(good_card, color=MINT, scale_factor=1.12), run_time=0.7)
    self.wait(1.4)

    # --- ACT 4: Full 30 / 34-Dim Feature Vector -> CardMLP ---
    self.play(
        FadeOut(VGroup(opp_panel, opp_cards, opp_note, dec_panel, dec_rows)),
        run_time=0.6,
    )

    f_groups = VGroup(
        make_pill('Hand Structure & Centrality (14 dims)', fill_color=TEAL, font_size=16),
        make_pill('Live Outs & Ready Hand (7 dims)', fill_color='#21766b', font_size=16),
        make_pill('Opponent Defense & 3P/4P Table (9 dims)', fill_color=CORAL, font_size=16),
        make_pill('+ Action Deltas: DRAW / DISCARD (+4 dims)', fill_color='#457b9d', font_size=16),
    ).arrange(DOWN, aligned_edge=LEFT, buff=0.26)
    f_groups.move_to([-3.65, 0.2, 0])

    mlp = make_mlp_diagram(
        layer_sizes=(6, 5, 5, 1),
        layer_labels=['30 / 34', '64 (Tanh)', '64 (Tanh)', '1'],
        colors=[SKY, TEAL, TEAL, GOLD],
        width=4.2,
        height=2.9,
    )
    mlp.move_to([2.6, 0.3, 0])

    arrow = Arrow(
        f_groups.get_right() + RIGHT * 0.15,
        mlp.get_left() + LEFT * 0.15,
        color=GOLD,
        buff=0.05,
        stroke_width=4,
    )
    mlp_title = Text('CardMLP (PyTorch)', font=FONT_MAIN, font_size=22, weight='BOLD', color=GOLD)
    mlp_title.next_to(mlp, UP, buff=0.25)

    out_desc = Text('V(s) / Q(s,a) / logit', font=FONT_MONO, font_size=15, color=GOLD)
    out_desc.next_to(mlp, RIGHT, buff=0.18).shift(UP * 0.25)
    if out_desc.get_right()[0] > 6.8:
      out_desc.next_to(mlp_title, RIGHT, buff=0.2)

    callout4 = make_callout(
        'Every RL bot shares this compact 30/34-dim encoder — fast 0.2 ms inference & 100K-game 2P/3P/4P learning!',
        border_color=GOLD,
    )
    self.play(
        FadeIn(f_groups, lag_ratio=0.12),
        Create(arrow),
        FadeIn(mlp_title), FadeIn(mlp),
        FadeTransform(callout3, callout4),
        run_time=1.2,
    )
    self.wait(2.2)
