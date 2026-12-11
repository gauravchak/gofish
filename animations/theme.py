"""Shared Family Rummy visual theme and reusable Manim components.

Uses ManimCommunity's Pango Text (no LaTeX required) and matches the web app's
felt-green, gold, teal, and coral palette.
"""

from manim import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    Circle,
    Line,
    RoundedRectangle,
    Scene,
    Text,
    VGroup,
)

# Family Rummy felt-table palette (matches templates/index.html & league.html)
BG_FELT = '#13382d'
PANEL_DARK = '#0d261f'
PANEL_BORDER = '#3e7a68'
GOLD = '#ffd166'
TEAL = '#2a9d8f'
MINT = '#80ed99'
ICE = '#a8dadc'
CORAL = '#e76f51'
CRIMSON = '#d90429'
ROSE = '#ff8fa3'
SKY = '#4cc9f0'
VIOLET = '#c77dff'
WHITE = '#ffffff'
SLATE = '#2b2d42'
CARD_WHITE = '#fbfcf8'
CARD_BLACK = '#161a1d'

FONT_MAIN = 'Helvetica Neue'
FONT_MONO = 'Menlo'


class FeltScene(Scene):
  """Base Scene with Family Rummy dark felt background and safe-margin helpers."""

  def setup(self):
    self.camera.background_color = BG_FELT


def make_header(title_str, subtitle_str=''):
  """Top title banner safely positioned within Manim's 14.22 x 8.0 frame."""
  title = Text(
      title_str, font=FONT_MAIN, font_size=34, weight='BOLD', color=GOLD
  )
  if subtitle_str:
    sub = Text(subtitle_str, font=FONT_MAIN, font_size=20, color=ICE)
    grp = VGroup(title, sub).arrange(DOWN, buff=0.14)
  else:
    grp = VGroup(title)
  grp.to_edge(UP, buff=0.35)
  return grp


def make_card(label, width=0.96, height=1.34, face_down=False, border_color=None):
  """Creates a crisp playing card mobject (e.g. '9♥', 'Q♠', or face-down deck)."""
  is_red = ('♥' in label) or ('♦' in label)
  if face_down:
    rect = RoundedRectangle(
        width=width,
        height=height,
        corner_radius=0.12,
        fill_color=SLATE,
        fill_opacity=1.0,
        stroke_color=border_color or ICE,
        stroke_width=2.5,
    )
    inner = Text(label, font=FONT_MAIN, font_size=18, weight='BOLD', color=WHITE)
    inner.move_to(rect.get_center())
    return VGroup(rect, inner)

  rect = RoundedRectangle(
      width=width,
      height=height,
      corner_radius=0.12,
      fill_color=CARD_WHITE,
      fill_opacity=1.0,
      stroke_color=border_color or '#cfd8dc',
      stroke_width=3.0 if border_color else 1.8,
  )
  txt_color = CRIMSON if is_red else CARD_BLACK
  lbl = Text(label, font=FONT_MAIN, font_size=28, weight='BOLD', color=txt_color)
  lbl.move_to(rect.get_center())
  return VGroup(rect, lbl)


def make_panel(width, height, title='', border_color=PANEL_BORDER, fill_opacity=0.88):
  """Creates a rounded info container box with an optional colored top label."""
  rect = RoundedRectangle(
      width=width,
      height=height,
      corner_radius=0.16,
      fill_color=PANEL_DARK,
      fill_opacity=fill_opacity,
      stroke_color=border_color,
      stroke_width=2.2,
  )
  if not title:
    return VGroup(rect)
  t = Text(title, font=FONT_MAIN, font_size=20, weight='BOLD', color=border_color)
  if t.width > width - 0.45:
    t.scale_to_fit_width(width - 0.45)
  t.next_to(rect.get_top(), DOWN, buff=0.16)
  return VGroup(rect, t)


def make_pill(text_str, fill_color=TEAL, text_color=WHITE, font_size=17, pad_x=0.28, pad_y=0.14):
  """Compact pill badge for features, metrics, or callout tags."""
  txt = Text(text_str, font=FONT_MAIN, font_size=font_size, weight='BOLD', color=text_color)
  bg = RoundedRectangle(
      width=txt.width + pad_x * 2,
      height=txt.height + pad_y * 2,
      corner_radius=0.16,
      fill_color=fill_color,
      fill_opacity=0.92,
      stroke_color=WHITE,
      stroke_opacity=0.22,
      stroke_width=1.2,
  )
  txt.move_to(bg.get_center())
  return VGroup(bg, txt)


def make_callout(text_str, border_color=GOLD, max_width=12.6, font_size=20):
  """Bottom takeaway banner with safe horizontal clamping."""
  txt = Text(text_str, font=FONT_MAIN, font_size=font_size, color=WHITE)
  if txt.width > max_width - 0.6:
    txt.scale_to_fit_width(max_width - 0.6)
  bg = RoundedRectangle(
      width=min(max_width, txt.width + 0.6),
      height=txt.height + 0.34,
      corner_radius=0.14,
      fill_color=PANEL_DARK,
      fill_opacity=0.94,
      stroke_color=border_color,
      stroke_width=2.2,
  )
  txt.move_to(bg.get_center())
  grp = VGroup(bg, txt)
  grp.to_edge(DOWN, buff=0.32)
  return grp


def make_mlp_diagram(layer_sizes=(5, 4, 4, 1), layer_labels=None, colors=None, width=4.4, height=2.6):
  """Draws a clean miniature neural network (CardMLP) with connecting edges."""
  colors = colors or [ICE, TEAL, TEAL, GOLD]
  n_layers = len(layer_sizes)
  xs = [
      -width / 2 + (i * width / max(n_layers - 1, 1))
      for i in range(n_layers)
  ]
  node_groups = []
  edges = VGroup()

  for li, count in enumerate(layer_sizes):
    col = VGroup()
    ys = (
        [0.0]
        if count == 1
        else [height / 2 - j * (height / (count - 1)) for j in range(count)]
    )
    for y in ys:
      c = Circle(
          radius=0.13,
          fill_color=colors[li % len(colors)],
          fill_opacity=0.92,
          stroke_color=WHITE,
          stroke_width=1.2,
      )
      c.move_to([xs[li], y, 0])
      col.add(c)
    node_groups.append(col)

  for li in range(n_layers - 1):
    for n1 in node_groups[li]:
      for n2 in node_groups[li + 1]:
        edges.add(
            Line(
                n1.get_center(),
                n2.get_center(),
                stroke_color=ICE,
                stroke_opacity=0.28,
                stroke_width=1.2,
            )
        )

  labels_grp = VGroup()
  if layer_labels:
    for li, text_str in enumerate(layer_labels):
      lbl = Text(text_str, font=FONT_MONO, font_size=15, color=ICE)
      lbl.move_to([xs[li], -height / 2 - 0.36, 0])
      labels_grp.add(lbl)

  return VGroup(edges, *node_groups, labels_grp)


def make_bar_row(label_str, frac, value_str, bar_color=TEAL, max_bar_w=3.2, label_w=2.1):
  """Creates a horizontal metric bar row with fixed-column track alignment."""
  lbl = Text(label_str, font=FONT_MAIN, font_size=18, weight='BOLD', color=WHITE)
  if lbl.width > label_w:
    lbl.scale_to_fit_width(label_w)
  lbl.move_to([0, 0, 0]).align_to([0, 0, 0], LEFT)
  track = RoundedRectangle(
      width=max_bar_w,
      height=0.28,
      corner_radius=0.1,
      fill_color='#1e3d34',
      fill_opacity=1.0,
      stroke_color=PANEL_BORDER,
      stroke_width=1.0,
  )
  track.move_to([label_w + 0.22 + max_bar_w / 2, 0, 0])
  fill_w = max(0.12, max_bar_w * max(0.0, min(1.0, frac)))
  fill = RoundedRectangle(
      width=fill_w,
      height=0.24,
      corner_radius=0.08,
      fill_color=bar_color,
      fill_opacity=0.95,
      stroke_width=0,
  )
  fill.align_to(track, LEFT).shift(RIGHT * 0.02)
  fill.set_y(track.get_y())
  val = Text(value_str, font=FONT_MONO, font_size=17, weight='BOLD', color=GOLD)
  val.next_to(track, RIGHT, buff=0.2)
  return VGroup(lbl, track, fill, val)
