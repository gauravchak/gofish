"""Render all GoFish RL educational animations with ManimCommunity.

Usage:
  python3 -m animations.render_all --quality low    # 480p15 fast preview
  python3 -m animations.render_all --quality medium # 720p30 balanced
  python3 -m animations.render_all --quality high   # 1080p60 crisp HD

Rendered MP4 files are saved under media/videos/ (gitignored — only Python
scripts are checked into git).
"""

import argparse
import os
import subprocess
import sys

SCENES = (
    ('animations/scene_01_features.py', 'SuitInvariantFeaturesScene'),
    ('animations/scene_02_td_and_ddqn.py', 'ValueAndDDQNScene'),
    ('animations/scene_03_ppo_and_grpo.py', 'PolicyGradientAndXRayGRPOScene'),
    ('animations/scene_04_alphazero_and_ensemble.py', 'AlphaZeroAndEnsembleScene'),
    ('animations/scene_05_oco_ranking.py', 'OCORankingScene'),
)

QUALITY_FLAGS = {
    'low': '-ql',
    'medium': '-qm',
    'high': '-qh',
}


def render_all(quality='medium', scenes=None):
  flag = QUALITY_FLAGS[quality]
  repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
  env = dict(os.environ)
  env['PYTHONPATH'] = repo_root + (
      os.pathsep + env['PYTHONPATH'] if env.get('PYTHONPATH') else ''
  )

  targets = SCENES
  if scenes:
    wanted = set(scenes)
    targets = [
        (path, cls)
        for path, cls in SCENES
        if cls in wanted or os.path.basename(path) in wanted
    ]
    if not targets:
      raise SystemExit(f'No matching scenes for: {scenes}')

  for script_path, scene_cls in targets:
    print(f'\n=== Rendering {scene_cls} ({quality}) ===', flush=True)
    cmd = [sys.executable, '-m', 'manim', flag, script_path, scene_cls]
    subprocess.run(cmd, cwd=repo_root, env=env, check=True)


def main():
  parser = argparse.ArgumentParser(
      description='Render GoFish ManimCommunity RL explainer videos.'
  )
  parser.add_argument(
      '--quality',
      choices=('low', 'medium', 'high'),
      default='medium',
      help='Render quality (low=480p15, medium=720p30, high=1080p60).',
  )
  parser.add_argument(
      '--scene',
      action='append',
      default=None,
      help='Optional scene class name to render (repeatable).',
  )
  args = parser.parse_args()
  render_all(quality=args.quality, scenes=args.scene)


if __name__ == '__main__':
  main()
