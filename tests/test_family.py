"""Unit tests for local family.json player profiles and Elo rating calculations."""

import json
import os
import tempfile
import unittest

from game import FamilyStore, GameEngine, expected_score


class TestFamilyStoreAndElo(unittest.TestCase):

  def test_expected_score_symmetry(self):
    self.assertAlmostEqual(expected_score(1000, 1000), 0.5)
    self.assertAlmostEqual(
        expected_score(1200, 1000) + expected_score(1000, 1200), 1.0
    )
    self.assertGreater(expected_score(1200, 1000), 0.75)

  def test_case_insensitive_name_resolution_and_persistence(self):
    with tempfile.TemporaryDirectory() as tmpdir:
      path = os.path.join(tmpdir, 'family.json')
      store = FamilyStore(path)
      self.assertEqual(store.ensure_player('Alice', 'human'), 'Alice')
      self.assertEqual(store.ensure_player('  alice ', 'human'), 'Alice')
      self.assertEqual(store.ensure_player('Tree Bot (1-Level)', 'bot:tree_1ply'), 'Tree Bot (1-Level)')

      # Only human players appear in the lobby name dropdown.
      self.assertEqual(store.list_human_names(), ['Alice'])

      # Reloading from disk preserves saved profiles.
      reloaded = FamilyStore(path)
      self.assertEqual(reloaded.list_human_names(), ['Alice'])
      self.assertEqual(len(reloaded.leaderboard()), 2)

  def test_two_player_elo_update_is_exact_and_zero_sum(self):
    with tempfile.TemporaryDirectory() as tmpdir:
      path = os.path.join(tmpdir, 'family.json')
      store = FamilyStore(path, initial_elo=1000.0, k_factor=32.0)

      deltas = store.record_match(
          'g1',
          [
              {'name': 'Alice', 'type': 'human'},
              {'name': 'Bob', 'type': 'human'},
          ],
          winner_idx=0,
      )
      self.assertEqual(deltas['Alice'], 16.0)
      self.assertEqual(deltas['Bob'], -16.0)
      self.assertEqual(store.data['players']['Alice']['elo'], 1016.0)
      self.assertEqual(store.data['players']['Bob']['elo'], 984.0)
      self.assertEqual(store.data['players']['Alice']['wins'], 1)
      self.assertEqual(store.data['players']['Bob']['losses'], 1)

      # Upset: lower-rated Bob beating Alice earns more than 16 points!
      deltas2 = store.record_match(
          'g2',
          [
              {'name': 'Alice', 'type': 'human'},
              {'name': 'Bob', 'type': 'human'},
          ],
          winner_idx=1,
      )
      self.assertGreater(deltas2['Bob'], 16.0)
      self.assertAlmostEqual(deltas2['Alice'] + deltas2['Bob'], 0.0, places=5)

  def test_multiplayer_elo_and_draw_are_zero_sum(self):
    with tempfile.TemporaryDirectory() as tmpdir:
      path = os.path.join(tmpdir, 'family.json')
      store = FamilyStore(path, initial_elo=1000.0, k_factor=32.0)

      # 3-player game: equal ratings -> winner +16, each of 2 losers -8.
      deltas = store.record_match(
          'g3',
          [
              {'name': 'Alice', 'type': 'human'},
              {'name': 'Bob', 'type': 'human'},
              {'name': 'Charlie', 'type': 'human'},
          ],
          winner_idx=0,
      )
      self.assertEqual(deltas['Alice'], 16.0)
      self.assertEqual(deltas['Bob'], -8.0)
      self.assertEqual(deltas['Charlie'], -8.0)
      self.assertAlmostEqual(sum(deltas.values()), 0.0, places=5)

      # Draw game preserves total Elo and increments draw counts.
      draw_deltas = store.record_match(
          'g4',
          [
              {'name': 'Alice', 'type': 'human'},
              {'name': 'Bob', 'type': 'human'},
              {'name': 'Charlie', 'type': 'human'},
          ],
          winner_idx=None,
      )
      self.assertAlmostEqual(sum(draw_deltas.values()), 0.0, places=5)
      self.assertEqual(store.data['players']['Alice']['draws'], 1)
      self.assertEqual(store.data['players']['Bob']['draws'], 1)
      self.assertEqual(store.data['players']['Charlie']['draws'], 1)

  def test_engine_integration_records_elo_and_blocks_duplicate_human_name(self):
    with tempfile.TemporaryDirectory() as tmpdir:
      path = os.path.join(tmpdir, 'family.json')
      store = FamilyStore(path)
      eng = GameEngine(family_store=store)

      self.assertTrue(eng.join_player('ip1', 'Alice', 'human')['ok'])
      # Another device cannot join with the exact same human name in one lobby.
      dup = eng.join_player('ip2', 'alice', 'human')
      self.assertFalse(dup['ok'])
      self.assertTrue(eng.join_player('bot:1', 'Tree Bot (1-Level)', 'bot:tree_1ply')['ok'])
      self.assertTrue(eng.start_match(seed=5))

      # Force an immediate Alice win
      eng.hands[0] = [
          [1, '♣'],
          [12, '♣'],
          [13, '♣'],
          [9, '♥'],
          [9, '♦'],
          [2, '♠'],
      ]
      eng.shown = [[9, '♠']]
      self.assertTrue(eng.draw(0, 'S')['ok'])
      self.assertTrue(eng.discard(0, [2, '♠'], by_index=False)['ok'])

      ui = eng.get_ui_state('ip1')
      self.assertEqual(ui['saved_human_names'], ['Alice'])
      self.assertEqual(len(ui['elo_updates']), 2)
      self.assertEqual(ui['elo_updates'][0]['name'], 'Alice')
      self.assertEqual(ui['elo_updates'][0]['delta'], 16.0)
      self.assertEqual(ui['players'][0]['elo'], 1016.0)
      self.assertEqual(ui['players'][1]['elo'], 984.0)

      # Verify JSON file on disk is valid and matches
      with open(path, 'r', encoding='utf-8') as f:
        saved = json.load(f)
      self.assertEqual(saved['players']['Alice']['elo'], 1016.0)
      self.assertEqual(saved['players']['Tree Bot (1-Level)']['elo'], 984.0)

  def test_luck_adjusted_skill_elo_is_zero_sum_and_idempotent(self):
    with tempfile.TemporaryDirectory() as tmpdir:
      store = FamilyStore(os.path.join(tmpdir, 'family.json'))
      p2 = [
          {'name': 'Alice', 'type': 'human'},
          {'name': 'Bob', 'type': 'human'},
      ]
      # Alice wins despite an unlucky 20% deal -> big Skill Elo reward (> +20)!
      d_upset = store.record_deal_analysis('g_upset', p2, winner_idx=0, expected_win_probs=[0.20, 0.80])
      self.assertAlmostEqual(sum(d_upset.values()), 0.0, places=5)
      self.assertGreater(d_upset['Alice'], 22.0)

      # Re-analyzing the same game_id must be idempotent (no double-counting!)
      d_repeat = store.record_deal_analysis('g_upset', p2, winner_idx=0, expected_win_probs=[0.20, 0.80])
      self.assertEqual(d_repeat, d_upset)
      self.assertEqual(store.data['players']['Alice']['analyzed_games'], 1)

      # Winning a lucky 80% deal should earn MUCH less Skill Elo than an upset!
      store2 = FamilyStore(os.path.join(tmpdir, 'family2.json'))
      d_lucky = store2.record_deal_analysis('g_lucky', p2, winner_idx=0, expected_win_probs=[0.80, 0.20])
      self.assertAlmostEqual(sum(d_lucky.values()), 0.0, places=5)
      self.assertLess(d_lucky['Alice'], 10.0)
      self.assertGreater(d_upset['Alice'], d_lucky['Alice'])

      # 3-player Luck-Adjusted Skill Elo must also be strictly zero-sum!
      p3 = [
          {'name': 'Alice', 'type': 'human'},
          {'name': 'Bob', 'type': 'human'},
          {'name': 'Charlie', 'type': 'human'},
      ]
      d3 = store2.record_deal_analysis('g3_skill', p3, winner_idx=1, expected_win_probs=[0.60, 0.20, 0.20])
      self.assertAlmostEqual(sum(d3.values()), 0.0, places=5)
      self.assertGreater(d3['Bob'], 20.0)
      self.assertLess(d3['Alice'], d3['Charlie'])

  def test_postgame_deal_analyzer_2p_and_3p(self):
    from game.analyzer import analyze_completed_deal

    for n_players in (2, 3):
      eng = GameEngine()
      for i in range(n_players):
        eng.join_player(f'p{i}', f'Player {i+1}', 'human')
      self.assertTrue(eng.start_match(seed=77 + n_players))
      self.assertEqual(len(eng.initial_hands), n_players)
      report = analyze_completed_deal(
          players=eng.players,
          initial_hands=eng.initial_hands,
          initial_deck=eng.initial_deck,
          initial_shown=eng.initial_shown,
          winner_idx=0,
          num_shuffles=8,
          seed=123,
      )
      self.assertEqual(len(report['players']), n_players)
      self.assertAlmostEqual(sum(report['expected_win_probs']), 1.0, places=4)
      for p in report['players']:
        self.assertEqual(len(p['starting_hand']), 6)
        self.assertTrue(len(p['verdict']) > 0)

  def test_mobile_game_chat_lifecycle_and_privacy(self):
    import time
    import app as web_app

    with tempfile.TemporaryDirectory() as tmpdir:
      orig_rm = web_app.room_manager
      try:
        web_app.room_manager = web_app.RoomManager(data_dir=tmpdir)
        c1 = web_app.app.test_client()
        c2 = web_app.app.test_client()
        c_spec = web_app.app.test_client()

        # Locked clients get 401 before entering family passphrase.
        self.assertEqual(c1.get('/state').status_code, 401)

        phrase = 'Two roads diverged in a yellow wood'
        self.assertTrue(
            c1.post('/api/enter_room', json={'phrase': phrase, 'confirm_create': True})
            .get_json()['ok']
        )
        self.assertTrue(c2.post('/api/enter_room', json={'phrase': phrase}).get_json()['ok'])
        self.assertTrue(c_spec.post('/api/enter_room', json={'phrase': phrase}).get_json()['ok'])

        room_id = c1.get('/state').get_json()['room_id']
        room = web_app.room_manager.get_room(room_id)

        # Unjoined spectator cannot post to /chat.
        unjoined = c_spec.post('/chat', json={'text': 'hi'})
        self.assertEqual(unjoined.status_code, 403)
        self.assertFalse(c_spec.get('/state').get_json()['chat_can_send'])

        # Two human players join and start a game.
        self.assertTrue(c1.post('/join', json={'name': 'Maya'}).get_json()['ok'])
        self.assertTrue(c2.post('/join', json={'name': 'Leo'}).get_json()['ok'])
        self.assertTrue(c1.post('/start').get_json()['ok'])

        # Empty message rejected; valid message returned directly to sender!
        bad = c1.post('/chat', json={'text': '   \n\t  '})
        self.assertEqual(bad.status_code, 400)

        ok_msg = c1.post(
            '/chat',
            json={'text': '  Good   luck! \x07 ', 'kind': 'text'},
        )
        self.assertEqual(ok_msg.status_code, 200)
        ok_body = ok_msg.get_json()
        self.assertTrue(ok_body['ok'])
        self.assertEqual(ok_body['message']['text'], 'Good luck!')
        self.assertTrue(ok_body['message']['is_self'])

        # Rate limit blocks instant double-send; Leo can send immediately!
        spam = c1.post('/chat', json={'text': 'spam'})
        self.assertEqual(spam.status_code, 429)
        leo_react = c2.post('/chat', json={'text': '🍀 Lucky!', 'kind': 'reaction'})
        self.assertEqual(leo_react.status_code, 200)

        # ZERO SERVER STORAGE: Maya's poll receives ONLY Leo's message (pops it from RAM),
        # Leo's poll receives ONLY Maya's message (pops it from RAM), then outbox is EMPTY!
        s_maya = c1.get('/state').get_json()
        s_leo = c2.get('/state').get_json()
        self.assertTrue(s_maya['chat_can_send'])
        self.assertEqual([m['text'] for m in s_maya['chat_new_messages']], ['🍀 Lucky!'])
        self.assertEqual([m['text'] for m in s_leo['chat_new_messages']], ['Good luck!'])
        self.assertEqual(len(room.pending_chat_outbox), 0)

        # Second poll returns zero messages (zero retention on server!).
        self.assertEqual(c1.get('/state').get_json()['chat_new_messages'], [])
        self.assertEqual(c2.get('/state').get_json()['chat_new_messages'], [])

        # Expired undelivered envelopes auto-purge from RAM cleanly.
        with room.lock:
          leo_id = room.engine.players[1]['id']
          maya_id = room.engine.players[0]['id']
          room.relay_chat_locked(maya_id, 'Maya', 'ephemeral', kind='text')
          self.assertIn(leo_id, room.pending_chat_outbox)
          room.pending_chat_outbox[leo_id][0]['expires_at'] = time.monotonic() - 1.0
        self.assertEqual(c2.get('/state').get_json()['chat_new_messages'], [])
        self.assertEqual(len(room.pending_chat_outbox), 0)

        # Rematch relays divider transiently; /restart wipes any pending packets & rotates epoch.
        epoch_before = s_maya['chat_epoch']
        room.engine.winner = 'Maya'
        self.assertTrue(c1.post('/rematch').get_json()['ok'])
        after_rematch = c1.get('/state').get_json()['chat_new_messages']
        self.assertEqual(len(after_rematch), 1)
        self.assertEqual(after_rematch[0]['kind'], 'system')

        self.assertTrue(c1.post('/restart').get_json()['ok'])
        after_restart = c1.get('/state').get_json()
        self.assertEqual(after_restart['chat_new_messages'], [])
        self.assertNotEqual(after_restart['chat_epoch'], epoch_before)
        self.assertEqual(len(room.pending_chat_outbox), 0)
      finally:
        web_app.room_manager = orig_rm

  def test_bridge_skill_leaderboard_ranking_and_shrinkage(self):
    with tempfile.TemporaryDirectory() as tmpdir:
      store = FamilyStore(os.path.join(tmpdir, 'family.json'))
      p_ab = [
          {'name': 'Alice', 'type': 'human'},
          {'name': 'Charlie', 'type': 'human'},
      ]
      for i in range(4):
        store.record_deal_analysis(
            f'g_ac_{i}', p_ab, winner_idx=0, expected_win_probs=[0.25, 0.75]
        )

      p_bd = [
          {'name': 'Bob', 'type': 'human'},
          {'name': 'Dana', 'type': 'human'},
      ]
      # Bob wins 1 game as 20% underdog (+0.80 excess wins, shrunk by 4-game prior -> 16.0).
      store.record_deal_analysis(
          'g_bd_0', p_bd, winner_idx=0, expected_win_probs=[0.20, 0.80]
      )
      # Add an unanalyzed player ("Eve") to verify 0-game baseline sits at 0.0.
      store.ensure_player('Eve', 'human')

      lb = {e['name']: e for e in store.leaderboard()}
      ordered_names = [e['name'] for e in store.leaderboard()]
      self.assertEqual(ordered_names, ['Alice', 'Bob', 'Eve', 'Dana', 'Charlie'])
      self.assertEqual(lb['Alice']['excess_wins'], 3.0)
      self.assertEqual(lb['Alice']['skill_score'], 37.5)
      self.assertEqual(lb['Bob']['excess_wins'], 0.8)
      self.assertEqual(lb['Bob']['skill_score'], 16.0)
      self.assertEqual(lb['Eve']['skill_score'], 0.0)
      self.assertLess(lb['Charlie']['skill_score'], 0.0)

  def test_auto_deal_analysis_populates_state_after_game_over(self):
    import time
    import app as web_app

    with tempfile.TemporaryDirectory() as tmpdir:
      orig_rm = web_app.room_manager
      try:
        web_app.room_manager = web_app.RoomManager(data_dir=tmpdir)
        c1 = web_app.app.test_client()
        c2 = web_app.app.test_client()
        phrase = 'And sorry I could not travel both'
        self.assertTrue(
            c1.post('/api/enter_room', json={'phrase': phrase, 'confirm_create': True})
            .get_json()['ok']
        )
        self.assertTrue(c2.post('/api/enter_room', json={'phrase': phrase}).get_json()['ok'])
        self.assertTrue(c1.post('/join', json={'name': 'Maya'}).get_json()['ok'])
        self.assertTrue(c2.post('/join', json={'name': 'Leo'}).get_json()['ok'])
        self.assertTrue(c1.post('/start').get_json()['ok'])

        room_id = c1.get('/state').get_json()['room_id']
        room = web_app.room_manager.get_room(room_id)
        with room.lock:
          room.engine.winner = 'Maya'
          room.engine.winner_idx = 0
        web_app.schedule_deal_analysis_if_needed(room)

        deadline = time.monotonic() + 8.0
        state = None
        while time.monotonic() < deadline:
          state = c1.get('/state').get_json()
          if state.get('deal_analysis') is not None:
            break
          time.sleep(0.05)

        self.assertIsNotNone(state['deal_analysis'])
        self.assertEqual(state['deal_analysis']['game_id'], room.engine.game_id)
        self.assertEqual(len(state['recent_games']), 1)
        self.assertEqual(state['recent_games'][0]['game_id'], room.engine.game_id)
        # Ensure bots are excluded from the family's /state leaderboard.
        room.family_store.ensure_player('Heuristic Bot', 'bot:heuristic')
        state_with_bot = c1.get('/state').get_json()
        self.assertTrue(all(not e['is_bot'] for e in state_with_bot['leaderboard']))
        lb = {e['name']: e for e in state['leaderboard']}
        self.assertEqual(lb['Maya']['analyzed_games'], 1)
        self.assertEqual(lb['Leo']['analyzed_games'], 1)
        self.assertAlmostEqual(
            lb['Maya']['excess_wins'] + lb['Leo']['excess_wins'], 0.0, places=2
        )
      finally:
        web_app.room_manager = orig_rm

  def test_encrypted_family_store_and_room_isolation(self):
    from game.crypto_store import (
        EncryptedFamilyStore,
        derive_room_credentials,
        room_file_path,
        validate_passphrase,
    )
    import app as web_app

    self.assertFalse(validate_passphrase('too short')[0])
    self.assertFalse(validate_passphrase('a' * 25)[0])
    self.assertTrue(validate_passphrase('Two roads diverged in a yellow wood')[0])

    with tempfile.TemporaryDirectory() as tmpdir:
      pepper = b'test-pepper-0123456789abcdef0123'
      rid, key = derive_room_credentials('Two roads diverged in a yellow wood', pepper)
      store = EncryptedFamilyStore(tmpdir, rid, key)
      store.ensure_player('SecretGrandma', 'human')

      enc_path = room_file_path(tmpdir, rid)
      with open(enc_path, 'rb') as f:
        raw_bytes = f.read()
      self.assertNotIn(b'SecretGrandma', raw_bytes)

      # Reload with right key succeeds; wrong key fails!
      reloaded = EncryptedFamilyStore(tmpdir, rid, key)
      self.assertIn('SecretGrandma', reloaded.list_human_names())
      wrong_key = bytes([b ^ 0xFF for b in key])
      with self.assertRaises(ValueError):
        EncryptedFamilyStore(tmpdir, rid, wrong_key)

      # RoomManager isolates two families, requires confirm_create, and evicts idle rooms.
      rm = web_app.RoomManager(data_dir=tmpdir, pepper=pepper)
      res_unconfirmed = rm.enter_room('Shall I compare thee to a summer day', confirm_create=False)
      self.assertFalse(res_unconfirmed['ok'])
      self.assertTrue(res_unconfirmed['needs_confirm'])

      r1 = rm.enter_room('Two roads diverged in a yellow wood', confirm_create=True)['room']
      r2 = rm.enter_room('Shall I compare thee to a summer day', confirm_create=True)['room']
      self.assertNotEqual(r1.room_id, r2.room_id)
      r1.engine.join_player('d1', 'Alice', 'human')
      self.assertEqual(r2.engine.players, [])

      # Idle eviction drops room from RAM and wipes key.
      r1.last_active_at -= 4000.0
      evicted = rm.evict_idle_rooms(max_idle_s=1800.0)
      self.assertEqual(evicted, 1)
      self.assertIsNone(rm.get_room(r1.room_id))
      self.assertIsNone(r1.family_store._enc_key)

  def test_phone_a_friend_only_on_active_player_turn(self):
    import app as web_app

    with tempfile.TemporaryDirectory() as tmpdir:
      orig_rm = web_app.room_manager
      try:
        web_app.room_manager = web_app.RoomManager(data_dir=tmpdir)
        c1 = web_app.app.test_client()
        c2 = web_app.app.test_client()
        c_spec = web_app.app.test_client()
        phrase = 'Two roads diverged in a yellow wood'
        self.assertTrue(
            c1.post('/api/enter_room', json={'phrase': phrase, 'confirm_create': True})
            .get_json()['ok']
        )
        self.assertTrue(c2.post('/api/enter_room', json={'phrase': phrase}).get_json()['ok'])
        self.assertTrue(c_spec.post('/api/enter_room', json={'phrase': phrase}).get_json()['ok'])

        # Blocked before game starts.
        self.assertEqual(c1.post('/api/phone_a_friend', json={'bot_key': 'heuristic'}).status_code, 400)

        self.assertTrue(c1.post('/join', json={'name': 'Alice'}).get_json()['ok'])
        self.assertTrue(c2.post('/join', json={'name': 'Bob'}).get_json()['ok'])
        self.assertTrue(c1.post('/start').get_json()['ok'])

        # Blocked for non-turn player and spectator.
        self.assertEqual(c2.post('/api/phone_a_friend', json={'bot_key': 'heuristic'}).status_code, 403)
        self.assertEqual(c_spec.post('/api/phone_a_friend', json={'bot_key': 'heuristic'}).status_code, 403)

        # Allowed on Alice's DRAW turn.
        draw_advice = c1.post('/api/phone_a_friend', json={'bot_key': 'heuristic'}).get_json()
        self.assertTrue(draw_advice['ok'])
        self.assertEqual(draw_advice['phase'], 'DRAW')
        self.assertIn(draw_advice['draw_choice'], ('T', 'S'))

        # Draw hidden -> allowed on Alice's DISCARD turn with discard_ranking!
        self.assertTrue(c1.post('/draw', json={'source': 'T'}).get_json()['ok'])
        disc_advice = c1.post('/api/phone_a_friend', json={'bot_key': 'heuristic'}).get_json()
        self.assertTrue(disc_advice['ok'])
        self.assertEqual(disc_advice['phase'], 'DISCARD')
        self.assertEqual(len(disc_advice['discard_ranking']), 7)
      finally:
        web_app.room_manager = orig_rm

  def test_passphrase_normalization_aad_swap_and_reload_after_eviction(self):
    import shutil
    from game.crypto_store import (
        EncryptedFamilyStore,
        derive_room_credentials,
        room_file_path,
    )
    import app as web_app

    with tempfile.TemporaryDirectory() as tmpdir:
      pepper = b'test-pepper-0123456789abcdef0123'
      rid_a, key_a = derive_room_credentials('Two roads diverged in a yellow wood', pepper)
      rid_norm, _ = derive_room_credentials('  Two   roads  diverged in a yellow wood  ', pepper)
      self.assertEqual(rid_a, rid_norm)

      # AAD binding prevents swapping Family A's encrypted file into Family B's slot.
      store_a = EncryptedFamilyStore(tmpdir, rid_a, key_a)
      store_a.ensure_player('Alice', 'human')
      rid_b, key_b = derive_room_credentials('Shall I compare thee to a summer day', pepper)
      shutil.copyfile(room_file_path(tmpdir, rid_a), room_file_path(tmpdir, rid_b))
      with self.assertRaises(ValueError):
        EncryptedFamilyStore(tmpdir, rid_b, key_b)

      # Evicting an idle room wipes RAM, and re-entering the same phrase reloads disk state.
      orig_rm = web_app.room_manager
      try:
        web_app.room_manager = web_app.RoomManager(data_dir=tmpdir, pepper=pepper)
        c1 = web_app.app.test_client()
        phrase = 'I wandered lonely as a cloud'
        self.assertTrue(
            c1.post('/api/enter_room', json={'phrase': phrase, 'confirm_create': True})
            .get_json()['ok']
        )
        room_id = c1.get('/state').get_json()['room_id']
        room = web_app.room_manager.get_room(room_id)
        room.family_store.record_deal_analysis(
            'g_evict',
            [{'name': 'Alice', 'type': 'human'}, {'name': 'Bob', 'type': 'human'}],
            winner_idx=0,
            expected_win_probs=[0.25, 0.75],
        )
        room.family_store.record_deal_report({
            'game_id': 'g_evict',
            'winner': 'Alice',
            'played_at': 'Nov 29, 08:00',
            'headline': 'Alice beat the odds',
            'num_shuffles': 24,
            'panel_size': 3,
            'starting_shown': '7♥',
            'players': [],
            'panel_results': [],
        })

        room.last_active_at -= 5000.0
        self.assertEqual(web_app.room_manager.evict_idle_rooms(max_idle_s=1800.0), 1)
        self.assertIsNone(web_app.room_manager.get_room(room_id))

        # Re-enter with extra whitespace -> reloads same encrypted room from disk!
        c2 = web_app.app.test_client()
        self.assertTrue(
            c2.post('/api/enter_room', json={'phrase': '  I   wandered lonely as a cloud '})
            .get_json()['ok']
        )
        state = c2.get('/state').get_json()
        self.assertEqual(state['room_id'], room_id)
        self.assertEqual(len(state['recent_games']), 1)
        lb = {e['name']: e for e in state['leaderboard']}
        self.assertEqual(lb['Alice']['analyzed_games'], 1)
      finally:
        web_app.room_manager = orig_rm

  def test_enter_room_rate_limit_and_concurrent_multi_room_bots(self):
    import time
    import app as web_app

    with tempfile.TemporaryDirectory() as tmpdir:
      orig_rm = web_app.room_manager
      try:
        web_app.room_manager = web_app.RoomManager(data_dir=tmpdir)
        c = web_app.app.test_client()
        for _ in range(web_app.ENTER_RATE_LIMIT_MAX):
          resp = c.post('/api/enter_room', json={'phrase': 'short'})
          self.assertEqual(resp.status_code, 400)
        blocked = c.post('/api/enter_room', json={'phrase': 'short'})
        self.assertEqual(blocked.status_code, 429)

        # Two rooms run bot-vs-bot matches concurrently without cross-talk.
        r1 = web_app.room_manager.enter_room('Two roads diverged in a yellow wood', confirm_create=True)['room']
        r2 = web_app.room_manager.enter_room('Shall I compare thee to a summer day', confirm_create=True)['room']
        for r in (r1, r2):
          with r.lock:
            r.bot_speed_key = 'fast'
            self.assertTrue(r.add_bot_locked('heuristic')['ok'])
            self.assertTrue(r.add_bot_locked('random')['ok'])
            self.assertTrue(r.engine.start_match(seed=42))
          web_app.schedule_bot_turn_if_needed(r)

        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
          if r1.engine.step_count >= 2 and r2.engine.step_count >= 2:
            break
          time.sleep(0.05)
        self.assertGreaterEqual(r1.engine.step_count, 2)
        self.assertGreaterEqual(r2.engine.step_count, 2)
        self.assertNotEqual(r1.engine.game_id, r2.engine.game_id)
      finally:
        web_app.room_manager = orig_rm

  def test_exact_deck_analyzer_and_rl_play_quality_attribution(self):
    from bots import HAS_TORCH
    from game.analyzer import analyze_completed_deal

    eng = GameEngine()
    eng.join_player('p0', 'Alice', 'human')
    eng.join_player('p1', 'Bob', 'human')
    self.assertTrue(eng.start_match(seed=99))
    # Play 2 full turns so trajectory has DISCARD decisions for both players.
    for _ in range(2):
      p = eng.turn
      self.assertTrue(eng.draw(p, 'T')['ok'])
      legal = eng.legal_discard_cards(p)
      self.assertTrue(eng.discard(p, legal[0], by_index=False)['ok'])

    report = analyze_completed_deal(
        players=eng.players,
        initial_hands=eng.initial_hands,
        initial_deck=eng.initial_deck,
        initial_shown=eng.initial_shown,
        winner_idx=0,
        num_shuffles=0,
        seed=99,
        trajectory=eng.trajectory,
    )
    self.assertEqual(report['num_shuffles'], 0)
    self.assertAlmostEqual(sum(report['expected_win_probs']), 1.0, places=4)
    if HAS_TORCH:
      for rep in report['players']:
        self.assertIsNotNone(rep['play_quality_pct'])
        self.assertGreaterEqual(rep['total_decisions'], 1)
        self.assertIn('incremental_wp_pct', rep)

  def test_losing_hand_cards_to_win_distance(self):
    from game.analyzer import analyze_completed_deal

    eng = GameEngine()
    eng.join_player('p0', 'Alice', 'human')
    eng.join_player('p1', 'Bob', 'human')
    eng.join_player('p2', 'Charlie', 'human')
    self.assertTrue(eng.start_match(seed=7))
    final_hands = [
        [(9, '♥'), (9, '♦'), (9, '♠'), (4, '♣'), (5, '♣'), (6, '♣')],  # Winner (0)
        [(2, '♥'), (2, '♦'), (2, '♠'), (7, '♣'), (8, '♣'), (13, '♦')],  # 1 card away
        [(3, '♥'), (3, '♦'), (3, '♠'), (5, '♦'), (9, '♣'), (12, '♠')],  # 2 cards away
    ]
    report = analyze_completed_deal(
        players=eng.players,
        initial_hands=eng.initial_hands,
        initial_deck=eng.initial_deck,
        initial_shown=eng.initial_shown,
        winner_idx=0,
        num_shuffles=0,
        seed=7,
        final_hands=final_hands,
    )
    self.assertEqual(report['players'][0]['cards_to_win'], 0)
    self.assertEqual(report['players'][1]['cards_to_win'], 1)
    self.assertEqual(report['players'][2]['cards_to_win'], 2)
    for rep in report['players']:
      self.assertEqual(len(rep['final_hand']), 6)

  def test_missed_winning_shown_draw_is_flagged_as_biggest_mistake(self):
    from bots import HAS_TORCH
    from game.analyzer import analyze_completed_deal

    if not HAS_TORCH:
      self.skipTest('PyTorch required for TDValueBot decision scoring')

    eng = GameEngine()
    eng.join_player('p0', 'Gaurav', 'human')
    eng.join_player('p1', 'Sagar', 'human')
    self.assertTrue(eng.start_match(seed=11))
    # Set Gaurav to hold 10H, 10D, 4C, 5C, 6C, 2S with 10S on Shown -> picking 10S wins!
    eng.hands[0] = [(10, '♥'), (10, '♦'), (4, '♣'), (5, '♣'), (6, '♣'), (2, '♠')]
    eng.shown = [(10, '♠')]
    eng.turn = 0
    eng.phase = 'DRAW'
    # Gaurav skips the winning 10S and draws Hidden instead.
    self.assertTrue(eng.draw(0, 'T')['ok'])
    self.assertTrue(eng.discard(0, 6, by_index=True)['ok'])

    report = analyze_completed_deal(
        players=eng.players,
        initial_hands=eng.initial_hands,
        initial_deck=eng.initial_deck,
        initial_shown=eng.initial_shown,
        winner_idx=1,
        num_shuffles=0,
        seed=11,
        trajectory=eng.trajectory,
    )
    gaurav_rep = report['players'][0]
    self.assertIn('winning Shown 10♠', gaurav_rep['biggest_mistake'])
    self.assertLess(gaurav_rep['play_quality_pct'], 80.0)
    self.assertTrue(len(report['turn_log']) >= 2)

  def test_leave_lobby_sort_hand_and_coached_turns(self):
    import app as web_app

    with tempfile.TemporaryDirectory() as tmpdir:
      orig_rm = web_app.room_manager
      try:
        web_app.room_manager = web_app.RoomManager(data_dir=tmpdir)
        c1 = web_app.app.test_client()
        c2 = web_app.app.test_client()
        phrase = 'Two roads diverged in a yellow wood'
        self.assertTrue(
            c1.post('/api/enter_room', json={'phrase': phrase, 'confirm_create': True})
            .get_json()['ok']
        )
        self.assertTrue(c2.post('/api/enter_room', json={'phrase': phrase}).get_json()['ok'])

        # Join and leave lobby cleanly before start.
        self.assertTrue(c1.post('/join', json={'name': 'Alice'}).get_json()['ok'])
        self.assertEqual(c1.get('/state').get_json()['joined_count'], 1)
        self.assertTrue(c1.post('/leave_lobby').get_json()['ok'])
        self.assertEqual(c1.get('/state').get_json()['joined_count'], 0)

        # Re-join both, start, test sort_hand and coached_turns tracking.
        self.assertTrue(c1.post('/join', json={'name': 'Alice'}).get_json()['ok'])
        self.assertTrue(c2.post('/join', json={'name': 'Bob'}).get_json()['ok'])
        self.assertTrue(c1.post('/start').get_json()['ok'])
        self.assertFalse(c1.post('/leave_lobby').get_json()['ok'])
        self.assertTrue(c1.post('/sort_hand', json={'mode': 'rank'}).get_json()['ok'])
        self.assertTrue(c1.post('/sort_hand', json={'mode': 'suit'}).get_json()['ok'])
        self.assertTrue(
            c1.post('/api/phone_a_friend', json={'bot_key': 'heuristic'}).get_json()['ok']
        )
        state = c1.get('/state').get_json()
        self.assertEqual(state['coached_turns'], [1, 0])

        # Verify /league serves a single official leaderboard (no instant matchup UI/route).
        league_resp = c1.get('/league')
        self.assertEqual(league_resp.status_code, 200)
        html = league_resp.get_data(as_text=True)
        self.assertIn('Official Bot Leaderboard', html)
        self.assertNotIn('Instant Bot-vs-Bot Matchup', html)
        self.assertEqual(c1.post('/api/arena_match', json={}).status_code, 404)
        ld = c1.get('/league_data').get_json()
        self.assertIn('advantage_leaderboard', ld)
        self.assertIn('bot_options', ld)

        # Verify web room engine enables the 4-attempt fair-deal evaluator.
        rm = web_app.room_manager.enter_room(phrase)['room']
        self.assertIsNotNone(rm.engine.deal_evaluator)
        self.assertEqual(rm.engine.max_deal_attempts, 4)
      finally:
        web_app.room_manager = orig_rm

  def test_onboarding_room_lifecycle_isolation_and_cleanup(self):
    import app as web_app
    from game.crypto_store import room_file_path

    with tempfile.TemporaryDirectory() as tmpdir:
      orig_rm = web_app.room_manager
      try:
        web_app.room_manager = web_app.RoomManager(data_dir=tmpdir)
        c_onb = web_app.app.test_client()
        c_real = web_app.app.test_client()
        c_attacker = web_app.app.test_client()

        # 1. Create a normal real family room first.
        real_phrase = 'Two roads diverged in a yellow wood'
        self.assertTrue(
            c_real.post('/api/enter_room', json={'phrase': real_phrase, 'confirm_create': True})
            .get_json()['ok']
        )
        real_id = c_real.get('/state').get_json()['room_id']
        real_path = room_file_path(web_app.room_manager.families_dir, real_id)
        self.assertTrue(os.path.exists(real_path))

        # Passing onboarding=True on an existing room must NEVER mark it onboarding or allow deletion!
        enter_existing = c_attacker.post(
            '/api/enter_room',
            json={'phrase': real_phrase, 'confirm_create': True, 'onboarding': True},
        ).get_json()
        self.assertTrue(enter_existing['ok'])
        self.assertFalse(enter_existing['is_onboarding'])
        self.assertFalse(c_attacker.get('/state').get_json()['is_onboarding'])
        end_existing = c_attacker.post('/api/end_onboarding').get_json()
        self.assertFalse(end_existing['deleted'])
        self.assertIsNotNone(web_app.room_manager.get_room(real_id))
        self.assertTrue(os.path.exists(real_path))

        # 2. Create a genuine onboarding room -> play quick solo -> end_onboarding deletes RAM + disk!
        onb_phrase = 'amber river lantern maple breeze'
        need_conf = c_onb.post(
            '/api/enter_room',
            json={'phrase': onb_phrase, 'confirm_create': False, 'onboarding': True},
        ).get_json()
        self.assertTrue(need_conf['needs_confirm'])

        created = c_onb.post(
            '/api/enter_room',
            json={'phrase': onb_phrase, 'confirm_create': True, 'onboarding': True},
        ).get_json()
        self.assertTrue(created['ok'])
        self.assertTrue(created['is_new'])
        self.assertTrue(created['is_onboarding'])

        onb_state = c_onb.get('/state').get_json()
        onb_id = onb_state['room_id']
        onb_path = room_file_path(web_app.room_manager.families_dir, onb_id)
        self.assertTrue(onb_state['is_onboarding'])
        self.assertTrue(os.path.exists(onb_path))

        self.assertTrue(
            c_onb.post('/quick_play', json={'name': 'Guest', 'bot_key': 'random'}).get_json()['ok']
        )
        end_res = c_onb.post('/api/end_onboarding').get_json()
        self.assertTrue(end_res['ok'])
        self.assertTrue(end_res['deleted'])
        self.assertIsNone(web_app.room_manager.get_room(onb_id))
        self.assertFalse(os.path.exists(onb_path))
        self.assertEqual(c_onb.get('/state').status_code, 401)

        # 3. Keep-this-room converts an onboarding room into a permanent room;
        # abandoned onboarding rooms get removed from disk on idle eviction.
        keep_phrase = 'bright cedar comet harbor meadow'
        c_onb.post(
            '/api/enter_room',
            json={'phrase': keep_phrase, 'confirm_create': True, 'onboarding': True},
        )
        keep_id = c_onb.get('/state').get_json()['room_id']
        keep_path = room_file_path(web_app.room_manager.families_dir, keep_id)
        self.assertTrue(c_onb.post('/api/keep_onboarding_room').get_json()['ok'])
        self.assertFalse(c_onb.get('/state').get_json()['is_onboarding'])
        self.assertTrue(c_onb.post('/api/leave_room').get_json()['ok'])
        self.assertTrue(os.path.exists(keep_path))

        abandoned_phrase = 'silver forest teapot whisper canyon'
        c_onb.post(
            '/api/enter_room',
            json={'phrase': abandoned_phrase, 'confirm_create': True, 'onboarding': True},
        )
        ab_id = c_onb.get('/state').get_json()['room_id']
        ab_path = room_file_path(web_app.room_manager.families_dir, ab_id)
        ab_room = web_app.room_manager.get_room(ab_id)
        ab_room.last_active_at -= 2000.0
        self.assertEqual(web_app.room_manager.evict_idle_rooms(max_idle_s=1800.0), 1)
        self.assertFalse(os.path.exists(ab_path))
      finally:
        web_app.room_manager = orig_rm

  def test_quick_play_automatically_matches_bot_by_elo(self):
    import app as web_app

    with tempfile.TemporaryDirectory() as tmpdir:
      orig_rm = web_app.room_manager
      try:
        web_app.room_manager = web_app.RoomManager(data_dir=tmpdir)
        c = web_app.app.test_client()
        phrase = 'Two roads diverged in a yellow wood'
        self.assertTrue(
            c.post('/api/enter_room', json={'phrase': phrase, 'confirm_create': True})
            .get_json()['ok']
        )
        # New 1000 Elo player gets matched with Random Bot (starter tier).
        self.assertTrue(c.post('/quick_play', json={'name': 'Alice'}).get_json()['ok'])
        s1 = c.get('/state').get_json()
        self.assertEqual(s1['players'][1]['type'], 'bot:random')

        # Boost Alice's Elo to 1050 and verify next Quick Play matches Heuristic Bot!
        room = web_app.room_manager.get_room(s1['room_id'])
        with room.lock:
          room.family_store.data['players']['Alice']['elo'] = 1050.0
          room.family_store._save()
        self.assertTrue(c.post('/restart').get_json()['ok'])
        self.assertTrue(c.post('/quick_play', json={'name': 'Alice'}).get_json()['ok'])
        s2 = c.get('/state').get_json()
        self.assertEqual(s2['players'][1]['type'], 'bot:heuristic')
      finally:
        web_app.room_manager = orig_rm


if __name__ == '__main__':
  unittest.main()
