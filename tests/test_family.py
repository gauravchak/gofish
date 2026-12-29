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
        self.assertFalse(os.path.exists(onb_path))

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

  def test_security_headers_csrf_415_413_and_healthz(self):
    import app as web_app

    with tempfile.TemporaryDirectory() as tmpdir:
      orig_rm = web_app.room_manager
      try:
        web_app.room_manager = web_app.RoomManager(data_dir=tmpdir)
        c = web_app.app.test_client()

        hz = c.get('/healthz')
        self.assertEqual(hz.status_code, 200)
        self.assertTrue(hz.get_json()['ok'])
        self.assertEqual(hz.headers.get('X-Content-Type-Options'), 'nosniff')
        self.assertEqual(hz.headers.get('X-Frame-Options'), 'DENY')
        self.assertEqual(hz.headers.get('Referrer-Policy'), 'no-referrer')
        self.assertIn('Permissions-Policy', hz.headers)
        self.assertIn("default-src 'self'", hz.headers.get('Content-Security-Policy', ''))
        self.assertIn("script-src 'self';", hz.headers.get('Content-Security-Policy', ''))
        self.assertNotIn("script-src 'self' 'unsafe-inline'", hz.headers.get('Content-Security-Policy', ''))

        hz_chk = c.get('/healthz?check_storage=1')
        self.assertEqual(hz_chk.status_code, 200)
        self.assertTrue(hz_chk.get_json()['ok'])

        # Cross-origin CSRF checks (including Referer prefix spoof!) -> 403
        self.assertEqual(
            c.post(
                '/api/enter_room',
                json={'phrase': 'Two roads diverged in a yellow wood'},
                headers={'Sec-Fetch-Site': 'cross-site'},
            ).status_code,
            403,
        )
        self.assertEqual(
            c.post(
                '/api/enter_room',
                json={'phrase': 'Two roads diverged in a yellow wood'},
                headers={'Origin': 'https://evil.example'},
            ).status_code,
            403,
        )
        self.assertEqual(
            c.post(
                '/api/enter_room',
                json={'phrase': 'Two roads diverged in a yellow wood'},
                headers={'Referer': 'https://evil.example/page'},
            ).status_code,
            403,
        )
        self.assertEqual(
            c.post(
                '/api/enter_room',
                json={'phrase': 'Two roads diverged in a yellow wood'},
                headers={'Referer': 'http://localhost.evil.com/page'},
            ).status_code,
            403,
        )

        # Non-object JSON body -> 400
        self.assertEqual(
            c.post('/api/enter_room', data='[1, 2, 3]', content_type='application/json').status_code,
            400,
        )

        # Non-JSON POST with body -> 415
        self.assertEqual(
            c.post('/api/enter_room', data='phrase=abc', content_type='text/plain').status_code,
            415,
        )

        # Oversized body (> 16 KB) -> 413
        big_payload = '{"phrase": "' + ('a' * 20000) + '"}'
        self.assertEqual(
            c.post('/api/enter_room', data=big_payload, content_type='application/json').status_code,
            413,
        )
      finally:
        web_app.room_manager = orig_rm

  def test_rate_limiter_passphrase_max_create_cap_and_max_players(self):
    import app as web_app
    from game.crypto_store import MAX_PASSPHRASE_LEN, validate_passphrase
    from game.family import FamilyStore

    # Bounded RateLimiter evicts oldest keys at max_keys.
    rl = web_app.RateLimiter(max_requests=2, window_s=60.0, max_keys=2)
    self.assertTrue(rl.allow('ip1'))
    self.assertTrue(rl.allow('ip1'))
    self.assertFalse(rl.allow('ip1'))
    self.assertTrue(rl.allow('ip2'))
    self.assertTrue(rl.allow('ip3'))
    self.assertEqual(len(rl), 2)

    # Passphrase max length enforced cleanly before splitting.
    self.assertFalse(validate_passphrase('a ' * 400)[0])
    self.assertFalse(validate_passphrase('abcdefghij' * 15)[0])
    self.assertTrue(validate_passphrase('a' + 'bcdefghij' * 5)[0])
    self.assertLessEqual(MAX_PASSPHRASE_LEN, 128)

    # FamilyStore max_players cap enforced for humans (bots exempt).
    with tempfile.TemporaryDirectory() as tmpdir:
      store = FamilyStore(path=os.path.join(tmpdir, 'fam.json'), max_players=2)
      store.ensure_player('Alice', 'human')
      store.ensure_player('Bob', 'human')
      store.ensure_player('Bot', 'bot:random')
      with self.assertRaises(ValueError):
        store.ensure_player('Charlie', 'human')
      # Re-ensuring existing player succeeds.
      self.assertEqual(store.ensure_player('Alice', 'human'), 'Alice')

      # CREATE_ROOM_RATE_LIMIT_MAX enforced per IP.
      orig_rm = web_app.room_manager
      try:
        rm = web_app.RoomManager(data_dir=tmpdir)
        web_app.room_manager = rm
        phrases = [
            'Two roads diverged in a yellow wood',
            'Shall I compare thee to a summer day',
            'I wandered lonely as a golden cloud',
            'Hope is the thing with bright feathers',
        ]
        for p in phrases[: web_app.CREATE_ROOM_RATE_LIMIT_MAX]:
          res = rm.enter_room(p, confirm_create=True, client_ip='1.2.3.4')
          self.assertTrue(res['ok'])
        blocked = rm.enter_room(phrases[3], confirm_create=True, client_ip='1.2.3.4')
        self.assertFalse(blocked['ok'])
        self.assertEqual(blocked['status'], 429)
      finally:
        web_app.room_manager = orig_rm

  def test_invite_code_required_when_configured(self):
    import app as web_app

    with tempfile.TemporaryDirectory() as tmpdir:
      orig_rm = web_app.room_manager
      orig_code = os.environ.get('GOFISH_CREATE_ROOM_CODE')
      os.environ['GOFISH_CREATE_ROOM_CODE'] = 'family-secret-42'
      try:
        web_app.room_manager = web_app.RoomManager(data_dir=tmpdir)
        c = web_app.app.test_client()
        phrase = 'Two roads diverged in a yellow wood'

        confirm = c.post('/api/enter_room', json={'phrase': phrase, 'confirm_create': False})
        self.assertEqual(confirm.status_code, 200)
        self.assertTrue(confirm.get_json()['needs_confirm'])
        self.assertTrue(confirm.get_json()['invite_required'])

        bad = c.post(
            '/api/enter_room',
            json={'phrase': phrase, 'confirm_create': True, 'invite_code': 'wrong'},
        )
        self.assertEqual(bad.status_code, 403)

        ok = c.post(
            '/api/enter_room',
            json={'phrase': phrase, 'confirm_create': True, 'invite_code': 'family-secret-42'},
        )
        self.assertEqual(ok.status_code, 200)
        self.assertTrue(ok.get_json()['ok'])

        # Onboarding room can start without code, but keeping it requires code.
        c2 = web_app.app.test_client()
        onb_phrase = 'bright cedar comet harbor meadow'
        self.assertEqual(
            c2.post(
                '/api/enter_room',
                json={'phrase': onb_phrase, 'confirm_create': True, 'onboarding': True},
            ).status_code,
            200,
        )
        self.assertEqual(c2.post('/api/keep_onboarding_room', json={}).status_code, 403)
        self.assertEqual(
            c2.post('/api/keep_onboarding_room', json={'invite_code': 'family-secret-42'}).status_code,
            200,
        )
      finally:
        web_app.room_manager = orig_rm
        if orig_code is None:
          os.environ.pop('GOFISH_CREATE_ROOM_CODE', None)
        else:
          os.environ['GOFISH_CREATE_ROOM_CODE'] = orig_code

  def test_ask_bot_validation_and_rate_limit(self):
    import app as web_app

    with tempfile.TemporaryDirectory() as tmpdir:
      orig_rm = web_app.room_manager
      try:
        web_app.room_manager = web_app.RoomManager(data_dir=tmpdir)
        c = web_app.app.test_client()

        # Invalid card IDs (bool, string, out of range, duplicate) -> 400
        self.assertEqual(
            c.post('/api/ask_bot', json={'bot_key': 'heuristic', 'hand_ids': [True, 1, 2, 3, 4, 5], 'shown_id': 6}).status_code,
            400,
        )
        self.assertEqual(
            c.post('/api/ask_bot', json={'bot_key': 'heuristic', 'hand_ids': ['0', 1, 2, 3, 4, 5], 'shown_id': 6}).status_code,
            400,
        )
        self.assertEqual(
            c.post('/api/ask_bot', json={'bot_key': 'heuristic', 'hand_ids': [0, 1, 2, 3, 4, 5], 'shown_id': 5}).status_code,
            400,
        )

        # Remaining burst calls succeed until ASK_BOT_RATE_LIMIT_MAX is hit -> 429.
        remaining = web_app.ASK_BOT_RATE_LIMIT_MAX - 3
        for _ in range(remaining):
          r = c.post(
              '/api/ask_bot',
              json={'bot_key': 'heuristic', 'hand_ids': [0, 1, 2, 3, 4, 5], 'shown_id': 6},
          )
          self.assertEqual(r.status_code, 200)
          self.assertTrue(r.get_json()['ok'])
        blocked = c.post(
            '/api/ask_bot',
            json={'bot_key': 'heuristic', 'hand_ids': [0, 1, 2, 3, 4, 5], 'shown_id': 6},
        )
        self.assertEqual(blocked.status_code, 429)
      finally:
        web_app.room_manager = orig_rm

  def test_phone_a_friend_step_cap_and_bot_speed_arena_guard(self):
    import app as web_app

    with tempfile.TemporaryDirectory() as tmpdir:
      orig_rm = web_app.room_manager
      try:
        web_app.room_manager = web_app.RoomManager(data_dir=tmpdir)
        c1 = web_app.app.test_client()
        c2 = web_app.app.test_client()
        phrase = 'Two roads diverged in a yellow wood'
        c1.post('/api/enter_room', json={'phrase': phrase, 'confirm_create': True})
        c2.post('/api/enter_room', json={'phrase': phrase})
        c1.post('/join', json={'name': 'Alice'})
        c2.post('/join', json={'name': 'Bob'})
        c1.post('/start')

        # First call on step 0 succeeds; duplicate call on same step -> 429.
        self.assertEqual(
            c1.post('/api/phone_a_friend', json={'bot_key': 'heuristic'}).status_code, 200
        )
        self.assertEqual(
            c1.post('/api/phone_a_friend', json={'bot_key': 'heuristic'}).status_code, 429
        )
        # Advancing to step 1 (after drawing) allows another coach tip.
        self.assertTrue(c1.post('/draw', json={'source': 'T'}).get_json()['ok'])
        self.assertEqual(
            c1.post('/api/phone_a_friend', json={'bot_key': 'heuristic'}).status_code, 200
        )

        # All-bot arena rejects 'fast' via /bot_speed.
        c3 = web_app.app.test_client()
        c3.post('/api/enter_room', json={'phrase': 'Shall I compare thee to a summer day', 'confirm_create': True})
        c3.post('/add_bot', json={'bot_key': 'random'})
        c3.post('/add_bot', json={'bot_key': 'heuristic'})
        self.assertEqual(c3.post('/bot_speed', json={'speed': 'fast'}).status_code, 400)
        self.assertEqual(c3.post('/bot_speed', json={'speed': 'normal'}).status_code, 200)
      finally:
        web_app.room_manager = orig_rm

  def test_async_analyze_deal_returns_202_then_200_cached(self):
    import time
    import app as web_app

    with tempfile.TemporaryDirectory() as tmpdir:
      orig_rm = web_app.room_manager
      try:
        web_app.room_manager = web_app.RoomManager(data_dir=tmpdir)
        c1 = web_app.app.test_client()
        phrase = 'Two roads diverged in a yellow wood'
        c1.post('/api/enter_room', json={'phrase': phrase, 'confirm_create': True})
        c1.post('/join', json={'name': 'Alice'})
        c1.post('/add_bot', json={'bot_key': 'random'})
        c1.post('/start')
        room_id = c1.get('/state').get_json()['room_id']
        room = web_app.room_manager.get_room(room_id)
        with room.lock:
          room.engine.winner = 'Alice'
          room.engine.winner_idx = 0

        res = c1.post('/api/analyze_deal', json={})
        self.assertEqual(res.status_code, 202)
        self.assertTrue(res.get_json()['pending'])

        # Wait briefly for async executor to finish and verify 200 cached.
        deadline = time.monotonic() + 5.0
        cached = None
        while time.monotonic() < deadline:
          with room.lock:
            if room.last_deal_analysis is not None:
              cached = room.last_deal_analysis
              break
          time.sleep(0.05)
        self.assertIsNotNone(cached)
        res2 = c1.post('/api/analyze_deal', json={})
        self.assertEqual(res2.status_code, 200)
        self.assertEqual(res2.get_json()['analysis']['game_id'], room.engine.game_id)
      finally:
        web_app.room_manager = orig_rm

  def test_firestore_room_storage_encrypted_blob_roundtrip(self):
    from game.crypto_store import (
        EncryptedFamilyStore,
        FirestoreRoomStorage,
        derive_room_credentials,
    )

    class FakeSnap:
      def __init__(self, data):
        self.exists = data is not None
        self._data = data

      def to_dict(self):
        return self._data

    class FakeDoc:
      def __init__(self, store, doc_id):
        self._store = store
        self._id = doc_id

      def get(self):
        return FakeSnap(self._store.get(self._id))

      def set(self, payload):
        self._store[self._id] = dict(payload)

      def delete(self):
        self._store.pop(self._id, None)

    class FakeCollection:
      def __init__(self):
        self.docs = {}
        self.get_calls = 0

      def document(self, doc_id):
        col = self

        class _CountingDoc(FakeDoc):
          def get(self_doc):
            col.get_calls += 1
            return super().get()

        return _CountingDoc(self.docs, doc_id)

      def list_documents(self):
        return list(self.docs.keys())

    class FakeClient:
      def __init__(self):
        self.cols = {}

      def collection(self, name):
        return self.cols.setdefault(name, FakeCollection())

    fake_client = FakeClient()
    storage = FirestoreRoomStorage(collection_name='test_rooms', client=fake_client)
    rid, key = derive_room_credentials('Two roads diverged in a yellow wood', b'p' * 32)
    store = EncryptedFamilyStore(None, rid, key, storage=storage)
    col = fake_client.cols['test_rooms']
    col.get_calls = 0
    store.ensure_player('AliceSecretName', 'human')
    self.assertEqual(col.get_calls, 0)

    raw_doc = col.docs[rid]
    self.assertTrue(raw_doc['blob'].startswith(b'GF2\x00'))
    self.assertNotIn(b'AliceSecretName', raw_doc['blob'])
    self.assertEqual(storage.count(), 1)

    reloaded = EncryptedFamilyStore(None, rid, key, storage=storage)
    self.assertIn('AliceSecretName', reloaded.data['players'])
    col.get_calls = 0
    storage.delete(rid)
    self.assertEqual(col.get_calls, 0)
    self.assertFalse(storage.exists(rid))
    self.assertEqual(storage.count(), 0)

  def test_gf2_zlib_compression_gf1_backcompat_and_size_trimming(self):
    import json
    import zlib
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    from game.crypto_store import (
        EncryptedFamilyStore,
        MAX_ROOM_BLOB_BYTES,
        MAX_ROOM_PLAINTEXT_BYTES,
        derive_room_credentials,
        room_file_path,
    )

    with tempfile.TemporaryDirectory() as tmpdir:
      rid, key = derive_room_credentials('Two roads diverged in a yellow wood', b'k' * 32)
      store = EncryptedFamilyStore(tmpdir, rid, key)
      for i in range(10):
        store.ensure_player(f'Player_{i}', 'human', save=False)
      store.data['recent_deal_analyses'] = [
          {'game_id': f'g{i}', 'turn_log': [{'action': 'discard 7H', 'best': 'discard 8S'}] * 80}
          for i in range(5)
      ]
      store._save()

      with open(room_file_path(tmpdir, rid), 'rb') as f:
        raw_bytes = f.read()
      plain_len = len(json.dumps(store.data, indent=2, sort_keys=True).encode('utf-8'))
      self.assertTrue(raw_bytes.startswith(b'GF2\x00'))
      self.assertLess(len(raw_bytes), plain_len // 4)
      reloaded = EncryptedFamilyStore(tmpdir, rid, key)
      self.assertEqual(len(reloaded.data['recent_deal_analyses']), 5)

      # Corrupted compressed payload is rejected cleanly.
      nonce = os.urandom(12)
      bad_ct = AESGCM(key).encrypt(nonce, b'not-valid-zlib-bytes', rid.encode('ascii'))
      with open(room_file_path(tmpdir, rid), 'wb') as f:
        f.write(b'GF2\x00' + nonce + bad_ct)
      with self.assertRaises(ValueError):
        EncryptedFamilyStore(tmpdir, rid, key)

      # Oversized decompressed payload (zip bomb) is rejected after decryption.
      huge_plain = b'{' + b'"x":"' + (b'a' * (MAX_ROOM_PLAINTEXT_BYTES + 1024)) + b'"}'
      huge_ct = AESGCM(key).encrypt(nonce, zlib.compress(huge_plain, level=6), rid.encode('ascii'))
      with open(room_file_path(tmpdir, rid), 'wb') as f:
        f.write(b'GF2\x00' + nonce + huge_ct)
      with self.assertRaises(ValueError):
        EncryptedFamilyStore(tmpdir, rid, key)

      # Legacy GF1\x00 uncompressed AES-GCM blob still loads cleanly.
      legacy_payload = json.dumps({
          'k_factor': 32.0,
          'initial_elo': 1000.0,
          'players': {'Grandma': {'name': 'Grandma', 'type': 'human', 'elo': 1000.0}},
          'recent_results': [],
          'analyzed_games': {},
          'recent_deal_analyses': [],
      }).encode('utf-8')
      legacy_ct = AESGCM(key).encrypt(nonce, legacy_payload, rid.encode('ascii'))
      with open(room_file_path(tmpdir, rid), 'wb') as f:
        f.write(b'GF1\x00' + nonce + legacy_ct)
      legacy_loaded = EncryptedFamilyStore(tmpdir, rid, key)
      self.assertIn('Grandma', legacy_loaded.data['players'])

      # Auto-trimming keeps oversized recent_deal_analyses under MAX_ROOM_BLOB_BYTES.
      import random
      rng = random.Random(123)
      alphabet = 'abcdefghijklmnopqrstuvwxyz0123456789'
      legacy_loaded.data['recent_deal_analyses'] = [
          {
              'game_id': f'big{i}',
              'turn_log': [
                  {'note': ''.join(rng.choice(alphabet) for _ in range(1200))}
                  for _ in range(60)
              ],
          }
          for i in range(5)
      ]
      legacy_loaded._save()
      with open(room_file_path(tmpdir, rid), 'rb') as f:
        trimmed_bytes = f.read()
      self.assertLessEqual(len(trimmed_bytes), MAX_ROOM_BLOB_BYTES)
      after_trim = EncryptedFamilyStore(tmpdir, rid, key)
      self.assertEqual(len(after_trim.data['recent_deal_analyses']), 5)
      self.assertNotIn('turn_log', after_trim.data['recent_deal_analyses'][-1])
      self.assertTrue(
          any('turn_log' not in r for r in after_trim.data['recent_deal_analyses'])
      )

  def test_bot_profile_bloat_prevented_and_total_player_cap(self):
    import app as web_app
    from game.crypto_store import room_file_path
    from game.family import FamilyStore

    # Total player cap rejects bots too once reached.
    with tempfile.TemporaryDirectory() as tmpdir:
      store = FamilyStore(
          path=os.path.join(tmpdir, 'cap.json'), max_players=2, max_total_players=4
      )
      store.ensure_player('Alice', 'human')
      store.ensure_player('Bob', 'human')
      store.ensure_player('Bot1', 'bot:random')
      store.ensure_player('Bot2', 'bot:heuristic')
      with self.assertRaises(ValueError):
        store.ensure_player('Bot3', 'bot:novice')

      # Repeated /add_bot + /remove_bot reuses #2 suffix and avoids disk writes.
      orig_rm = web_app.room_manager
      try:
        web_app.room_manager = web_app.RoomManager(data_dir=tmpdir)
        c = web_app.app.test_client()
        phrase = 'Two roads diverged in a yellow wood'
        c.post('/api/enter_room', json={'phrase': phrase, 'confirm_create': True})
        room_id = c.get('/state').get_json()['room_id']
        room_path = room_file_path(web_app.room_manager.families_dir, room_id)
        mtime_before = os.stat(room_path).st_mtime_ns
        room = web_app.room_manager.get_room(room_id)
        writes = []
        orig_save = room.family_store._save
        room.family_store._save = lambda: writes.append(1) or orig_save()

        first_bot = c.post('/add_bot', json={'bot_key': 'random'}).get_json()
        self.assertTrue(first_bot['ok'])
        for _ in range(10):
          second = c.post('/add_bot', json={'bot_key': 'random'}).get_json()
          self.assertTrue(second['ok'])
          self.assertTrue(
              c.post('/remove_bot', json={'bot_id': second['bot_id']}).get_json()['ok']
          )

        bot_names = sorted(
            name
            for name, p in room.family_store.data['players'].items()
            if str(p.get('type', '')).startswith('bot:')
        )
        self.assertEqual(len(bot_names), 2)
        self.assertTrue(any(n.endswith('#2') for n in bot_names))
        self.assertEqual(writes, [])
        self.assertEqual(os.stat(room_path).st_mtime_ns, mtime_before)
      finally:
        web_app.room_manager = orig_rm

  def test_firestore_mode_requires_explicit_secrets(self):
    import app as web_app
    from game.crypto_store import create_room_storage

    saved = {
        k: os.environ.get(k)
        for k in (
            'GOFISH_STORAGE_BACKEND',
            'GOFISH_SECRET_KEY',
            'GOFISH_SERVER_PEPPER',
            'K_SERVICE',
        )
    }
    try:
      # Misspelled backend fails closed.
      os.environ['GOFISH_STORAGE_BACKEND'] = 'firestoree'
      with self.assertRaises(ValueError):
        create_room_storage('/tmp/unused')
      with self.assertRaises(ValueError):
        web_app._storage_backend_name()

      # Cloud Run rejects file backend.
      os.environ['K_SERVICE'] = 'gofish-test'
      os.environ['GOFISH_STORAGE_BACKEND'] = 'file'
      with self.assertRaises(RuntimeError):
        create_room_storage('/tmp/unused')
      with self.assertRaises(RuntimeError):
        web_app._storage_backend_name()
      os.environ.pop('K_SERVICE', None)

      os.environ['GOFISH_STORAGE_BACKEND'] = 'firestore'
      os.environ.pop('GOFISH_SECRET_KEY', None)
      os.environ.pop('GOFISH_SERVER_PEPPER', None)
      with self.assertRaises(RuntimeError):
        web_app._init_secret_key()
      with self.assertRaises(RuntimeError):
        web_app._init_server_pepper()

      # Short or low-entropy secrets rejected.
      os.environ['GOFISH_SECRET_KEY'] = 'x'
      os.environ['GOFISH_SERVER_PEPPER'] = 'a' * 64
      with self.assertRaises(RuntimeError):
        web_app._init_secret_key()
      with self.assertRaises(RuntimeError):
        web_app._init_server_pepper()

      strong_key = '0123456789abcdef' * 4
      strong_pep = 'fedcba9876543210' * 4
      os.environ['GOFISH_SECRET_KEY'] = strong_key
      os.environ['GOFISH_SERVER_PEPPER'] = strong_pep
      self.assertEqual(web_app._init_secret_key(), strong_key.encode('utf-8'))
      self.assertEqual(web_app._init_server_pepper(), strong_pep.encode('utf-8'))
    finally:
      for k, v in saved.items():
        if v is None:
          os.environ.pop(k, None)
        else:
          os.environ[k] = v

  def test_wordlist_entropy_and_no_inline_scripts_or_handlers(self):
    import json
    import re

    with open('static/wordlist.js', 'r', encoding='utf-8') as f:
      wl_src = f.read()
    words = json.loads(wl_src.split('window.GOFISH_WORDLIST = ', 1)[1].rstrip(';\n '))
    self.assertEqual(len(words), 2048)
    self.assertEqual(len(set(words)), 2048)
    self.assertTrue(all(re.fullmatch(r'[a-z]{3,8}', w) for w in words))

    with open('static/app.js', 'r', encoding='utf-8') as f:
      app_js = f.read()
    self.assertNotIn('sunny river lantern maple', app_js)
    # Only crypto.getRandomValues may be used for phrase generation.
    gen_section = app_js.split('function secureRandomInt', 1)[1].split('function openDeleteRoomModal', 1)[0]
    self.assertNotIn('Math.random', gen_section)
    self.assertIn('crypto.getRandomValues', gen_section)

    for tpl in ('templates/index.html', 'templates/league.html'):
      with open(tpl, 'r', encoding='utf-8') as f:
        html = f.read()
      self.assertNotIn('<script>', html)
      self.assertEqual(
          re.findall(r'\bon(?:click|change|input|keydown|keyup|submit|mouseenter|mouseleave)=', html, re.I),
          [],
      )

  def test_single_read_unlock_conflict_merge_retry_and_non_mutating_trim(self):
    import zlib
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    import app as web_app
    from game.crypto_store import (
        EncryptedFamilyStore,
        FirestoreRoomStorage,
        MAX_ROOM_PLAINTEXT_BYTES,
        StorageConflictError,
        derive_room_credentials,
    )

    class VersionedDoc:
      def __init__(self, col, doc_id):
        self._col = col
        self._id = doc_id

      def get(self):
        self._col.get_calls += 1
        data = self._col.docs.get(self._id)

        class _Snap:
          exists = data is not None

          def to_dict(self_s):
            return data

        return _Snap()

      def set(self, payload, expected_version=None):
        if self._col.fail_next > 0:
          self._col.fail_next -= 1
          raise ConnectionError('transient failure')
        cur = self._col.docs.get(self._id)
        cur_ver = int(cur.get('version', 1)) if cur else 0
        if expected_version is not None and cur_ver != expected_version:
          raise StorageConflictError('stale version')
        self._col.docs[self._id] = dict(payload)

      def delete(self):
        self._col.docs.pop(self._id, None)

    class VersionedCollection:
      def __init__(self):
        self.docs = {}
        self.get_calls = 0
        self.fail_next = 0

      def document(self, doc_id):
        return VersionedDoc(self, doc_id)

      def list_documents(self):
        return list(self.docs.keys())

    class VersionedClient:
      def __init__(self):
        self.cols = {}

      def collection(self, name):
        return self.cols.setdefault(name, VersionedCollection())

    fake_client = VersionedClient()
    storage = FirestoreRoomStorage(collection_name='occ_rooms', client=fake_client)
    col = fake_client.collection('occ_rooms')
    phrase = 'Two roads diverged in a yellow wood'
    pepper = b'p' * 32

    orig_rm = web_app.room_manager
    try:
      rm = web_app.RoomManager(data_dir='/tmp/unused', pepper=pepper, storage=storage)
      web_app.room_manager = rm
      res = rm.enter_room(phrase, confirm_create=True)
      self.assertTrue(res['ok'])
      room = res['room']
      rid = room.room_id

      # Cold unlock of existing room issues EXACTLY 1 read!
      rm.rooms.clear()
      col.get_calls = 0
      res2 = rm.enter_room(phrase)
      self.assertTrue(res2['ok'])
      self.assertEqual(col.get_calls, 1)
      store_a = res2['room'].family_store

      # Simulate concurrent writer updating the same room.
      _, enc_key = derive_room_credentials(phrase, pepper)
      store_b = EncryptedFamilyStore(None, rid, enc_key, storage=storage)
      store_b.ensure_player('BobFromOtherRev', 'human')

      # Writer A saves Alice -> encounters StorageConflictError -> reloads, merges Bob, retries!
      store_a.ensure_player('AliceLocal', 'human')
      reloaded = EncryptedFamilyStore(None, rid, enc_key, storage=storage)
      self.assertIn('AliceLocal', reloaded.data['players'])
      self.assertIn('BobFromOtherRev', reloaded.data['players'])

      # Transient failure retries and succeeds.
      col.fail_next = 1
      store_a.ensure_player('CharlieRetry', 'human')
      self.assertFalse(store_a.dirty)
      self.assertIn('CharlieRetry', store_a.data['players'])

      # Trailing compressed data in GF2\x00 is rejected.
      nonce = os.urandom(12)
      valid_z = zlib.compress(b'{"players":{}}', level=6) + b'junk'
      ct = AESGCM(enc_key).encrypt(nonce, valid_z, rid.encode('ascii'))
      storage.write(rid, b'GF2\x00' + nonce + ct, expected_version=None)
      with self.assertRaises(ValueError):
        EncryptedFamilyStore(None, rid, enc_key, storage=storage)

      # Non-mutating trim: failing to fit keeps self.data untouched.
      store_a.data['players']['HugeBlob'] = {
          'name': 'HugeBlob',
          'blob': 'x' * (MAX_ROOM_PLAINTEXT_BYTES + 100),
      }
      store_a.data['recent_deal_analyses'] = [{'game_id': 'keep_me', 'turn_log': [1, 2, 3]}]
      with self.assertRaises(ValueError):
        store_a._build_bounded_payload(store_a.data)
      self.assertEqual(len(store_a.data['recent_deal_analyses']), 1)
      self.assertIn('turn_log', store_a.data['recent_deal_analyses'][0])
    finally:
      web_app.room_manager = orig_rm

  def test_idle_only_eviction_bot_fallback_phone_quota_and_delete_room(self):
    import time
    import app as web_app

    with tempfile.TemporaryDirectory() as tmpdir:
      orig_rm = web_app.room_manager
      orig_max_ram = web_app.MAX_ACTIVE_ROOMS_RAM
      try:
        web_app.MAX_ACTIVE_ROOMS_RAM = 1
        web_app.room_manager = web_app.RoomManager(data_dir=tmpdir)
        rm = web_app.room_manager

        p1 = 'Two roads diverged in a yellow wood'
        p2 = 'Shall I compare thee to a summer day'
        r1 = rm.enter_room(p1, confirm_create=True)['room']
        # Active room must NOT be evicted -> 503.
        blocked = rm.enter_room(p2, confirm_create=True)
        self.assertFalse(blocked['ok'])
        self.assertEqual(blocked['status'], 503)
        self.assertIsNotNone(rm.get_room(r1.room_id))

        # Once genuinely idle, r1 IS evicted and p2 succeeds.
        r1.last_active_at -= web_app.ROOM_IDLE_TTL_S + 10.0
        r2_res = rm.enter_room(p2, confirm_create=True)
        self.assertTrue(r2_res['ok'])
        self.assertIsNone(rm.get_room(r1.room_id))

        # Broken bot raising exception / illegal action falls back cleanly without stalling.
        class BrokenBot:
          name = 'Broken Bot'
          player_type = 'bot:broken'
          last_thought = ''

          def choose_draw(self, obs):
            raise RuntimeError('boom')

          def choose_discard(self, obs):
            return (99, 'X')  # illegal card

        r2 = r2_res['room']
        with r2.lock:
          r2.bot_speed_key = 'fast'
          r2.engine.join_player('bot:99', 'Broken Bot', 'bot:broken')
          r2.bot_policies['bot:99'] = BrokenBot()
          r2.engine.join_player('bot:100', 'Random Opponent', 'bot:random')
          r2.bot_policies['bot:100'] = web_app.create_bot('random')
          self.assertTrue(r2.engine.start_match(seed=5))
        web_app.schedule_bot_turn_if_needed(r2)
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and r2.engine.step_count < 2:
          time.sleep(0.05)
        self.assertGreaterEqual(r2.engine.step_count, 2)

        # Phone a Friend quota NOT consumed when semaphore is saturated.
        web_app.MAX_ACTIVE_ROOMS_RAM = 10
        c = web_app.app.test_client()
        p3 = 'I wandered lonely as a golden cloud'
        c.post('/api/enter_room', json={'phrase': p3, 'confirm_create': True})
        c.post('/join', json={'name': 'Alice'})
        c.post('/add_bot', json={'bot_key': 'random'})
        c.post('/start')
        # Acquire both semaphore slots temporarily.
        self.assertTrue(web_app.BOT_INFERENCE_SEMAPHORE.acquire(timeout=0.5))
        self.assertTrue(web_app.BOT_INFERENCE_SEMAPHORE.acquire(timeout=0.5))
        try:
          sat = c.post('/api/phone_a_friend', json={'bot_key': 'heuristic'})
          self.assertEqual(sat.status_code, 429)
        finally:
          web_app.BOT_INFERENCE_SEMAPHORE.release()
          web_app.BOT_INFERENCE_SEMAPHORE.release()
        # Next call on the EXACT same step still succeeds!
        self.assertEqual(
            c.post('/api/phone_a_friend', json={'bot_key': 'heuristic'}).status_code,
            200,
        )

        # Non-string enum inputs -> 400 (never 500).
        self.assertEqual(c.post('/add_bot', json={'bot_key': []}).status_code, 400)
        self.assertEqual(c.post('/bot_speed', json={'speed': {}}).status_code, 400)

        # Persistent room delete requires matching phrase + confirm: true.
        self.assertEqual(
            c.post('/api/delete_room', json={'phrase': p2, 'confirm': True}).status_code,
            403,
        )
        del_ok = c.post('/api/delete_room', json={'phrase': p3, 'confirm': True})
        self.assertEqual(del_ok.status_code, 200)
        self.assertTrue(del_ok.get_json()['deleted'])
        self.assertEqual(c.get('/state').status_code, 401)
      finally:
        web_app.MAX_ACTIVE_ROOMS_RAM = orig_max_ram
        web_app.room_manager = orig_rm

  def test_bot_model_caching_and_masked_human_ids(self):
    from bots import HAS_TORCH, clear_bot_cache, create_bot

    eng = GameEngine()
    eng.join_player('secret-device-id-123', 'Alice', 'human')
    eng.join_player('bot:1', 'Bot', 'bot:random')
    ui = eng.get_ui_state('secret-device-id-123')
    self.assertIsNone(ui['players'][0]['id'])
    self.assertEqual(ui['players'][1]['id'], 'bot:1')

    if HAS_TORCH:
      clear_bot_cache()
      b1 = create_bot('rl_td_value')
      b2 = create_bot('rl_td_value')
      self.assertIsNot(b1, b2)
      self.assertIs(b1.net, b2.net)
      self.assertFalse(b1.net.training)
      b1.last_thought = 'changed'
      self.assertEqual(b2.last_thought, '')

  def test_dirty_room_eviction_flushes_or_retains_on_failure(self):
    import app as web_app
    from game.crypto_store import FirestoreRoomStorage, StorageConflictError

    class FlakyStorage:
      def __init__(self):
        self.docs = {}
        self.fail_writes = False

      def exists(self, rid):
        return rid in self.docs

      def read_with_version(self, rid):
        rec = self.docs.get(rid)
        return (rec['blob'], rec['version']) if rec else (None, 0)

      def read(self, rid):
        return self.read_with_version(rid)[0]

      def write(self, rid, payload, expected_version=None):
        if self.fail_writes:
          raise ConnectionError('simulated outage')
        cur = self.docs.get(rid)
        cur_ver = cur['version'] if cur else 0
        if expected_version is not None and cur_ver != expected_version:
          raise StorageConflictError('stale')
        new_ver = cur_ver + 1
        self.docs[rid] = {'blob': bytes(payload), 'version': new_ver}
        return new_ver

      def delete(self, rid):
        self.docs.pop(rid, None)

      def count(self):
        return len(self.docs)

    storage = FlakyStorage()
    orig_rm = web_app.room_manager
    try:
      rm = web_app.RoomManager(data_dir='/tmp/unused', pepper=b'p' * 32, storage=storage)
      web_app.room_manager = rm
      phrase = 'Two roads diverged in a yellow wood'
      room = rm.enter_room(phrase, confirm_create=True)['room']

      # Queue a dirty mutation while storage writes fail.
      storage.fail_writes = True
      with self.assertRaises(ConnectionError):
        room.family_store.ensure_player('DirtyPlayer', 'human')
      self.assertTrue(room.family_store.dirty)

      # Reaper must NOT evict or wipe the key when flushing fails!
      room.last_active_at -= web_app.ROOM_IDLE_TTL_S + 10.0
      self.assertEqual(rm.evict_idle_rooms(), 0)
      self.assertIn(room.room_id, rm.rooms)
      self.assertIsNotNone(room.family_store._enc_key)

      # Once storage recovers, reaper flushes dirty state and evicts cleanly.
      storage.fail_writes = False
      self.assertEqual(rm.evict_idle_rooms(), 1)
      self.assertNotIn(room.room_id, rm.rooms)

      # Re-entering reloads the flushed DirtyPlayer from storage!
      reloaded = rm.enter_room(phrase)['room']
      self.assertIn('DirtyPlayer', reloaded.family_store.data['players'])
    finally:
      web_app.room_manager = orig_rm

  def test_two_writer_profile_conflict_merge_preserves_both_matches(self):
    from game.crypto_store import (
        EncryptedFamilyStore,
        FirestoreRoomStorage,
        StorageConflictError,
        derive_room_credentials,
    )

    class _Doc:
      def __init__(self, col, did):
        self._col = col
        self._id = did

      def get(self):
        data = self._col.docs.get(self._id)

        class _Snap:
          exists = data is not None

          def to_dict(self_s):
            return data

        return _Snap()

      def set(self, payload, expected_version=None):
        cur = self._col.docs.get(self._id)
        cur_ver = int(cur.get('version', 1)) if cur else 0
        if expected_version is not None and cur_ver != expected_version:
          raise StorageConflictError('stale version')
        self._col.docs[self._id] = dict(payload)

      def delete(self):
        self._col.docs.pop(self._id, None)

    class _Col:
      def __init__(self):
        self.docs = {}

      def document(self, did):
        return _Doc(self, did)

      def list_documents(self):
        return list(self.docs.keys())

    class _Client:
      def __init__(self):
        self.cols = {}

      def collection(self, name):
        return self.cols.setdefault(name, _Col())

    storage = FirestoreRoomStorage(collection_name='merge_rooms', client=_Client())
    rid, key = derive_room_credentials('Two roads diverged in a yellow wood', b'p' * 32)
    seed = EncryptedFamilyStore(None, rid, key, storage=storage)
    seed.ensure_player('Alice', 'human')
    seed.ensure_player('Bob', 'human')

    writer_a = EncryptedFamilyStore(None, rid, key, storage=storage)
    writer_b = EncryptedFamilyStore(None, rid, key, storage=storage)
    players = [
        {'name': 'Alice', 'type': 'human'},
        {'name': 'Bob', 'type': 'human'},
    ]

    # Writer A records match gA (Alice wins); Writer B concurrently records gB (Bob wins).
    writer_a.record_match('gA', players, winner_idx=0)
    writer_b.record_match('gB', players, winner_idx=1)

    final = EncryptedFamilyStore(None, rid, key, storage=storage)
    ids = {r['game_id'] for r in final.data['recent_results']}
    self.assertEqual(ids, {'gA', 'gB'})
    alice = final.data['players']['Alice']
    bob = final.data['players']['Bob']
    self.assertEqual((alice['games'], alice['wins'], alice['losses']), (2, 1, 1))
    self.assertEqual((bob['games'], bob['wins'], bob['losses']), (2, 1, 1))
    # Sequential Elo replay conserves total rating exactly at 2000.0 (and Bob gained slightly less than 16 after Alice won first? Actually Bob gained >16 beating higher-rated Alice -> Alice ends < 1000? Check != 1000!).
    self.assertAlmostEqual(alice['elo'] + bob['elo'], 2000.0, places=1)
    self.assertNotAlmostEqual(alice['elo'], 1000.0, places=1)

  def test_stale_writer_cannot_resurrect_deleted_room(self):
    from game.crypto_store import (
        EncryptedFamilyStore,
        FirestoreRoomStorage,
        RoomDeletedError,
        StorageConflictError,
        derive_room_credentials,
    )

    class _Doc:
      def __init__(self, col, did):
        self._col = col
        self._id = did

      def get(self):
        data = self._col.docs.get(self._id)

        class _Snap:
          exists = data is not None

          def to_dict(self_s):
            return data

        return _Snap()

      def set(self, payload, expected_version=None):
        cur = self._col.docs.get(self._id)
        cur_ver = int(cur.get('version', 1)) if cur else 0
        if expected_version is not None and cur_ver != expected_version:
          raise StorageConflictError('stale version')
        self._col.docs[self._id] = dict(payload)

      def delete(self):
        self._col.docs.pop(self._id, None)

    class _Col:
      def __init__(self):
        self.docs = {}

      def document(self, did):
        return _Doc(self, did)

      def list_documents(self):
        return list(self.docs.keys())

    class _Client:
      def __init__(self):
        self.cols = {}

      def collection(self, name):
        return self.cols.setdefault(name, _Col())

    storage = FirestoreRoomStorage(collection_name='del_rooms', client=_Client())
    rid, key = derive_room_credentials('Two roads diverged in a yellow wood', b'p' * 32)
    writer_a = EncryptedFamilyStore(None, rid, key, storage=storage)
    writer_a.ensure_player('Alice', 'human')
    self.assertTrue(storage.exists(rid))

    # Another instance deletes the room permanently.
    storage.delete(rid)
    self.assertFalse(storage.exists(rid))

    # Stale Writer A must fail with RoomDeletedError and NEVER recreate the doc.
    with self.assertRaises(RoomDeletedError):
      writer_a.ensure_player('ZombiePlayer', 'human')
    self.assertFalse(storage.exists(rid))
    self.assertTrue(writer_a.deleted_remotely)

  def test_slow_firestore_unlock_does_not_block_other_rooms(self):
    import threading
    import time
    import app as web_app
    from game.crypto_store import derive_room_credentials

    phrase_a = 'Two roads diverged in a yellow wood'
    phrase_b = 'Shall I compare thee to a summer day'
    pepper = b'p' * 32
    rid_b, _ = derive_room_credentials(phrase_b, pepper)

    entered_b = threading.Event()
    release_b = threading.Event()

    class BlockingStorage:
      def __init__(self):
        self.docs = {}

      def exists(self, rid):
        return rid in self.docs

      def read_with_version(self, rid):
        if rid == rid_b:
          entered_b.set()
          release_b.wait(timeout=5.0)
        rec = self.docs.get(rid)
        return (rec['blob'], rec['version']) if rec else (None, 0)

      def read(self, rid):
        return self.read_with_version(rid)[0]

      def write(self, rid, payload, expected_version=None):
        cur = self.docs.get(rid)
        new_ver = (cur['version'] if cur else 0) + 1
        self.docs[rid] = {'blob': bytes(payload), 'version': new_ver}
        return new_ver

      def delete(self, rid):
        self.docs.pop(rid, None)

      def count(self):
        return len(self.docs)

    orig_rm = web_app.room_manager
    try:
      rm = web_app.RoomManager(data_dir='/tmp/unused', pepper=pepper, storage=BlockingStorage())
      web_app.room_manager = rm
      room_a = rm.enter_room(phrase_a, confirm_create=True)['room']

      result_b = {}

      def _load_b():
        result_b.update(rm.enter_room(phrase_b, confirm_create=True))

      t = threading.Thread(target=_load_b, daemon=True)
      t.start()
      self.assertTrue(entered_b.wait(timeout=2.0))

      # While Room B is blocked in slow Firestore I/O, Room A remains instant!
      t0 = time.monotonic()
      self.assertIs(rm.get_room(room_a.room_id), room_a)
      self.assertTrue(rm.enter_room(phrase_a)['ok'])
      elapsed = time.monotonic() - t0
      self.assertLess(elapsed, 0.5)

      release_b.set()
      t.join(timeout=3.0)
      self.assertTrue(result_b.get('ok'))
    finally:
      release_b.set()
      web_app.room_manager = orig_rm

  def test_robots_txt_noindex_and_require_room_for_lab(self):
    import app as web_app

    with tempfile.TemporaryDirectory() as tmpdir:
      orig_rm = web_app.room_manager
      orig_flag = os.environ.get('GOFISH_REQUIRE_ROOM_FOR_LAB')
      os.environ['GOFISH_REQUIRE_ROOM_FOR_LAB'] = '1'
      try:
        web_app.room_manager = web_app.RoomManager(data_dir=tmpdir)
        c = web_app.app.test_client()

        robots = c.get('/robots.txt')
        self.assertEqual(robots.status_code, 200)
        self.assertIn('text/plain', robots.content_type)
        self.assertIn('Disallow: /', robots.get_data(as_text=True))

        for path in ('/', '/healthz', '/league'):
          resp = c.get(path)
          self.assertEqual(resp.status_code, 200)
          self.assertEqual(resp.headers.get('X-Robots-Tag'), 'noindex, nofollow')

        # Unauthenticated /api/ask_bot is blocked with 401 when flag is set.
        blocked = c.post(
            '/api/ask_bot',
            json={'bot_key': 'heuristic', 'hand_ids': [0, 1, 2, 3, 4, 5], 'shown_id': 6},
        )
        self.assertEqual(blocked.status_code, 401)
        self.assertTrue(blocked.get_json().get('locked'))

        # Unlock a room -> /api/ask_bot succeeds.
        c.post(
            '/api/enter_room',
            json={'phrase': 'Two roads diverged in a yellow wood', 'confirm_create': True},
        )
        allowed = c.post(
            '/api/ask_bot',
            json={'bot_key': 'heuristic', 'hand_ids': [0, 1, 2, 3, 4, 5], 'shown_id': 6},
        )
        self.assertEqual(allowed.status_code, 200)
        self.assertTrue(allowed.get_json().get('ok'))
      finally:
        web_app.room_manager = orig_rm
        if orig_flag is None:
          os.environ.pop('GOFISH_REQUIRE_ROOM_FOR_LAB', None)
        else:
          os.environ['GOFISH_REQUIRE_ROOM_FOR_LAB'] = orig_flag

  def test_structured_ops_logging_omits_sensitive_data(self):
    import json
    import app as web_app

    secret_phrase = 'Two roads diverged in a yellow wood'
    player_name = 'SuperSecretPlayerName'
    with tempfile.TemporaryDirectory() as tmpdir:
      orig_rm = web_app.room_manager
      try:
        web_app.room_manager = web_app.RoomManager(data_dir=tmpdir)
        c = web_app.app.test_client()
        with self.assertLogs('gofish.ops', level='INFO') as cm:
          created = c.post(
              '/api/enter_room',
              json={'phrase': secret_phrase, 'confirm_create': True},
              environ_base={'REMOTE_ADDR': '203.0.113.77'},
          ).get_json()
          room_id = created['room_id']
          c.post('/join', json={'name': player_name})
          # Trigger enter rate limit hit.
          for _ in range(web_app.ENTER_RATE_LIMIT_MAX + 1):
            c.post(
                '/api/enter_room',
                json={'phrase': 'too short'},
                environ_base={'REMOTE_ADDR': '203.0.113.77'},
            )
          web_app.room_manager.delete_room(room_id, only_if_onboarding=False)

        events = [json.loads(r.getMessage()) for r in cm.records]
        names = {e['event'] for e in events}
        self.assertIn('room_created', names)
        self.assertIn('limit_hit', names)
        self.assertIn('room_deleted', names)

        joined = '\n'.join(r.getMessage() for r in cm.records)
        self.assertNotIn(secret_phrase, joined)
        self.assertNotIn(player_name, joined)
        self.assertNotIn(room_id, joined)
        self.assertNotIn('203.0.113.77', joined)
      finally:
        web_app.room_manager = orig_rm


if __name__ == '__main__':
  unittest.main()
