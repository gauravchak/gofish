"""Playwright end-to-end tests for passphrase-gated rooms, cookies, and mobile UI."""

import os
import tempfile
import threading
import unittest

from werkzeug.serving import make_server

import app as web_app


class TestPlaywrightE2E(unittest.TestCase):
  """Boots a local threaded Flask server and drives isolated Chromium contexts."""

  def test_passphrase_gate_multiplayer_reconnect_observer_and_isolation(self):
    from playwright.sync_api import sync_playwright

    with tempfile.TemporaryDirectory() as tmpdir:
      orig_rm = web_app.room_manager
      web_app.room_manager = web_app.RoomManager(data_dir=tmpdir)
      server = make_server('127.0.0.1', 0, web_app.app, threaded=True)
      port = server.server_port
      base_url = f'http://127.0.0.1:{port}'
      srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
      srv_thread.start()

      try:
        with sync_playwright() as p:
          browser = p.chromium.launch(headless=True)
          try:
            ctx_alice = browser.new_context(
                viewport={'width': 390, 'height': 844}
            )
            ctx_bob = browser.new_context(
                viewport={'width': 390, 'height': 844}
            )
            ctx_obs = browser.new_context(
                viewport={'width': 390, 'height': 844}
            )
            ctx_other_family = browser.new_context(
                viewport={'width': 390, 'height': 844}
            )

            page_a = ctx_alice.new_page()
            page_b = ctx_bob.new_page()
            page_o = ctx_obs.new_page()
            page_f2 = ctx_other_family.new_page()
            csp_errors = []
            for pg in (page_a, page_b, page_o, page_f2):
              pg.on('console', lambda m: csp_errors.append(m.text) if 'Content Security Policy' in m.text else None)
              pg.on('pageerror', lambda e: csp_errors.append(str(e)))

            # 1. Alice hits landing gate; short phrase rejected; valid phrase prompts confirm.
            page_a.goto(base_url, wait_until='domcontentloaded')
            page_a.locator('#gateBox').wait_for(state='visible')
            page_a.fill('#phraseInput', 'too short')
            page_a.click('#enterRoomBtn')
            page_a.locator('#gateHint').wait_for(state='visible')
            self.assertIn('at least 20', page_a.inner_text('#gateHint'))

            phrase1 = 'Two roads diverged in a yellow wood'
            page_a.fill('#phraseInput', phrase1)
            page_a.click('#enterRoomBtn')
            page_a.locator('#confirmCreateBox').wait_for(state='visible')
            page_a.click('#confirmCreateBtn')
            page_a.locator('#lobbyBox').wait_for(state='visible')
            # Simplified lobby has only Join Game and Quick Play Solo (no manual bot dropdown).
            self.assertEqual(page_a.locator('#botSelect').count(), 0)
            self.assertEqual(page_a.locator('#addBotBtn').count(), 0)
            self.assertTrue(page_a.locator('#joinBtn').is_visible())
            self.assertTrue(page_a.locator('#quickPlayBtn').is_visible())
            self.assertFalse(page_a.locator('#startBtn').is_visible())

            page_a.fill('#nameInput', 'Alice')
            page_a.click('#joinBtn')
            page_a.wait_for_function(
                "() => document.getElementById('myIdentity').innerText.includes('Alice')"
            )
            self.assertFalse(page_a.locator('#joinBtn').is_visible())
            self.assertTrue(page_a.locator('#quickPlayBtn').is_visible())

            # 2. Bob enters the same secret phrase directly (no shareable invite link).
            page_b.goto(base_url, wait_until='domcontentloaded')
            self.assertEqual(page_b.locator('#copyInviteBtn').count(), 0)
            page_b.fill('#phraseInput', phrase1)
            page_b.click('#enterRoomBtn')
            page_b.locator('#lobbyBox').wait_for(state='visible')
            page_b.wait_for_function(
                "() => document.getElementById('lobbyRoster').innerText.includes('Alice')"
            )
            page_b.fill('#nameInput', 'Bob')
            page_b.click('#joinBtn')
            page_b.wait_for_function(
                "() => !document.getElementById('startBtn').disabled"
            )
            page_b.click('#startBtn')
            page_b.locator('#gameArea').wait_for(state='visible')

            # 3. Alice reloads her browser tab -> cookie auto-reconnects her to her seat!
            page_a.reload(wait_until='domcontentloaded')
            page_a.locator('#gameArea').wait_for(state='visible')
            page_a.wait_for_function(
                "() => document.getElementById('lockedPlayerBadge').innerText.includes('Alice')"
            )
            page_a.locator('#myHandBox').wait_for(state='visible')

            # 4. Observer Carol enters same phrase mid-game -> Observer Mode (no hand!).
            page_o.goto(base_url, wait_until='domcontentloaded')
            page_o.fill('#phraseInput', phrase1)
            page_o.click('#enterRoomBtn')
            page_o.locator('#gameArea').wait_for(state='visible')
            page_o.wait_for_function(
                "() => document.getElementById('lockedPlayerBadge').innerText.includes('Observing')"
            )
            self.assertFalse(page_o.locator('#myHandBox').is_visible())

            # 5. Different family phrase sees a completely isolated empty lobby.
            phrase2 = 'Shall I compare thee to a summer day'
            page_f2.goto(base_url, wait_until='domcontentloaded')
            page_f2.fill('#phraseInput', phrase2)
            page_f2.click('#enterRoomBtn')
            page_f2.locator('#confirmCreateBtn').click()
            page_f2.locator('#lobbyBox').wait_for(state='visible')
            self.assertIn(
                'Players joined: 0 / 4', page_f2.inner_text('#lobbyInfo')
            )

            # 6. Stop Game returns seated players & observers to Family Home.
            page_a.on('dialog', lambda d: d.accept())
            page_a.click('#stopGameBtn')
            page_a.locator('#lobbyBox').wait_for(state='visible')
            page_o.locator('#lobbyBox').wait_for(state='visible')

            # 7. Persistent room deletion modal requires matching phrase and deletes cleanly.
            page_f2.click('#deleteRoomBtn')
            page_f2.locator('#deleteRoomModal').wait_for(state='visible')
            page_f2.fill('#deletePhraseInput', phrase2)
            page_f2.click('#confirmDeleteRoomBtn')
            page_f2.locator('#gateBox').wait_for(state='visible')
            page_f2.locator('#gateNotice').wait_for(state='visible')
            self.assertIn('permanently deleted', page_f2.inner_text('#gateNotice'))
            self.assertEqual(csp_errors, [])
          finally:
            browser.close()
      finally:
        server.shutdown()
        server.server_close()
        web_app.room_manager = orig_rm

  def test_phone_a_friend_mobile_chat_remember_switch_and_recent_games(self):
    import time
    from playwright.sync_api import sync_playwright

    with tempfile.TemporaryDirectory() as tmpdir:
      orig_rm = web_app.room_manager
      web_app.room_manager = web_app.RoomManager(data_dir=tmpdir)
      server = make_server('127.0.0.1', 0, web_app.app, threaded=True)
      port = server.server_port
      base_url = f'http://127.0.0.1:{port}'
      srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
      srv_thread.start()

      try:
        with sync_playwright() as p:
          browser = p.chromium.launch(headless=True)
          try:
            ctx_a = browser.new_context(viewport={'width': 390, 'height': 844})
            ctx_b = browser.new_context(viewport={'width': 390, 'height': 844})
            page_a = ctx_a.new_page()
            page_b = ctx_b.new_page()

            phrase = 'I wandered lonely as a cloud'
            page_a.goto(base_url, wait_until='domcontentloaded')
            page_a.fill('#phraseInput', phrase)
            page_a.check('#rememberPhraseChk')
            page_a.click('#enterRoomBtn')
            page_a.click('#confirmCreateBtn')
            page_a.locator('#lobbyBox').wait_for(state='visible')
            page_a.fill('#nameInput', 'Alice')
            page_a.click('#joinBtn')

            page_b.goto(base_url, wait_until='domcontentloaded')
            page_b.fill('#phraseInput', phrase)
            page_b.click('#enterRoomBtn')
            page_b.locator('#lobbyBox').wait_for(state='visible')
            page_b.fill('#nameInput', 'Bob')
            page_b.click('#joinBtn')
            page_b.wait_for_function("() => !document.getElementById('startBtn').disabled")
            page_b.click('#startBtn')
            page_a.locator('#gameArea').wait_for(state='visible')
            page_b.locator('#gameArea').wait_for(state='visible')

            # 1. Phone a Friend: visible on Alice's turn, hidden on Bob's turn.
            page_a.locator('#phoneFriendBox').wait_for(state='visible')
            self.assertFalse(page_b.locator('#phoneFriendBox').is_visible())
            page_a.select_option('#coachBotSelect', 'heuristic')
            page_a.click('#phoneFriendBtn')
            page_a.locator('#coachAdviceBox').wait_for(state='visible')
            self.assertIn('Heuristic', page_a.inner_text('#coachAdviceBox'))

            # Draw Hidden -> advice resets for DISCARD, then Phone a Friend shows 7-card ranking!
            page_a.click('.card.deck')
            page_a.wait_for_function(
                "() => document.getElementById('coachAdviceBox').style.display === 'none'"
            )
            page_a.click('#phoneFriendBtn')
            page_a.locator('#coachAdviceBox').wait_for(state='visible')
            self.assertIn('Put down', page_a.inner_text('#coachAdviceBox'))

            # 2. Mobile Game <-> Chat tab switching & unread badge.
            page_a.click('#tabChatBtn')
            page_a.fill('#chatInput', 'Good luck!')
            page_a.click('#chatSendBtn')
            page_b.locator('#chatUnreadBadge').wait_for(state='visible')
            self.assertEqual(page_b.inner_text('#chatUnreadBadge'), '1')
            page_b.click('#tabChatBtn')
            page_b.wait_for_function(
                "() => document.getElementById('chatMessages').innerText.includes('Good luck!')"
            )
            page_a.click('#tabGameBtn')
            page_b.click('#tabGameBtn')

            # 3. Finish game -> auto deal analysis -> Last 5 Games clickable on Family Home!
            room_id = page_a.evaluate("fetch('/state').then(r => r.json()).then(d => d.room_id)")
            room = web_app.room_manager.get_room(room_id)
            with room.lock:
              room.engine.winner = 'Alice'
              room.engine.winner_idx = 0
            web_app.schedule_deal_analysis_if_needed(room)
            deadline = time.monotonic() + 8.0
            while time.monotonic() < deadline:
              if room.last_deal_analysis is not None:
                break
              time.sleep(0.05)

            page_a.on('dialog', lambda d: d.accept())
            page_a.click('#stopGameBtn')
            page_a.locator('#recentGamesBox').wait_for(state='visible')
            page_a.locator('#recentGamesList button').first.click()
            page_a.locator('#recentGamesList .analysis-box').wait_for(state='visible')

            # 4. Remember-on-device auto-unlocks a fresh tab; Switch Family locks & clears it.
            page_a2 = ctx_a.new_page()
            page_a2.goto(base_url, wait_until='domcontentloaded')
            page_a2.locator('#lobbyBox').wait_for(state='visible')
            page_a2.click('#switchFamilyBtn')
            page_a2.locator('#gateBox').wait_for(state='visible')
          finally:
            browser.close()
      finally:
        server.shutdown()
        server.server_close()
        web_app.room_manager = orig_rm

  def test_whats_this_full_onboarding_tour_and_cleanup(self):
    import glob
    from playwright.sync_api import sync_playwright

    with tempfile.TemporaryDirectory() as tmpdir:
      orig_rm = web_app.room_manager
      web_app.room_manager = web_app.RoomManager(data_dir=tmpdir)
      server = make_server('127.0.0.1', 0, web_app.app, threaded=True)
      port = server.server_port
      base_url = f'http://127.0.0.1:{port}'
      srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
      srv_thread.start()

      try:
        with sync_playwright() as p:
          browser = p.chromium.launch(headless=True)
          try:
            ctx = browser.new_context(viewport={'width': 390, 'height': 844})
            page = ctx.new_page()

            page.goto(base_url, wait_until='domcontentloaded')
            page.locator('#gateBox').wait_for(state='visible')
            # Phrase input is visible text; chat tabs hidden at gate.
            self.assertEqual(page.get_attribute('#phraseInput', 'type'), 'text')
            self.assertFalse(page.locator('#segTabs').is_visible())

            # Quick Rules modal works from Gate.
            page.click('#gateRulesBtn')
            page.locator('#rulesModal').wait_for(state='visible')
            page.click('#rulesModal button:has-text("Got It")')
            page.locator('#rulesModal').wait_for(state='hidden')

            # Start "What's this?" onboarding tour.
            page.click('#whatsThisBtn')
            page.locator('#tourCard').wait_for(state='visible')
            self.assertIn('Welcome to Family Rummy', page.inner_text('#tourTitle'))

            # Step 1: Random 6-word passphrase auto-generated (66 bits).
            page.click('#tourActions button:has-text("Start Tour")')
            page.wait_for_function(
                "() => document.getElementById('phraseInput').value.trim().split(/\\s+/).length === 6"
            )
            page.click('#tourActions button:has-text("Next")')

            # Step 2: Enter Family Room -> Confirm Create -> Lobby.
            page.click('#enterRoomBtn')
            page.locator('#confirmCreateBtn').wait_for(state='visible')
            self.assertIn('Confirm New Room', page.inner_text('#tourTitle'))
            page.click('#confirmCreateBtn')

            page.locator('#lobbyBox').wait_for(state='visible')
            page.locator('#onboardingRoomBadge').wait_for(state='visible')
            page.wait_for_function(
                "() => document.getElementById('tourTitle').innerText.includes('Welcome to the Family Lobby')"
            )
            self.assertEqual(page.inner_text('#tourStepBadge').upper(), 'STEP 3 OF 6')
            self.assertEqual(page.input_value('#nameInput'), 'Guest')
            self.assertFalse(page.locator('#datasetBadge').is_visible())
            room_id = page.evaluate("fetch('/state').then(r => r.json()).then(d => d.room_id)")
            enc_files = glob.glob(os.path.join(tmpdir, 'families', '*.json.enc'))
            self.assertEqual(len(enc_files), 0)

            # Step 3: Quick Play Solo -> Goal -> Draw -> Discard -> Companion Bar.
            page.click('#quickPlayBtn')
            page.locator('#gameArea').wait_for(state='visible')
            page.wait_for_function(
                "() => document.getElementById('gamePlayersBar').innerText.includes('Random Bot')"
            )
            page.wait_for_function(
                "() => document.getElementById('tourTitle').innerText.includes('Two Sets of 3')"
            )
            goal_overlap = page.evaluate("""() => {
              const c = document.getElementById('tourCard').getBoundingClientRect();
              const r = document.getElementById('tourSpotlightRing').getBoundingClientRect();
              return !(c.right <= r.left || c.left >= r.right || c.bottom <= r.top || c.top >= r.bottom);
            }""")
            self.assertFalse(goal_overlap)
            page.click('#tourActions button:has-text("Got it")')
            page.wait_for_function(
                "() => document.getElementById('tourTitle').innerText.includes('Draw 1 Card')"
            )
            page.click('#hiddenDeckCard')
            page.wait_for_function(
                "() => document.getElementById('tourTitle').innerText.includes('Put 1 Card Down')"
            )
            page.locator('#hand .card:not(.card-locked)').first.click()
            page.locator('#tourMiniBar').wait_for(state='visible')

            # Finish game cleanly and verify Tour Complete + Delete Practice Room.
            room = web_app.room_manager.get_room(room_id)
            with room.lock:
              room.engine.winner = 'Guest'
              room.engine.winner_idx = 0
            page.locator('#tourCard').wait_for(state='visible')
            self.assertIn('Practice Hand', page.inner_text('#tourTitle'))
            page.click('#tourActions button:has-text("Delete Practice Room")')

            page.locator('#gateBox').wait_for(state='visible')
            page.locator('#gateNotice').wait_for(state='visible')
            self.assertIn('Practice room deleted', page.inner_text('#gateNotice'))
            self.assertEqual(glob.glob(os.path.join(tmpdir, 'families', '*.json.enc')), [])
            self.assertIsNone(
                page.evaluate("localStorage.getItem('gofish_saved_family_phrase_v1')")
            )
          finally:
            browser.close()
      finally:
        server.shutdown()
        server.server_close()
        web_app.room_manager = orig_rm


if __name__ == '__main__':
  unittest.main()
