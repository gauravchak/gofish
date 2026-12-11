# How to Build a Multiplayer Web App (Flask + JavaScript)

> **The big idea:** A web game has two halves that talk over HTTP. **Python (Flask)** on the server owns the rules, cards, and encrypted save files. **HTML, CSS, and JavaScript** in each player's browser draws the cards on screen and asks the server for updates every 750 milliseconds.

---

## 1. The Client–Server Loop

When you open `http://localhost:7171` on your phone or laptop:

1. **Flask serves one HTML page** (`GET /` in [`app.py`](../app.py) returns [`templates/index.html`](../templates/index.html)).
2. **JavaScript polls `GET /state` every 750ms** to ask: *"What does the table look like right now for my device?"*
3. **Flask builds a personalized JSON snapshot** using `engine.get_ui_state(device_id)`:
   - It sends **your** 6 cards (`hand`), the top `shown` card, `turn`, `phase` (`"DRAW"` or `"DISCARD"`), and the family `leaderboard`.
   - It **never** sends other players' hidden cards or the hidden deck order — even if someone inspects network traffic in DevTools, they cannot cheat.
4. **When you tap a card or button**, JavaScript sends a `POST` request (`/draw`, `/discard`, `/reorder`, `/sort_hand`, `/join`, `/leave_lobby`, `/api/phone_a_friend`), Flask updates the `GameEngine` under a thread lock, and JavaScript immediately calls `refresh()` to redraw.

---

## 2. How `div id="..."` Lets JavaScript Change Text and Behavior on Your Turn

In [`templates/index.html`](../templates/index.html), every region of the screen has a unique HTML `id`:

```html
<div class="box" id="myHandBox">
  <div id="handPrompt">Your Hand (Tap a card to move it to the front of your hand):</div>
  <div id="hand"></div>
  <div id="actionHint" class="hint"></div>
</div>
```

Because JavaScript can grab any element by its `id` with `document.getElementById('...')`, **the exact same `div` changes both its message and what tapping a card does depending on the game state!**

### Example: Reordering vs. Putting Down a Card *(simplified from `templates/index.html`)*

In `refresh()`, JavaScript checks two booleans from `/state`:

```javascript
const canDiscard = Boolean(
  data.started && !data.winner && data.turn === data.my_player && data.phase === 'DISCARD'
);
```

1. **Change the prompt text using `#handPrompt`:**
   - When `canDiscard` is `true`, JavaScript sets:
     `document.getElementById('handPrompt').innerText = 'Your Turn — Tap a card to put down!';`
   - When it is **not** your turn (or you are in `DRAW` phase), it switches the text back to:
     `'Your Hand (Tap a card to move it to the front of your hand):'`
2. **Change what tapping a card does inside `#hand`:**
   - Each card `<div>` gets an `onclick` handler:
     ```javascript
     div.onclick = () => {
       canDiscard ? post('/discard', {index: idx}) : post('/reorder', {index: idx});
     };
     ```
   - **Not your turn (or `DRAW` phase):** tapping a card calls `/reorder`, which moves that card to the front of your hand so you can organize your sets while waiting!
   - **Your turn in `DISCARD` phase:** tapping a card calls `/discard` to put that card onto the Shown pile (unless it's the exact card you just picked from Shown, which `forbidden_discard_idx` blocks!).

### Other Key `id`s That Drive the UI
- **`#gateBox` vs. `#lobbyBox` vs. `#gameArea`:** One page contains all three screens. `showGate()`, `hideGate()`, and `refresh()` toggle `style.display = 'block'` or `'none'` so switching between the passphrase screen, Family Home lobby, and live card table feels instant with zero page reloads.
- **`#phoneFriendBox`:** Hidden (`display: none`) unless `isMyTurn` is true, and `#coachAdviceBox` automatically clears whenever `game_id`, `turn`, or `phase` changes.
- **`#deadCardsBox`:** A collapsible drawer showing buried cards from `data.discard_pile` (so humans have the same legal discard-pile memory as bots).
- **Card CSS States (`.card-new`, `.card-in-set`, `.card-locked`, `.pile-active`):** `get_ui_state()` sends `last_drawn_idx`, `complete_set_indices`, and `forbidden_discard_idx` so JavaScript can visually highlight newly drawn cards, formed 3-card sets, and active draw piles using pure CSS classes.
- **`#tabGameBtn` / `#tabChatBtn` & `#turnTabDot`:** On mobile, tapping **Chat** slides `#chatPane` into view without leaving the page. If it becomes your turn while you are chatting, `#turnTabDot` and `#chatTurnBanner` appear and trigger Web Audio + `navigator.vibrate`.

---

## 3. Keeping Mobile Taps Smooth (Differential DOM Updates)

If JavaScript blindly ran `handEl.innerHTML = ''` every 750ms while polling `/state`, tapping a card on a phone would occasionally fail because the card DOM node gets destroyed mid-tap!

To prevent this, [`templates/index.html`](../templates/index.html) keeps **cache keys** like `lastHandKey` (tracking `hand`, `canDiscard`, `lock`, `drawn`, `sets`, and `armed`), `lastPlayersBarKey`, `lastLeaderboardKey`, and `lastRecentGamesKey` *(simplified below)*:

```javascript
const handKey = JSON.stringify({hand: data.hand, canDiscard, forbidden: data.forbidden_discard_idx});
if (handKey !== lastHandKey) {
  lastHandKey = handKey;
  // Only rebuild the card DOM elements when something actually changed!
}
```

Whenever nothing changed between polls, JavaScript skips rebuilding `#hand`, keeping mobile taps rock-solid.

---

## 4. Sessions, Encrypted Rooms, & Zero-Storage Chat

- **Multiple Families (`RoomManager`):** [`app.py`](../app.py) keeps each family in an isolated `RoomState` keyed by an opaque `room_id` derived (`HMAC-SHA256`) from their 20+ character secret phrase.
- **Browser Identity (Cookies, Not IP):** Each browser receives a signed `HttpOnly` cookie (`device_id`) so two phones on the same home Wi-Fi never collide on IP address, and refreshing a tab reconnects you to your seat.
- **Encrypted at Rest (`game/crypto_store.py`):** Each family's leaderboard and last 5 games are encrypted on disk with **AES-256-GCM** using a `scrypt`-derived key held in RAM only while the room is active.
- **WhatsApp-Style Ephemeral Chat:** Chat messages are **never** saved on the server; they sit in a recipient's RAM-only outbox until their next `/state` poll pops and deletes them, and are stored only in `localStorage` on each player's device.
- **Thread Safety (`room.lock`):** Because multiple family phones poll `/state` or `POST /draw` concurrently while `_bot_turn_loop` plays computer turns in a background thread, every `RoomState` wraps `GameEngine` mutations in a `threading.Lock` so two requests can never pop the same card from `engine.deck`.
- **Client Polish vs. Server Authority:** Disabling a locked card in JavaScript (`isLocked`) gives instant visual feedback, but the *real* anti-cheat rule is always enforced on the server inside `GameEngine.discard()` ([`game/engine.py`](../game/engine.py)).
- **UI Card Order vs. Canonical ML Order:** Tapping a card to `/reorder` or `/sort_hand` only changes your visual hand order; `GameEngine.get_observation()` always runs `sort_cards()` so bots and logs stay 100% invariant to how humans organize their cards.

---

## 5. Testing a Web App Locally (Unit Tests + Playwright)

- **Python `unittest` + Flask `test_client()`** ([`tests/test_family.py`](../tests/test_family.py)): Fast in-memory tests for rules, encryption, rate limits, and API routes.
- **Playwright Browser E2E** ([`tests/test_e2e_playwright.py`](../tests/test_e2e_playwright.py)): Launches real headless Chromium contexts (`390×844` mobile viewports) with independent cookie jars so one test can verify Alice, Bob, an Observer, and a second isolated Family interacting in real time.

---

## Student Challenges

1. **Add a Keyboard Shortcut:** In [`templates/index.html`](../templates/index.html), add a `keydown` listener so desktop players can press `1`–`7` to discard/reorder cards or `H` / `S` to draw from Hidden or Shown.
2. **Add a Win-Streak Counter:** Track each player's current win streak in [`game/family.py`](../game/family.py) and display a `🔥 3` badge next to their name on the Skill Leaderboard.
3. **Replace Polling with SSE:** Try adding a `/stream` Server-Sent Events endpoint in [`app.py`](../app.py) so browsers receive updates immediately when any player acts instead of polling `/state` every 750ms.
