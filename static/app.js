const queryStr = '';
const NEW_PLAYER_OPTION = '__NEW__';
const SAVED_PHRASE_KEY = 'gofish_saved_family_phrase_v1';
const SOUND_MUTE_KEY = 'gofish_sound_muted_v1';
const TWO_TAP_KEY = 'gofish_two_tap_discard_v1';
const TOUR_STORAGE_KEY = 'gofish_tour_state_v1';
let activePhrase = '';
let isRoomUnlocked = false;
let isOnboardingRoom = false;
let stateEpoch = 0;
let wasMyTurn = false;
let isSoundMuted = false;
let twoTapDiscard = false;
let armedDiscardIdx = null;
let deadCardsExpanded = false;
let lastDeadCardsKey = '';
let celebratedWinGameId = '';
try {
  isSoundMuted = localStorage.getItem(SOUND_MUTE_KEY) === '1';
  twoTapDiscard = localStorage.getItem(TWO_TAP_KEY) === '1';
} catch (e) {}
let isSubmitting = false;
let isRefreshing = false;
let isSendingChat = false;
let botOptionsLoaded = false;
let lastNameOptionsKey = '';
let activeTab = 'game';
let currentChatEpoch = '';
let currentChatScope = '';
let localChatMessages = [];
let renderedChatKeys = new Set();
let seenChatKeys = new Set();
let unreadChatCount = 0;
let toastTimer = null;
let chatErrTimer = null;
let sharedAudioCtx = null;

// Differential DOM keys prevent 750ms polling from dropping touch taps!
let lastLobbyRosterKey = '';
let lastLeaderboardKey = '';
let lastPlayersBarKey = '';
let lastHandKey = '';
let lastMovesKey = '';
let lastArenaHandsKey = '';
let lastWinBoxKey = '';

// Keep height synced cleanly with iOS Safari's visualViewport when keyboard opens.
function syncViewportHeight() {
  const h = window.visualViewport ? window.visualViewport.height : window.innerHeight;
  document.documentElement.style.setProperty('--app-h', `${Math.round(h)}px`);
  if (window.scrollY !== 0) window.scrollTo(0, 0);
  if (activeTab === 'chat') {
    const box = document.getElementById('chatMessages');
    const input = document.getElementById('chatInput');
    if (box && (document.activeElement === input || (box.scrollHeight - box.scrollTop - box.clientHeight) < 80)) {
      requestAnimationFrame(() => { box.scrollTop = box.scrollHeight; });
    }
  }
}
if (window.visualViewport) {
  window.visualViewport.addEventListener('resize', syncViewportHeight);
  window.visualViewport.addEventListener('scroll', syncViewportHeight);
}
window.addEventListener('resize', syncViewportHeight);
syncViewportHeight();

// Unlock Web Audio on first user touch so iOS Safari allows turn chimes from chat!
function unlockAudio() {
  try {
    const AudioCls = window.AudioContext || window.webkitAudioContext;
    if (!AudioCls) return;
    if (!sharedAudioCtx) sharedAudioCtx = new AudioCls();
    if (sharedAudioCtx.state === 'suspended') sharedAudioCtx.resume();
  } catch (e) {}
}
window.addEventListener('pointerdown', unlockAudio, {once: true});

function syncSoundButton() {
  const btn = document.getElementById('muteBtn');
  if (btn) btn.innerText = isSoundMuted ? '🔇' : '🔊';
  const chk = document.getElementById('twoTapDiscardChk');
  if (chk) chk.checked = twoTapDiscard;
}

function toggleSoundMute() {
  isSoundMuted = !isSoundMuted;
  try { localStorage.setItem(SOUND_MUTE_KEY, isSoundMuted ? '1' : '0'); } catch (e) {}
  syncSoundButton();
}

function toggleTwoTapDiscard() {
  const chk = document.getElementById('twoTapDiscardChk');
  twoTapDiscard = Boolean(chk && chk.checked);
  armedDiscardIdx = null;
  lastHandKey = '';
  try { localStorage.setItem(TWO_TAP_KEY, twoTapDiscard ? '1' : '0'); } catch (e) {}
}

function toggleDeadCards() {
  deadCardsExpanded = !deadCardsExpanded;
  document.getElementById('deadCardsGrid').style.display = deadCardsExpanded ? 'flex' : 'none';
  document.getElementById('deadCardsArrow').innerText = deadCardsExpanded ? '▾' : '▸';
}

function celebrateWin() {
  if (!isSoundMuted) {
    try {
      const AudioCls = window.AudioContext || window.webkitAudioContext;
      if (AudioCls) {
        if (!sharedAudioCtx) sharedAudioCtx = new AudioCls();
        if (sharedAudioCtx.state === 'suspended') sharedAudioCtx.resume();
        [523.25, 659.25, 783.99, 1046.5].forEach((freq, i) => {
          const osc = sharedAudioCtx.createOscillator();
          const g = sharedAudioCtx.createGain();
          const t0 = sharedAudioCtx.currentTime + i * 0.09;
          osc.type = 'triangle';
          osc.frequency.setValueAtTime(freq, t0);
          g.gain.setValueAtTime(0.12, t0);
          g.gain.exponentialRampToValueAtTime(0.001, t0 + 0.35);
          osc.connect(g); g.connect(sharedAudioCtx.destination);
          osc.start(t0); osc.stop(t0 + 0.35);
        });
      }
    } catch (e) {}
  }
  const layer = document.createElement('div');
  layer.className = 'confetti-layer';
  const colors = ['#ffd166', '#2a9d8f', '#e76f51', '#80ed99', '#a8dadc', '#ffbe0b'];
  for (let i = 0; i < 36; i++) {
    const bit = document.createElement('div');
    bit.className = 'confetti-bit';
    bit.style.left = (Math.random() * 100).toFixed(1) + '%';
    bit.style.background = colors[i % colors.length];
    bit.style.animationDelay = (Math.random() * 0.5).toFixed(2) + 's';
    bit.style.animationDuration = (1.7 + Math.random() * 0.9).toFixed(2) + 's';
    layer.appendChild(bit);
  }
  document.body.appendChild(layer);
  setTimeout(() => layer.remove(), 2900);
}

function notifyMyTurn() {
  if (isSoundMuted) return;
  if (navigator.vibrate) {
    navigator.vibrate([200, 100, 200]);
  }
  try {
    const AudioCls = window.AudioContext || window.webkitAudioContext;
    if (!AudioCls) return;
    if (!sharedAudioCtx) sharedAudioCtx = new AudioCls();
    if (sharedAudioCtx.state === 'suspended') sharedAudioCtx.resume();
    const osc = sharedAudioCtx.createOscillator();
    const gain = sharedAudioCtx.createGain();
    osc.type = 'sine';
    osc.frequency.setValueAtTime(587.33, sharedAudioCtx.currentTime);
    osc.frequency.exponentialRampToValueAtTime(880, sharedAudioCtx.currentTime + 0.15);
    gain.gain.setValueAtTime(0.15, sharedAudioCtx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.001, sharedAudioCtx.currentTime + 0.4);
    osc.connect(gain);
    gain.connect(sharedAudioCtx.destination);
    osc.start();
    osc.stop(sharedAudioCtx.currentTime + 0.4);
  } catch (e) {}
}

function colorClass(label) {
  return (label.includes('♥') || label.includes('♦')) ? 'red' : '';
}

function switchTab(tab) {
  activeTab = (tab === 'chat') ? 'chat' : 'game';
  const isChat = (activeTab === 'chat');
  const gamePane = document.getElementById('gamePane');
  const chatPane = document.getElementById('chatPane');

  gamePane.classList.toggle('pane-active', !isChat);
  chatPane.classList.toggle('pane-active', isChat);
  gamePane.setAttribute('aria-hidden', String(isChat));
  chatPane.setAttribute('aria-hidden', String(!isChat));

  document.getElementById('tabGameBtn').classList.toggle('seg-active', !isChat);
  document.getElementById('tabChatBtn').classList.toggle('seg-active', isChat);

  if (isChat) {
    markAllChatSeen();
    hideChatToast();
    scrollChatToBottom(false);
  } else {
    document.getElementById('chatInput').blur();
  }
  if (typeof tourState !== 'undefined' && tourState.active) {
    syncTourPosition(currentTourTargetId, currentTourCenterWhenNone);
  }
}

function chatStorageKey(scope) {
  return `gofish_device_chat_v1_${scope}`;
}

function loadDeviceChat(scope) {
  try {
    const raw = localStorage.getItem(chatStorageKey(scope));
    const parsed = raw ? JSON.parse(raw) : [];
    return Array.isArray(parsed) ? parsed.slice(-120) : [];
  } catch (e) {
    return [];
  }
}

function saveDeviceChat() {
  if (!currentChatScope) return;
  try {
    localStorage.setItem(
      chatStorageKey(currentChatScope),
      JSON.stringify(localChatMessages.slice(-120))
    );
  } catch (e) {}
}

function loadSeenKeys(scope) {
  try {
    const raw = localStorage.getItem(`gofish_seen_keys_v1_${scope}`);
    const arr = raw ? JSON.parse(raw) : [];
    return new Set(Array.isArray(arr) ? arr.slice(-200) : []);
  } catch (e) {
    return new Set();
  }
}

function saveSeenKeys() {
  if (!currentChatScope) return;
  try {
    localStorage.setItem(
      `gofish_seen_keys_v1_${currentChatScope}`,
      JSON.stringify(Array.from(seenChatKeys).slice(-200))
    );
  } catch (e) {}
}

function markAllChatSeen() {
  localChatMessages.forEach((m) => {
    if (m.key) seenChatKeys.add(m.key);
  });
  saveSeenKeys();
  unreadChatCount = 0;
  document.getElementById('chatUnreadBadge').hidden = true;
}

function clearLocalChat() {
  localChatMessages = [];
  renderedChatKeys = new Set();
  seenChatKeys = new Set();
  unreadChatCount = 0;
  if (currentChatScope) {
    try {
      localStorage.removeItem(chatStorageKey(currentChatScope));
      localStorage.removeItem(`gofish_seen_keys_v1_${currentChatScope}`);
    } catch (e) {}
  }
  resetChatDomEmpty();
  document.getElementById('chatUnreadBadge').hidden = true;
}

function resetChatDomEmpty() {
  const box = document.getElementById('chatMessages');
  box.textContent = '';
  const empty = document.createElement('div');
  empty.id = 'chatEmpty';
  empty.className = 'chat-empty';
  empty.innerHTML = '💬 Say hi to the table! Chats live <strong>only on your device</strong> — switch back to <strong>🃏 Game</strong> anytime.';
  box.appendChild(empty);
}

function hideChatToast() {
  if (toastTimer) {
    clearTimeout(toastTimer);
    toastTimer = null;
  }
  document.getElementById('chatPreviewToast').hidden = true;
}

function showChatToast(msg) {
  const el = document.getElementById('chatPreviewToast');
  el.innerText = `💬 ${msg.sender}: ${msg.text}`;
  el.hidden = false;
  if (toastTimer) clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { el.hidden = true; }, 3500);
}

function scrollChatToBottom(smooth) {
  const box = document.getElementById('chatMessages');
  if (smooth) {
    box.scrollTo({top: box.scrollHeight, behavior: 'smooth'});
  } else {
    box.scrollTop = box.scrollHeight;
  }
  document.getElementById('chatJumpBottomBtn').hidden = true;
}

function showChatError(msg) {
  const el = document.getElementById('chatErr');
  if (chatErrTimer) {
    clearTimeout(chatErrTimer);
    chatErrTimer = null;
  }
  if (!msg) {
    el.hidden = true;
    el.innerText = '';
    return;
  }
  el.innerText = msg;
  el.hidden = false;
  chatErrTimer = setTimeout(() => { el.hidden = true; }, 2500);
}

async function sendChat(text, kind = 'text') {
  const clean = (text || '').trim();
  if (!clean || isSendingChat) return;
  isSendingChat = true;
  const sendBtn = document.getElementById('chatSendBtn');
  if (sendBtn) sendBtn.disabled = true;
  showChatError('');
  try {
    const res = await fetch('/chat' + queryStr, {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({text: clean, kind})
    });
    let result = {};
    try {
      result = await res.json();
    } catch (e) {
      result = {};
    }
    if (!res.ok || !result.ok) {
      showChatError(result.error || (res.status === 429 ? 'Slow down — too many messages.' : 'Could not send message.'));
      return;
    }
    if (kind === 'text') {
      document.getElementById('chatInput').value = '';
    }
    if (result.message) {
      ingestIncomingMessages(
        [result.message],
        currentChatEpoch || 'local',
        true
      );
    }
  } catch (e) {
    showChatError('Connection error — try again.');
  } finally {
    isSendingChat = false;
    if (sendBtn) sendBtn.disabled = false;
  }
}

function submitChatForm(event) {
  event.preventDefault();
  const input = document.getElementById('chatInput');
  sendChat(input.value, 'text');
}

function buildChatBubbleNode(m) {
  const row = document.createElement('div');
  if (m.kind === 'system') {
    row.className = 'bubble-row system';
    const b = document.createElement('div');
    b.className = 'bubble';
    b.textContent = m.text;
    row.appendChild(b);
    return row;
  }
  row.className = 'bubble-row ' + (m.is_self ? 'self' : 'other') + (m.kind === 'reaction' ? ' reaction' : '');
  const meta = document.createElement('div');
  meta.className = 'bubble-meta';
  meta.textContent = (m.is_self ? 'You' : m.sender) + (m.ts ? ` · ${m.ts}` : '');
  const bubble = document.createElement('div');
  bubble.className = 'bubble';
  bubble.textContent = m.text;
  row.appendChild(meta);
  row.appendChild(bubble);
  return row;
}

function ingestIncomingMessages(rawList, epoch, fromSelfSend) {
  if (!rawList || !rawList.length) return;
  const box = document.getElementById('chatMessages');
  const emptyEl = document.getElementById('chatEmpty');
  const nearBottom = (box.scrollHeight - box.scrollTop - box.clientHeight) < 56;
  let sentBySelf = fromSelfSend;
  let newestOther = null;
  const frag = document.createDocumentFragment();
  let added = 0;

  rawList.forEach((raw) => {
    const key = raw.key || `${epoch}:${raw.id}`;
    if (renderedChatKeys.has(key)) return;
    const msg = {...raw, key};
    renderedChatKeys.add(key);
    localChatMessages.push(msg);
    frag.appendChild(buildChatBubbleNode(msg));
    added += 1;
    if (msg.is_self) {
      seenChatKeys.add(key);
      sentBySelf = true;
    } else if (msg.kind !== 'system') {
      newestOther = msg;
    } else {
      seenChatKeys.add(key);
    }
  });

  if (!added) return;
  if (emptyEl) emptyEl.remove();
  if (localChatMessages.length > 120) {
    localChatMessages = localChatMessages.slice(-120);
  }
  saveDeviceChat();
  box.appendChild(frag);

  if (nearBottom || sentBySelf) {
    box.scrollTop = box.scrollHeight;
    document.getElementById('chatJumpBottomBtn').hidden = true;
  } else if (activeTab === 'chat') {
    document.getElementById('chatJumpBottomBtn').hidden = false;
  }

  if (activeTab === 'chat') {
    markAllChatSeen();
  } else if (newestOther && !seenChatKeys.has(newestOther.key)) {
    showChatToast(newestOther);
  }
}

function renderChatIncremental(data) {
  const canSend = Boolean(data.chat_can_send);
  document.getElementById('chatComposer').hidden = !canSend;
  document.getElementById('chatQuickChips').hidden = !canSend;
  const roHint = document.getElementById('chatReadOnlyHint');
  roHint.hidden = canSend;
  if (!canSend) {
    roHint.textContent = data.started
      ? 'Spectating — only joined players can send messages.'
      : 'Join the game on the Game tab to chat with the table.';
  }

  const epoch = data.chat_epoch || 'default';
  const scope = (data.my_player !== null && data.my_name)
    ? `player_${data.my_name.toLowerCase()}`
    : `guest_${epoch}`;

  if (scope !== currentChatScope) {
    currentChatScope = scope;
    localChatMessages = loadDeviceChat(scope);
    seenChatKeys = loadSeenKeys(scope);
    renderedChatKeys = new Set();
    const box = document.getElementById('chatMessages');
    if (localChatMessages.length > 0) {
      box.textContent = '';
      const frag = document.createDocumentFragment();
      localChatMessages.forEach((m) => {
        if (m.key) renderedChatKeys.add(m.key);
        frag.appendChild(buildChatBubbleNode(m));
      });
      box.appendChild(frag);
      box.scrollTop = box.scrollHeight;
    } else {
      resetChatDomEmpty();
    }
  }

  if (currentChatEpoch && epoch !== currentChatEpoch) {
    if (localChatMessages.length > 0) {
      ingestIncomingMessages(
        [{id: `sep_${Date.now()}`, kind: 'system', text: '── New Lobby Session ──', sender: 'Table', is_self: false}],
        epoch,
        false
      );
    }
  }
  currentChatEpoch = epoch;

  ingestIncomingMessages(data.chat_new_messages || [], epoch, false);

  if (activeTab === 'chat') {
    markAllChatSeen();
  } else {
    unreadChatCount = localChatMessages.filter(
      (m) => m.key && !seenChatKeys.has(m.key) && !m.is_self && m.kind !== 'system'
    ).length;
    const badge = document.getElementById('chatUnreadBadge');
    badge.hidden = (unreadChatCount === 0);
    if (unreadChatCount > 0) {
      badge.textContent = unreadChatCount > 9 ? '9+' : String(unreadChatCount);
    }
  }
}

async function post(url, body = {}) {
  if (isSubmitting) return;
  isSubmitting = true;
  try {
    const res = await fetch(url + queryStr, {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(body)
    });
    let result = {};
    try {
      result = await res.json();
    } catch (e) {
      result = {};
    }
    const errMsg = (!res.ok || !result.ok)
      ? (result.error || (res.status === 429 ? 'Too many requests — slow down.' : (res.status === 503 ? 'Server busy — try again shortly.' : 'Request failed.')))
      : '';
    const hintEl = document.getElementById('actionHint');
    if (hintEl) hintEl.innerText = errMsg;
    const lobbyHintEl = document.getElementById('lobbyHint');
    if (lobbyHintEl) lobbyHintEl.innerText = errMsg;
  } catch (e) {
    const hintEl = document.getElementById('actionHint');
    if (hintEl) hintEl.innerText = 'Network error — please try again.';
    const lobbyHintEl = document.getElementById('lobbyHint');
    if (lobbyHintEl) lobbyHintEl.innerText = 'Network error — please try again.';
  } finally {
    isSubmitting = false;
  }
  refresh();
}

function onNameSelectChange() {
  const sel = document.getElementById('nameSelect');
  const input = document.getElementById('nameInput');
  const showFreeform = (sel.style.display === 'none') || (sel.value === NEW_PLAYER_OPTION);
  input.style.display = showFreeform ? 'inline-block' : 'none';
  if (showFreeform) input.focus();
}

function getSelectedPlayerName() {
  const sel = document.getElementById('nameSelect');
  if (sel.style.display !== 'none' && sel.value && sel.value !== NEW_PLAYER_OPTION) {
    return sel.value;
  }
  return document.getElementById('nameInput').value.trim();
}

function updateNameDropdown(savedNames, joinedNames) {
  const sel = document.getElementById('nameSelect');
  const input = document.getElementById('nameInput');
  const names = savedNames || [];
  const joinedSet = new Set((joinedNames || []).map((n) => n.toLowerCase()));
  const key = JSON.stringify({names, joined: Array.from(joinedSet).sort()});

  if (names.length === 0) {
    sel.style.display = 'none';
    input.style.display = 'inline-block';
    lastNameOptionsKey = key;
    return;
  }

  if (key !== lastNameOptionsKey) {
    const prevValue = sel.value;
    sel.innerHTML = '';
    let firstAvailable = null;
    names.forEach((name) => {
      const opt = document.createElement('option');
      const inLobby = joinedSet.has(name.toLowerCase());
      opt.value = name;
      opt.innerText = inLobby ? `${name} (in lobby)` : name;
      opt.disabled = inLobby;
      if (!inLobby && firstAvailable === null) firstAvailable = name;
      sel.appendChild(opt);
    });
    const newOpt = document.createElement('option');
    newOpt.value = NEW_PLAYER_OPTION;
    newOpt.innerText = '+ New player...';
    sel.appendChild(newOpt);

    if (prevValue === NEW_PLAYER_OPTION) {
      sel.value = NEW_PLAYER_OPTION;
    } else if (prevValue && names.includes(prevValue) && !joinedSet.has(prevValue.toLowerCase())) {
      sel.value = prevValue;
    } else {
      sel.value = firstAvailable !== null ? firstAvailable : NEW_PLAYER_OPTION;
    }
    lastNameOptionsKey = key;
  }

  sel.style.display = 'inline-block';
  input.style.display = (sel.value === NEW_PLAYER_OPTION) ? 'inline-block' : 'none';
}

function formatSkillBadge(entry) {
  if (!entry || !entry.analyzed_games) return 'New';
  const sc = Number(entry.skill_score || 0);
  const sign = sc > 0 ? '+' : '';
  return `Skill ${sign}${sc.toFixed(1)}`;
}

function findLeaderboardEntry(entries, name) {
  if (!entries || !name) return null;
  const target = String(name).toLowerCase();
  return entries.find((e) => String(e.name).toLowerCase() === target) || null;
}

function renderLeaderboard(entries, show) {
  const box = document.getElementById('leaderboardBox');
  const body = document.getElementById('leaderboardBody');
  if (!show || !entries || entries.length === 0) {
    box.style.display = 'none';
    return;
  }
  box.style.display = 'block';
  const key = JSON.stringify(entries);
  if (key === lastLeaderboardKey) return;
  lastLeaderboardKey = key;

  body.innerHTML = '';
  entries.forEach((entry, idx) => {
    const tr = document.createElement('tr');
    const ag = Number(entry.analyzed_games || 0);
    const skillVal = Number(entry.skill_score || 0);
    const skillStr = ag > 0 ? `${skillVal > 0 ? '+' : ''}${skillVal.toFixed(1)}` : '—';
    const skillCls = ag > 0 ? (skillVal > 0 ? 'num delta-up' : (skillVal < 0 ? 'num delta-down' : 'num')) : 'num';

    const excessVal = Number(entry.excess_wins || 0);
    const excessStr = ag > 0 ? `${excessVal >= 0 ? '+' : ''}${excessVal.toFixed(2)}` : '—';
    const excessCls = ag > 0 ? (excessVal > 0 ? 'num delta-up' : (excessVal < 0 ? 'num delta-down' : 'num')) : 'num';

    const pqStr = (entry.avg_play_quality_pct !== null && entry.avg_play_quality_pct !== undefined)
      ? `${Math.round(entry.avg_play_quality_pct)}%`
      : '—';
    const alphaStr = (entry.avg_skill_alpha_pct !== null && entry.avg_skill_alpha_pct !== undefined)
      ? `${entry.avg_skill_alpha_pct >= 0 ? '+' : ''}${entry.avg_skill_alpha_pct}%`
      : '—';
    const alphaCls = (entry.avg_skill_alpha_pct > 0) ? 'num delta-up' : (entry.avg_skill_alpha_pct < 0 ? 'num delta-down' : 'num');
    const cells = [
      {text: String(idx + 1), cls: ''},
      {text: (entry.is_bot ? '🤖 ' : '🧑 ') + entry.name, cls: ''},
      {text: skillStr, cls: skillCls},
      {text: excessStr, cls: excessCls},
      {text: pqStr, cls: 'num'},
      {text: alphaStr, cls: alphaCls},
      {text: `${entry.wins}-${entry.losses}-${entry.draws}`, cls: 'num'},
    ];
    cells.forEach((c) => {
      const td = document.createElement('td');
      td.className = c.cls;
      td.innerText = c.text;
      tr.appendChild(td);
    });
    body.appendChild(tr);
  });
}

let isAnalyzingDeal = false;
let lastRenderedAnalysisId = '';

async function analyzeCurrentDeal() {
  if (isAnalyzingDeal) return;
  const btn = document.getElementById('analyzeDealBtn');
  isAnalyzingDeal = true;
  if (btn) {
    btn.disabled = true;
    btn.innerText = '⏳ Replaying deal with bots...';
  }
  try {
    const res = await fetch('/api/analyze_deal' + queryStr, {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: '{}'
    });
    let result = {};
    try {
      result = await res.json();
    } catch (e) {
      result = {};
    }
    if (result.ok && result.analysis) {
      renderDealAnalysis(result.analysis);
    } else if (result.ok && result.pending) {
      document.getElementById('actionHint').innerText = '⏳ Analysis queued — results will appear shortly.';
    } else if (result.error || !res.ok) {
      document.getElementById('actionHint').innerText =
        result.error || (res.status === 503 ? 'Analysis queue full — try again shortly.' : 'Could not analyze deal.');
    }
  } finally {
    isAnalyzingDeal = false;
    if (btn) {
      btn.disabled = false;
      btn.innerText = '🔮 Was It Luck or Skill? (Replay Deal with Bots)';
    }
  }
  refresh();
}

function buildDealAnalysisContent(container, analysis) {
  container.innerHTML = '';

  const head = document.createElement('div');
  head.className = 'analysis-head';
  head.innerText = analysis.headline;
  container.appendChild(head);

  const sub = document.createElement('div');
  sub.className = 'analysis-sub';
  sub.innerText = analysis.num_shuffles > 0
    ? `Replayed exact starting hands across ${analysis.num_shuffles} shuffled decks + ${analysis.panel_size} bots (Starting Shown: ${analysis.starting_shown})`
    : `Exact-deck replay across ${analysis.panel_size} RL bots + turn-by-turn RL decision analysis (Starting Shown: ${analysis.starting_shown})`;
  container.appendChild(sub);

  (analysis.players || []).forEach((p) => {
    const card = document.createElement('div');
    card.className = 'analysis-player';

    const top = document.createElement('div');
    top.className = 'analysis-row';
    const nm = document.createElement('strong');
    nm.innerText = `${p.won ? '🏆 ' : ''}${p.is_bot ? '🤖 ' : '🧑 '}${p.name}`;
    if (p.coached_turns && p.coached_turns > 0) {
      const cPill = document.createElement('span');
      cPill.className = 'coached-pill';
      cPill.innerText = `📞 Coached (${p.coached_turns})`;
      nm.appendChild(cPill);
    }
    const pill = document.createElement('span');
    pill.className = 'verdict-pill';
    pill.innerText = p.verdict;
    top.appendChild(nm);
    top.appendChild(pill);
    card.appendChild(top);

    const track = document.createElement('div');
    track.className = 'prob-track';
    const fill = document.createElement('div');
    fill.className = 'prob-fill';
    fill.style.width = Math.max(3, Math.min(100, p.expected_win_pct)) + '%';
    track.appendChild(fill);
    card.appendChild(track);

    const stats = document.createElement('div');
    stats.style.fontSize = '13px';
    stats.style.color = '#d8f3dc';
    const alphaSign = p.skill_alpha_pct >= 0 ? '+' : '';
    const alphaCls = p.skill_alpha_pct >= 0 ? 'delta-up' : 'delta-down';
    stats.innerHTML =
      `Exact-Deck Bot Prob: <strong>${p.expected_win_pct.toFixed(0)}%</strong> ` +
      `(${p.exact_deck_wins}/${p.exact_deck_total} bots) · ` +
      `Skill Alpha: <span class="${alphaCls}">${alphaSign}${p.skill_alpha_pct.toFixed(0)}%</span>`;
    if (p.skill_score !== undefined) {
      const sSign = p.skill_score > 0 ? '+' : '';
      const sCls = p.skill_score > 0 ? 'delta-up' : (p.skill_score < 0 ? 'delta-down' : '');
      const eSign = (p.excess_wins || 0) >= 0 ? '+' : '';
      let deltaHtml = '';
      if (p.skill_score_delta !== undefined) {
        const sdSign = p.skill_score_delta > 0 ? '+' : '';
        const sdCls = p.skill_score_delta > 0 ? 'delta-up' : (p.skill_score_delta < 0 ? 'delta-down' : '');
        deltaHtml = ` (<span class="${sdCls}">${sdSign}${p.skill_score_delta.toFixed(1)}</span> this game)`;
      }
      stats.innerHTML +=
        ` · Skill: <span class="${sCls}"><strong>${sSign}${p.skill_score.toFixed(1)}</strong></span>` +
        `${deltaHtml} · Total: ${eSign}${(p.excess_wins || 0).toFixed(2)} hands vs avg`;
    }
    card.appendChild(stats);

    if (p.play_quality_pct !== null && p.play_quality_pct !== undefined) {
      const pqLine = document.createElement('div');
      pqLine.style.fontSize = '12px';
      pqLine.style.color = '#ffd166';
      pqLine.style.marginTop = '3px';
      const inc = Number(p.incremental_wp_pct || 0);
      const incSign = inc >= 0 ? '+' : '';
      pqLine.innerText =
        `🎯 Play Quality: ${p.play_quality_pct.toFixed(0)}% (${p.optimal_moves}/${p.total_decisions} optimal · ` +
        `Incremental Win Prob: ${incSign}${inc.toFixed(0)}%)`;
      card.appendChild(pqLine);
    }
    if (p.best_move) {
      const bestEl = document.createElement('div');
      bestEl.style.fontSize = '12px';
      bestEl.style.color = '#95d5b2';
      bestEl.style.marginTop = '2px';
      bestEl.innerText = `✨ Best Move — ${p.best_move}`;
      card.appendChild(bestEl);
    }
    if (p.biggest_mistake) {
      const missEl = document.createElement('div');
      missEl.style.fontSize = '12px';
      missEl.style.color = '#ffadad';
      missEl.style.marginTop = '2px';
      missEl.innerText = `⚠️ Biggest Mistake — ${p.biggest_mistake}`;
      card.appendChild(missEl);
    }

    const detail = document.createElement('div');
    detail.style.fontSize = '12px';
    detail.style.color = '#a8dadc';
    detail.style.marginTop = '3px';
    detail.innerText = p.verdict_detail;
    card.appendChild(detail);

    const appendMiniCardsRow = (labelText, cardsList) => {
      if (!cardsList || !cardsList.length) return;
      const handRow = document.createElement('div');
      handRow.style.marginTop = '6px';
      const lbl = document.createElement('span');
      lbl.style.fontSize = '12px';
      lbl.style.color = '#a8dadc';
      lbl.innerText = labelText;
      handRow.appendChild(lbl);
      cardsList.forEach((cLbl) => {
        const c = document.createElement('span');
        c.className = 'card card-xs ' + colorClass(cLbl);
        c.innerText = cLbl;
        handRow.appendChild(c);
      });
      card.appendChild(handRow);
    };

    appendMiniCardsRow('Starting cards: ', p.starting_hand);
    appendMiniCardsRow('Final cards: ', p.final_hand);

    if (!p.won && p.cards_to_win !== null && p.cards_to_win !== undefined && p.cards_to_win > 0) {
      const distEl = document.createElement('div');
      distEl.style.fontSize = '12px';
      distEl.style.color = '#a8dadc';
      distEl.style.marginTop = '4px';
      distEl.innerText =
        `🏁 Needed ${p.cards_to_win} more card${p.cards_to_win === 1 ? '' : 's'} to win (if played optimally)`;
      card.appendChild(distEl);
    }
    container.appendChild(card);
  });

  if (analysis.panel_results && analysis.panel_results.length) {
    const foot = document.createElement('div');
    foot.style.fontSize = '12px';
    foot.style.color = '#a8dadc';
    foot.style.marginTop = '8px';
    foot.style.textAlign = 'center';
    foot.innerText =
      'Exact-deck bot winners: ' +
      analysis.panel_results.map((r) => `${r.bot} → ${r.winner}`).join(' · ');
    container.appendChild(foot);
  }

  if (analysis.turn_log && analysis.turn_log.length) {
    const det = document.createElement('details');
    det.className = 'replay-details';
    const sum = document.createElement('summary');
    sum.innerText = `🎞️ Turn-by-Turn Replay (${analysis.turn_log.length} decisions)`;
    det.appendChild(sum);
    analysis.turn_log.forEach((item) => {
      const row = document.createElement('div');
      row.className = 'replay-row';
      const left = document.createElement('span');
      left.innerText = `T${item.turn} ${item.player}: ${item.action}`;
      const right = document.createElement('span');
      if (item.regret_pct >= 5) {
        right.className = 'delta-down';
        right.innerText = `-${item.regret_pct}% (best: ${item.best})`;
      } else {
        right.className = 'delta-up';
        right.innerText = '✓ Optimal';
      }
      row.appendChild(left);
      row.appendChild(right);
      det.appendChild(row);
    });
    container.appendChild(det);
  }
}

function renderDealAnalysis(analysis) {
  const box = document.getElementById('dealAnalysisBox');
  const btn = document.getElementById('analyzeDealBtn');
  if (!analysis) {
    box.style.display = 'none';
    box.innerHTML = '';
    lastRenderedAnalysisId = '';
    if (btn && !isAnalyzingDeal) btn.style.display = 'inline-block';
    return;
  }
  if (btn) btn.style.display = 'none';
  if (lastRenderedAnalysisId === analysis.game_id && box.style.display === 'block') {
    return;
  }
  lastRenderedAnalysisId = analysis.game_id || 'done';
  box.style.display = 'block';
  buildDealAnalysisContent(box, analysis);
}

let lastRecentGamesKey = '';
let expandedRecentGameId = '';

function renderRecentGames(games, show) {
  const box = document.getElementById('recentGamesBox');
  const list = document.getElementById('recentGamesList');
  if (!show || !games || games.length === 0) {
    box.style.display = 'none';
    return;
  }
  box.style.display = 'block';
  const key = JSON.stringify({games, expandedRecentGameId});
  if (key === lastRecentGamesKey) return;
  lastRecentGamesKey = key;

  list.innerHTML = '';
  games.forEach((g) => {
    const wrap = document.createElement('div');
    wrap.style.background = 'rgba(0,0,0,0.22)';
    wrap.style.borderRadius = '10px';
    wrap.style.border = '1px solid rgba(255,255,255,0.12)';
    wrap.style.overflow = 'hidden';

    const btn = document.createElement('button');
    btn.type = 'button';
    btn.style.width = '100%';
    btn.style.margin = '0';
    btn.style.padding = '10px 12px';
    btn.style.background = 'transparent';
    btn.style.color = '#fff';
    btn.style.display = 'flex';
    btn.style.justifyContent = 'space-between';
    btn.style.alignItems = 'center';
    btn.style.gap = '8px';
    btn.style.textAlign = 'left';
    btn.style.fontSize = '14px';

    const isOpen = (expandedRecentGameId === g.game_id);
    const left = document.createElement('div');
    const winnerLabel = g.winner === 'Draw' ? '🤝 Draw' : `🏆 ${g.winner || 'Winner'}`;
    const names = (g.players || []).map((p) => p.name).join(' vs ');
    left.innerText = `${winnerLabel} · ${names}`;

    const right = document.createElement('span');
    right.style.fontSize = '12px';
    right.style.color = '#a8dadc';
    right.style.whiteSpace = 'nowrap';
    right.innerText = `${g.played_at || ''} ${isOpen ? '▾' : '▸'}`.trim();

    btn.appendChild(left);
    btn.appendChild(right);
    btn.onclick = () => {
      expandedRecentGameId = isOpen ? '' : g.game_id;
      lastRecentGamesKey = '';
      renderRecentGames(games, true);
    };
    wrap.appendChild(btn);

    if (isOpen) {
      const detail = document.createElement('div');
      detail.className = 'analysis-box';
      detail.style.margin = '0';
      detail.style.border = 'none';
      detail.style.borderTop = '1px solid rgba(255,255,255,0.12)';
      detail.style.borderRadius = '0';
      buildDealAnalysisContent(detail, g);
      wrap.appendChild(detail);
    }
    list.appendChild(wrap);
  });
}

function renderEloBanner(updates) {
  const el = document.getElementById('eloBanner');
  if (!updates || updates.length === 0) {
    el.style.display = 'none';
    return;
  }
  el.style.display = 'block';
  el.innerHTML = '';
  const prefix = document.createElement('span');
  prefix.innerText = '📊 Elo: ';
  el.appendChild(prefix);
  updates.forEach((u, idx) => {
    if (idx > 0) {
      const sep = document.createElement('span');
      sep.innerText = '  ·  ';
      el.appendChild(sep);
    }
    const nameSpan = document.createElement('span');
    nameSpan.innerText = `${u.name} ${Math.round(u.elo)} (`;
    el.appendChild(nameSpan);
    const dSpan = document.createElement('span');
    const sign = u.delta >= 0 ? '+' : '';
    dSpan.className = u.delta >= 0 ? 'delta-up' : 'delta-down';
    dSpan.innerText = `${sign}${u.delta}`;
    el.appendChild(dSpan);
    const closeSpan = document.createElement('span');
    closeSpan.innerText = ')';
    el.appendChild(closeSpan);
  });
}

function joinWithName() {
  post('/join', {name: getSelectedPlayerName()});
}

function quickPlaySolo() {
  post('/quick_play', {name: getSelectedPlayerName(), bot_key: 'auto'});
}

function confirmStopGame() {
  if (confirm("Are you sure you want to stop the game and return everyone to the lobby?")) {
    post('/restart');
  }
}

function populateBotOptions(options) {
  if (botOptionsLoaded || !options || !options.length) return;
  const coachSel = document.getElementById('coachBotSelect');
  if (coachSel) {
    coachSel.innerHTML = '';
    options.filter((opt) => opt.key !== 'auto').forEach((opt) => {
      const el = document.createElement('option');
      el.value = opt.key;
      el.innerText = opt.label;
      if (opt.key === 'rl_alphazero') el.selected = true;
      coachSel.appendChild(el);
    });
  }
  botOptionsLoaded = true;
}

let isAskingCoach = false;
let lastCoachStateKey = '';

async function askBotCoach() {
  if (isAskingCoach) return;
  const btn = document.getElementById('phoneFriendBtn');
  const box = document.getElementById('coachAdviceBox');
  const botKey = (document.getElementById('coachBotSelect') || {}).value || 'rl_alphazero';
  isAskingCoach = true;
  if (btn) {
    btn.disabled = true;
    btn.innerText = '📞 Thinking...';
  }
  try {
    const res = await fetch('/api/phone_a_friend', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({bot_key: botKey})
    });
    let data = {};
    try {
      data = await res.json();
    } catch (e) {
      data = {};
    }
    box.style.display = 'block';
    box.innerHTML = '';
    if (!res.ok || !data.ok) {
      box.innerText = data.error || (res.status === 429 ? 'Coach rate limit reached — wait a moment.' : 'Could not get bot advice.');
      return;
    }
    const head = document.createElement('div');
    head.style.color = '#ffd166';
    head.style.fontWeight = 'bold';
    head.innerText = `🤖 ${data.bot_name}: ${data.recommendation}`;
    box.appendChild(head);

    const thought = document.createElement('div');
    thought.style.color = '#d8f3dc';
    thought.style.marginTop = '4px';
    thought.innerText = data.thought || '';
    box.appendChild(thought);

    if (data.discard_ranking && data.discard_ranking.length) {
      const list = document.createElement('div');
      list.style.marginTop = '8px';
      list.style.display = 'flex';
      list.style.flexDirection = 'column';
      list.style.gap = '4px';
      data.discard_ranking.forEach((item, idx) => {
        const row = document.createElement('div');
        row.style.display = 'flex';
        row.style.alignItems = 'center';
        row.style.gap = '6px';
        row.style.fontSize = '12px';

        const lbl = document.createElement('span');
        lbl.style.minWidth = '38px';
        lbl.style.fontWeight = idx === 0 ? 'bold' : 'normal';
        lbl.style.color = idx === 0 ? '#95d5b2' : '#fff';
        lbl.innerText = item.card;

        const track = document.createElement('div');
        track.style.flex = '1';
        track.style.height = '8px';
        track.style.background = 'rgba(255,255,255,0.12)';
        track.style.borderRadius = '999px';
        track.style.overflow = 'hidden';

        const fill = document.createElement('div');
        fill.style.height = '100%';
        fill.style.width = `${Math.max(4, Math.min(100, item.bar_pct || 0))}%`;
        fill.style.background = idx === 0 ? '#52b788' : '#457b9d';
        track.appendChild(fill);

        const val = document.createElement('span');
        val.style.minWidth = '56px';
        val.style.textAlign = 'right';
        val.style.color = '#a8dadc';
        val.innerText = item.display || '';

        row.appendChild(lbl);
        row.appendChild(track);
        row.appendChild(val);
        list.appendChild(row);
      });
      box.appendChild(list);
    }
  } finally {
    isAskingCoach = false;
    if (btn) {
      btn.disabled = false;
      btn.innerText = '📞 Phone a Friend';
    }
  }
}

function updatePhraseCount() {
  const val = (document.getElementById('phraseInput').value || '').trim().replace(/\s+/g, ' ');
  const el = document.getElementById('phraseCount');
  el.innerText = `${val.length} / 20+ characters`;
  el.style.color = val.length >= 20 ? '#95d5b2' : '#a8dadc';
  document.getElementById('confirmCreateBox').style.display = 'none';
  document.getElementById('gateHint').innerText = '';
}

function secureRandomInt(max) {
  if (!window.crypto || typeof window.crypto.getRandomValues !== 'function') {
    throw new Error('Secure random generator is unavailable in this browser.');
  }
  const buf = new Uint32Array(1);
  const limit = Math.floor(0x100000000 / max) * max;
  while (true) {
    window.crypto.getRandomValues(buf);
    if (buf[0] < limit) {
      return buf[0] % max;
    }
  }
}

function generateMemorablePhrase() {
  const words = window.GOFISH_WORDLIST;
  if (!Array.isArray(words) || words.length < 2048) {
    throw new Error('Passphrase dictionary failed to load. Please refresh the page.');
  }
  for (let attempt = 0; attempt < 8; attempt++) {
    const picked = [];
    for (let i = 0; i < 6; i++) {
      picked.push(words[secureRandomInt(words.length)]);
    }
    const phrase = picked.join(' ');
    if (phrase.length >= 20 && new Set(phrase).size >= 6) return phrase;
  }
  throw new Error('Could not generate a strong random phrase. Please try again.');
}

function fillRandomPhrase() {
  const hintEl = document.getElementById('gateHint');
  try {
    const phrase = generateMemorablePhrase();
    const inp = document.getElementById('phraseInput');
    inp.value = phrase;
    updatePhraseCount();
    if (tourState.active) {
      tourState.phrase = phrase;
      saveTourState();
    }
    const notice = document.getElementById('gateNotice');
    if (notice) notice.hidden = true;
  } catch (err) {
    if (hintEl) hintEl.innerText = err && err.message ? err.message : 'Secure random phrase generation failed.';
  }
}

function openDeleteRoomModal() {
  const errEl = document.getElementById('deleteRoomErr');
  const inp = document.getElementById('deletePhraseInput');
  if (errEl) errEl.innerText = '';
  if (inp) inp.value = '';
  const modal = document.getElementById('deleteRoomModal');
  if (modal) modal.hidden = false;
  if (inp) inp.focus();
}

function closeDeleteRoomModal() {
  const modal = document.getElementById('deleteRoomModal');
  if (modal) modal.hidden = true;
}

async function confirmDeleteRoom() {
  const inp = document.getElementById('deletePhraseInput');
  const errEl = document.getElementById('deleteRoomErr');
  const btn = document.getElementById('confirmDeleteRoomBtn');
  const phrase = inp ? inp.value : '';
  if (!phrase || phrase.trim().length < 20) {
    if (errEl) errEl.innerText = 'Enter your full 20+ character family secret phrase.';
    return;
  }
  if (errEl) errEl.innerText = '';
  if (btn) btn.disabled = true;
  try {
    const res = await fetch('/api/delete_room', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({phrase, confirm: true})
    });
    let data = {};
    try { data = await res.json(); } catch (e) { data = {}; }
    if (!res.ok || !data.ok) {
      if (errEl) errEl.innerText = data.error || 'Could not delete room.';
      return;
    }
    stateEpoch += 1;
    clearLocalChat();
    activePhrase = '';
    isOnboardingRoom = false;
    try { localStorage.removeItem(SAVED_PHRASE_KEY); } catch (e) {}
    closeDeleteRoomModal();
    if (inp) inp.value = '';
    document.getElementById('phraseInput').value = '';
    updatePhraseCount();
    showGate();
    showGateNotice('🗑 Family room permanently deleted.');
  } catch (e) {
    if (errEl) errEl.innerText = 'Network error — please try again.';
  } finally {
    if (btn) btn.disabled = false;
  }
}

function openRulesModal() {
  const tourBtn = document.getElementById('rulesStartTourBtn');
  if (tourBtn) tourBtn.style.display = (!isRoomUnlocked && !tourState.active) ? 'inline-block' : 'none';
  document.getElementById('rulesModal').hidden = false;
}

function closeRulesModal() {
  document.getElementById('rulesModal').hidden = true;
}

// --- Slack-Style Full-Session Onboarding Tour ---
let tourState = {active: false, step: null, phrase: '', createdRoom: false, completedGameId: '', prefilledName: false};
let lastTourData = null;
let lastScrolledTourKey = '';
let lastTourRenderKey = '';
let currentTourTargetId = null;
let currentTourCenterWhenNone = false;
try {
  const savedTour = sessionStorage.getItem(TOUR_STORAGE_KEY);
  if (savedTour) {
    const parsed = JSON.parse(savedTour);
    if (parsed && parsed.active) {
      tourState = {
        active: true,
        step: parsed.step || 'welcome',
        phrase: parsed.phrase || '',
        createdRoom: Boolean(parsed.createdRoom),
        completedGameId: parsed.completedGameId || '',
        prefilledName: Boolean(parsed.prefilledName),
      };
    }
  }
} catch (e) {}

function saveTourState() {
  try {
    if (tourState.active) {
      sessionStorage.setItem(TOUR_STORAGE_KEY, JSON.stringify(tourState));
    } else {
      sessionStorage.removeItem(TOUR_STORAGE_KEY);
    }
  } catch (e) {}
}

function clearGateNotice() {
  const el = document.getElementById('gateNotice');
  if (el) {
    el.hidden = true;
    el.innerText = '';
  }
}

function showGateNotice(msg) {
  const el = document.getElementById('gateNotice');
  if (el && msg) {
    el.innerText = msg;
    el.hidden = false;
  }
}

function startOnboardingTour() {
  clearGateNotice();
  lastScrolledTourKey = '';
  tourState = {
    active: true,
    step: 'welcome',
    phrase: '',
    createdRoom: false,
    completedGameId: '',
    prefilledName: false,
  };
  saveTourState();
  renderTour(lastTourData);
}

function setTourStep(nextStep) {
  tourState.step = nextStep;
  if (nextStep === 'phrase') {
    const inp = document.getElementById('phraseInput');
    if (!tourState.phrase || inp.value.trim().length < 20) {
      const phrase = generateMemorablePhrase();
      tourState.phrase = phrase;
      inp.value = phrase;
      updatePhraseCount();
    }
    const chk = document.getElementById('rememberPhraseChk');
    if (chk) chk.checked = false;
  }
  saveTourState();
  renderTour(lastTourData);
}

async function exitOnboardingTour(showNotice = true) {
  stateEpoch += 1;
  const hadRoom = isOnboardingRoom || tourState.createdRoom;
  const tourPhrase = tourState.phrase;
  tourState = {active: false, step: null, phrase: '', createdRoom: false, completedGameId: '', prefilledName: false};
  lastScrolledTourKey = '';
  saveTourState();
  hideTourUI();

  if (hadRoom) {
    clearLocalChat();
    activePhrase = '';
    isOnboardingRoom = false;
    try { localStorage.removeItem(SAVED_PHRASE_KEY); } catch (e) {}
    try {
      await fetch('/api/end_onboarding', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: '{}'
      });
    } catch (e) {}
    const inp = document.getElementById('phraseInput');
    if (inp) inp.value = '';
    updatePhraseCount();
    showGate();
    if (showNotice) {
      showGateNotice('✅ Practice room deleted! Enter your family phrase — or tap 🎲 Random to create a new room.');
    }
  } else {
    const inp = document.getElementById('phraseInput');
    if (inp && tourPhrase && inp.value === tourPhrase) {
      inp.value = '';
      updatePhraseCount();
    }
    document.getElementById('confirmCreateBox').style.display = 'none';
  }
}

async function keepOnboardingRoom() {
  try {
    const inviteEl = document.getElementById('inviteCodeInput');
    const payload = (inviteEl && inviteEl.value.trim())
      ? {invite_code: inviteEl.value.trim()}
      : {};
    const res = await fetch('/api/keep_onboarding_room', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(payload)
    });
    let data = {};
    try { data = await res.json(); } catch (e) { data = {}; }
    if (!res.ok || !data.ok) {
      const hintEl = document.getElementById('actionHint');
      if (hintEl) hintEl.innerText = data.error || 'Could not save room.';
      return;
    }
  } catch (e) {
    return;
  }
  isOnboardingRoom = false;
  document.getElementById('onboardingRoomBadge').hidden = true;
  const delBtn = document.getElementById('deleteRoomBtn');
  if (delBtn) delBtn.hidden = false;
  tourState = {active: false, step: null, phrase: '', createdRoom: false, completedGameId: '', prefilledName: false};
  saveTourState();
  hideTourUI();
  refresh();
}

function dismissTourCompletion() {
  if (lastTourData && lastTourData.game_id) {
    tourState.completedGameId = lastTourData.game_id;
  }
  tourState.step = 'playing';
  saveTourState();
  renderTour(lastTourData);
}

function hideTourUI() {
  document.body.classList.remove('tour-active');
  lastTourRenderKey = '';
  currentTourTargetId = null;
  currentTourCenterWhenNone = false;
  document.getElementById('tourSpotlightRing').hidden = true;
  document.getElementById('tourCard').hidden = true;
  document.getElementById('tourMiniBar').hidden = true;
}

function makeTourBtn(label, cls, onClick) {
  const b = document.createElement('button');
  b.type = 'button';
  b.className = cls;
  b.style.margin = '0';
  b.innerText = label;
  b.onclick = onClick;
  return b;
}

function syncTourPosition(targetId, centerWhenNone = false) {
  const ring = document.getElementById('tourSpotlightRing');
  const card = document.getElementById('tourCard');
  const mini = document.getElementById('tourMiniBar');
  if (mini && !mini.hidden) {
    mini.classList.toggle('tour-mini-top', activeTab === 'chat');
  }
  if (card.hidden) {
    ring.hidden = true;
    return;
  }
  const target = (targetId && activeTab === 'game') ? document.getElementById(targetId) : null;
  const visible = target && target.offsetParent !== null && getComputedStyle(target).visibility !== 'hidden';
  if (!visible) {
    ring.hidden = true;
    card.classList.remove('tour-top');
    card.classList.toggle('tour-center', Boolean(centerWhenNone));
    return;
  }

  card.classList.remove('tour-center');
  const scrollKey = `${tourState.step}:${targetId}`;
  if (lastScrolledTourKey !== scrollKey) {
    lastScrolledTourKey = scrollKey;
    try {
      target.scrollIntoView({behavior: 'auto', block: 'center'});
    } catch (e) {}
  }

  const rect = target.getBoundingClientRect();
  if (rect.width <= 0 || rect.height <= 0) {
    ring.hidden = true;
    return;
  }
  const pad = 6;
  const top = Math.max(4, rect.top - pad);
  const left = Math.max(4, rect.left - pad);
  const width = Math.min(window.innerWidth - left - 4, rect.width + pad * 2);
  const height = Math.min(window.innerHeight - top - 4, rect.height + pad * 2);
  ring.style.top = `${top}px`;
  ring.style.left = `${left}px`;
  ring.style.width = `${width}px`;
  ring.style.height = `${height}px`;
  ring.hidden = false;

  // Flip coachmark card to whichever side of the spotlighted target has room
  const cardHeight = card.offsetHeight || 200;
  const spaceAbove = rect.top - 56;
  const spaceBelow = window.innerHeight - rect.bottom - 12;
  const wouldOverlapBottom = rect.bottom > (window.innerHeight - cardHeight - 24);
  const useTop = wouldOverlapBottom && spaceAbove > spaceBelow && spaceAbove > 90;
  card.classList.toggle('tour-top', Boolean(useTop));
}

function syncTourWithGameState(data) {
  if (!data) return;
  if (data.is_onboarding && !tourState.active) {
    tourState = {
      active: true,
      step: data.winner ? 'complete' : (data.started ? 'playing' : 'lobby'),
      phrase: activePhrase || '',
      createdRoom: true,
      completedGameId: '',
      prefilledName: false,
    };
    saveTourState();
  }
  if (!tourState.active) return;

  if (!data.started) {
    if (['welcome', 'phrase', 'enter_room', 'confirm_create', 'goal_hand', 'draw_turn', 'discard_turn'].includes(tourState.step)) {
      tourState.step = 'lobby';
      saveTourState();
    }
    if (tourState.step === 'lobby' && !tourState.prefilledName) {
      const inp = document.getElementById('nameInput');
      const sel = document.getElementById('nameSelect');
      if (inp && sel && sel.style.display === 'none' && data.my_player === null) {
        if (!inp.value.trim() && document.activeElement !== inp) {
          inp.value = 'Guest';
        }
        tourState.prefilledName = true;
        saveTourState();
      }
    }
    return;
  }

  const isMyTurn = Boolean(!data.winner && data.turn === data.my_player);
  if (data.winner) {
    if (tourState.completedGameId !== data.game_id && tourState.step !== 'complete') {
      tourState.step = 'complete';
      saveTourState();
    }
    return;
  }

  if (tourState.step === 'lobby' || tourState.step === 'complete') {
    tourState.step = 'goal_hand';
    saveTourState();
  } else if (tourState.step === 'goal_hand' && isMyTurn && data.phase === 'DISCARD') {
    tourState.step = 'discard_turn';
    saveTourState();
  } else if (tourState.step === 'draw_turn' && isMyTurn && data.phase === 'DISCARD') {
    tourState.step = 'discard_turn';
    saveTourState();
  } else if (tourState.step === 'discard_turn' && (!isMyTurn || data.phase === 'DRAW')) {
    tourState.step = 'playing';
    saveTourState();
  }
}

function renderTour(data) {
  lastTourData = data || lastTourData;
  if (!tourState.active) {
    hideTourUI();
    return;
  }
  document.body.classList.add('tour-active');

  const card = document.getElementById('tourCard');
  const mini = document.getElementById('tourMiniBar');
  const ring = document.getElementById('tourSpotlightRing');

  if (tourState.step === 'playing') {
    card.hidden = true;
    ring.hidden = true;
    mini.hidden = false;
    currentTourTargetId = null;
    currentTourCenterWhenNone = false;
    lastTourRenderKey = 'playing';
    const d = lastTourData;
    const miniText = document.getElementById('tourMiniText');
    if (!d || !d.started) {
      miniText.innerText = '🎓 Practice room ready — start another game or finish & delete anytime.';
    } else if (d.turn !== d.my_player) {
      miniText.innerText = '🤖 Bot turn… Tap cards in your hand to organize while waiting!';
    } else if ((d.complete_set_indices || []).length >= 3) {
      miniText.innerText = '✅ You have 1 set (green underline)! Build 1 more set of 3 to win.';
    } else if ((d.discard_pile || []).length > 2) {
      miniText.innerText = '💡 Your turn! Check Shown or Buried Discard Pile for dead cards.';
    } else {
      miniText.innerText = '🎮 Play out the hand! Try 📞 Phone a Friend or 💬 Chat anytime.';
    }
    mini.classList.toggle('tour-mini-top', activeTab === 'chat');
    return;
  }

  mini.hidden = true;
  card.hidden = false;

  const d = lastTourData || {};
  const hasLocked = Boolean(d.forbidden_discard_idx !== null && d.forbidden_discard_idx !== undefined);
  const shownLbl = d.shown || 'Shown';
  const renderKey = JSON.stringify({
    step: tourState.step,
    created: isOnboardingRoom || tourState.createdRoom,
    shown: tourState.step === 'draw_turn' ? shownLbl : '',
    locked: tourState.step === 'discard_turn' ? hasLocked : false,
    winner: tourState.step === 'complete' ? (d.winner || '') : '',
    myName: tourState.step === 'complete' ? (d.my_name || '') : '',
    phase: tourState.step === 'goal_hand' ? (d.phase || '') : '',
  });
  if (renderKey === lastTourRenderKey) {
    syncTourPosition(currentTourTargetId, currentTourCenterWhenNone);
    return;
  }
  lastTourRenderKey = renderKey;

  const stepBadge = document.getElementById('tourStepBadge');
  const titleEl = document.getElementById('tourTitle');
  const bodyEl = document.getElementById('tourBody');
  const exEl = document.getElementById('tourExamples');
  const actEl = document.getElementById('tourActions');
  const exitBtn = document.getElementById('tourExitBtn');

  exEl.hidden = true;
  exEl.innerHTML = '';
  actEl.innerHTML = '';
  exitBtn.innerText = (isOnboardingRoom || tourState.createdRoom) ? 'Delete & Exit' : 'Exit Tour';

  let targetId = null;
  let centerWhenNone = false;

  if (tourState.step === 'welcome') {
    stepBadge.innerText = 'Welcome Tour';
    titleEl.innerText = '🃏 Welcome to Family Rummy!';
    bodyEl.innerHTML =
      'Play fast 2–4 player <strong>Two-Sets-of-3</strong> with family or AI bots. ' +
      'No logins or emails — every room is protected by a shared secret phrase.<br><br>' +
      'This tour will create a <strong>temporary practice room</strong> with a random phrase, walk through playing a full hand, and <strong>delete the practice room</strong> when you finish.';
    centerWhenNone = true;
    actEl.appendChild(makeTourBtn('Cancel', 'btn-mini', () => exitOnboardingTour(false)));
    actEl.appendChild(makeTourBtn('Start Tour →', 'btn-gold', () => setTourStep('phrase')));
  } else if (tourState.step === 'phrase') {
    stepBadge.innerText = 'Step 1 of 6';
    titleEl.innerText = 'Pick a Random Secret Phrase';
    bodyEl.innerHTML =
      'We generated a random 20+ character phrase for your practice room. ' +
      'In real play, choose any memorable phrase and text it to family so everyone joins the same private table.';
    targetId = 'phraseRow';
    actEl.appendChild(makeTourBtn('🎲 New Phrase', 'btn-blue', () => { fillRandomPhrase(); }));
    actEl.appendChild(makeTourBtn('Next →', 'btn-gold', () => setTourStep('enter_room')));
  } else if (tourState.step === 'enter_room') {
    stepBadge.innerText = 'Step 2 of 6';
    titleEl.innerText = 'Open Your Practice Room';
    bodyEl.innerHTML =
      'Tap <strong>Enter Family Room</strong> below to unlock this phrase. ' +
      'Because no room exists for it yet, you\'ll be asked once to confirm creating it.';
    targetId = 'enterRoomBtn';
    actEl.appendChild(makeTourBtn('← Back', 'btn-mini', () => setTourStep('phrase')));
    const hint = document.createElement('span');
    hint.style.cssText = 'font-size: 12px; color: #ffd166; font-weight: 700;';
    hint.innerText = '👆 Tap Enter Family Room';
    actEl.appendChild(hint);
  } else if (tourState.step === 'confirm_create') {
    stepBadge.innerText = 'Step 2 of 6';
    titleEl.innerText = 'Confirm New Room';
    bodyEl.innerHTML =
      'That extra check stops typos from accidentally creating a blank room. ' +
      'Tap <strong>Create Room</strong> to create your temporary encrypted table!';
    targetId = 'confirmCreateBtn';
    const hint = document.createElement('span');
    hint.style.cssText = 'font-size: 12px; color: #ffd166; font-weight: 700;';
    hint.innerText = '👆 Tap Create Room';
    actEl.appendChild(hint);
  } else if (tourState.step === 'lobby') {
    stepBadge.innerText = 'Step 3 of 6';
    titleEl.innerText = 'Welcome to the Family Lobby!';
    bodyEl.innerHTML =
      'Enter any name and pick <strong>Join Game</strong> (to wait for family) or <strong>Quick Play Solo</strong> to start right away against an AI bot matched to your Elo!';
    targetId = 'quickPlayPanel';
    const hint = document.createElement('span');
    hint.style.cssText = 'font-size: 12px; color: #ffd166; font-weight: 700;';
    hint.innerText = '👆 Tap Quick Play Solo';
    actEl.appendChild(hint);
  } else if (tourState.step === 'goal_hand') {
    stepBadge.innerText = 'Step 4 of 6';
    titleEl.innerText = 'Your Goal: Two Sets of 3';
    bodyEl.innerHTML =
      'Make <strong>two valid 3-card sets</strong> out of your 6 cards. ' +
      'Completed sets get a <strong>green underline</strong> automatically. You can also tap <strong>Sort Rank</strong> or <strong>Sort Suit</strong> anytime.';
    exEl.hidden = false;
    exEl.innerHTML =
      '<div><strong>3 of a kind:</strong> <span class="card card-xs red">9♥</span><span class="card card-xs red">9♦</span><span class="card card-xs">9♠</span></div>' +
      '<div><strong>Suited run:</strong> <span class="card card-xs">4♣</span><span class="card card-xs">5♣</span><span class="card card-xs">6♣</span></div>';
    targetId = 'myHandBox';
    actEl.appendChild(makeTourBtn('Got it, let\'s draw →', 'btn-gold', () => {
      const latest = lastTourData || {};
      if (latest.turn === latest.my_player && latest.phase === 'DISCARD') {
        setTourStep('discard_turn');
      } else {
        setTourStep('draw_turn');
      }
    }));
  } else if (tourState.step === 'draw_turn') {
    stepBadge.innerText = 'Step 5 of 6';
    titleEl.innerText = 'Draw 1 Card';
    bodyEl.innerHTML =
      `It's your turn! Pick 1 card from either the face-down <strong>Hidden</strong> deck or the face-up <strong>Shown (${shownLbl})</strong> card.`;
    targetId = 'drawPilesRow';
    const hint = document.createElement('span');
    hint.style.cssText = 'font-size: 12px; color: #ffd166; font-weight: 700;';
    hint.innerText = '👆 Tap Hidden or Shown';
    actEl.appendChild(hint);
  } else if (tourState.step === 'discard_turn') {
    stepBadge.innerText = 'Step 6 of 6';
    titleEl.innerText = 'Put 1 Card Down';
    bodyEl.innerHTML = hasLocked
      ? 'You now hold 7 cards. Tap the card you want least to put it down. <strong>Note:</strong> the dashed card was just taken from Shown, so it\'s locked this turn. Try <strong>📞 Phone a Friend</strong> if you want a bot hint!'
      : 'You now hold 7 cards — tap any card to put it down onto Shown and return to 6. Want a second opinion? Tap <strong>📞 Phone a Friend</strong> below!';
    targetId = 'myHandBox';
    const hint = document.createElement('span');
    hint.style.cssText = 'font-size: 12px; color: #ffd166; font-weight: 700;';
    hint.innerText = '👆 Tap a card to put down';
    actEl.appendChild(hint);
  } else if (tourState.step === 'complete') {
    stepBadge.innerText = 'Tour Complete';
    titleEl.innerText = (d.my_name && d.winner === d.my_name)
      ? '🏆 You Won the Practice Hand!'
      : (d.winner === 'Draw' ? '🤝 Practice Hand Drawn!' : `🎓 Practice Hand Complete (${d.winner || 'Bot'} Won)`);
    bodyEl.innerHTML =
      'Nice work — that\'s a full game! Below you can see the <strong>Skill vs. Luck</strong> replay (AI bots replaying your exact deal). ' +
      'When you\'re ready, delete this temporary practice room to start fresh with your own family phrase.';
    actEl.appendChild(makeTourBtn('🗑 Delete Practice Room & Finish', 'btn-gold', () => exitOnboardingTour(true)));
    actEl.appendChild(makeTourBtn('Play Another Hand', 'btn-blue', () => {
      dismissTourCompletion();
      post('/rematch');
    }));
    actEl.appendChild(makeTourBtn('Keep This Room', 'btn-mini', () => keepOnboardingRoom()));
  }

  currentTourTargetId = targetId;
  currentTourCenterWhenNone = centerWhenNone;
  syncTourPosition(currentTourTargetId, currentTourCenterWhenNone);
  requestAnimationFrame(() => syncTourPosition(currentTourTargetId, currentTourCenterWhenNone));
}

let pollTimer = null;
function stopPolling() {
  if (pollTimer !== null) {
    clearTimeout(pollTimer);
    pollTimer = null;
  }
}
function scheduleNextPoll(delayMs) {
  stopPolling();
  if (!isRoomUnlocked || document.hidden) return;
  pollTimer = setTimeout(() => {
    pollTimer = null;
    if (isRoomUnlocked && !document.hidden) refresh();
  }, delayMs);
}

function showGate(msg = '') {
  isRoomUnlocked = false;
  isOnboardingRoom = false;
  stopPolling();
  document.body.classList.add('gate-locked');
  document.querySelectorAll('.confetti-layer').forEach((el) => el.remove());
  document.getElementById('gateBox').style.display = 'block';
  document.getElementById('familyRoomBar').style.display = 'none';
  document.getElementById('lobbyBox').style.display = 'none';
  document.getElementById('leaderboardBox').style.display = 'none';
  document.getElementById('recentGamesBox').style.display = 'none';
  document.getElementById('gameArea').style.display = 'none';
  document.getElementById('stopGameBtn').style.display = 'none';
  document.getElementById('onboardingRoomBadge').hidden = true;
  if (activeTab !== 'game') switchTab('game');
  if (msg) document.getElementById('gateHint').innerText = msg;
  if (tourState.active) renderTour(null);
}

function hideGate() {
  isRoomUnlocked = true;
  document.body.classList.remove('gate-locked');
  document.getElementById('gateBox').style.display = 'none';
  document.getElementById('confirmCreateBox').style.display = 'none';
  const invWrap = document.getElementById('inviteCodeWrap');
  if (invWrap) invWrap.style.display = 'none';
  document.getElementById('familyRoomBar').style.display = 'flex';
  clearGateNotice();
}

async function enterRoomWithPhrase(phrase, confirmCreate, onboarding = false) {
  const hintEl = document.getElementById('gateHint');
  hintEl.innerText = '';
  clearGateNotice();
  try {
    const reqBody = {
      phrase,
      confirm_create: Boolean(confirmCreate),
      onboarding: Boolean(onboarding),
    };
    if (confirmCreate) {
      const invEl = document.getElementById('inviteCodeInput');
      if (invEl && invEl.value.trim()) reqBody.invite_code = invEl.value.trim();
    }
    const res = await fetch('/api/enter_room', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(reqBody)
    });
    let data = {};
    try {
      data = await res.json();
    } catch (e) {
      data = {};
    }
    if (data.needs_confirm) {
      document.getElementById('confirmCreateBox').style.display = 'block';
      const invWrap = document.getElementById('inviteCodeWrap');
      if (invWrap) invWrap.style.display = data.invite_required ? 'block' : 'none';
      if (tourState.active) {
        tourState.step = 'confirm_create';
        saveTourState();
        renderTour(null);
      }
      return false;
    }
    if (!res.ok || !data.ok) {
      hintEl.innerText = data.error || (res.status === 429 ? 'Too many attempts — wait a minute.' : (res.status === 503 ? 'Server busy — try again shortly.' : 'Could not open family room.'));
      return false;
    }
    activePhrase = phrase;
    stateEpoch += 1;
    isOnboardingRoom = Boolean(data.is_onboarding);
    if (tourState.active) {
      tourState.createdRoom = isOnboardingRoom;
      tourState.step = 'lobby';
      saveTourState();
    }
    if (!isOnboardingRoom && !tourState.active && document.getElementById('rememberPhraseChk').checked) {
      try { localStorage.setItem(SAVED_PHRASE_KEY, phrase); } catch (e) {}
    }
    hideGate();
    document.getElementById('lobbyBox').style.display = 'block';
    if (tourState.active) {
      syncTourWithGameState({started: false, is_onboarding: isOnboardingRoom, my_player: null});
      renderTour({started: false, is_onboarding: isOnboardingRoom, my_player: null});
    }
    await refresh();
    return true;
  } catch (e) {
    hintEl.innerText = 'Network error — please try again.';
    return false;
  }
}

function submitEnterRoom(confirmCreate) {
  const phrase = document.getElementById('phraseInput').value || '';
  enterRoomWithPhrase(phrase, confirmCreate, tourState.active);
}

async function leaveFamilyRoom() {
  stateEpoch += 1;
  const wasOnboarding = isOnboardingRoom || tourState.active;
  if (wasOnboarding) clearLocalChat();
  activePhrase = '';
  isOnboardingRoom = false;
  tourState = {active: false, step: null, phrase: '', createdRoom: false, completedGameId: '', prefilledName: false};
  lastScrolledTourKey = '';
  saveTourState();
  hideTourUI();
  try { localStorage.removeItem(SAVED_PHRASE_KEY); } catch (e) {}
  await fetch('/api/leave_room', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: '{}'
  });
  document.getElementById('phraseInput').value = '';
  updatePhraseCount();
  showGate();
  if (wasOnboarding) {
    showGateNotice('✅ Practice room deleted! Enter your family phrase — or tap 🎲 Random to create a new room.');
  }
}

async function refresh() {
  if (isRefreshing || !isRoomUnlocked || document.hidden) return;
  isRefreshing = true;
  const myEpoch = stateEpoch;
  let nextDelayMs = 1500;
  try {
    const res = await fetch('/state');
    if (res.status === 429 || res.status === 503) {
      nextDelayMs = 3000;
      return;
    }
    let data = {};
    try {
      data = await res.json();
    } catch (e) {
      nextDelayMs = 3000;
      return;
    }
    if (myEpoch !== stateEpoch) return;
    if (res.status === 401 || data.locked) {
      showGate();
      return;
    }
    nextDelayMs = (data.started && !data.winner) ? 750 : 1500;
    if (!isRoomUnlocked) hideGate();
    isOnboardingRoom = Boolean(data.is_onboarding);
    document.getElementById('onboardingRoomBadge').hidden = !isOnboardingRoom;
    const delRoomBtn = document.getElementById('deleteRoomBtn');
    if (delRoomBtn) delRoomBtn.hidden = isOnboardingRoom;

    populateBotOptions(data.bot_options);
    const totalGames = data.saved_games > 0 ? data.saved_games : (data.room_games_count || 0);
    document.getElementById('datasetBadge').innerText =
      `${totalGames} ${totalGames === 1 ? 'game' : 'games'}`;
    document.getElementById('stopGameBtn').style.display = data.started ? 'inline-block' : 'none';

    const isMyTurn = Boolean(data.started && !data.winner && data.turn === data.my_player);
    document.getElementById('turnTabDot').hidden = !isMyTurn;
    document.getElementById('chatTurnBanner').hidden = !isMyTurn;
    if (isMyTurn) {
      document.getElementById('chatTurnPhase').textContent =
        data.phase === 'DRAW' ? 'Pick Hidden or Shown card!' : 'Tap a card to put down!';
    }
    if (isMyTurn && !wasMyTurn) {
      notifyMyTurn();
    }
    wasMyTurn = isMyTurn;

    const phoneBox = document.getElementById('phoneFriendBox');
    const coachBox = document.getElementById('coachAdviceBox');
    const coachKey = isMyTurn ? `${data.game_id}:${data.turn}:${data.phase}:${(data.hand || []).length}` : '';
    if (coachKey !== lastCoachStateKey) {
      lastCoachStateKey = coachKey;
      if (coachBox) {
        coachBox.style.display = 'none';
        coachBox.innerHTML = '';
      }
    }
    if (phoneBox) phoneBox.style.display = isMyTurn ? 'block' : 'none';

    renderChatIncremental(data);

    if (!data.started) {
      document.getElementById('lobbyBox').style.display = 'block';
      document.getElementById('gameArea').style.display = 'none';
      document.getElementById('lobbyInfo').innerText = `Players joined: ${data.joined_count} / 4 — ${data.log}`;

      const rosterKey = JSON.stringify(data.players || []);
      if (rosterKey !== lastLobbyRosterKey) {
        lastLobbyRosterKey = rosterKey;
        const rosterEl = document.getElementById('lobbyRoster');
        rosterEl.innerHTML = '';
        (data.players || []).forEach((p) => {
          const chip = document.createElement('span');
          chip.className = 'chip';
          const label = document.createElement('span');
          label.innerText = (p.is_bot ? '🤖 ' : '🧑 ') + p.name;
          chip.appendChild(label);
          const eloTag = document.createElement('span');
          eloTag.className = 'chip-elo';
          eloTag.innerText = `(${Math.round(p.elo)})`;
          chip.appendChild(eloTag);
          if (p.is_bot) {
            const rm = document.createElement('button');
            rm.className = 'chip-remove';
            rm.innerText = '×';
            rm.title = 'Remove computer player';
            rm.onclick = () => post('/remove_bot', {bot_id: p.id});
            chip.appendChild(rm);
          }
          rosterEl.appendChild(chip);
        });
      }

      const joinControls = document.getElementById('joinControls');
      const joinBtn = document.getElementById('joinBtn');
      const quickPlayBtn = document.getElementById('quickPlayBtn');
      const quickPlayPanel = document.getElementById('quickPlayPanel');
      const idText = document.getElementById('myIdentity');
      const canQuickPlay = (data.joined_count === 0 || (data.joined_count === 1 && data.my_player !== null));
      if (data.my_player !== null) {
        idText.innerText = data.joined_count === 1
          ? `✅ You joined as: ${data.my_name} — waiting for family, or play solo`
          : `✅ You joined as: ${data.my_name}`;
        joinControls.style.display = 'none';
        joinBtn.style.display = 'none';
        document.getElementById('leaveLobbyWrap').style.display = 'block';
      } else {
        idText.innerText = data.joined_count === 0
          ? 'Enter your name and pick how to play:'
          : 'Enter your name to join the room:';
        joinControls.style.display = 'block';
        joinBtn.style.display = 'inline-flex';
        document.getElementById('leaveLobbyWrap').style.display = 'none';
        updateNameDropdown(data.saved_human_names, data.player_names);
        joinBtn.disabled = data.joined_count >= 4;
      }

      renderLeaderboard(data.leaderboard, true);
      renderRecentGames(data.recent_games, true);

      quickPlayBtn.style.display = canQuickPlay ? 'inline-flex' : 'none';
      quickPlayPanel.style.display = (data.my_player !== null && !canQuickPlay) ? 'none' : 'block';

      const startBtn = document.getElementById('startBtn');
      startBtn.disabled = data.joined_count < 2;
      startBtn.style.display = data.joined_count >= 2 ? 'inline-block' : 'none';
      startBtn.innerText = `Start Game (${data.joined_count} Players)`;
      syncTourWithGameState(data);
      renderTour(data);
      return;
    }

    document.getElementById('lobbyBox').style.display = 'none';
    renderLeaderboard(data.leaderboard, false);
    renderRecentGames(null, false);
    document.getElementById('gameArea').style.display = 'block';

    const badge = document.getElementById('lockedPlayerBadge');
    const mySeat = (data.my_player !== null && data.players) ? data.players[data.my_player] : null;
    const myLbEntry = mySeat ? findLeaderboardEntry(data.leaderboard, mySeat.name) : null;
    badge.innerText = mySeat
      ? `🔒 Playing as ${data.my_name} (${formatSkillBadge(myLbEntry)})`
      : (data.is_bot_arena
          ? `🏟️ Spectating Bot-vs-Bot Arena`
          : `👀 Observing Live Game (Stop returns everyone to Family Home)`);

    const hasAnyBot = (data.players || []).some((p) => p.is_bot);
    document.getElementById('botArenaBar').style.display = hasAnyBot ? 'block' : 'none';
    ['slow', 'normal', 'fast'].forEach((sp) => {
      const btn = document.getElementById('speed' + sp[0].toUpperCase() + sp.slice(1));
      if (btn) btn.className = 'speed-btn' + (data.bot_speed === sp ? ' speed-btn-active' : '');
    });

    const brainBox = document.getElementById('botBrainBox');
    if (data.bot_thought) {
      brainBox.style.display = 'block';
      brainBox.innerText = '🧠 Bot Brain — ' + data.bot_thought;
    } else {
      brainBox.style.display = 'none';
    }

    document.getElementById('myHandBox').style.display = data.my_player !== null ? 'block' : 'none';
    const arenaBox = document.getElementById('arenaHandsBox');
    const arenaList = document.getElementById('arenaHandsList');
    if (data.is_bot_arena && data.arena_hands && data.arena_hands.length) {
      arenaBox.style.display = 'block';
      const arenaKey = JSON.stringify(data.arena_hands);
      if (arenaKey !== lastArenaHandsKey) {
        lastArenaHandsKey = arenaKey;
        arenaList.innerHTML = '';
        data.arena_hands.forEach((ah) => {
          const wrap = document.createElement('div');
          wrap.className = 'arena-hand';
          const title = document.createElement('div');
          title.style.fontSize = '13px';
          title.style.color = '#a8dadc';
          title.innerText = '🤖 ' + ah.name;
          wrap.appendChild(title);
          ah.cards.forEach((lbl) => {
            const c = document.createElement('div');
            c.className = 'card card-sm ' + colorClass(lbl);
            c.innerText = lbl;
            wrap.appendChild(c);
          });
          arenaList.appendChild(wrap);
        });
      }
    } else {
      arenaBox.style.display = 'none';
    }

    const playersKey = JSON.stringify({players: data.players, turn: data.turn, winner: data.winner, lb: data.leaderboard});
    if (playersKey !== lastPlayersBarKey) {
      lastPlayersBarKey = playersKey;
      const playersBar = document.getElementById('gamePlayersBar');
      playersBar.innerHTML = '';
      (data.players || []).forEach((p, idx) => {
        const chip = document.createElement('span');
        const isActive = (!data.winner && data.turn === idx);
        chip.className = 'chip' + (isActive ? ' chip-active' : '');
        const label = document.createElement('span');
        label.innerText = (isActive ? '▶ ' : '') + (p.is_bot ? '🤖 ' : '🧑 ') + p.name;
        chip.appendChild(label);
        const eloTag = document.createElement('span');
        eloTag.className = 'chip-elo';
        if (p.is_bot) {
          eloTag.innerText = `(Elo ${Math.round(p.elo || 1000)})`;
        } else {
          const lbEntry = findLeaderboardEntry(data.leaderboard, p.name);
          eloTag.innerText = `(${formatSkillBadge(lbEntry)})`;
        }
        chip.appendChild(eloTag);
        playersBar.appendChild(chip);
      });
    }

    document.getElementById('log').innerText = data.log;
    document.getElementById('deckCount').innerText = `(${data.deck_count} left)`;

    const canDraw = Boolean(!data.winner && data.turn === data.my_player && data.phase === 'DRAW');
    const hiddenEl = document.getElementById('hiddenDeckCard');
    if (hiddenEl) {
      hiddenEl.className = 'card deck ' + (canDraw ? 'pile-active' : 'pile-idle');
    }
    const shownEl = document.getElementById('shownCard');
    shownEl.innerText = data.shown;
    shownEl.className = 'card ' + colorClass(data.shown) + ' ' + (canDraw ? 'pile-active' : 'pile-idle');

    // Buried discard pile viewer (excludes the top Shown card already displayed above)
    const deadBox = document.getElementById('deadCardsBox');
    const buried = (data.discard_pile && data.discard_pile.length > 1)
      ? data.discard_pile.slice(0, -1).reverse()
      : [];
    if (buried.length > 0) {
      deadBox.style.display = 'block';
      document.getElementById('deadCardsLabel').innerText =
        `🪦 Buried Discard Pile (${buried.length} dead ${buried.length === 1 ? 'card' : 'cards'})`;
      const deadKey = JSON.stringify(buried);
      if (deadKey !== lastDeadCardsKey) {
        lastDeadCardsKey = deadKey;
        const grid = document.getElementById('deadCardsGrid');
        grid.innerHTML = '';
        buried.forEach((lbl) => {
          const sp = document.createElement('span');
          sp.className = 'card card-xs ' + colorClass(lbl);
          sp.innerText = lbl;
          grid.appendChild(sp);
        });
      }
    } else {
      deadBox.style.display = 'none';
      lastDeadCardsKey = '';
    }

    const statusEl = document.getElementById('status');
    const winBox = document.getElementById('winningHandBox');
    const rematchBox = document.getElementById('rematchBox');

    rematchBox.style.display = data.winner ? 'block' : 'none';
    renderEloBanner(data.elo_updates);
    renderDealAnalysis(data.winner ? data.deal_analysis : null);

    if (data.winner === 'Draw') {
      statusEl.innerText = "🤝 Draw Game";
      winBox.style.display = 'none';
    } else if (data.winner) {
      statusEl.innerText = `🏆 ${data.winner} Wins!`;
      if (data.my_name && data.winner === data.my_name && celebratedWinGameId !== data.game_id) {
        celebratedWinGameId = data.game_id;
        celebrateWin();
      }
      winBox.style.display = 'block';
      const winKey = JSON.stringify({w: data.winner, s: data.winning_sets, h: data.winning_hand});
      if (winKey !== lastWinBoxKey) {
        lastWinBoxKey = winKey;
        document.getElementById('winningHandLabel').innerText = `${data.winner}'s Winning Hand:`;
        const winCardsEl = document.getElementById('winningHandCards');
        winCardsEl.innerHTML = '';
        const sets = (data.winning_sets && data.winning_sets.length === 2)
          ? data.winning_sets
          : [data.winning_hand];
        sets.forEach((cardSet, setIdx) => {
          if (setIdx > 0) {
            const sep = document.createElement('span');
            sep.className = 'set-sep';
            winCardsEl.appendChild(sep);
          }
          cardSet.forEach((label) => {
            const div = document.createElement('div');
            div.className = 'card card-sm ' + colorClass(label);
            div.innerText = label;
            winCardsEl.appendChild(div);
          });
        });
      }
    } else {
      winBox.style.display = 'none';
      if (data.turn === data.my_player) {
        statusEl.innerText = data.phase === 'DRAW'
          ? "👉 YOUR TURN: Pick Hidden or Shown card!"
          : "👉 YOUR TURN: Tap a card in your hand to put down!";
      } else {
        statusEl.innerText = `⏳ Waiting for ${data.turn_name}...`;
      }
    }

    const canDiscard = Boolean(!data.winner && data.turn === data.my_player && data.phase === 'DISCARD');
    if (!canDiscard) armedDiscardIdx = null;
    document.getElementById('myHandBox').classList.toggle('hand-discard-mode', canDiscard);
    document.getElementById('handPrompt').innerText = canDiscard
      ? (twoTapDiscard
          ? "Your Turn — Tap a card twice to put it down:"
          : "Your Turn — Tap a card to put it down:")
      : "Your Hand (Tap a card to move it to the front of your hand):";

    const handCueEl = document.getElementById('handCue');
    if (handCueEl) {
      if (!data.winner && canDiscard && data.forbidden_discard_idx !== null && data.forbidden_discard_idx !== undefined) {
        handCueEl.hidden = false;
        handCueEl.style.color = '#ffd166';
        handCueEl.innerText = '⛔ Dashed card was picked from Shown — pick another card to put down.';
      } else if (!data.winner && (data.complete_set_indices || []).length >= 3) {
        handCueEl.hidden = false;
        handCueEl.style.color = '#95d5b2';
        handCueEl.innerText = '✅ Green-underlined cards form a valid 3-card set!';
      } else {
        handCueEl.hidden = true;
        handCueEl.innerText = '';
      }
    }

    const completeSetSet = new Set(data.complete_set_indices || []);
    const handKey = JSON.stringify({
      hand: data.hand,
      canDiscard,
      lock: data.forbidden_discard_idx,
      drawn: data.last_drawn_idx,
      sets: data.complete_set_indices || [],
      armed: armedDiscardIdx,
    });
    if (handKey !== lastHandKey) {
      lastHandKey = handKey;
      const handEl = document.getElementById('hand');
      handEl.innerHTML = '';
      data.hand.forEach((label, idx) => {
        const div = document.createElement('div');
        const isLocked = canDiscard && data.forbidden_discard_idx === idx;
        const isNew = canDiscard && data.last_drawn_idx === idx;
        const isInSet = completeSetSet.has(idx);
        const isArmed = canDiscard && twoTapDiscard && armedDiscardIdx === idx;
        div.className =
          'card ' + colorClass(label) +
          (isLocked ? ' card-locked' : '') +
          (isNew ? ' card-new' : '') +
          (isInSet ? ' card-in-set' : '') +
          (canDiscard && !isLocked ? ' card-discardable' : '') +
          (isArmed ? ' card-armed' : '');
        div.innerText = label;
        if (isLocked) {
          div.title = 'Just picked from Shown — pick a different card to put down';
        } else if (isNew) {
          div.title = 'Just drawn this turn';
        } else if (isInSet) {
          div.title = 'Part of a valid 3-card set!';
        }
        div.onclick = () => {
          if (isLocked) {
            document.getElementById('actionHint').innerText =
              'Cannot put down the exact card you just picked from Shown.';
            return;
          }
          if (canDiscard) {
            if (twoTapDiscard && armedDiscardIdx !== idx) {
              armedDiscardIdx = idx;
              document.getElementById('actionHint').innerText =
                `Tap ${label} again to put it down.`;
              lastHandKey = '';
              refresh();
              return;
            }
            armedDiscardIdx = null;
            post('/discard', {index: idx});
          } else {
            post('/reorder', {index: idx});
          }
        };
        handEl.appendChild(div);
      });
    }

    const moves = data.recent_moves || [];
    const movesBox = document.getElementById('recentMovesBox');
    if (moves.length > 0) {
      movesBox.style.display = 'block';
      const movesKey = JSON.stringify(moves);
      if (movesKey !== lastMovesKey) {
        lastMovesKey = movesKey;
        const movesList = document.getElementById('recentMovesList');
        movesList.innerHTML = '';
        moves.slice().reverse().forEach((entry) => {
          const li = document.createElement('li');
          li.innerText = entry;
          movesList.appendChild(li);
        });
      }
    } else {
      lastMovesKey = '';
      movesBox.style.display = 'none';
    }
    syncTourWithGameState(data);
    renderTour(data);
  } catch (e) {
    nextDelayMs = 3000;
    const hintEl = document.getElementById('actionHint');
    if (hintEl && !hintEl.innerText) {
      hintEl.innerText = 'Connection hiccup — reconnecting...';
    }
  } finally {
    isRefreshing = false;
    scheduleNextPoll(nextDelayMs);
  }
}

async function initApp() {
  try {
    const res = await fetch('/state');
    if (res.ok) {
      hideGate();
      await refresh();
      return;
    }
    if (res.status === 429 || res.status === 503 || res.status >= 500) {
      showGate(res.status === 429 ? 'Too many requests — wait a moment and refresh.' : 'Server temporarily busy — please retry in a moment.');
      return;
    }
  } catch (e) {
    showGate('Network error reaching server — please retry.');
    return;
  }
  if (tourState.active && ['lobby', 'goal_hand', 'draw_turn', 'discard_turn', 'playing', 'complete'].includes(tourState.step)) {
    tourState = {active: false, step: null, phrase: '', createdRoom: false, completedGameId: '', prefilledName: false};
    saveTourState();
  }
  try {
    const saved = localStorage.getItem(SAVED_PHRASE_KEY);
    if (saved && saved.trim().length >= 20) {
      document.getElementById('phraseInput').value = saved;
      document.getElementById('rememberPhraseChk').checked = true;
      updatePhraseCount();
      await enterRoomWithPhrase(saved, false);
      return;
    }
  } catch (e) {}
  showGate();
}

function bindStaticEventHandlers() {
  const on = (id, evt, fn) => {
    const el = document.getElementById(id);
    if (el) el.addEventListener(evt, fn);
  };
  on('tabGameBtn', 'click', () => switchTab('game'));
  on('tabChatBtn', 'click', () => switchTab('chat'));
  on('rulesHelpBtn', 'click', openRulesModal);
  on('muteBtn', 'click', toggleSoundMute);
  on('stopGameBtn', 'click', confirmStopGame);
  on('chatPreviewToast', 'click', () => switchTab('chat'));
  on('whatsThisBtn', 'click', startOnboardingTour);
  on('gateRulesBtn', 'click', openRulesModal);
  on('phraseInput', 'input', updatePhraseCount);
  on('phraseInput', 'keydown', (e) => {
    if (e.key === 'Enter') submitEnterRoom(false);
  });
  on('randomPhraseBtn', 'click', fillRandomPhrase);
  on('enterRoomBtn', 'click', () => submitEnterRoom(false));
  on('confirmCreateBtn', 'click', () => submitEnterRoom(true));
  on('cancelCreateBtn', 'click', () => {
    document.getElementById('confirmCreateBox').style.display = 'none';
  });
  on('deleteRoomBtn', 'click', openDeleteRoomModal);
  on('switchFamilyBtn', 'click', leaveFamilyRoom);
  on('lobbyRulesBtn', 'click', openRulesModal);
  on('leaveLobbyBtn', 'click', () => post('/leave_lobby'));
  on('nameSelect', 'change', onNameSelectChange);
  on('joinBtn', 'click', joinWithName);
  on('quickPlayBtn', 'click', quickPlaySolo);
  on('startBtn', 'click', () => post('/start'));
  on('speedSlow', 'click', () => post('/bot_speed', {speed: 'slow'}));
  on('speedNormal', 'click', () => post('/bot_speed', {speed: 'normal'}));
  on('speedFast', 'click', () => post('/bot_speed', {speed: 'fast'}));
  on('analyzeDealBtn', 'click', analyzeCurrentDeal);
  on('rematchBtn', 'click', () => post('/rematch'));
  on('hiddenDeckCard', 'click', () => post('/draw', {source: 'T'}));
  on('shownCard', 'click', () => post('/draw', {source: 'S'}));
  on('sortRankBtn', 'click', () => post('/sort_hand', {mode: 'rank'}));
  on('sortSuitBtn', 'click', () => post('/sort_hand', {mode: 'suit'}));
  on('twoTapDiscardChk', 'change', toggleTwoTapDiscard);
  on('phoneFriendBtn', 'click', askBotCoach);
  on('deadCardsToggle', 'click', toggleDeadCards);
  on('clearLocalChatBtn', 'click', clearLocalChat);
  on('chatTurnBanner', 'click', () => switchTab('game'));
  on('chatJumpBottomBtn', 'click', () => scrollChatToBottom(true));
  document.querySelectorAll('#chatQuickChips .chip-react').forEach((btn) => {
    btn.addEventListener('click', () => sendChat(btn.dataset.reaction || btn.innerText, 'reaction'));
  });
  on('chatComposer', 'submit', submitChatForm);
  on('rulesModal', 'click', (e) => {
    if (e.target === e.currentTarget) closeRulesModal();
  });
  on('rulesCloseBtn', 'click', closeRulesModal);
  on('rulesStartTourBtn', 'click', () => {
    closeRulesModal();
    startOnboardingTour();
  });
  on('rulesGotItBtn', 'click', closeRulesModal);
  on('deleteRoomModal', 'click', (e) => {
    if (e.target === e.currentTarget) closeDeleteRoomModal();
  });
  on('deleteRoomCancelBtn', 'click', closeDeleteRoomModal);
  on('confirmDeleteRoomBtn', 'click', confirmDeleteRoom);
  on('tourExitBtn', 'click', () => exitOnboardingTour(true));
  on('tourMiniFinishBtn', 'click', () => exitOnboardingTour(true));
}

document.getElementById('gamePane').addEventListener('scroll', () => {
  if (tourState.active) syncTourPosition(currentTourTargetId, currentTourCenterWhenNone);
}, {passive: true});
window.addEventListener('resize', () => {
  if (tourState.active) syncTourPosition(currentTourTargetId, currentTourCenterWhenNone);
});
window.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') {
    if (!document.getElementById('rulesModal').hidden) closeRulesModal();
    const dm = document.getElementById('deleteRoomModal');
    if (dm && !dm.hidden) closeDeleteRoomModal();
  }
});

document.addEventListener('visibilitychange', () => {
  if (document.hidden) {
    stopPolling();
  } else if (isRoomUnlocked) {
    refresh();
  }
});

bindStaticEventHandlers();
syncSoundButton();
initApp();
