const TRACKED = [
  {key: 'rl_alphazero', label: 'RL + Tree (AlphaZero-Lite)', color: '#ffbe0b'},
  {key: 'rl_deepsets', label: 'RL Card-Attention DeepSets', color: '#ff6b6b'},
  {key: 'rl_policy_gradient', label: 'RL PPO Policy Gradient', color: '#80ed99'},
  {key: 'rl_q_learning', label: 'RL Double DQN', color: '#4cc9f0'},
  {key: 'rl_td_value', label: 'RL TD Value', color: '#f77f00'},
  {key: 'heuristic', label: 'Heuristic Bot', color: '#ff8fa3'},
  {key: 'tree_1ply', label: 'Tree Bot (1-Level)', color: '#c77dff'},
];

let leagueHistory = [];
let advantageData = null;
let showAllAdvantage = false;
const visibleKeys = new Set(TRACKED.map((t) => t.key));
let currentPuzzle = null;

function setAdvFilter(showAll) {
  showAllAdvantage = showAll;
  document.getElementById('btnTopOnly').classList.toggle('active', !showAll);
  document.getElementById('btnShowAll').classList.toggle('active', showAll);
  renderAdvantageBoard();
}

function renderAdvantageBoard() {
  const box = document.getElementById('advantageBoard');
  if (!advantageData || !advantageData.entries || !advantageData.entries.length) {
    box.innerText = 'No official leaderboard yet. Run: python -m scripts.benchmark_advantage';
    return;
  }
  const allRows = advantageData.entries;
  const rows = showAllAdvantage
    ? allRows
    : allRows.filter((r) => r.category !== 'starter');

  const hasOco = allRows.some((r) => typeof r.bt_elo === 'number');
  const oco = advantageData.oco_summary || null;

  const sub = document.getElementById('advSubtitle');
  const ocoText = (oco && oco.adaptive_games > 0)
    ? ` + ${oco.adaptive_games.toLocaleString()} Online Frank-Wolfe adaptive H2H games (log det I: +${oco.log_det_gain})`
    : '';
  sub.innerText =
    `Official ranking vs ${advantageData.baseline_description} ` +
    `(${advantageData.games_per_bot.toLocaleString()} anchor games / strategy${ocoText} · updated ${advantageData.generated_at}).`;

  const maxAbs = Math.max(
    1.5,
    ...rows.map((r) => Math.abs(r.excess_per_100))
  );

  box.innerHTML = '';
  const tbl = document.createElement('table');
  const thead = document.createElement('thead');
  const hr = document.createElement('tr');
  const headers = hasOco
    ? [
        '#',
        'Strategy',
        'BT-Elo (±95% CI)',
        'Excess / 100 Deals',
        'Decisive Win%',
        '5k Win% (±SE)',
        'Nash %',
        'McNemar z',
      ]
    : [
        '#',
        'Strategy',
        'Excess / 100 Deals',
        'Decisive Win%',
        'Sweeps (2-0 / 0-2)',
        '5k Win% (±SE)',
        'Heur / Tree1',
        'McNemar z',
      ];
  headers.forEach((h) => {
    const th = document.createElement('th');
    th.innerText = h;
    hr.appendChild(th);
  });
  thead.appendChild(hr);
  tbl.appendChild(thead);

  const tbody = document.createElement('tbody');
  rows.forEach((r) => {
    const tr = document.createElement('tr');

    const tdRank = document.createElement('td');
    tdRank.style.textAlign = 'left';
    tdRank.style.fontWeight = 'bold';
    tdRank.innerText = `#${r.rank}`;
    tr.appendChild(tdRank);

    const tdName = document.createElement('td');
    tdName.style.textAlign = 'left';
    tdName.innerText = r.name;
    if (r.category === 'baseline') {
      const tag = document.createElement('span');
      tag.className = 'pill-tag pill-base';
      tag.innerText = 'BASELINE';
      tdName.appendChild(tag);
    }
    tr.appendChild(tdName);

    if (hasOco) {
      const tdElo = document.createElement('td');
      tdElo.style.fontWeight = 'bold';
      tdElo.style.color = r.bt_elo >= 1015 ? '#80ed99' : (r.bt_elo <= 985 ? '#ff8fa3' : '#ffd166');
      tdElo.innerText = `${r.bt_elo.toFixed(1)} ±${r.bt_ci95.toFixed(1)}`;
      tr.appendChild(tdElo);
    }

    const tdAdv = document.createElement('td');
    const wrap = document.createElement('div');
    wrap.className = 'adv-wrap';
    const valSpan = document.createElement('span');
    valSpan.style.fontWeight = 'bold';
    valSpan.style.color = r.excess_per_100 > 0 ? '#80ed99' : (r.excess_per_100 < 0 ? '#ff8fa3' : '#ffd166');
    valSpan.innerText = `${r.excess_per_100 >= 0 ? '+' : ''}${r.excess_per_100.toFixed(2)}`;
    const track = document.createElement('div');
    track.className = 'adv-track';
    const mid = document.createElement('div');
    mid.className = 'adv-mid';
    track.appendChild(mid);
    const pctW = Math.min(50, (Math.abs(r.excess_per_100) / maxAbs) * 50);
    if (pctW > 0.5) {
      const bar = document.createElement('div');
      bar.className = r.excess_per_100 >= 0 ? 'adv-bar-pos' : 'adv-bar-neg';
      bar.style.width = pctW.toFixed(1) + '%';
      track.appendChild(bar);
    }
    wrap.appendChild(valSpan);
    wrap.appendChild(track);
    tdAdv.appendChild(wrap);
    tr.appendChild(tdAdv);

    const tdDec = document.createElement('td');
    tdDec.innerText = `${r.decisive_win_pct.toFixed(1)}%`;
    tr.appendChild(tdDec);

    if (!hasOco) {
      const tdSw = document.createElement('td');
      tdSw.innerText = `${r.sweeps_win}–${r.sweeps_loss}`;
      tr.appendChild(tdSw);
    }

    const tdWin = document.createElement('td');
    tdWin.innerText = `${r.win_pct.toFixed(2)}% ±${r.se_pct.toFixed(2)}%`;
    tr.appendChild(tdWin);

    if (hasOco) {
      const tdNash = document.createElement('td');
      const nw = typeof r.nash_weight_pct === 'number' ? r.nash_weight_pct : 0;
      tdNash.style.color = nw >= 5.0 ? '#ffd166' : '#a8dadc';
      tdNash.innerText = nw > 0 ? `${nw.toFixed(1)}%` : '—';
      tr.appendChild(tdNash);
    } else {
      const tdSplit = document.createElement('td');
      tdSplit.innerText = `${r.vs_heuristic_pct.toFixed(1)}% / ${r.vs_tree1_pct.toFixed(1)}%`;
      tr.appendChild(tdSplit);
    }

    const tdZ = document.createElement('td');
    const pill = document.createElement('span');
    pill.className =
      'pill-tag ' + (r.mcnemar_z >= 0.8 ? 'pill-pos' : (r.mcnemar_z <= -0.8 ? 'pill-neg' : 'pill-neu'));
    pill.innerText = `${r.mcnemar_z >= 0 ? '+' : ''}${r.mcnemar_z.toFixed(2)}`;
    tdZ.appendChild(pill);
    tr.appendChild(tdZ);

    tbody.appendChild(tr);
  });
  tbl.appendChild(tbody);
  const wrapScroll = document.createElement('div');
  wrapScroll.className = 'table-scroll';
  wrapScroll.appendChild(tbl);
  box.appendChild(wrapScroll);

  if (oco && oco.top_h2h && oco.top_h2h.length) {
    const h2hDiv = document.createElement('div');
    h2hDiv.style.marginTop = '12px';
    h2hDiv.style.fontSize = '12px';
    h2hDiv.style.color = '#d8f3dc';
    const topLines = oco.top_h2h.slice(0, 6).map(
      (m) => `${m.name_a} vs ${m.name_b}: ${m.sweeps_a}–${m.sweeps_b} (${m.decisive_pct_a.toFixed(1)}% decisive, ${m.games}g)`
    );
    h2hDiv.innerText =
      `🔬 OCO Frank-Wolfe Key Head-to-Head Playoffs (Max Non-Transitivity: ${oco.max_nontransitivity_pct}%): ` +
      topLines.join(' · ');
    box.appendChild(h2hDiv);
  }
}

function colorClass(label) {
  return (label.includes('♥') || label.includes('♦')) ? 'red' : '';
}

function fillSelect(id, options, defaultKey) {
  const sel = document.getElementById(id);
  sel.innerHTML = '';
  options.forEach((opt) => {
    const el = document.createElement('option');
    el.value = opt.key;
    el.innerText = opt.label;
    if (opt.key === defaultKey) el.selected = true;
    sel.appendChild(el);
  });
}

async function dealPuzzle() {
  const res = await fetch('/api/random_puzzle');
  currentPuzzle = await res.json();
  const wrap = document.getElementById('puzzleHandDisplay');
  wrap.innerHTML = '';

  const handLabel = document.createElement('span');
  handLabel.style.fontSize = '13px';
  handLabel.style.color = '#a8dadc';
  handLabel.innerText = 'Hand: ';
  wrap.appendChild(handLabel);

  currentPuzzle.hand_labels.forEach((lbl) => {
    const div = document.createElement('div');
    div.className = 'card ' + colorClass(lbl);
    div.innerText = lbl;
    wrap.appendChild(div);
  });

  const shownWrap = document.createElement('span');
  shownWrap.className = 'shown-wrap';
  const sLbl = document.createElement('span');
  sLbl.style.fontSize = '12px';
  sLbl.style.color = '#ffd166';
  sLbl.innerText = 'Shown: ';
  shownWrap.appendChild(sLbl);
  const sCard = document.createElement('div');
  sCard.className = 'card ' + colorClass(currentPuzzle.shown_label);
  sCard.innerText = currentPuzzle.shown_label;
  shownWrap.appendChild(sCard);
  wrap.appendChild(shownWrap);

  askBot();
}

async function askBot() {
  if (!currentPuzzle) return;
  const btn = document.getElementById('askBotBtn');
  const out = document.getElementById('brainResult');
  btn.disabled = true;
  out.innerText = '🧠 Thinking...';
  try {
    const res = await fetch('/api/ask_bot', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        bot_key: document.getElementById('brainBotSelect').value,
        hand_ids: currentPuzzle.hand_ids,
        shown_id: currentPuzzle.shown_id,
      }),
    });
    let data = {};
    try {
      data = await res.json();
    } catch (e) {
      data = {};
    }
    if (!res.ok || !data.ok) {
      if (res.status === 401 || data.locked) {
        out.innerText = '🔒 Enter your family room on the Home page to use the Bot Brain sandbox.';
      } else {
        out.innerText = data.error || (res.status === 429 ? 'Rate limit reached — wait a moment.' : 'Error asking bot.');
      }
      return;
    }
    out.innerHTML = '';

    const drawPill = document.createElement('div');
    drawPill.className = 'thought-pill';
    drawPill.innerText = `1️⃣ Draw Decision (${data.bot_name}): ${data.draw_label} — ${data.draw_thought}`;
    out.appendChild(drawPill);

    const discTitle = document.createElement('div');
    discTitle.style.fontSize = '13px';
    discTitle.style.color = '#a8dadc';
    discTitle.style.margin = '10px 0 4px 0';
    discTitle.innerText = `2️⃣ If it took Shown, best discard is ${data.discard_choice} (${data.discard_thought}):`;
    out.appendChild(discTitle);

    (data.discard_ranking || []).forEach((item) => {
      const row = document.createElement('div');
      row.className = 'rank-row';
      const cEl = document.createElement('span');
      cEl.className = 'rank-card ' + colorClass(item.card);
      cEl.innerText = item.card;
      const track = document.createElement('div');
      track.className = 'rank-track';
      const fill = document.createElement('div');
      fill.className = 'rank-fill';
      fill.style.width = Math.max(item.bar_pct, 4) + '%';
      track.appendChild(fill);
      const vEl = document.createElement('span');
      vEl.className = 'rank-val';
      vEl.innerText = item.display;
      row.appendChild(cEl); row.appendChild(track); row.appendChild(vEl);
      out.appendChild(row);
    });
  } finally {
    btn.disabled = false;
  }
}

function renderLeagueChart() {
  const box = document.getElementById('content');
  if (!leagueHistory.length) {
    box.innerText = 'No training curve history yet. Run: python -m scripts.league';
    return;
  }
  box.innerHTML = '';
  const hist = leagueHistory;
  const latestGames = hist[hist.length - 1].games_total || 0;
  const titleEl = document.getElementById('leagueChartTitle');
  if (titleEl && latestGames > 0) {
    titleEl.innerText = `📈 View ${latestGames.toLocaleString()}-Game RL Training Curves (32-game mid-training snapshots — not official rankings)`;
  }
  const active = TRACKED.filter((t) => visibleKeys.has(t.key));

  const W = 700, H = 320, padL = 52, padR = 24, padT = 20, padB = 36;
  const allElos = [];
  hist.forEach((h) => (active.length ? active : TRACKED).forEach((t) => {
    if (h.elos[t.key] !== undefined) allElos.push(h.elos[t.key]);
  }));
  const minY = Math.floor((Math.min(...allElos) - 30) / 50) * 50;
  const maxY = Math.ceil((Math.max(...allElos) + 30) / 50) * 50;
  const maxG = Math.max(hist.length - 1, 1);

  const xPos = (i) => padL + (i / maxG) * (W - padL - padR);
  const yPos = (e) => padT + (1 - (e - minY) / Math.max(maxY - minY, 1)) * (H - padT - padB);

  const ns = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(ns, 'svg');
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);

  for (let e = minY; e <= maxY; e += 100) {
    const y = yPos(e);
    const line = document.createElementNS(ns, 'line');
    line.setAttribute('x1', padL); line.setAttribute('x2', W - padR);
    line.setAttribute('y1', y); line.setAttribute('y2', y);
    line.setAttribute('stroke', 'rgba(255,255,255,0.14)');
    svg.appendChild(line);
    const txt = document.createElementNS(ns, 'text');
    txt.setAttribute('x', padL - 8); txt.setAttribute('y', y + 4);
    txt.setAttribute('fill', '#a8dadc'); txt.setAttribute('font-size', '11');
    txt.setAttribute('text-anchor', 'end');
    txt.textContent = String(e);
    svg.appendChild(txt);
  }

  hist.forEach((h, i) => {
    const txt = document.createElementNS(ns, 'text');
    txt.setAttribute('x', xPos(i)); txt.setAttribute('y', H - 12);
    txt.setAttribute('fill', '#a8dadc'); txt.setAttribute('font-size', '11');
    txt.setAttribute('text-anchor', 'middle');
    txt.textContent = `Gen ${h.generation}`;
    svg.appendChild(txt);
  });

  active.forEach((t) => {
    if (!hist.every((h) => h.elos && h.elos[t.key] !== undefined)) return;
    const pts = hist.map((h, i) => `${xPos(i).toFixed(1)},${yPos(h.elos[t.key]).toFixed(1)}`).join(' ');
    const poly = document.createElementNS(ns, 'polyline');
    poly.setAttribute('fill', 'none');
    poly.setAttribute('stroke', t.color);
    poly.setAttribute('stroke-width', t.key.startsWith('rl_') ? '3' : '2');
    if (!t.key.startsWith('rl_')) poly.setAttribute('stroke-dasharray', '5,4');
    poly.setAttribute('points', pts);
    svg.appendChild(poly);

    hist.forEach((h, i) => {
      const c = document.createElementNS(ns, 'circle');
      c.setAttribute('cx', xPos(i)); c.setAttribute('cy', yPos(h.elos[t.key]));
      c.setAttribute('r', '5'); c.setAttribute('fill', t.color);
      c.style.cursor = 'pointer';
      c.onmouseenter = () => {
        const vh = h.vs_heuristic && h.vs_heuristic[t.key] !== null
          ? ` · ${h.vs_heuristic[t.key]}% vs Heur` : '';
        const vt = h.vs_tree1 && h.vs_tree1[t.key] !== null
          ? ` · ${h.vs_tree1[t.key]}% vs Tree1` : '';
        document.getElementById('chartTooltip').innerText =
          `Gen ${h.generation} (${h.games_total.toLocaleString()} games) — ${t.label}: ${Math.round(h.elos[t.key])} Elo (${h.win_rates[t.key]}% overall${vh}${vt})`;
      };
      svg.appendChild(c);
    });
  });
  box.appendChild(svg);

  const leg = document.createElement('div');
  leg.className = 'legend';
  TRACKED.forEach((t) => {
    const item = document.createElement('span');
    item.className = 'legend-item' + (visibleKeys.has(t.key) ? '' : ' legend-off');
    item.onclick = () => {
      if (visibleKeys.has(t.key)) visibleKeys.delete(t.key);
      else visibleKeys.add(t.key);
      renderLeagueChart();
    };
    const dot = document.createElement('span');
    dot.className = 'dot'; dot.style.background = t.color;
    const lbl = document.createElement('span');
    lbl.innerText = t.label;
    item.appendChild(dot); item.appendChild(lbl);
    leg.appendChild(item);
  });
  box.appendChild(leg);
}

async function init() {
  const res = await fetch('/league_data');
  const data = await res.json();
  const opts = data.bot_options || [];
  fillSelect('brainBotSelect', opts, 'rl_ensemble_soft');
  advantageData = data.advantage_leaderboard || null;
  leagueHistory = data.available ? (data.history || []) : [];
  renderAdvantageBoard();
  renderLeagueChart();
  dealPuzzle();
}

function bindLeagueHandlers() {
  const on = (id, fn) => {
    const el = document.getElementById(id);
    if (el) el.addEventListener('click', fn);
  };
  on('btnTopOnly', () => setAdvFilter(false));
  on('btnShowAll', () => setAdvFilter(true));
  on('dealPuzzleBtn', dealPuzzle);
  on('askBotBtn', askBot);
}

bindLeagueHandlers();
init();
