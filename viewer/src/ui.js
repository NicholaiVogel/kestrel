// Kestrel Live Lab interface. Owns DOM chrome around the 3D canvas.
// Contract: createUI(onAction) -> { update(state), canvas }.
import './style.css';

const GITHUB = 'https://github.com/NicholaiVogel/kestrel';
const CONTACT_N = 0.05; // a foot counts as loaded above this many newtons

const RANGES = {
  gravity: { min: 0, max: 20, step: 0.01, dec: 2, unit: 'm/s²' },
  wind: { min: -1, max: 1, step: 0.01, dec: 2, unit: 'N', signed: true },
  friction: { min: 0.01, max: 1.5, step: 0.01, dec: 2, unit: 'μ' },
  impulse: { min: 0.01, max: 0.3, step: 0.01, dec: 2, unit: 'N·s' },
};
const GRAVITY_PRESETS = [
  [0, 'Zero'],
  [1.62, 'Moon'],
  [3.71, 'Mars'],
  [9.81, 'Earth'],
];
const SPEEDS = [0.25, 0.5, 1];
const TOOLS = [
  ['orbit', 'Orbit', 'Drag to orbit, scroll to zoom'],
  ['push', 'Push', 'Tap the robot to push it along the view direction'],
  ['ball', 'Ball', 'Tap the robot to throw a ball from the camera'],
];
const drivingMode = new URLSearchParams(location.search).get('drive') === '1';
const ladderMode=drivingMode&&new URLSearchParams(location.search).get('model')==='11';
const oneMode=ladderMode||(drivingMode&&new URLSearchParams(location.search).get('model')==='10');
const fuseMode=drivingMode&&new URLSearchParams(location.search).get('model')==='09';
const omniMode=oneMode||fuseMode||(drivingMode&&new URLSearchParams(location.search).get('model')==='08');
const stormMode=omniMode||(drivingMode&&new URLSearchParams(location.search).get('model')==='07');
import { channels } from './outage.js';
const KEYS = [
  ...(stormMode ? [['W / S','Forward / reverse'],['A / D','Strafe left / right'],['Q / E','Rotate left / right'],['Sticks','Left: travel, right: turn']] : drivingMode ? [['W', 'Hold to walk, release to idle'], ['A / D', 'Steer while walking'], ['Stick', 'Push up, then angle left or right']] : []),
  ['Space', 'Start, pause or resume'],
  ...(!stormMode ? [['S', 'Stop in place']]:[]),
  ['R', 'Reset to rest'],
  ['.', 'Step one tick'],
  ['B', 'Throw a ball'],
  ['N','Nuke · simulated shockwave'],
  ['F', 'Recenter camera'],
  ['Drag', 'Orbit camera'],
  ['Wheel', 'Zoom'],
];

const I = {
  play: '<path d="M7 4.5v15l12-7.5z" fill="currentColor" stroke="none"/>',
  pause: '<rect x="6" y="4.5" width="4" height="15" rx="1" fill="currentColor" stroke="none"/><rect x="14" y="4.5" width="4" height="15" rx="1" fill="currentColor" stroke="none"/>',
  stop: '<rect x="5" y="5" width="14" height="14" rx="1.5" fill="currentColor" stroke="none"/>',
  step: '<path d="M5 5v14l9-7z" fill="currentColor" stroke="none"/><path d="M18 5v14"/>',
  reset: '<path d="M19 5v14l-9-7z" fill="currentColor" stroke="none"/><path d="M6 5v14"/>',
  orbit: '<ellipse cx="12" cy="12" rx="9.5" ry="4"/><path d="M12 2.5v3M12 18.5v3"/><circle cx="12" cy="12" r="2.2" fill="currentColor" stroke="none"/><path d="M18.5 6.2l2.6.9-.8 2.6"/>',
  push: '<path d="M5 3.5l5.6 16 2.3-6.6 6.6-2.3z"/><path d="M14.5 14.5l5 5"/>',
  ball: '<circle cx="15" cy="12" r="5.5"/><path d="M2.5 9h4.5M2 12h5M2.5 15h4.5"/>',
  blast: '<circle cx="12" cy="12" r="2" fill="currentColor"/><path fill="currentColor" stroke="none" d="M8.5 12H2a10 10 0 0 1 5-8.66L10.25 9A3.5 3.5 0 0 0 8.5 12ZM13.75 9 17 3.34A10 10 0 0 1 22 12h-6.5A3.5 3.5 0 0 0 13.75 9ZM10.25 15a3.5 3.5 0 0 0 3.5 0L17 20.66a10 10 0 0 1-10 0Z"/>',
  hit: '<path d="M3 12h8.5"/><path d="M8.5 8.5L12 12l-3.5 3.5"/><rect x="14.5" y="4" width="6" height="16" rx="1.5"/>',
  view: '<path d="M4 8.5V4h4.5M15.5 4H20v4.5M20 15.5V20h-4.5M8.5 20H4v-4.5"/><circle cx="12" cy="12" r="2.5"/>',
  follow: '<circle cx="12" cy="12" r="6.5"/><circle cx="12" cy="12" r="1.6" fill="currentColor" stroke="none"/><path d="M12 2v3.5M12 18.5V22M2 12h3.5M18.5 12H22"/>',

  keys: '<rect x="2.5" y="6" width="19" height="12" rx="2"/><path d="M6.5 10h1M10.5 10h1M14.5 10h1M7 14h10"/>',
  panel: '<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M15 4v16"/>',
  sliders: '<path d="M4 7h9M17 7h3M4 17h3M11 17h9"/><circle cx="15" cy="7" r="2"/><circle cx="9" cy="17" r="2"/>',
  defaults: '<path d="M4 12a8 8 0 1 0 2.4-5.7"/><path d="M4 4v4.5h4.5"/>',
  chip: '<rect x="6" y="6" width="12" height="12" rx="1.5"/><rect x="9.5" y="9.5" width="5" height="5" rx=".5"/><path d="M9 2.5V6M15 2.5V6M9 18v3.5M15 18v3.5M2.5 9H6M2.5 15H6M18 9h3.5M18 15h3.5"/>',
  alert: '<path d="M12 3.5L2.5 20h19z"/><path d="M12 10v4.5M12 17.2v.1"/>',
  close: '<path d="M6 6l12 12M18 6L6 18"/>',
  chevron: '<path d="M6 9.5l6 6 6-6"/>',
  github: '<path fill="currentColor" stroke="none" d="M12 .8C5.8.8.8 5.8.8 12c0 4.9 3.2 9.1 7.7 10.6.6.1.8-.2.8-.5v-2c-3.1.7-3.8-1.3-3.8-1.3-.5-1.3-1.2-1.6-1.2-1.6-1-.7.1-.7.1-.7 1.1.1 1.7 1.2 1.7 1.2 1 1.7 2.6 1.2 3.3.9.1-.7.4-1.2.7-1.5-2.5-.3-5.1-1.2-5.1-5.5 0-1.2.4-2.2 1.2-3-.1-.3-.5-1.4.1-3 0 0 .9-.3 3.1 1.2a10.6 10.6 0 0 1 5.6 0c2.1-1.5 3.1-1.2 3.1-1.2.6 1.6.2 2.7.1 3 .7.8 1.2 1.8 1.2 3 0 4.3-2.6 5.2-5.1 5.5.4.3.8 1 .8 2v3c0 .3.2.6.8.5a11.2 11.2 0 0 0 7.7-10.6C23.2 5.8 18.2.8 12 .8z"/>',
  mark: '<path d="M2.5 15.5L12 4l9.5 11.5-9.5-3.6z" fill="currentColor" stroke="none"/><path d="M12 11.9V20" />',
};

const icon = (name, cls = '') =>
  `<svg class="i ${cls}" viewBox="0 0 24 24" aria-hidden="true" focusable="false">${I[name]}</svg>`;

const esc = (s) =>
  String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]);

const finite = (v, d = 0) => (Number.isFinite(+v) ? +v : d);
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const MINUS = '\u2212';
const signed = (v, dec) => {
  const n = finite(v);
  const s = Math.abs(n).toFixed(dec);
  if (+s === 0) return (0).toFixed(dec);
  return (n < 0 ? MINUS : '+') + s;
};
const fmtRange = (key, v) => {
  const r = RANGES[key];
  const n = finite(v);
  if (r.signed) {
    const s = Math.abs(n).toFixed(r.dec);
    return +s === 0 ? (0).toFixed(r.dec) : (n < 0 ? '-' : '+') + s;
  }
  return n.toFixed(r.dec);
};
const snap = (key, v) => {
  const r = RANGES[key];
  const n = clamp(finite(v, r.min), r.min, r.max);
  return +(Math.round(n / r.step) * r.step).toFixed(r.dec);
};
const fmtLoad = (n) => {
  const v = Math.max(0, finite(n));
  return v >= 10 ? v.toFixed(1) : v.toFixed(2);
};
const speedLabel = (s) => (s === 0.25 ? '¼×' : s === 0.5 ? '½×' : `${s}×`);

// ---------------------------------------------------------------- template

function rangeField(key, label, hint, extra = '') {
  const r = RANGES[key];
  const unitBefore = key === 'friction';
  return `
  <div class="field" data-field="${key}">
    <div class="field-head">
      <label class="field-label" for="k-${key}">${label}</label>
      <span class="num-wrap">${unitBefore ? `<span class="unit">${r.unit}</span>` : ''}<input class="num" id="k-${key}-num" type="text" inputmode="decimal" autocomplete="off" spellcheck="false" aria-label="${label} value"${hint ? ` aria-describedby="k-${key}-hint"` : ''}>${unitBefore ? '' : `<span class="unit">${r.unit}</span>`}</span>
    </div>
    <input class="range${r.signed ? ' bipolar' : ''}" id="k-${key}" type="range" min="${r.min}" max="${r.max}" step="${r.step}"${hint ? ` aria-describedby="k-${key}-hint"` : ''}>
    ${extra}
    ${hint ? `<p class="hint" id="k-${key}-hint">${hint}</p>` : ''}
  </div>`;
}

function dialSVG() {
  // Semicircle gauge, tilt mapped so ±45° spans the full half dial.
  const cx = 60;
  const cy = 58;
  const r = 48;
  let ticks = '';
  for (let t = -45; t <= 45; t += 5) {
    const a = ((t * 2 - 90) * Math.PI) / 180;
    const major = t % 15 === 0;
    const r0 = major ? r - 7 : r - 4;
    ticks += `<line x1="${(cx + Math.cos(a) * r0).toFixed(2)}" y1="${(cy + Math.sin(a) * r0).toFixed(2)}" x2="${(cx + Math.cos(a) * r).toFixed(2)}" y2="${(cy + Math.sin(a) * r).toFixed(2)}" class="${major ? 'tk-major' : 'tk'}"/>`;
  }
  const lab = (t, anchor) => {
    const a = ((t * 2 - 90) * Math.PI) / 180;
    const rr = r - 15;
    return `<text x="${(cx + Math.cos(a) * rr).toFixed(1)}" y="${(cy + Math.sin(a) * rr + 3).toFixed(1)}" text-anchor="${anchor}" class="tk-label">${t === 0 ? '0' : Math.abs(t)}</text>`;
  };
  return `
  <svg class="dial" viewBox="0 0 120 64" aria-hidden="true" focusable="false">
    <path d="M${cx - r} ${cy} A${r} ${r} 0 0 1 ${cx + r} ${cy}" class="dial-arc"/>
    ${ticks}
    ${lab(-45, 'start')}${lab(45, 'end')}
    <g class="needle" data-needle>
      <line x1="${cx}" y1="${cy}" x2="${cx}" y2="${cy - r + 3}"/>
    </g>
    <circle cx="${cx}" cy="${cy}" r="3" class="hub"/>
  </svg>`;
}

function template() {
  return `
<div class="app" data-panel="open" data-status="Loading">
  <header class="bar">
    <a class="brand" href="${GITHUB}" target="_blank" rel="noopener" aria-label="Kestrel on GitHub">
      ${icon('mark', 'brand-mark')}
      <span class="brand-name">Kestrel</span>
      <span class="brand-sub">Live lab</span>
    </a>
    <div class="bar-status">
      <span class="status" role="status" aria-live="polite"><span class="dot" aria-hidden="true"></span><span data-o="status">Loading</span></span>
      <span class="backend" data-tip="" data-o="backend-wrap">${icon('chip')}<span data-o="backend">Initializing</span></span>
    </div>
    <div class="bar-actions">
      <button class="ibtn" type="button" data-o="keys-btn" aria-haspopup="dialog" aria-expanded="false" aria-controls="k-keys" data-tip="Keyboard and mouse" data-tip-pos="below">${icon('keys')}<span class="sr">Keyboard and mouse</span></button>
      <a class="ibtn" href="${GITHUB}" target="_blank" rel="noopener" data-tip="Source on GitHub" data-tip-pos="below">${icon('github')}<span class="sr">Source on GitHub</span></a>
      <button class="ibtn" type="button" data-o="panel-btn" aria-controls="k-panel" aria-expanded="true" data-tip="Controls" data-tip-pos="below-end">${icon('panel', 'only-wide')}${icon('sliders', 'only-narrow')}<span class="sr">Toggle controls</span></button>
    </div>
    <div class="keys" id="k-keys" role="dialog" aria-label="Keyboard and mouse" hidden>
      <div class="keys-head"><span>Keyboard and mouse</span><button class="ibtn sm" type="button" data-o="keys-close">${icon('close')}<span class="sr">Close</span></button></div>
      <dl>${KEYS.map(([k, d]) => `<div><dt><kbd>${esc(k)}</kbd></dt><dd>${esc(d)}</dd></div>`).join('')}</dl>
      <p class="keys-note">Push and Ball tools: tap the robot. Strength is set by Impulse.</p>
    </div>
  </header>

  <main class="stage" data-o="stage">
    <canvas class="viewport" data-o="canvas" tabindex="0" aria-label="3D view of Kestrel. Drag to orbit, scroll to zoom."></canvas>

    <div class="rail glass" role="toolbar" aria-label="Viewport tools" aria-orientation="vertical">
      <div class="seg-v" role="radiogroup" aria-label="Pointer tool" data-o="tools">
        ${TOOLS.map(([v, l, d]) => `<button type="button" role="radio" class="rbtn" data-v="${v}" aria-checked="false" aria-label="${l}. ${d}" data-tip="${l}" data-tip-pos="right">${icon(v)}</button>`).join('')}
      </div>
      <span class="rail-sep" aria-hidden="true"></span>
      <button type="button" class="rbtn" data-act="hit" data-gate aria-label="Side push. One click lateral impulse" data-tip="Side push" data-tip-pos="right">${icon('hit')}</button>
      <button type="button" class="rbtn" data-act="blast" data-gate aria-label="Nuke. Simulated shockwave" data-tip="Nuke  N" data-tip-pos="right" style="color:#d84a20">${icon('blast')}</button>
      <button type="button" class="rbtn" data-act="view" aria-label="Recenter camera" data-tip="Recenter  F" data-tip-pos="right">${icon('view')}</button>
      <button type="button" class="rbtn" data-toggle="follow" aria-pressed="false" aria-label="Camera follows robot" data-tip="Follow" data-tip-pos="right">${icon('follow')}</button>
    </div>
    <p class="tool-hint glass" data-o="tool-hint" hidden></p>

    <div class="part glass" data-o="part" hidden><span class="part-k">Part</span><span class="part-v" data-o="part-v"></span></div>

    <div class="notice" data-o="notice" hidden></div>

    <div class="transport glass" role="group" aria-label="Simulation">
      <button type="button" class="tbtn" data-act="reset" data-gate aria-label="Reset to rest" data-tip="Reset  R">${icon('reset')}</button>
      <button type="button" class="tbtn play" data-act="play" data-gate data-o="play" aria-label="Run" data-tip="Run  Space">${icon('play', 'ic-play')}${icon('pause', 'ic-pause')}</button>
      <button type="button" class="tbtn" data-act="step" data-gate aria-label="Step one tick" data-tip="Step  .">${icon('step')}</button>
      <div class="clock">
        <div class="clock-read" role="timer" aria-label="Elapsed simulation time"><span data-o="time">0.00</span><span class="clock-unit">s</span></div>
        <div class="progress" role="progressbar" aria-label="Repeating reference motion" title="Reference phase (repeats without resetting physics)" aria-valuemin="0" data-o="progress"><span data-o="progress-fill"></span></div>
      </div>
      <div class="seg" role="radiogroup" aria-label="Playback speed" data-o="speed">
        ${SPEEDS.map((s) => `<button type="button" role="radio" class="sbtn" data-v="${s}" aria-checked="false" aria-label="${s} times speed">${speedLabel(s)}</button>`).join('')}
      </div>
      <button type="button" class="tbtn" data-act="stop" aria-label="Stop in place" data-tip="${stormMode?'Stop simulation':'Stop in place  S'}" data-tip-pos="above-end">${icon('stop')}</button>
    </div>
  </main>

  <aside class="panel" id="k-panel" aria-label="Lab controls">
    <section class="sec" aria-labelledby="h-balance">
      <header class="sec-head"><h2 id="h-balance">Balance</h2><span class="sec-meta" data-o="phase">No contact</span></header>
      <div class="balance">
        <div class="tilt">
          ${dialSVG()}
          <div class="tilt-read"><span class="big" data-o="tilt">0.0</span><span class="unit">°</span><span class="tilt-k">Torso roll</span><span class="tilt-peak">Peak <span class="mono" data-o="peak">0.0</span>°</span></div>
        </div>
        <div class="loads" role="group" aria-label="Foot load">
          <div class="loads-read">
            <span><span class="lk">L</span><span class="lv" data-o="left">0.00</span><span class="unit">N</span></span>
            <span class="lshare" data-o="share"></span>
            <span><span class="lv" data-o="right">0.00</span><span class="unit">N</span><span class="lk">R</span></span>
          </div>
          <div class="loadbar" aria-hidden="true"><span class="lb-l" data-o="lb-l"></span><span class="lb-r" data-o="lb-r"></span><span class="lb-mid"></span></div>
        </div>
        <div class="trace-wrap">
          <canvas class="trace" data-o="trace" role="img" aria-label="Roll and foot contact over the last ten seconds"></canvas>
          <div class="trace-legend" aria-hidden="true"><span class="lg-tilt">Roll</span><span class="lg-l">L foot</span><span class="lg-r">R foot</span></div>
        </div>
        <dl class="readouts">
          <div><dt>Distance</dt><dd><span data-o="distance">0</span><span class="unit">mm</span></dd></div>
          <div><dt>Lateral</dt><dd><span data-o="lateral">0</span><span class="unit">mm</span></dd></div>
          <div><dt>Self contacts</dt><dd><span data-o="contacts">0</span><span class="unit">ticks</span></dd></div>
        </dl>
      </div>
    </section>

    <section class="sec" aria-labelledby="h-policy">
      <nav class="row" aria-label="Other controllers">
        <a class="ghost" href="${drivingMode ? './' : '?drive=1'}" title="Opens a fresh simulation">${drivingMode ? 'Open motion lab' : 'Drive Kestrel'} ↗</a>
        ${drivingMode ? `<a class="ghost" href="${stormMode?'?drive=1':'?drive=1&model=07'}">${stormMode?'Drive 06':'Storm 07'} ↗</a>
        <a class="ghost" href="${omniMode&&!fuseMode?'?drive=1&model=09':'?drive=1&model=08'}">${omniMode&&!fuseMode?'Fuse 09':'Omni 08'} ↗</a>`:''}
      </nav>
      <header class="sec-head"><h2 id="h-policy">Policy</h2><span class="sec-meta">Checkpoint <span class="mono" data-o="ckpt">-</span></span></header>
      <div class="ticks" role="radiogroup" aria-labelledby="h-policy" data-o="checkpoints"></div>
      <div class="field">
        <div class="field-head"><label class="field-label" for="k-clip">Reference clip</label></div>
        <div class="select"><select id="k-clip" data-o="clip"></select>${icon('chevron')}</div>
      </div>
    </section>

    <section class="sec" aria-labelledby="h-env">
      <header class="sec-head"><h2 id="h-env">Environment</h2><button type="button" class="ghost" data-act="defaults">${icon('defaults')}Defaults</button></header>
      ${drivingMode?`<div class="field">
        <div class="field-head"><label class="field-label" for="k-cut">Servo outage</label><span data-o="cut-status" role="status"></span></div>
        <div class="select"><select id="k-cut" data-o="cut"><option value="off">All powered</option><option value="one">Random · one at a time</option><option value="two">Random · two at a time</option>${channels.map((x,i)=>`<option value="${i}">${x}</option>`).join('')}</select>${icon('chevron')}</div>
        <div class="select" style="margin-top:6px"><select aria-label="Outage duration" data-o="duration"><option value="4">80 ms</option><option value="12">240 ms</option><option value="-1">Until restored</option></select>${icon('chevron')}</div>
      </div>`:''}
      ${rangeField('gravity', 'Gravity', '', `<div class="chips" role="group" aria-label="Gravity presets" data-o="gpresets">${GRAVITY_PRESETS.map(([v, l]) => `<button type="button" class="chip" data-v="${v}" aria-pressed="false"><span>${l}</span><span class="chip-n">${v.toFixed(2)}</span></button>`).join('')}</div>`)}
      ${rangeField('wind', 'Wind', 'Constant lateral force on the body, not air speed.', '<div class="scale" aria-hidden="true"><span>-1</span><span>0</span><span>+1</span></div>')}
      <div class="field">
        <div class="field-head"><span class="field-label" id="h-surface">Surface</span></div>
        <div class="chips wrap" role="radiogroup" aria-labelledby="h-surface" data-o="surfaces"></div>
      </div>
      ${rangeField('friction', 'Friction', 'Foot to floor sliding coefficient.')}
    </section>

    <section class="sec" aria-labelledby="h-int">
      <header class="sec-head"><h2 id="h-int">Interaction</h2></header>
      ${rangeField('impulse', 'Impulse', 'Strength of Push, Ball and Side push.')}
    </section>

    <section class="sec sec-last" aria-labelledby="h-render">
      <header class="sec-head"><h2 id="h-render">Compute</h2></header>
      <div class="row">
        <span class="row-k" id="h-gpu">Prefer GPU</span>
        <button type="button" class="switch" role="switch" aria-checked="false" aria-labelledby="h-gpu" data-toggle="gpu"><span></span></button>
      </div>
      <div class="row"><span class="row-k">Active backend</span><span class="row-v mono" data-o="backend2">Initializing</span></div>
    </section>
  </aside>
</div>`;
}

// ---------------------------------------------------------------- component

export function createUI(onAction = () => {}) {
  let root = document.getElementById('app');
  if (!root) {
    root = document.createElement('div');
    root.id = 'app';
    document.body.append(root);
  }
  root.innerHTML = template();

  const q = (s) => root.querySelector(s);
  const o = (name) => root.querySelector(`[data-o="${name}"]`);
  const app = q('.app');
  const canvas = o('canvas');

  let state = {};
  const prev = Object.create(null);
  const changed = (key, v) => {
    const k = typeof v === 'object' && v !== null ? JSON.stringify(v) : v;
    if (prev[key] === k) return false;
    prev[key] = k;
    return true;
  };

  const emit = (type, value) => {
    delete prev[type]; // let the next state re-assert the true value
    try {
      onAction(type, value);
    } catch (err) {
      console.error('[kestrel ui] action failed', type, err);
    }
  };

  // ------------------------------------------------------------ radio groups
  function setRadio(group, value) {
    const items = [...group.querySelectorAll('[role="radio"]')];
    let any = false;
    for (const b of items) {
      const on = b.dataset.v === String(value);
      b.setAttribute('aria-checked', on ? 'true' : 'false');
      b.tabIndex = on ? 0 : -1;
      any ||= on;
    }
    if (!any && items[0]) items[0].tabIndex = 0;
  }
  function bindRadio(group, type, parse) {
    group.addEventListener('click', (e) => {
      const b = e.target.closest('[role="radio"]');
      if (!b || b.disabled || !group.contains(b)) return;
      setRadio(group, b.dataset.v);
      emit(type, parse(b.dataset.v));
    });
    group.addEventListener('keydown', (e) => {
      const items = [...group.querySelectorAll('[role="radio"]:not(:disabled)')];
      const i = items.indexOf(document.activeElement);
      if (i < 0) return;
      let n = -1;
      if (e.key === 'ArrowRight' || e.key === 'ArrowDown') n = (i + 1) % items.length;
      else if (e.key === 'ArrowLeft' || e.key === 'ArrowUp') n = (i - 1 + items.length) % items.length;
      else if (e.key === 'Home') n = 0;
      else if (e.key === 'End') n = items.length - 1;
      if (n < 0) return;
      e.preventDefault();
      e.stopPropagation();
      items[n].focus();
      items[n].click();
    });
  }

  const tools = o('tools');
  const speed = o('speed');
  const ckpts = o('checkpoints');
  const surfaces = o('surfaces');
  bindRadio(tools, 'tool', String);
  bindRadio(speed, 'speed', Number);
  bindRadio(ckpts, 'checkpoint', Number);
  bindRadio(surfaces, 'surface', String);

  // ------------------------------------------------------------ ranges
  let pointerHeld = false;
  window.addEventListener('pointerup', () => (pointerHeld = false), true);
  window.addEventListener('pointercancel', () => (pointerHeld = false), true);

  const ranges = {};
  for (const key of Object.keys(RANGES)) {
    const r = RANGES[key];
    const input = q(`#k-${key}`);
    const num = q(`#k-${key}-num`);
    const ctl = { input, num, last: -Infinity };
    ctl.paint = (v) => {
      const p = (v - r.min) / (r.max - r.min);
      const z = r.signed ? (0 - r.min) / (r.max - r.min) : 0;
      input.style.setProperty('--a', Math.min(p, z));
      input.style.setProperty('--b', Math.max(p, z));
      input.setAttribute('aria-valuetext', `${fmtRange(key, v)} ${r.unit === 'μ' ? '' : r.unit}`.trim());
    };
    ctl.show = (v) => {
      input.value = v;
      ctl.paint(v);
      if (document.activeElement !== num) num.value = fmtRange(key, v);
    };
    ctl.busy = () => (pointerHeld && document.activeElement === input) || performance.now() - ctl.last < 350;
    ctl.commit = (raw) => {
      const v = snap(key, String(raw).replace(MINUS, '-').replace(',', '.'));
      ctl.last = performance.now();
      input.value = v;
      ctl.paint(v);
      num.value = fmtRange(key, v);
      emit(key, v);
    };
    input.addEventListener('pointerdown', () => (pointerHeld = true));
    input.addEventListener('input', () => {
      const v = snap(key, input.value);
      ctl.last = performance.now();
      ctl.paint(v);
      num.value = fmtRange(key, v);
      emit(key, v);
    });
    input.addEventListener('dblclick', () => num.focus());
    num.addEventListener('focus', () => num.select());
    num.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') {
        e.preventDefault();
        ctl.commit(num.value);
        num.select();
      } else if (e.key === 'Escape') {
        e.preventDefault();
        num.value = fmtRange(key, input.value);
        num.blur();
      } else if (e.key === 'ArrowUp' || e.key === 'ArrowDown') {
        e.preventDefault();
        const mul = e.shiftKey ? 10 : 1;
        ctl.commit(+input.value + (e.key === 'ArrowUp' ? 1 : -1) * r.step * mul);
        num.select();
      }
      e.stopPropagation(); // keep lab hotkeys out of text entry
    });
    num.addEventListener('change', () => {
      if (snap(key, String(num.value).replace(MINUS, '-').replace(',', '.')) !== snap(key, input.value)) ctl.commit(num.value);
    });
    num.addEventListener('blur', () => (num.value = fmtRange(key, input.value)));
    ranges[key] = ctl;
  }

  // gravity presets
  const gpresets = o('gpresets');
  gpresets.addEventListener('click', (e) => {
    const b = e.target.closest('.chip');
    if (b) ranges.gravity.commit(b.dataset.v);
  });

  // clip select
  if(drivingMode){
    o('cut').addEventListener('change',()=>emit('outage',o('cut').value));
    o('duration').addEventListener('change',()=>emit('duration',+o('duration').value));
  }
  const clipSel = o('clip');
  clipSel.addEventListener('change', () => emit('clip', clipSel.value));

  // ------------------------------------------------------------ actions and toggles
  const parseVal = (s) => (s === 'true' ? true : s === 'false' ? false : s !== '' && Number.isFinite(+s) ? +s : s);
  root.addEventListener('click', (e) => {
    const a = e.target.closest('[data-act]');
    if (a && !a.disabled) {
      if (a.dataset.act === 'reload') return location.reload();
      emit(a.dataset.act, a.dataset.val !== undefined ? parseVal(a.dataset.val) : true);
      return;
    }
    const t = e.target.closest('[data-toggle]');
    if (t && !t.disabled) {
      const key = t.dataset.toggle;
      const next = !state[key];
      state = { ...state, [key]: next };
      paintToggle(t, next);
      emit(key, next);
    }
  });
  const paintToggle = (el, on) => {
    el.setAttribute(el.getAttribute('role') === 'switch' ? 'aria-checked' : 'aria-pressed', on ? 'true' : 'false');
  };

  // panel toggle
  const panelBtn = o('panel-btn');
  const narrow = window.matchMedia('(max-width: 760px)');
  const setPanel = (open) => {
    app.dataset.panel = open ? 'open' : 'closed';
    panelBtn.setAttribute('aria-expanded', open ? 'true' : 'false');
  };
  setPanel(!narrow.matches);
  narrow.addEventListener?.('change', (e) => setPanel(!e.matches));
  panelBtn.addEventListener('click', () => setPanel(app.dataset.panel !== 'open'));

  // keys popover
  const keysBtn = o('keys-btn');
  const keys = q('#k-keys');
  const setKeys = (open) => {
    keys.hidden = !open;
    keysBtn.setAttribute('aria-expanded', open ? 'true' : 'false');
    if (open) o('keys-close').focus();
  };
  keysBtn.addEventListener('click', () => setKeys(keys.hidden));
  o('keys-close').addEventListener('click', () => {
    setKeys(false);
    keysBtn.focus();
  });
  document.addEventListener('keydown', (e) => {
    if (e.key !== 'Escape') return;
    if (!keys.hidden) {
      setKeys(false);
      keysBtn.focus();
    } else if (narrow.matches && app.dataset.panel === 'open' && app.contains(document.activeElement) && q('.panel').contains(document.activeElement)) {
      setPanel(false);
      panelBtn.focus();
    }
  });
  document.addEventListener('pointerdown', (e) => {
    if (!keys.hidden && !keys.contains(e.target) && !keysBtn.contains(e.target)) setKeys(false);
  });

  // ------------------------------------------------------------ trace
  const trace = o('trace');
  const tctx = trace.getContext('2d');
  let samples = [];
  let traceDirty = true;
  let lastT = -1;
  const drawTrace = () => {
    traceDirty = false;
    const dpr = Math.min(window.devicePixelRatio || 1, 3);
    const w = trace.clientWidth;
    const h = trace.clientHeight;
    if (!w || !h) return;
    if (trace.width !== Math.round(w * dpr) || trace.height !== Math.round(h * dpr)) {
      trace.width = Math.round(w * dpr);
      trace.height = Math.round(h * dpr);
    }
    const c = tctx;
    c.setTransform(dpr, 0, 0, dpr, 0, 0);
    c.clearRect(0, 0, w, h);
    const rowH = 5;
    const gap = 3;
    const plotH = h - (rowH * 2 + gap * 3);
    const dur = 10;
    const start = Math.max(0, lastT - dur);
    const x = (t) => ((t - start) / dur) * (w - 1) + 0.5;
    let maxTilt = 10;
    for (const s of samples) maxTilt = Math.max(maxTilt, Math.abs(s.tilt));
    maxTilt = Math.ceil(maxTilt / 5) * 5;
    const mid = plotH / 2;
    const y = (v) => mid - (v / maxTilt) * (mid - 2);
    // grid: seconds
    c.strokeStyle = 'rgba(255,255,255,0.06)';
    c.lineWidth = 1;
    c.beginPath();
    for (let s = Math.floor(start) + 1; s < start + dur; s += 1) {
      const xx = Math.round(x(s)) + 0.5;
      c.moveTo(xx, 0);
      c.lineTo(xx, h);
    }
    c.stroke();
    c.strokeStyle = 'rgba(255,255,255,0.14)';
    c.beginPath();
    c.moveTo(0, Math.round(mid) + 0.5);
    c.lineTo(w, Math.round(mid) + 0.5);
    c.stroke();
    // scale label
    c.fillStyle = 'rgba(255,255,255,0.38)';
    c.font = '9px ui-monospace, "JetBrains Mono", Menlo, monospace';
    c.textBaseline = 'top';
    c.fillText(`±${maxTilt}°`, 3, 2);
    // gait rows
    const yl = plotH + gap;
    const yr = yl + rowH + gap;
    c.fillStyle = 'rgba(255,255,255,0.05)';
    c.fillRect(0, yl, w, rowH);
    c.fillRect(0, yr, w, rowH);
    for (let i = 1; i < samples.length; i++) {
      const a = samples[i - 1];
      const b = samples[i];
      const x0 = x(a.t);
      const ww = Math.max(1, x(b.t) - x0);
      if (a.l > CONTACT_N) {
        c.fillStyle = '#e88a52';
        c.fillRect(x0, yl, ww, rowH);
      }
      if (a.r > CONTACT_N) {
        c.fillStyle = '#c9c4bb';
        c.fillRect(x0, yr, ww, rowH);
      }
    }
    // tilt line
    if (samples.length > 1) {
      c.strokeStyle = '#7cc4ff';
      c.lineWidth = 1.25;
      c.lineJoin = 'round';
      c.beginPath();
      samples.forEach((s, i) => (i ? c.lineTo(x(s.t), y(s.tilt)) : c.moveTo(x(s.t), y(s.tilt))));
      c.stroke();
    }
    // playhead
    if (samples.length) {
      const px = Math.round(x(samples[samples.length - 1].t)) + 0.5;
      c.strokeStyle = 'rgba(255,255,255,0.35)';
      c.beginPath();
      c.moveTo(px, 0);
      c.lineTo(px, h);
      c.stroke();
    }
  };
  if ('ResizeObserver' in window) new ResizeObserver(() => drawTrace()).observe(trace);

  // ------------------------------------------------------------ notice
  const notice = o('notice');
  const renderNotice = (s) => {
    const st = s.status;
    const msg = s.message ? esc(s.message) : '';
    let html = '';
    let kind = '';
    if (st === 'Loading') {
      kind = 'loading';
      html = `<div class="nt-body"><span class="nt-title">${msg || 'Loading simulation'}</span><span class="nt-bar" aria-hidden="true"><span></span></span></div>`;
    } else if (st === 'Error') {
      kind = 'error';
      html = `${icon('alert', 'nt-ic')}<div class="nt-body"><span class="nt-title">Simulation stopped</span>${msg ? `<span class="nt-msg">${msg}</span>` : ''}<span class="nt-actions">${s.gpu ? '<button type="button" class="btn" data-act="gpu" data-val="false">Use CPU</button>' : ''}<button type="button" class="btn" data-act="reload">Reload</button></span></div>`;
    } else if (msg) {
      kind = 'info';
      html = `<div class="nt-body"><span class="nt-msg">${msg}</span></div>`;
    }
    notice.hidden = !html;
    notice.dataset.kind = kind;
    notice.setAttribute('role', kind === 'error' ? 'alert' : 'status');
    notice.innerHTML = html;
  };

  // ------------------------------------------------------------ update
  const toolHint = o('tool-hint');
  const playBtn = o('play');
  const gated = [...root.querySelectorAll('[data-gate]')];
  const needle = q('[data-needle]');
  const txt = (name, v) => {
    const el = o(name);
    if (el && el.textContent !== v) el.textContent = v;
  };

  function update(next) {
    if (!next || typeof next !== 'object') return;
    state = { ...state, ...next };
    const s = state;
    const status = s.status || 'Loading';

    if (changed('status', status)) {
      app.dataset.status = status;
      txt('status', status);
      const busy = status === 'Loading' || status === 'Error';
      for (const b of gated) b.disabled = busy;
      const mode = status === 'Running' ? 'pause' : 'play';
      playBtn.dataset.mode = mode;
      const label = mode === 'pause' ? 'Pause' : status === 'Ready' ? 'Start' : 'Resume';
      playBtn.setAttribute('aria-label', label);
      playBtn.dataset.tip = `${label}  Space`;
    }
    const nkey = `${status}|${s.message || ''}|${s.gpu}`;
    if (changed('notice', nkey)) renderNotice(s);

    if (changed('backend', s.backend)) {
      const b = s.backend || 'Initializing';
      txt('backend', b);
      txt('backend2', b);
      const wrap = o('backend-wrap');
      wrap.dataset.kind = b === 'WebGPU' ? 'gpu' : b === 'WebGPU (software)' ? 'soft' : b === 'CPU' ? 'cpu' : 'init';
      wrap.dataset.tip = b === 'WebGPU (software)' ? 'Software adapter, expect a lower frame rate' : b === 'CPU' ? 'CPU inference · MuJoCo on CPU' : b === 'WebGPU' ? 'WebGPU inference · MuJoCo on CPU' : 'Detecting compute backend';
      wrap.setAttribute('aria-label', `Compute backend: ${b}`);
    }

    if (changed('tool', s.tool)) {
      setRadio(tools, s.tool);
      const t = TOOLS.find(([v]) => v === s.tool);
      toolHint.hidden = !t || t[0] === 'orbit';
      if (t) toolHint.textContent = t[2];
      app.dataset.tool = s.tool || 'orbit';
    }
    for (const key of ['follow', 'gpu']) {
      if (changed(key, !!s[key])) root.querySelectorAll(`[data-toggle="${key}"]`).forEach((el) => paintToggle(el, !!s[key]));
    }
    if (changed('speed', s.speed)) setRadio(speed, s.speed);

    // clock
    const t = Math.max(0, finite(s.time));
    txt('time', t.toFixed(2));
    const length = s.referenceLength || 1;
    const tick = s.referenceTick || 0;
    if (changed('progress', `${tick}|${length}`)) {
      o('progress-fill').style.transform = `scaleX(${tick / length})`;
      const pb = o('progress');
      pb.setAttribute('aria-valuemax', String(length));
      pb.setAttribute('aria-valuenow', String(tick));
      pb.setAttribute('aria-valuetext', `Reference ${(tick / 50).toFixed(2)} of ${(length / 50).toFixed(2)} seconds`);
    }

    // In local command mode the motion selector sends a velocity, not a clip.
    if (s.drive && changed('command', `${s.driving}|${s.tool}|${Math.sign(s.turn)}|${s.steer}|${s.goal}|${s.course}|${s.landing}|${s.braking}`)) {
      ckpts.style.display = 'none';
      q('#h-policy').textContent = s.landing ? 'Command 06' : s.course ? 'Command 05' : s.steer ? 'Command 04' : 'Command 03';
      q('#h-policy + .sec-meta').textContent = s.driving ? 'Request · 0.10 m/s' : 'Request · 0.00 m/s';
      q('label[for="k-clip"]').textContent = 'Drive preset · experimental steering';
      o('progress').hidden = true;
      toolHint.hidden = false;
      if (s.tool === 'orbit') {
        if (s.braking) toolHint.textContent = 'Braking · finishing step';
        else if (s.goal) toolHint.textContent = s.driving ? 'Target set · Esc to cancel' : 'Idle requested · Esc to clear marker';
        else if (s.turn) toolHint.textContent = s.turn>0 ? 'Turning left' : 'Turning right';
        else toolHint.textContent = (s.driving ? 'Forward · A / D to steer' : 'Idle · hold W to walk') + (s.course ? ' · Shift-click floor to aim' : '');
      }
    }
    if(stormMode) {
      q('#h-policy').textContent = ladderMode ? 'One 11 · balance' : oneMode ? 'One 10 · pilot' : fuseMode ? 'Fuse 09' : omniMode ? 'Omni 08' : new URLSearchParams(location.search).get('step') === '192' ? 'Storm 07 · 192' : 'Storm 07 · 320';
      const c=s.trial||s.request||{velocity:0,side:0,turn:0};
      q('#h-policy + .sec-meta').textContent=`${Math.round(1000*c.velocity)} / ${Math.round(1000*c.side)} mm/s · ${c.turn.toFixed(2)} rad/s`;
      q('label[for="k-clip"]').textContent='Requested motion · experimental';
      if(s.tool==='orbit'&&!s.goal) toolHint.textContent=s.braking?'Braking · finishing step':s.trial?`${c.attack!==undefined?`Hunt ${c.attack}`:'Stress'} · μ ${(c.friction??s.friction).toFixed(2)} · ${Math.hypot(c.fx||0,c.wind??s.wind).toFixed(2)} N · ${s.clip==='weather'?'manual':'move to override'}`:oneMode?'WASD move · Q/E turn · Shift sprint request':'W/S forward/back · A/D strafe · Q/E turn';
    }
    // policy
    if (changed('checkpoints', s.checkpoints || [])) {
      const list = Array.isArray(s.checkpoints) ? s.checkpoints : [];
      ckpts.style.setProperty('--n', Math.max(1, list.length));
      ckpts.innerHTML = list
        .map((c) => `<button type="button" role="radio" class="tick" data-v="${esc(c)}" aria-checked="false" aria-label="Checkpoint ${esc(c)} million steps"><span class="tick-mark" aria-hidden="true"></span><span class="tick-n">${esc(c)}</span></button>`)
        .join('');
      delete prev.checkpoint;
    }
    if (changed('checkpoint', s.checkpoint)) {
      setRadio(ckpts, s.checkpoint);
      txt('ckpt', s.checkpoint == null ? '-' : `${s.checkpoint}M`);
    }
    if (changed('clips', s.clips || [])) {
      const list = Array.isArray(s.clips) ? s.clips : [];
      clipSel.innerHTML = list.map((c) => `<option value="${esc(c.id)}">${esc(c.name || c.id)}${s.drive ? '' : `  ${esc(c.id)}`}</option>`).join('');
      delete prev.clip;
    }
    if(drivingMode){
      o('cut').value=s.outage||'off';o('duration').value=String(s.duration||12);
      o('duration').disabled=s.outage==='off';
      txt('cut-status',s.outage==='off'?'':s.outageText||'Armed');
    }
    if (changed('clip', s.clip) && clipSel.value !== s.clip) clipSel.value = s.clip ?? '';

    // environment
    for (const key of Object.keys(RANGES)) {
      const v = snap(key, s[key]);
      const ctl = ranges[key];
      if (ctl.busy()) continue;
      if (changed(key, v)) ctl.show(v);
    }
    if (changed('gpreset', snap('gravity', s.gravity))) {
      for (const b of gpresets.children) b.setAttribute('aria-pressed', Math.abs(+b.dataset.v - finite(s.gravity)) < 0.005 ? 'true' : 'false');
    }
    if (changed('surfaces', s.surfaces || [])) {
      const list = Array.isArray(s.surfaces) ? s.surfaces : [];
      surfaces.innerHTML = list.map((v) => `<button type="button" role="radio" class="chip" data-v="${esc(v)}" aria-checked="false">${esc(v)}</button>`).join('');
      delete prev.surface;
    }
    if (changed('surface', s.surface)) setRadio(surfaces, s.surface);

    // telemetry
    const tilt = finite(s.tilt);
    const L = Math.max(0, finite(s.left));
    const R = Math.max(0, finite(s.right));
    txt('tilt', Math.abs(tilt) < 0.05 ? '0.0' : tilt.toFixed(1).replace('-', MINUS));
    needle.setAttribute('transform', `rotate(${clamp(tilt, -45, 45) * 2} 60 58)`);
    const warn = Math.abs(tilt) >= 20 ? '1' : '0';
    if (app.dataset.tiltWarn !== warn) app.dataset.tiltWarn = warn;
    txt('left', fmtLoad(L));
    txt('right', fmtLoad(R));
    const total = L + R;
    const lOn = L > CONTACT_N;
    const rOn = R > CONTACT_N;
    txt('phase', s.fallen ? 'Fallen' : lOn && rOn ? 'Double support' : lOn ? 'Left stance' : rOn ? 'Right stance' : 'No contact');
    if (total > CONTACT_N) {
      const lp = L / total;
      o('lb-l').style.transform = `scaleX(${lp})`;
      o('lb-r').style.transform = `scaleX(${1 - lp})`;
      txt('share', `${Math.round(lp * 100)}% : ${Math.round((1 - lp) * 100)}%`);
    } else {
      o('lb-l').style.transform = 'scaleX(0)';
      o('lb-r').style.transform = 'scaleX(0)';
      txt('share', '');
    }
    txt('distance', String(Math.round(finite(s.distance))).replace('-', MINUS));
    txt('lateral', signed(Math.round(finite(s.lateral)), 0));
    txt('contacts', String(Math.max(0, Math.round(finite(s.contacts)))));

    // hovered part
    const part = o('part');
    if (changed('selected', s.selected || '')) {
      part.hidden = !s.selected;
      o('part-v').textContent = s.selected || '';
    }

    // Keep the graph tied to solver time, including across controller changes.
    if (t < lastT - 1e-6) {
      samples = [];
      traceDirty = true;
    }
    if (t !== lastT) {
      samples.push({ t, tilt, l: L, r: R });
      while (samples.length && samples[0].t < t - 10) samples.shift();
      traceDirty = true;
    }
    lastT = t;
    let peak = 0;
    for (const p of samples) peak = Math.max(peak, Math.abs(p.tilt));
    txt('peak', peak.toFixed(1));
    if (traceDirty && app.dataset.panel === 'open') drawTrace();
  }

  // repaint trace when panel reopens
  new MutationObserver(() => app.dataset.panel === 'open' && requestAnimationFrame(drawTrace)).observe(app, {
    attributes: true,
    attributeFilter: ['data-panel'],
  });

  return { update, canvas };
}

export default createUI;