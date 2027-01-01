/* ==========================================================================
   GemFlow AI — Main Application Controller
   ========================================================================== */

import {
  parseTallyLines,
  recalculateTallyText,
  runGeminiTransform,
  transcribeAudioWithGemini,
  testGeminiApiKey,
  applyDictionaryReplacements
} from './gemini.js';

const SETTINGS_STORAGE_KEY = 'gemflow_settings_v1';
const MAX_API_KEYS = 4;

const DEFAULT_SETTINGS = {
  apiKeys: [],       // [{ id, name, key }]
  activeKeyId: null, // string | null
  dictionary: [],    // [{ id, term, replacement }]
  snippets: [],      // [{ id, trigger, content }]
  whatsappNumber: '',
  historyCount: 15
};

const MODES = {
  chat: {
    label: 'Chat Mode',
    placeholder: 'Tap the orb to dictate or type here. Filler words & self-corrections are cleaned while keeping facts, names, dates, and numbers verbatim.'
  },
  tally: {
    label: 'Tally Mode',
    placeholder: 'Enter or dictate items like:\nHaircut = 500\nHair Spa = 1200\nBeard Trim = 250\n\nEdit any amount and tap Apply to recalculate Total.'
  },
  prompt: {
    label: 'Prompt Mode',
    placeholder: 'Speak a rough idea and tap Apply to structure it into a sharp, detailed AI prompt...'
  },
  social: {
    label: 'Social Mode',
    placeholder: 'Dictate your update, announcement, or offer to craft a crisp social post...'
  },
  email: {
    label: 'Email Mode',
    placeholder: 'Dictate the key points for an email. Names, dates, and figures stay verbatim...'
  },
  salon: {
    label: 'Salon Dictation Mode',
    placeholder: 'Dictate client formulas, color ratios, treatments, bookings, prices, or aftercare notes...'
  }
};

const MOODS = {
  clean: 'Clean',
  humble: 'Humble',
  executive: 'Executive',
  casual: 'Casual',
  firm: 'Firm',
  empathetic: 'Empathetic',
  persuasive: 'Persuasive',
  luxury: 'Luxury',
  'ultra-short': 'Ultra-Short',
  apologetic: 'Apologetic'
};

const LANGUAGES = [
  { name: 'English', bcp47: 'en-IN' },
  { name: 'Hindi', bcp47: 'hi-IN' },
  { name: 'Hinglish', bcp47: 'en-IN' },
  { name: 'Marathi', bcp47: 'mr-IN' },
  { name: 'Tamil', bcp47: 'ta-IN' },
  { name: 'Telugu', bcp47: 'te-IN' },
  { name: 'Spanish', bcp47: 'es-ES' },
  { name: 'French', bcp47: 'fr-FR' },
  { name: 'German', bcp47: 'de-DE' },
  { name: 'Arabic', bcp47: 'ar-AE' }
];

const THEME_META_COLORS = {
  'salon-light': '#F97316',
  'obsidian-gold': '#17140F',
  'electric-bento': '#0A1629',
  'cyberpunk-neon': '#070A12'
};

// ==========================================================================
// Settings Persistence (ONLY Settings are persisted in localStorage)
// ==========================================================================

function loadSettings() {
  try {
    const raw = localStorage.getItem(SETTINGS_STORAGE_KEY);
    if (!raw) return structuredClone(DEFAULT_SETTINGS);
    const parsed = JSON.parse(raw);

    const apiKeys = Array.isArray(parsed.apiKeys)
      ? parsed.apiKeys
          .filter((k) => k && typeof k.name === 'string' && typeof k.key === 'string' && k.key.trim())
          .slice(0, MAX_API_KEYS)
          .map((k) => ({ id: String(k.id || makeId()), name: k.name.trim(), key: k.key.trim() }))
      : [];

    const activeKeyExists = apiKeys.some((k) => k.id === parsed.activeKeyId);
    const activeKeyId = activeKeyExists ? parsed.activeKeyId : (apiKeys[0]?.id || null);

    const dictionary = Array.isArray(parsed.dictionary)
      ? parsed.dictionary
          .filter((d) => d && typeof d.term === 'string' && d.term.trim())
          .map((d) => ({
            id: String(d.id || makeId()),
            term: d.term.trim(),
            replacement: typeof d.replacement === 'string' ? d.replacement.trim() : ''
          }))
      : [];

    const snippets = Array.isArray(parsed.snippets)
      ? parsed.snippets
          .filter((s) => s && typeof s.trigger === 'string' && typeof s.content === 'string' && s.trigger.trim() && s.content.trim())
          .map((s) => ({
            id: String(s.id || makeId()),
            trigger: s.trigger.trim(),
            content: s.content.trim()
          }))
      : [];

    const whatsappNumber = typeof parsed.whatsappNumber === 'string' ? parsed.whatsappNumber : '';
    const historyCount = clampHistoryCount(parsed.historyCount ?? DEFAULT_SETTINGS.historyCount);

    return { apiKeys, activeKeyId, dictionary, snippets, whatsappNumber, historyCount };
  } catch {
    return structuredClone(DEFAULT_SETTINGS);
  }
}

function saveSettings() {
  const payload = {
    apiKeys: settings.apiKeys.slice(0, MAX_API_KEYS),
    activeKeyId: settings.activeKeyId,
    dictionary: settings.dictionary,
    snippets: settings.snippets,
    whatsappNumber: settings.whatsappNumber,
    historyCount: clampHistoryCount(settings.historyCount)
  };
  localStorage.setItem(SETTINGS_STORAGE_KEY, JSON.stringify(payload));
}

function clampHistoryCount(value) {
  const num = parseInt(value, 10);
  if (!Number.isFinite(num)) return DEFAULT_SETTINGS.historyCount;
  return Math.max(1, Math.min(50, num));
}

function makeId() {
  return `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 7)}`;
}

// ==========================================================================
// In-Memory UI State (ALWAYS resets to Default Launch State on every reload)
// ==========================================================================

const settings = loadSettings();

const state = {
  theme: 'salon-light',
  mode: 'chat',
  mood: 'clean',
  language: 'English',
  rawTranscript: '',
  hasRewritten: false,
  isListening: false,
  isProcessing: false,
  history: [] // Session-only; capped at settings.historyCount
};

// Voice recognition & audio level refs
let recognition = null;
let mediaRecorder = null;
let recordedChunks = [];
let recordStartedAt = 0;
let recordTimerId = null;
let isRecordingViaMedia = false;
let audioCtx = null;
let analyser = null;
let micStream = null;
let levelRaf = null;
let toastTimer = null;

// ==========================================================================
// DOM References
// ==========================================================================

const el = {
  metaThemeColor: document.getElementById('metaThemeColor'),
  activeModeLabel: document.getElementById('activeModeLabel'),
  historyBtn: document.getElementById('historyBtn'),
  historyBadge: document.getElementById('historyBadge'),
  themeBtn: document.getElementById('themeBtn'),
  themePopover: document.getElementById('themePopover'),
  settingsBtn: document.getElementById('settingsBtn'),

  modeStrip: document.getElementById('modeStrip'),
  moodStrip: document.getElementById('moodStrip'),
  activeMoodLabel: document.getElementById('activeMoodLabel'),

  statusDot: document.getElementById('statusDot'),
  keyStatusText: document.getElementById('keyStatusText'),
  rewrittenBadge: document.getElementById('rewrittenBadge'),
  snippetsInsertBtn: document.getElementById('snippetsInsertBtn'),
  copyBtn: document.getElementById('copyBtn'),
  clearBtn: document.getElementById('clearBtn'),
  whatsappBtn: document.getElementById('whatsappBtn'),

  transcriptInput: document.getElementById('transcriptInput'),
  interimBar: document.getElementById('interimBar'),
  interimText: document.getElementById('interimText'),
  tallySummary: document.getElementById('tallySummary'),
  tallyItemCount: document.getElementById('tallyItemCount'),
  tallyDirtyHint: document.getElementById('tallyDirtyHint'),
  tallyTotalDisplay: document.getElementById('tallyTotalDisplay'),

  aiLauncher: document.getElementById('aiLauncher'),
  launchGeminiBtn: document.getElementById('launchGeminiBtn'),
  launchClaudeBtn: document.getElementById('launchClaudeBtn'),
  launchChatgptBtn: document.getElementById('launchChatgptBtn'),

  voiceOrb: document.getElementById('voiceOrb'),
  orbMicIcon: document.getElementById('orbMicIcon'),
  orbStopIcon: document.getElementById('orbStopIcon'),
  orbSpinner: document.getElementById('orbSpinner'),
  orbLabel: document.getElementById('orbLabel'),
  modeHintText: document.getElementById('modeHintText'),

  languageBtn: document.getElementById('languageBtn'),
  languageBtnLabel: document.getElementById('languageBtnLabel'),
  languagePopover: document.getElementById('languagePopover'),
  languageList: document.getElementById('languageList'),
  originalBtn: document.getElementById('originalBtn'),
  promptBtn: document.getElementById('promptBtn'),
  solveBtn: document.getElementById('solveBtn'),
  applyBtn: document.getElementById('applyBtn'),

  snippetsPopover: document.getElementById('snippetsPopover'),
  snippetsPopoverList: document.getElementById('snippetsPopoverList'),
  manageSnippetsBtn: document.getElementById('manageSnippetsBtn'),

  toast: document.getElementById('toast'),
  toastMessage: document.getElementById('toastMessage'),
  toastActionBtn: document.getElementById('toastActionBtn'),

  modalBackdrop: document.getElementById('modalBackdrop'),
  settingsSheet: document.getElementById('settingsSheet'),
  closeSettingsBtn: document.getElementById('closeSettingsBtn'),

  testApiKeyBtn: document.getElementById('testApiKeyBtn'),
  apiKeyCount: document.getElementById('apiKeyCount'),
  savedKeysList: document.getElementById('savedKeysList'),
  showAddKeyBtn: document.getElementById('showAddKeyBtn'),
  addKeyForm: document.getElementById('addKeyForm'),
  newKeyNameInput: document.getElementById('newKeyNameInput'),
  newKeyValueInput: document.getElementById('newKeyValueInput'),
  cancelAddKeyBtn: document.getElementById('cancelAddKeyBtn'),

  dictionaryCount: document.getElementById('dictionaryCount'),
  dictionaryList: document.getElementById('dictionaryList'),
  dictionaryForm: document.getElementById('dictionaryForm'),
  dictTermInput: document.getElementById('dictTermInput'),
  dictReplaceInput: document.getElementById('dictReplaceInput'),

  snippetsCount: document.getElementById('snippetsCount'),
  snippetsList: document.getElementById('snippetsList'),
  snippetsForm: document.getElementById('snippetsForm'),
  snippetTriggerInput: document.getElementById('snippetTriggerInput'),
  snippetContentInput: document.getElementById('snippetContentInput'),

  whatsappNumberInput: document.getElementById('whatsappNumberInput'),
  historyCountInput: document.getElementById('historyCountInput'),
  historyDecBtn: document.getElementById('historyDecBtn'),
  historyIncBtn: document.getElementById('historyIncBtn'),
  copySetupLinkBtn: document.getElementById('copySetupLinkBtn'),

  historySheet: document.getElementById('historySheet'),
  historySubtitle: document.getElementById('historySubtitle'),
  closeHistoryBtn: document.getElementById('closeHistoryBtn'),
  clearHistoryBtn: document.getElementById('clearHistoryBtn'),
  historyList: document.getElementById('historyList')
};

// ==========================================================================
// Initialization (Enforces Default Launch State on every load)
// ==========================================================================

function init() {
  const importedNotice = importSettingsFromHash();

  applyTheme('salon-light');
  setMode('chat');
  setMood('clean');
  setLanguage('English');
  el.transcriptInput.value = '';
  state.rawTranscript = '';
  state.hasRewritten = false;
  state.history = [];

  renderLanguageOptions();
  updateStatusIndicator();
  updateOriginalButton();
  updateHistoryUI();
  bindEvents();
  registerServiceWorker();

  if (importedNotice) {
    showToast(importedNotice, 4500);
  }
}

/**
 * Safely pre-load a Gemini API key or full settings snapshot from a private URL
 * hash fragment (#key=Name:AIza... or #setup=<base64url>). Hash fragments are
 * never sent to servers, and the hash is wiped immediately after import.
 */
function importSettingsFromHash() {
  const rawHash = window.location.hash || '';
  if (!rawHash || rawHash.length < 5) return '';

  const clearHash = () => {
    try {
      window.history.replaceState(null, '', window.location.pathname + window.location.search);
    } catch {
      // ignore if history API restricted
    }
  };

  if (rawHash.startsWith('#key=')) {
    const decoded = decodeURIComponent(rawHash.slice(5)).trim();
    clearHash();
    if (!decoded) return '';

    const colonIdx = decoded.indexOf(':');
    const name = colonIdx > 0 && colonIdx <= 40 ? decoded.slice(0, colonIdx).trim() : 'Primary';
    const key = colonIdx > 0 && colonIdx <= 40 ? decoded.slice(colonIdx + 1).trim() : decoded;
    if (!key) return '';

    const existing = settings.apiKeys.find((k) => k.key === key);
    if (existing) {
      settings.activeKeyId = existing.id;
      saveSettings();
      return `Activated saved key "${existing.name}"`;
    }
    if (settings.apiKeys.length >= MAX_API_KEYS) {
      return 'Already at maximum 4 API keys';
    }
    const entry = { id: makeId(), name: name || 'Primary', key };
    settings.apiKeys.push(entry);
    settings.activeKeyId = entry.id;
    saveSettings();
    return `Pre-loaded API key "${entry.name}"`;
  }

  if (rawHash.startsWith('#setup=')) {
    const encoded = rawHash.slice(7).trim();
    clearHash();
    if (!encoded) return '';
    try {
      const b64 = encoded.replace(/-/g, '+').replace(/_/g, '/');
      const padded = b64 + '='.repeat((4 - (b64.length % 4)) % 4);
      const bin = atob(padded);
      const bytes = Uint8Array.from(bin, (c) => c.charCodeAt(0));
      const jsonStr = new TextDecoder().decode(bytes);
      const data = JSON.parse(jsonStr);

      let addedKeys = 0;
      if (Array.isArray(data.apiKeys)) {
        for (const k of data.apiKeys.slice(0, MAX_API_KEYS)) {
          if (!k || typeof k.key !== 'string' || !k.key.trim()) continue;
          const cleanKey = k.key.trim();
          const cleanName = typeof k.name === 'string' && k.name.trim() ? k.name.trim().slice(0, 40) : 'Key';
          const dup = settings.apiKeys.find((e) => e.key === cleanKey);
          if (!dup && settings.apiKeys.length < MAX_API_KEYS) {
            const entry = { id: makeId(), name: cleanName, key: cleanKey };
            settings.apiKeys.push(entry);
            if (!settings.activeKeyId) settings.activeKeyId = entry.id;
            addedKeys++;
          }
        }
      }
      if (Array.isArray(data.dictionary)) {
        settings.dictionary = data.dictionary
          .filter((d) => d && typeof d.term === 'string' && d.term.trim())
          .map((d) => ({ id: makeId(), term: d.term.trim(), replacement: typeof d.replacement === 'string' ? d.replacement.trim() : '' }));
      }
      if (Array.isArray(data.snippets)) {
        settings.snippets = data.snippets
          .filter((s) => s && typeof s.trigger === 'string' && typeof s.content === 'string' && s.trigger.trim() && s.content.trim())
          .map((s) => ({ id: makeId(), trigger: s.trigger.trim(), content: s.content.trim() }));
      }
      if (typeof data.whatsappNumber === 'string') {
        settings.whatsappNumber = data.whatsappNumber.trim();
      }
      if (data.historyCount !== undefined) {
        settings.historyCount = clampHistoryCount(data.historyCount);
      }
      saveSettings();
      return addedKeys > 0
        ? `Imported ${addedKeys} API ${addedKeys === 1 ? 'key' : 'keys'} & settings`
        : 'Imported saved settings';
    } catch {
      return 'Invalid setup link';
    }
  }

  return '';
}

function registerServiceWorker() {
  if ('serviceWorker' in navigator) {
    navigator.serviceWorker.register('./sw.js').catch(() => {});
  }
}

// ==========================================================================
// Theme, Mode, Mood, Language
// ==========================================================================

function applyTheme(themeId) {
  state.theme = THEME_META_COLORS[themeId] ? themeId : 'salon-light';
  document.documentElement.setAttribute('data-theme', state.theme);
  el.metaThemeColor.setAttribute('content', THEME_META_COLORS[state.theme]);

  el.themePopover.querySelectorAll('.theme-option').forEach((btn) => {
    const isActive = btn.dataset.themeValue === state.theme;
    btn.classList.toggle('active', isActive);
    btn.setAttribute('aria-checked', String(isActive));
  });
}

function setMode(modeId) {
  state.mode = MODES[modeId] ? modeId : 'chat';
  el.activeModeLabel.textContent = MODES[state.mode].label;
  el.transcriptInput.placeholder = MODES[state.mode].placeholder;
  el.transcriptInput.classList.toggle('tally-font', state.mode === 'tally');

  el.modeStrip.querySelectorAll('.mode-pill').forEach((btn) => {
    const isActive = btn.dataset.mode === state.mode;
    btn.classList.toggle('active', isActive);
    btn.setAttribute('aria-pressed', String(isActive));
  });

  updateModeHint();
  updateTallySummary();
  el.aiLauncher.classList.toggle('hidden', state.mode !== 'prompt');
}

function setMood(moodId) {
  state.mood = MOODS[moodId] ? moodId : 'clean';
  el.activeMoodLabel.textContent = MOODS[state.mood];

  el.moodStrip.querySelectorAll('.mood-pill').forEach((btn) => {
    const isActive = btn.dataset.mood === state.mood;
    btn.classList.toggle('active', isActive);
    btn.setAttribute('aria-checked', String(isActive));
  });

  updateModeHint();
}

function setLanguage(langName) {
  const exists = LANGUAGES.some((l) => l.name === langName);
  state.language = exists ? langName : 'English';
  el.languageBtnLabel.textContent = state.language;

  el.languageList.querySelectorAll('.lang-option').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.lang === state.language);
  });

  if (recognition && state.isListening) {
    // Restart recognition with new language seamlessly
    stopDictation();
    setTimeout(() => startDictation(), 150);
  }

  updateModeHint();
}

function updateModeHint() {
  const modeShort = state.mode === 'salon' ? 'Salon Dictation' : state.mode.charAt(0).toUpperCase() + state.mode.slice(1);
  el.modeHintText.textContent = `${modeShort} · ${MOODS[state.mood]} · ${state.language}`;
}

function renderLanguageOptions() {
  el.languageList.innerHTML = '';
  for (const lang of LANGUAGES) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = `lang-option${lang.name === state.language ? ' active' : ''}`;
    btn.dataset.lang = lang.name;
    btn.textContent = lang.name;
    btn.addEventListener('click', () => {
      setLanguage(lang.name);
      closeAllPopovers();
    });
    el.languageList.appendChild(btn);
  }
}

// ==========================================================================
// Status & UI Helpers
// ==========================================================================

function updateStatusIndicator() {
  el.statusDot.className = 'status-dot';
  if (state.isProcessing) {
    el.statusDot.classList.add('busy');
    el.keyStatusText.textContent = 'Processing…';
    return;
  }
  if (state.isListening) {
    el.statusDot.classList.add('listening');
    el.keyStatusText.textContent = 'Listening';
    return;
  }
  const activeKey = settings.apiKeys.find((k) => k.id === settings.activeKeyId);
  if (activeKey) {
    el.keyStatusText.textContent = activeKey.name;
  } else {
    el.statusDot.classList.add('no-key');
    el.keyStatusText.textContent = 'No API key';
  }
}

function updateOriginalButton() {
  const current = el.transcriptInput.value;
  const hasRaw = state.rawTranscript.length > 0;
  const differs = hasRaw && current !== state.rawTranscript;
  el.originalBtn.disabled = !hasRaw || !differs;
  el.rewrittenBadge.classList.toggle('hidden', !state.hasRewritten);
}

function setProcessing(busy, label = 'Processing…') {
  state.isProcessing = busy;
  el.orbMicIcon.classList.toggle('hidden', busy || state.isListening);
  el.orbStopIcon.classList.toggle('hidden', busy || !state.isListening);
  el.orbSpinner.classList.toggle('hidden', !busy);
  el.orbLabel.textContent = busy ? label : (state.isListening ? 'Tap to stop' : 'Tap to dictate');
  el.applyBtn.disabled = busy;
  el.promptBtn.disabled = busy;
  el.solveBtn.disabled = busy;
  updateStatusIndicator();
}

function showToast(message, durationMs = 3000, actionLabel = null, onAction = null) {
  if (toastTimer) clearTimeout(toastTimer);
  el.toastMessage.textContent = message;

  if (actionLabel && typeof onAction === 'function') {
    el.toastActionBtn.textContent = actionLabel;
    el.toastActionBtn.classList.remove('hidden');
    el.toastActionBtn.onclick = () => {
      hideToast();
      onAction();
    };
  } else {
    el.toastActionBtn.classList.add('hidden');
    el.toastActionBtn.onclick = null;
  }

  el.toast.classList.remove('hidden');
  toastTimer = setTimeout(hideToast, durationMs);
}

function hideToast() {
  el.toast.classList.add('hidden');
  if (toastTimer) {
    clearTimeout(toastTimer);
    toastTimer = null;
  }
}

function updateTallySummary() {
  if (state.mode !== 'tally') {
    el.tallySummary.classList.add('hidden');
    return;
  }

  const parsed = parseTallyLines(el.transcriptInput.value);
  if (!parsed.hasItems) {
    el.tallySummary.classList.add('hidden');
    return;
  }

  el.tallySummary.classList.remove('hidden');
  el.tallyItemCount.textContent = `${parsed.items.length} ${parsed.items.length === 1 ? 'item' : 'items'}`;
  el.tallyDirtyHint.classList.toggle('hidden', !parsed.isDirty);
  el.tallyTotalDisplay.textContent = `Total = ${parsed.formattedTotal}`;
}

// ==========================================================================
// Session History (In-memory ONLY, capped by settings.historyCount)
// ==========================================================================

function pushHistoryEntry(text, actionLabel = null) {
  const clean = (text || '').trim();
  if (!clean) return;
  const entry = {
    id: makeId(),
    mode: state.mode,
    mood: state.mood,
    action: actionLabel || MOODS[state.mood],
    text: clean,
    timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
  };

  state.history.unshift(entry);
  const limit = clampHistoryCount(settings.historyCount);
  if (state.history.length > limit) {
    state.history = state.history.slice(0, limit);
  }
  updateHistoryUI();
}

function updateHistoryUI() {
  const count = state.history.length;
  el.historyBadge.textContent = String(count);
  el.historyBadge.classList.toggle('hidden', count === 0);
  el.historySubtitle.textContent = `Clears on reload · Max ${clampHistoryCount(settings.historyCount)}`;

  el.historyList.innerHTML = '';
  if (count === 0) {
    const empty = document.createElement('p');
    empty.className = 'empty-hint';
    empty.textContent = 'No session entries yet. Dictate or apply a rewrite to see recent history here.';
    el.historyList.appendChild(empty);
    return;
  }

  for (const item of state.history) {
    const card = document.createElement('article');
    card.className = 'history-card';

    const top = document.createElement('div');
    top.className = 'history-card-top';

    const tags = document.createElement('div');
    tags.className = 'history-tags';
    const modeTag = document.createElement('span');
    modeTag.className = 'history-tag';
    modeTag.textContent = item.mode === 'salon' ? 'Salon' : item.mode.charAt(0).toUpperCase() + item.mode.slice(1);
    const moodTag = document.createElement('span');
    moodTag.className = 'history-tag';
    moodTag.textContent = item.action;
    tags.append(modeTag, moodTag);

    const time = document.createElement('span');
    time.className = 'history-time';
    time.textContent = item.timestamp;
    top.append(tags, time);

    const preview = document.createElement('p');
    preview.className = 'history-preview';
    preview.textContent = item.text;

    const restoreBtn = document.createElement('button');
    restoreBtn.type = 'button';
    restoreBtn.className = 'history-restore-btn';
    restoreBtn.textContent = 'Restore';
    restoreBtn.addEventListener('click', () => {
      setMode(item.mode);
      el.transcriptInput.value = item.text;
      state.rawTranscript = item.text;
      state.hasRewritten = false;
      updateTallySummary();
      updateOriginalButton();
      closeSheets();
      showToast('Restored from session history');
    });

    card.append(top, preview, restoreBtn);
    el.historyList.appendChild(card);
  }
}

// ==========================================================================
// Voice Dictation (Web Speech API + Live Audio Level Pulse)
// ==========================================================================

function toggleDictation() {
  if (state.isProcessing) return;
  if (state.isListening) {
    stopDictation();
  } else {
    startDictation();
  }
}

function getSpeechLangCode() {
  const found = LANGUAGES.find((l) => l.name === state.language);
  return found ? found.bcp47 : 'en-IN';
}

function isIOSDevice() {
  return /iPhone|iPad|iPod/i.test(navigator.userAgent);
}

function isStandalonePWA() {
  return window.matchMedia?.('(display-mode: standalone)').matches || window.navigator.standalone === true;
}

function canUseMediaRecorder() {
  return Boolean(navigator.mediaDevices?.getUserMedia && typeof MediaRecorder !== 'undefined');
}

function pickAudioMimeType() {
  if (typeof MediaRecorder === 'undefined' || !MediaRecorder.isTypeSupported) {
    return isIOSDevice() ? 'audio/mp4' : 'audio/webm';
  }
  const preferred = isIOSDevice()
    ? ['audio/mp4', 'audio/aac', 'audio/webm']
    : ['audio/webm;codecs=opus', 'audio/webm', 'audio/mp4', 'audio/ogg'];
  return preferred.find((m) => MediaRecorder.isTypeSupported(m)) || '';
}

function blobToBase64(blob) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onloadend = () => {
      const result = String(reader.result || '');
      const idx = result.indexOf(',');
      resolve(idx >= 0 ? result.slice(idx + 1) : result);
    };
    reader.onerror = () => reject(new Error('Could not read audio recording.'));
    reader.readAsDataURL(blob);
  });
}

function appendTranscribedText(chunk) {
  const cleanedChunk = (chunk || '').trim();
  if (!cleanedChunk) return;
  const existing = el.transcriptInput.value.trim();
  el.transcriptInput.value = existing ? `${existing} ${cleanedChunk}` : cleanedChunk;
  // Always retain raw unedited speech in state so Original restores it
  state.rawTranscript = state.rawTranscript.trim()
    ? `${state.rawTranscript.trim()} ${cleanedChunk}`
    : cleanedChunk;
  el.transcriptInput.scrollTop = el.transcriptInput.scrollHeight;
  updateTallySummary();
  updateOriginalButton();
}

function formatDuration(ms) {
  const totalSec = Math.max(0, Math.floor(ms / 1000));
  const m = Math.floor(totalSec / 60);
  const s = String(totalSec % 60).padStart(2, '0');
  return `${m}:${s}`;
}

function promptAddKeyForVoice(contextMsg) {
  showToast(contextMsg, 5500, 'Add API Key', () => openSettings(true));
  el.transcriptInput.focus();
}

function startDictation() {
  const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;

  // On iOS (Chrome, Safari, and Add-to-Home-Screen PWAs), Apple's SpeechRecognition is frequently
  // blocked with service-not-allowed. Prefer MediaRecorder + Gemini audio whenever a key is saved!
  if (isIOSDevice() && canUseMediaRecorder() && settings.apiKeys.length > 0) {
    startMediaRecorderDictation();
    return;
  }

  if (isIOSDevice() && isStandalonePWA() && canUseMediaRecorder()) {
    promptAddKeyForVoice('Add your Gemini API key in Settings (gear icon) to enable Voice Orb dictation in the Home Screen app.');
    return;
  }

  if (!SpeechRecognition) {
    if (canUseMediaRecorder() && settings.apiKeys.length > 0) {
      startMediaRecorderDictation();
      return;
    }
    if (canUseMediaRecorder() && settings.apiKeys.length === 0) {
      promptAddKeyForVoice('Add a Gemini API key for Voice Orb dictation, or use your keyboard mic key.');
      return;
    }
    showToast('Speech recognition is unavailable here. Type or use your keyboard mic key.', 4800);
    el.transcriptInput.focus();
    return;
  }

  try {
    isRecordingViaMedia = false;
    recognition = new SpeechRecognition();
    recognition.continuous = true;
    recognition.interimResults = true;
    recognition.lang = getSpeechLangCode();

    recognition.onstart = () => {
      state.isListening = true;
      el.voiceOrb.classList.add('listening');
      el.voiceOrb.setAttribute('aria-pressed', 'true');
      el.voiceOrb.setAttribute('aria-label', 'Stop voice dictation');
      el.orbMicIcon.classList.add('hidden');
      el.orbStopIcon.classList.remove('hidden');
      el.orbLabel.textContent = 'Listening… tap to stop';
      updateStatusIndicator();
      if (!isIOSDevice()) {
        startMicLevelMeter();
      }
    };

    recognition.onresult = (event) => {
      let interim = '';
      let finalChunk = '';

      for (let i = event.resultIndex; i < event.results.length; i++) {
        const res = event.results[i];
        const transcript = res[0]?.transcript || '';
        if (res.isFinal) {
          finalChunk += transcript;
        } else {
          interim += transcript;
        }
      }

      if (finalChunk.trim()) {
        appendTranscribedText(finalChunk);
      }

      if (interim.trim()) {
        el.interimText.textContent = interim.trim();
        el.interimBar.classList.remove('hidden');
      } else {
        el.interimBar.classList.add('hidden');
      }
    };

    recognition.onerror = (event) => {
      if (event.error === 'service-not-allowed') {
        cleanupListeningUI();
        if (canUseMediaRecorder() && settings.apiKeys.length > 0) {
          startMediaRecorderDictation();
          return;
        }
        if (isIOSDevice()) {
          promptAddKeyForVoice('Add your Gemini API key in Settings (gear icon) for Voice Orb dictation, or use your keyboard mic key.');
        } else {
          showToast('Speech service blocked. Check browser mic & dictation settings.', 5000);
        }
      } else if (event.error === 'not-allowed') {
        showToast(
          isIOSDevice()
            ? 'Allow Microphone in iPhone Settings → Apps → Safari/Chrome, or use the keyboard mic key.'
            : 'Microphone permission denied. Please allow mic access in browser settings.',
          5000
        );
      } else if (event.error !== 'no-speech' && event.error !== 'aborted') {
        showToast(`Voice error: ${event.error}`);
      }
    };

    recognition.onend = () => {
      if (!isRecordingViaMedia) {
        cleanupListeningUI();
      }
    };

    recognition.start();
  } catch {
    cleanupListeningUI();
    if (canUseMediaRecorder() && settings.apiKeys.length > 0) {
      startMediaRecorderDictation();
    } else {
      showToast('Could not start microphone dictation.');
    }
  }
}

async function startMediaRecorderDictation() {
  try {
    // Reuse the already-approved mic stream so iOS does not prompt every time
    const stream = (micStream && micStream.getTracks().some((t) => t.readyState === 'live'))
      ? micStream
      : await navigator.mediaDevices.getUserMedia({ audio: true });
    micStream = stream;
    recordedChunks = [];
    const chosenMime = pickAudioMimeType();
    let recorder;
    try {
      recorder = chosenMime ? new MediaRecorder(stream, { mimeType: chosenMime }) : new MediaRecorder(stream);
    } catch {
      recorder = new MediaRecorder(stream);
    }
    mediaRecorder = recorder;
    isRecordingViaMedia = true;
    recordStartedAt = Date.now();

    recorder.ondataavailable = (ev) => {
      if (ev.data && ev.data.size > 0) {
        recordedChunks.push(ev.data);
      }
    };

    recorder.onerror = () => {
      isRecordingViaMedia = false;
      mediaRecorder = null;
      cleanupListeningUI();
      showToast('Recording error on this device. Try again or use your keyboard mic key.', 4500);
    };

    recorder.onstop = async () => {
      const elapsed = Date.now() - recordStartedAt;
      const mimeType = recorder.mimeType || chosenMime || (isIOSDevice() ? 'audio/mp4' : 'audio/webm');
      const chunks = recordedChunks;
      recordedChunks = [];
      isRecordingViaMedia = false;
      mediaRecorder = null;
      cleanupListeningUI();

      if (elapsed < 450 || chunks.length === 0) {
        showToast('Speak for a second, then tap the orb again to stop.');
        return;
      }

      const blob = new Blob(chunks, { type: mimeType });
      if (blob.size < 200) {
        showToast('No audio captured. Please try again.');
        return;
      }

      setProcessing(true, 'Transcribing…');
      try {
        const base64Data = await blobToBase64(blob);
        const result = await transcribeAudioWithGemini({
          base64Data,
          mimeType: blob.type || mimeType,
          language: state.language,
          apiKeys: settings.apiKeys,
          activeKeyId: settings.activeKeyId,
          dictionary: settings.dictionary
        });

        const transcript = (result.text || '').trim();
        if (!transcript || /^\[SILENCE\]$/i.test(transcript)) {
          showToast('No speech detected. Speak closer to the mic and try again.');
        } else {
          appendTranscribedText(transcript);
          showToast(result.fellBack ? `Transcribed via "${result.usedKeyName}" (fallback)` : 'Voice transcribed');
        }
      } catch (err) {
        showToast(`Voice error: ${err.message}`, 5200, 'Check Keys', () => openSettings(false));
      } finally {
        setProcessing(false);
      }
    };

    // Start without timeslice on iOS so WebKit writes one valid, uncorrupted MP4 audio container
    if (isIOSDevice()) {
      recorder.start();
    } else {
      recorder.start(250);
    }

    state.isListening = true;
    el.voiceOrb.classList.add('listening');
    el.voiceOrb.setAttribute('aria-pressed', 'true');
    el.voiceOrb.setAttribute('aria-label', 'Stop voice recording');
    el.orbMicIcon.classList.add('hidden');
    el.orbStopIcon.classList.remove('hidden');
    el.orbLabel.textContent = 'Listening… 0:00 · tap to stop';
    el.interimText.textContent = 'Recording voice… tap orb when done';
    el.interimBar.classList.remove('hidden');
    updateStatusIndicator();

    // Avoid AudioContext on the live MediaRecorder stream on iOS (prevents WebKit muting/interruptions)
    if (!isIOSDevice()) {
      startMicLevelMeter(stream);
    }

    if (recordTimerId) clearInterval(recordTimerId);
    recordTimerId = setInterval(() => {
      if (!state.isListening || !isRecordingViaMedia) return;
      el.orbLabel.textContent = `Listening… ${formatDuration(Date.now() - recordStartedAt)} · tap to stop`;
    }, 500);
  } catch (err) {
    cleanupListeningUI();
    if (err && (err.name === 'NotAllowedError' || err.name === 'PermissionDeniedError')) {
      showToast('Microphone permission denied. Allow Microphone in iPhone Settings, or use the keyboard mic key.', 5500);
    } else {
      showToast('Could not access microphone. Try your iPhone keyboard mic key.', 4500);
    }
  }
}

function stopDictation() {
  if (isRecordingViaMedia && mediaRecorder && mediaRecorder.state !== 'inactive') {
    try {
      mediaRecorder.stop();
    } catch {
      cleanupListeningUI();
    }
    return;
  }
  if (recognition) {
    try {
      recognition.stop();
    } catch {
      // ignore already stopped
    }
  }
  cleanupListeningUI();
}

function cleanupListeningUI() {
  if (recordTimerId) {
    clearInterval(recordTimerId);
    recordTimerId = null;
  }
  state.isListening = false;
  el.voiceOrb.classList.remove('listening');
  el.voiceOrb.setAttribute('aria-pressed', 'false');
  el.voiceOrb.setAttribute('aria-label', 'Start voice dictation');
  el.voiceOrb.style.setProperty('--orb-level', '1');
  el.interimBar.classList.add('hidden');
  el.interimText.textContent = '';

  if (!state.isProcessing) {
    el.orbMicIcon.classList.remove('hidden');
    el.orbStopIcon.classList.add('hidden');
    el.orbLabel.textContent = 'Tap to dictate';
  }
  stopMicLevelMeter();
  updateStatusIndicator();
}

async function startMicLevelMeter(existingStream = null) {
  if (!existingStream && !navigator.mediaDevices?.getUserMedia) return;
  try {
    const stream = existingStream || await navigator.mediaDevices.getUserMedia({ audio: true });
    micStream = stream;
    audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    const source = audioCtx.createMediaStreamSource(stream);
    analyser = audioCtx.createAnalyser();
    analyser.fftSize = 128;
    source.connect(analyser);

    const data = new Uint8Array(analyser.frequencyBinCount);
    const tick = () => {
      if (!state.isListening || !analyser) return;
      analyser.getByteFrequencyData(data);
      let sum = 0;
      for (let i = 0; i < data.length; i++) sum += data[i];
      const avg = sum / data.length;
      const scale = 1 + Math.min(0.16, (avg / 255) * 0.28);
      el.voiceOrb.style.setProperty('--orb-level', scale.toFixed(3));
      levelRaf = requestAnimationFrame(tick);
    };
    tick();
  } catch {
    // Gracefully rely on pure CSS breathing pulse if AudioContext unavailable
  }
}

function stopMicLevelMeter() {
  if (levelRaf) {
    cancelAnimationFrame(levelRaf);
    levelRaf = null;
  }
  // Keep micStream alive for the session: stopping tracks makes iOS ask
  // for microphone permission again on the next dictation.
  if (audioCtx) {
    audioCtx.close().catch(() => {});
    audioCtx = null;
  }
  analyser = null;
}

// ==========================================================================
// Core Bottom Bar Actions: Original | Prompt | Solve | Apply
// ==========================================================================

async function handleOriginal() {
  if (!state.rawTranscript) return;
  el.transcriptInput.value = state.rawTranscript;
  state.hasRewritten = false;
  updateTallySummary();
  updateOriginalButton();
  const copiedOriginal = await autoCopyText(state.rawTranscript);
  showToast(copiedOriginal ? 'Original restored · Copied' : 'Original unedited speech restored');
}

async function handleAction(action) {
  if (state.isListening) stopDictation();
  const currentText = el.transcriptInput.value.trim();

  if (!currentText) {
    showToast('Dictate or type something first');
    el.transcriptInput.focus();
    return;
  }

  // Snapshot original raw text before first transformation if user typed manually
  if (!state.rawTranscript) {
    state.rawTranscript = currentText;
  }

  // TALLY MODE Apply: Deterministically recalculate "Total = Amount" whenever lines exist
  if (action === 'apply' && state.mode === 'tally') {
    const recalc = recalculateTallyText(currentText);
    if (recalc && recalc.parsed.hasItems) {
      el.transcriptInput.value = recalc.text;
      state.hasRewritten = true;
      updateTallySummary();
      updateOriginalButton();
      pushHistoryEntry(recalc.text, 'Tally Total');
      showToast(`Total recalculated = ${recalc.parsed.formattedTotal}`);
      return;
    }
    // Otherwise prose was dictated — fall through to Gemini to extract "Item = Amount" lines
  }

  // If no Gemini key is configured, show friendly action prompt (and run local dictionary check for Apply)
  if (settings.apiKeys.length === 0) {
    showToast(
      'Add a Gemini API key in Settings to enable AI rewriting',
      4500,
      'Open Settings',
      () => openSettings(true)
    );
    return;
  }

  // Source text: for Apply rewrite, use rawTranscript when rewriting to another mood/mode from previous output,
  // unless user manually edited the rewritten output directly
  const inputForModel = (action === 'apply' && state.mode === 'tally')
    ? currentText
    : currentText;

  setProcessing(
    true,
    action === 'prompt' ? 'Crafting prompt…' : action === 'solve' ? 'Solving…' : `Applying ${MOODS[state.mood]}…`
  );

  try {
    const result = await runGeminiTransform({
      text: inputForModel,
      action,
      mode: state.mode,
      mood: state.mood,
      language: state.language,
      apiKeys: settings.apiKeys,
      activeKeyId: settings.activeKeyId,
      dictionary: settings.dictionary,
      snippets: settings.snippets
    });

    let finalOutput = applyDictionaryReplacements(result.text, settings.dictionary);

    // Always verify and recalculate Tally total deterministically after Gemini structures lines
    if (action === 'apply' && state.mode === 'tally') {
      const verified = recalculateTallyText(finalOutput);
      if (verified && verified.parsed.hasItems) {
        finalOutput = verified.text;
      }
    }

    el.transcriptInput.value = finalOutput;
    state.hasRewritten = true;
    updateTallySummary();
    updateOriginalButton();

    const actionBadge = action === 'prompt' ? 'Prompt' : action === 'solve' ? 'Solve' : MOODS[state.mood];
    pushHistoryEntry(finalOutput, actionBadge);

    if (result.fellBack) {
      showToast(`Used "${result.usedKeyName}" (fallback from "${result.fallbackFrom}")`, 3800);
    } else if (action === 'apply' && state.mode === 'tally') {
      const parsed = parseTallyLines(finalOutput);
      const copiedTally = await autoCopyText(finalOutput);
      showToast((parsed.hasItems ? `Tally updated · Total = ${parsed.formattedTotal}` : 'Applied') + (copiedTally ? ' · Copied' : ''));
    } else {
      const copied = await autoCopyText(finalOutput);
      showToast(copied ? `${actionBadge} applied · Copied` : `${actionBadge} applied`);
    }
  } catch (err) {
    if (err.code === 'NO_API_KEYS') {
      showToast('Add a Gemini API key in Settings first', 4000, 'Open Settings', () => openSettings(true));
    } else {
      showToast(`Gemini error: ${err.message}`, 4800, 'Check Keys', () => openSettings(false));
    }
  } finally {
    setProcessing(false);
  }
}

// ==========================================================================
// Copy, Clear, WhatsApp Send
// ==========================================================================

async function autoCopyText(text) {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    return false;
  }
}

async function handleCopy() {
  const text = el.transcriptInput.value.trim();
  if (!text) {
    showToast('Nothing to copy yet');
    return;
  }
  try {
    await navigator.clipboard.writeText(text);
    showToast('Copied to clipboard');
  } catch {
    el.transcriptInput.select();
    document.execCommand('copy');
    showToast('Copied to clipboard');
  }
}

function handleClear() {
  if (state.isListening) stopDictation();
  el.transcriptInput.value = '';
  state.rawTranscript = '';
  state.hasRewritten = false;
  updateTallySummary();
  updateOriginalButton();
  el.transcriptInput.focus();
  showToast('Cleared');
}

function handleWhatsAppSend() {
  const text = el.transcriptInput.value.trim();
  if (!text) {
    showToast('Dictate or type a message first');
    return;
  }

  const digits = (settings.whatsappNumber || '').replace(/[^\d]/g, '');
  const encoded = encodeURIComponent(text);
  const url = digits ? `https://wa.me/${digits}?text=${encoded}` : `https://wa.me/?text=${encoded}`;
  window.open(url, '_blank', 'noopener,noreferrer');
}

async function copyTextWithFallback(text) {
  if (navigator.clipboard?.writeText) {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch {
      // Fall through to hidden textarea execCommand fallback for older mobile WebViews
    }
  }
  const prevActive = document.activeElement;
  const hidden = document.createElement('textarea');
  hidden.value = text;
  hidden.setAttribute('readonly', '');
  hidden.style.position = 'fixed';
  hidden.style.top = '-9999px';
  hidden.style.left = '-9999px';
  hidden.style.opacity = '0';
  document.body.appendChild(hidden);
  try {
    hidden.focus();
    hidden.select();
    hidden.setSelectionRange(0, hidden.value.length);
    return document.execCommand('copy');
  } catch {
    return false;
  } finally {
    document.body.removeChild(hidden);
    if (prevActive && typeof prevActive.focus === 'function') {
      try {
        prevActive.focus({ preventScroll: true });
      } catch {
        // ignore focus restore failures
      }
    }
  }
}

async function handleLaunchAI(provider) {
  const promptText = el.transcriptInput.value.trim();
  if (!promptText) {
    showToast('Dictate or type a prompt first.');
    el.transcriptInput.focus();
    return;
  }

  let targetUrl = '';
  let toastMessage = '';
  if (provider === 'gemini') {
    targetUrl = 'https://gemini.google.com/app';
    toastMessage = 'Copied! Paste into Gemini and hit Go.';
  } else if (provider === 'claude') {
    targetUrl = 'https://claude.ai/new';
    toastMessage = 'Copied! Paste into Claude and hit Go.';
  } else if (provider === 'chatgpt') {
    targetUrl = `https://chatgpt.com/?prompt=${encodeURIComponent(promptText.slice(0, 4000))}`;
    toastMessage = 'Copied! Opening ChatGPT…';
  } else {
    return;
  }

  await copyTextWithFallback(promptText);
  showToast(toastMessage, 3200);

  // Never clear dictated transcript or Ready to Send text so user can try another AI
  setTimeout(() => {
    window.open(targetUrl, '_blank', 'noopener,noreferrer');
  }, 150);
}

// ==========================================================================
// Popovers & Modal Sheets
// ==========================================================================

function closeAllPopovers() {
  el.themePopover.classList.add('hidden');
  el.languagePopover.classList.add('hidden');
  el.snippetsPopover.classList.add('hidden');
  el.themeBtn.setAttribute('aria-expanded', 'false');
  el.languageBtn.setAttribute('aria-expanded', 'false');
}

function openSettings(autoOpenAddKey = false) {
  closeAllPopovers();
  renderSettings();
  el.modalBackdrop.classList.remove('hidden');
  el.historySheet.classList.add('hidden');
  el.settingsSheet.classList.remove('hidden');

  if (autoOpenAddKey && settings.apiKeys.length < MAX_API_KEYS) {
    showAddKeyForm();
  } else {
    hideAddKeyForm();
  }
}

function openHistory() {
  closeAllPopovers();
  updateHistoryUI();
  el.modalBackdrop.classList.remove('hidden');
  el.settingsSheet.classList.add('hidden');
  el.historySheet.classList.remove('hidden');
}

function closeSheets() {
  el.modalBackdrop.classList.add('hidden');
  el.settingsSheet.classList.add('hidden');
  el.historySheet.classList.add('hidden');
  hideAddKeyForm();
}

function showAddKeyForm() {
  if (settings.apiKeys.length >= MAX_API_KEYS) return;
  el.addKeyForm.classList.remove('hidden');
  el.showAddKeyBtn.classList.add('hidden');
  el.newKeyNameInput.value = '';
  el.newKeyValueInput.value = '';
  el.newKeyNameInput.focus();
}

function hideAddKeyForm() {
  el.addKeyForm.classList.add('hidden');
  el.showAddKeyBtn.classList.remove('hidden');
  el.newKeyNameInput.value = '';
  el.newKeyValueInput.value = '';
}

// ==========================================================================
// Render Settings (API Keys, Dictionary, Snippets, WhatsApp, History Count)
// ==========================================================================

function renderSettings() {
  renderApiKeysList();
  renderDictionaryList();
  renderSnippetsList();
  el.whatsappNumberInput.value = settings.whatsappNumber;
  el.historyCountInput.value = String(clampHistoryCount(settings.historyCount));
}

function renderApiKeysList() {
  const count = settings.apiKeys.length;
  el.apiKeyCount.textContent = `${count} / ${MAX_API_KEYS}`;
  el.showAddKeyBtn.disabled = count >= MAX_API_KEYS;
  el.showAddKeyBtn.querySelector('span').textContent = count >= MAX_API_KEYS
    ? 'Maximum 4 keys saved'
    : 'Add API key';

  el.savedKeysList.innerHTML = '';
  if (count === 0) {
    const empty = document.createElement('p');
    empty.className = 'empty-hint';
    empty.textContent = 'No API keys saved yet. Tap "+ Add API key" below to connect Gemini.';
    el.savedKeysList.appendChild(empty);
    return;
  }

  for (const entry of settings.apiKeys) {
    const isActive = entry.id === settings.activeKeyId;
    const row = document.createElement('div');
    row.className = `key-row${isActive ? ' active' : ''}`;

    const label = document.createElement('label');
    label.className = 'key-radio-label';

    const radio = document.createElement('input');
    radio.type = 'radio';
    radio.name = 'activeGeminiKey';
    radio.value = entry.id;
    radio.checked = isActive;
    radio.addEventListener('change', () => {
      settings.activeKeyId = entry.id;
      saveSettings();
      renderApiKeysList();
      updateStatusIndicator();
      showToast(`Active key: ${entry.name}`);
    });

    // Strictly single-line name-only row — NO masked dot bars or key text
    const nameSpan = document.createElement('span');
    nameSpan.className = 'key-row-name';
    nameSpan.textContent = entry.name;

    label.append(radio, nameSpan);

    const delBtn = document.createElement('button');
    delBtn.type = 'button';
    delBtn.className = 'row-delete-btn';
    delBtn.setAttribute('aria-label', `Delete ${entry.name}`);
    delBtn.innerHTML = `<svg class="ui-icon" viewBox="0 0 24 24" aria-hidden="true"><polyline points="3 6 5 6 21 6"/><path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"/><path d="M9 6V4a1 1 0 0 1 1-1h4a1 1 0 0 1 1 1v2"/></svg>`;
    delBtn.addEventListener('click', () => {
      settings.apiKeys = settings.apiKeys.filter((k) => k.id !== entry.id);
      if (settings.activeKeyId === entry.id) {
        settings.activeKeyId = settings.apiKeys[0]?.id || null;
      }
      saveSettings();
      renderApiKeysList();
      updateStatusIndicator();
      showToast(`Removed "${entry.name}"`);
    });

    row.append(label, delBtn);
    el.savedKeysList.appendChild(row);
  }
}

function renderDictionaryList() {
  el.dictionaryCount.textContent = String(settings.dictionary.length);
  el.dictionaryList.innerHTML = '';

  if (settings.dictionary.length === 0) {
    const empty = document.createElement('p');
    empty.className = 'empty-hint';
    empty.textContent = 'No custom words added yet.';
    el.dictionaryList.appendChild(empty);
    return;
  }

  for (const item of settings.dictionary) {
    const row = document.createElement('div');
    row.className = 'compact-item-row';

    const copy = document.createElement('div');
    copy.className = 'compact-item-text';
    const title = document.createElement('strong');
    title.textContent = item.replacement ? `${item.term} → ${item.replacement}` : item.term;
    copy.appendChild(title);

    const delBtn = document.createElement('button');
    delBtn.type = 'button';
    delBtn.className = 'row-delete-btn';
    delBtn.setAttribute('aria-label', `Remove ${item.term}`);
    delBtn.innerHTML = `<svg class="ui-icon" viewBox="0 0 24 24" aria-hidden="true"><line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/></svg>`;
    delBtn.addEventListener('click', () => {
      settings.dictionary = settings.dictionary.filter((d) => d.id !== item.id);
      saveSettings();
      renderDictionaryList();
    });

    row.append(copy, delBtn);
    el.dictionaryList.appendChild(row);
  }
}

function renderSnippetsList() {
  el.snippetsCount.textContent = String(settings.snippets.length);
  el.snippetsList.innerHTML = '';

  if (settings.snippets.length === 0) {
    const empty = document.createElement('p');
    empty.className = 'empty-hint';
    empty.textContent = 'No snippets saved yet.';
    el.snippetsList.appendChild(empty);
    return;
  }

  for (const item of settings.snippets) {
    const row = document.createElement('div');
    row.className = 'compact-item-row';

    const copy = document.createElement('div');
    copy.className = 'compact-item-text';
    const title = document.createElement('strong');
    title.textContent = item.trigger;
    const preview = document.createElement('small');
    preview.textContent = item.content;
    copy.append(title, preview);

    const delBtn = document.createElement('button');
    delBtn.type = 'button';
    delBtn.className = 'row-delete-btn';
    delBtn.setAttribute('aria-label', `Remove snippet ${item.trigger}`);
    delBtn.innerHTML = `<svg class="ui-icon" viewBox="0 0 24 24" aria-hidden="true"><line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/></svg>`;
    delBtn.addEventListener('click', () => {
      settings.snippets = settings.snippets.filter((s) => s.id !== item.id);
      saveSettings();
      renderSnippetsList();
    });

    row.append(copy, delBtn);
    el.snippetsList.appendChild(row);
  }
}

function renderSnippetsPopover() {
  el.snippetsPopoverList.innerHTML = '';
  if (settings.snippets.length === 0) {
    const empty = document.createElement('p');
    empty.className = 'empty-hint';
    empty.textContent = 'No snippets yet. Add them in Settings.';
    el.snippetsPopoverList.appendChild(empty);
    return;
  }

  for (const item of settings.snippets) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'snippet-quick-item';
    const title = document.createElement('strong');
    title.textContent = item.trigger;
    const preview = document.createElement('span');
    preview.textContent = item.content;
    btn.append(title, preview);
    btn.addEventListener('click', () => {
      insertTextAtCursor(item.content);
      closeAllPopovers();
      showToast(`Inserted "${item.trigger}"`);
    });
    el.snippetsPopoverList.appendChild(btn);
  }
}

function insertTextAtCursor(textToInsert) {
  const ta = el.transcriptInput;
  const start = ta.selectionStart ?? ta.value.length;
  const end = ta.selectionEnd ?? ta.value.length;
  const before = ta.value.slice(0, start);
  const after = ta.value.slice(end);
  const spacer = before && !/\s$/.test(before) ? ' ' : '';
  ta.value = before + spacer + textToInsert + after;
  const caret = (before + spacer + textToInsert).length;
  ta.setSelectionRange(caret, caret);
  ta.focus();

  if (!state.hasRewritten) {
    state.rawTranscript = ta.value;
  }
  updateTallySummary();
  updateOriginalButton();
}

// ==========================================================================
// Event Binding
// ==========================================================================

function bindEvents() {
  // Header buttons
  el.historyBtn.addEventListener('click', openHistory);
  el.settingsBtn.addEventListener('click', () => openSettings(false));

  el.themeBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    const isHidden = el.themePopover.classList.contains('hidden');
    closeAllPopovers();
    if (isHidden) {
      el.themePopover.classList.remove('hidden');
      el.themeBtn.setAttribute('aria-expanded', 'true');
    }
  });

  el.themePopover.querySelectorAll('.theme-option').forEach((btn) => {
    btn.addEventListener('click', () => {
      applyTheme(btn.dataset.themeValue);
      closeAllPopovers();
    });
  });

  // Mode pills
  el.modeStrip.querySelectorAll('.mode-pill').forEach((btn) => {
    btn.addEventListener('click', () => setMode(btn.dataset.mode));
  });

  // Mood Tone pills — clicking a mood applies it immediately (no Apply tap needed)
  el.moodStrip.querySelectorAll('.mood-pill').forEach((btn) => {
    btn.addEventListener('click', () => {
      setMood(btn.dataset.mood);
      if (el.transcriptInput.value.trim() && !state.isProcessing) {
        handleAction('apply');
      }
    });
  });

  // Card toolbar
  el.snippetsInsertBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    const isHidden = el.snippetsPopover.classList.contains('hidden');
    closeAllPopovers();
    if (isHidden) {
      renderSnippetsPopover();
      el.snippetsPopover.classList.remove('hidden');
    }
  });
  el.manageSnippetsBtn.addEventListener('click', () => {
    openSettings(false);
    setTimeout(() => el.snippetTriggerInput.focus(), 200);
  });
  el.copyBtn.addEventListener('click', handleCopy);
  el.clearBtn.addEventListener('click', handleClear);
  el.whatsappBtn.addEventListener('click', handleWhatsAppSend);

  // Prompt Mode AI Launcher buttons
  el.launchGeminiBtn.addEventListener('click', () => handleLaunchAI('gemini'));
  el.launchClaudeBtn.addEventListener('click', () => handleLaunchAI('claude'));
  el.launchChatgptBtn.addEventListener('click', () => handleLaunchAI('chatgpt'));

  // Transcript manual editing
  el.transcriptInput.addEventListener('input', () => {
    if (!state.hasRewritten) {
      state.rawTranscript = el.transcriptInput.value;
    }
    updateTallySummary();
    updateOriginalButton();
  });

  // Voice Orb
  el.voiceOrb.addEventListener('click', toggleDictation);

  // Fixed Bottom Control Bar: English | Original | Prompt | Solve | Apply
  el.languageBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    const isHidden = el.languagePopover.classList.contains('hidden');
    closeAllPopovers();
    if (isHidden) {
      el.languagePopover.classList.remove('hidden');
      el.languageBtn.setAttribute('aria-expanded', 'true');
    }
  });
  el.originalBtn.addEventListener('click', handleOriginal);
  el.promptBtn.addEventListener('click', () => handleAction('prompt'));
  el.solveBtn.addEventListener('click', () => handleAction('solve'));
  el.applyBtn.addEventListener('click', () => handleAction('apply'));

  // Close popovers on outside click
  document.addEventListener('click', (e) => {
    if (!e.target.closest('.popover') && !e.target.closest('#themeBtn') && !e.target.closest('#languageBtn') && !e.target.closest('#snippetsInsertBtn')) {
      closeAllPopovers();
    }
  });

  // Sheets close
  el.modalBackdrop.addEventListener('click', closeSheets);
  el.closeSettingsBtn.addEventListener('click', closeSheets);
  el.closeHistoryBtn.addEventListener('click', closeSheets);
  el.clearHistoryBtn.addEventListener('click', () => {
    state.history = [];
    updateHistoryUI();
    showToast('Session history cleared');
  });

  // Escape key closes popovers/sheets
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
      closeAllPopovers();
      closeSheets();
    }
  });

  // Settings: Test active Gemini API key
  el.testApiKeyBtn.addEventListener('click', async () => {
    if (settings.apiKeys.length === 0) {
      showToast('Add a Gemini API key first');
      return;
    }
    el.testApiKeyBtn.disabled = true;
    el.testApiKeyBtn.textContent = 'Testing…';
    try {
      const res = await testGeminiApiKey({
        apiKeys: settings.apiKeys,
        activeKeyId: settings.activeKeyId
      });
      showToast(`✓ "${res.usedKeyName}" working (${res.model})`, 4200);
    } catch (err) {
      showToast(`Key test failed: ${err.message}`, 5500);
    } finally {
      el.testApiKeyBtn.disabled = false;
      el.testApiKeyBtn.textContent = 'Test';
    }
  });

  // Settings: Add API Key flow (fields shown ONLY when tapping "+ Add API key")
  el.showAddKeyBtn.addEventListener('click', showAddKeyForm);
  el.cancelAddKeyBtn.addEventListener('click', hideAddKeyForm);

  el.addKeyForm.addEventListener('submit', (e) => {
    e.preventDefault();
    if (settings.apiKeys.length >= MAX_API_KEYS) {
      showToast('Maximum 4 API keys allowed');
      return;
    }
    const name = el.newKeyNameInput.value.trim();
    const key = el.newKeyValueInput.value.trim();
    if (!name || !key) return;

    const entry = { id: makeId(), name, key };
    settings.apiKeys.push(entry);
    if (!settings.activeKeyId) {
      settings.activeKeyId = entry.id;
    }
    saveSettings();
    hideAddKeyForm();
    renderApiKeysList();
    updateStatusIndicator();
    showToast(`Saved "${name}"`);
  });

  // Settings: Dictionary
  el.dictionaryForm.addEventListener('submit', (e) => {
    e.preventDefault();
    const term = el.dictTermInput.value.trim();
    const replacement = el.dictReplaceInput.value.trim();
    if (!term) return;
    settings.dictionary.push({ id: makeId(), term, replacement });
    saveSettings();
    el.dictTermInput.value = '';
    el.dictReplaceInput.value = '';
    renderDictionaryList();
    showToast(`Added "${term}" to dictionary`);
  });

  // Settings: Snippets
  el.snippetsForm.addEventListener('submit', (e) => {
    e.preventDefault();
    const trigger = el.snippetTriggerInput.value.trim();
    const content = el.snippetContentInput.value.trim();
    if (!trigger || !content) return;
    settings.snippets.push({ id: makeId(), trigger, content });
    saveSettings();
    el.snippetTriggerInput.value = '';
    el.snippetContentInput.value = '';
    renderSnippetsList();
    showToast(`Added snippet "${trigger}"`);
  });

  // Settings: WhatsApp number
  el.whatsappNumberInput.addEventListener('input', () => {
    settings.whatsappNumber = el.whatsappNumberInput.value.trim();
    saveSettings();
  });

  // Settings: History count
  const applyHistoryCount = (val) => {
    const clamped = clampHistoryCount(val);
    settings.historyCount = clamped;
    el.historyCountInput.value = String(clamped);
    if (state.history.length > clamped) {
      state.history = state.history.slice(0, clamped);
    }
    saveSettings();
    updateHistoryUI();
  };

  el.historyCountInput.addEventListener('change', () => applyHistoryCount(el.historyCountInput.value));
  el.historyDecBtn.addEventListener('click', () => applyHistoryCount(settings.historyCount - 1));
  el.historyIncBtn.addEventListener('click', () => applyHistoryCount(settings.historyCount + 1));

  // Settings: Copy private #setup= link (never sent to servers; stays in browser fragment)
  el.copySetupLinkBtn.addEventListener('click', async () => {
    try {
      const payload = {
        apiKeys: settings.apiKeys.map((k) => ({ name: k.name, key: k.key })),
        dictionary: settings.dictionary.map((d) => ({ term: d.term, replacement: d.replacement })),
        snippets: settings.snippets.map((s) => ({ trigger: s.trigger, content: s.content })),
        whatsappNumber: settings.whatsappNumber,
        historyCount: clampHistoryCount(settings.historyCount)
      };
      const bytes = new TextEncoder().encode(JSON.stringify(payload));
      let bin = '';
      for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
      const encoded = btoa(bin).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
      const url = `${window.location.origin}${window.location.pathname}#setup=${encoded}`;

      if (navigator.clipboard?.writeText) {
        await navigator.clipboard.writeText(url);
        showToast('Private setup link copied — do not share publicly', 4200);
      } else {
        window.prompt('Copy this private setup link:', url);
      }
    } catch {
      showToast('Could not generate setup link');
    }
  });
}

init();
