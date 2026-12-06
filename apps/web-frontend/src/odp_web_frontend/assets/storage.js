const KEY_SETTINGS = "odp_web_settings_v1";
const KEY_HISTORY = "odp_web_history_v1";

export function loadSettings() {
  try {
    const raw = localStorage.getItem(KEY_SETTINGS);
    if (!raw) return null;
    return JSON.parse(raw);
  } catch {
    return null;
  }
}

export function saveSettings(settings) {
  localStorage.setItem(KEY_SETTINGS, JSON.stringify(settings));
}

export function loadHistory() {
  try {
    const raw = localStorage.getItem(KEY_HISTORY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

export function pushHistory(item, maxItems = 20) {
  const hist = loadHistory();
  hist.unshift(item);
  const sliced = hist.slice(0, maxItems);
  localStorage.setItem(KEY_HISTORY, JSON.stringify(sliced));
  return sliced;
}

export function clearHistory() {
  localStorage.removeItem(KEY_HISTORY);
}

