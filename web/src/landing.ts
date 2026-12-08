const themeToggleBtn = document.getElementById('theme-toggle');

function getSystemScheme(): 'light' | 'dark' {
  return window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
}

function applyScheme(value: string | null): void {
  const meta = document.querySelector('meta[name="color-scheme"]') as HTMLMetaElement | null;
  if (value === 'light' || value === 'dark') {
    if (meta) meta.content = value;
    document.documentElement.dataset.theme = value;
  } else {
    if (meta) meta.content = 'light dark';
    delete document.documentElement.dataset.theme;
  }
}

try {
  const initSaved = localStorage.getItem('color-scheme');
  if (initSaved === 'light' || initSaved === 'dark') applyScheme(initSaved);
} catch {
  // ignore
}

themeToggleBtn?.addEventListener('click', () => {
  let stored: string | null = null;
  try {
    stored = localStorage.getItem('color-scheme');
  } catch {
    stored = document.documentElement.dataset.theme ?? null;
  }
  const sys = getSystemScheme();
  const current = stored === 'light' || stored === 'dark' ? stored : sys;
  const target: 'light' | 'dark' = current === 'dark' ? 'light' : 'dark';
  try {
    if (target === sys) localStorage.removeItem('color-scheme');
    else localStorage.setItem('color-scheme', target);
  } catch {
    // ignore
  }
  applyScheme(target === sys ? null : target);
});

window.addEventListener('storage', (ev) => {
  if (ev.key === 'color-scheme') applyScheme(ev.newValue);
});
