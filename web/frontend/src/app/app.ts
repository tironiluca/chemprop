import { ChangeDetectionStrategy, Component, inject, signal } from '@angular/core';
import { RouterLink, RouterLinkActive, RouterOutlet } from '@angular/router';

import { ApiService } from './core/api.service';

type Theme = 'light' | 'dark';

const NAV = [
  { path: '/dashboard', label: 'Overview', glyph: '◆' },
  { path: '/datasets', label: 'Datasets', glyph: '▤' },
  { path: '/train', label: 'Train', glyph: '◉' },
  { path: '/models', label: 'Models', glyph: '◈' },
  { path: '/predict', label: 'Predict', glyph: '→' },
  { path: '/jobs', label: 'Runs', glyph: '≡' },
] as const;

@Component({
  selector: 'app-root',
  changeDetection: ChangeDetectionStrategy.OnPush,
  imports: [RouterOutlet, RouterLink, RouterLinkActive],
  templateUrl: './app.html',
  styleUrl: './app.scss',
})
export class App {
  private readonly api = inject(ApiService);

  protected readonly nav = NAV;
  protected readonly version = signal<string>('');
  protected readonly authRequired = signal(false);
  protected readonly authenticated = signal(true);
  protected readonly tokenInput = signal('');
  protected readonly loginError = signal('');
  protected readonly theme = signal<Theme>(readStoredTheme());

  constructor() {
    this.applyTheme();
    this.api.authStatus().subscribe({
      next: (s) => {
        this.authRequired.set(s.auth_required);
        this.authenticated.set(s.authenticated);
        if (s.authenticated) {
          this.loadVersion();
        }
      },
      error: () => this.authenticated.set(false),
    });
  }

  private loadVersion(): void {
    this.api.meta().subscribe({
      next: (m) => this.version.set(m.chemprop_version),
      error: () => this.version.set(''),
    });
  }

  protected toggleTheme(): void {
    this.theme.update((t) => (t === 'dark' ? 'light' : 'dark'));
    localStorage.setItem('chemprop-ui-theme', this.theme());
    this.applyTheme();
  }

  private applyTheme(): void {
    document.documentElement.dataset['theme'] = this.theme();
  }

  protected submitToken(event: Event): void {
    event.preventDefault();
    this.loginError.set('');
    this.api.login(this.tokenInput()).subscribe({
      next: () => {
        this.authenticated.set(true);
        this.tokenInput.set('');
        this.loadVersion();
      },
      error: (e: Error) => this.loginError.set(e.message),
    });
  }

  protected signOut(): void {
    this.api.logout().subscribe(() => this.authenticated.set(false));
  }
}

function readStoredTheme(): Theme {
  const stored = localStorage.getItem('chemprop-ui-theme');
  if (stored === 'light' || stored === 'dark') {
    return stored;
  }
  return window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
}
