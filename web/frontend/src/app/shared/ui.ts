import { ChangeDetectionStrategy, Component, computed, input } from '@angular/core';

import { JobStatus } from '../core/api.types';

/** Status is never carried by colour alone: every badge pairs a glyph with the word. */
@Component({
  selector: 'app-status-badge',
  changeDetection: ChangeDetectionStrategy.OnPush,
  template: `
    <span class="badge" [class]="'badge--' + status()">
      <span class="badge__glyph" aria-hidden="true">{{ glyph() }}</span>
      {{ status() }}
    </span>
  `,
  styles: `
    .badge {
      display: inline-flex;
      align-items: center;
      gap: 5px;
      padding: 2px 9px 2px 7px;
      font-size: 12px;
      font-weight: 500;
      border-radius: 999px;
      background: var(--surface-3);
      color: var(--text-secondary);
      white-space: nowrap;
      text-transform: capitalize;
    }
    .badge__glyph {
      font-size: 11px;
      line-height: 1;
    }
    .badge--running {
      color: var(--status-running);
      background: color-mix(in srgb, var(--status-running) 12%, var(--surface-1));
    }
    .badge--succeeded {
      color: var(--status-good-text);
      background: color-mix(in srgb, var(--status-good) 12%, var(--surface-1));
    }
    .badge--failed {
      color: var(--status-critical);
      background: color-mix(in srgb, var(--status-critical) 12%, var(--surface-1));
    }
    .badge--queued {
      color: var(--text-secondary);
    }
    .badge--cancelled {
      color: var(--text-secondary);
    }
  `,
})
export class StatusBadge {
  readonly status = input.required<JobStatus>();
  protected readonly glyph = computed(
    () =>
      ({
        queued: '◦',
        running: '◍',
        succeeded: '✓',
        failed: '✕',
        cancelled: '⊘',
      })[this.status()],
  );
}

/** A headline number with its label; no chart, so no hover layer. */
@Component({
  selector: 'app-stat',
  changeDetection: ChangeDetectionStrategy.OnPush,
  template: `
    <div class="stat">
      <div class="stat__label">{{ label() }}</div>
      <div class="stat__value">{{ value() }}</div>
      @if (hint()) {
        <div class="stat__hint">{{ hint() }}</div>
      }
    </div>
  `,
  styles: `
    .stat {
      display: flex;
      flex-direction: column;
      gap: 2px;
    }
    .stat__label {
      font-size: 11px;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: var(--text-secondary);
    }
    .stat__value {
      font-size: 26px;
      font-weight: 600;
      letter-spacing: -0.02em;
      font-variant-numeric: tabular-nums;
    }
    .stat__hint {
      font-size: 12px;
      color: var(--text-secondary);
    }
  `,
})
export class Stat {
  readonly label = input.required<string>();
  readonly value = input.required<string | number>();
  readonly hint = input<string>('');
}
