import { ChangeDetectionStrategy, Component, computed, input, model } from '@angular/core';

import { ColumnProfile } from '../core/api.types';

/**
 * Picks one or more columns from a dataset. Columns are user-supplied CSV headers, so they are
 * only ever bound as text — never interpolated into markup.
 */
@Component({
  selector: 'app-column-picker',
  changeDetection: ChangeDetectionStrategy.OnPush,
  template: `
    <div class="picker">
      <div class="picker__head">
        <span class="label">{{ label() }}</span>
        @if (suggestion()) {
          <button class="btn btn--ghost btn--sm" type="button" (click)="useSuggestion()">
            Use {{ suggestion() }}
          </button>
        }
      </div>
      <p class="field__hint">{{ hint() }}</p>
      <div class="picker__options">
        @for (c of options(); track c.name) {
          <label class="option" [class.option--on]="selected().includes(c.name)">
            <input
              type="checkbox"
              [checked]="selected().includes(c.name)"
              (change)="toggle(c.name)"
            />
            <span class="option__name">{{ c.name }}</span>
            <span class="option__kind">{{ c.looks_like_smiles ? 'SMILES' : c.kind }}</span>
          </label>
        }
      </div>
      @if (selected().length === 0) {
        <p class="field__error">Choose at least one column.</p>
      }
    </div>
  `,
  styles: `
    .picker {
      display: flex;
      flex-direction: column;
      gap: 6px;
    }
    .picker__head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
    }
    .picker__options {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      max-height: 180px;
      overflow: auto;
      padding: 2px;
    }
    .option {
      display: inline-flex;
      align-items: center;
      gap: 7px;
      padding: 5px 10px 5px 8px;
      border: 1px solid var(--border-strong);
      border-radius: 999px;
      font-size: 13px;
      cursor: pointer;
    }
    .option--on {
      border-color: var(--series-1);
      background: color-mix(in srgb, var(--series-1) 10%, var(--surface-1));
    }
    .option__name {
      font-family: var(--font-mono);
      font-size: 12px;
    }
    .option__kind {
      font-size: 11px;
      color: var(--text-secondary);
      text-transform: uppercase;
      letter-spacing: 0.03em;
    }
  `,
})
export class ColumnPicker {
  readonly label = input.required<string>();
  readonly hint = input<string>('');
  readonly options = input.required<ColumnProfile[]>();
  readonly selected = model.required<string[]>();
  /** 'smiles' offers the first SMILES-looking column; 'numeric' offers the first numeric one. */
  readonly suggest = input<'smiles' | 'numeric' | 'none'>('none');

  protected readonly suggestion = computed(() => {
    const mode = this.suggest();
    if (mode === 'none') {
      return null;
    }
    const match = this.options().find((c) =>
      mode === 'smiles' ? c.looks_like_smiles : c.kind === 'numeric' || c.kind === 'binary',
    );
    return match && !this.selected().includes(match.name) ? match.name : null;
  });

  protected toggle(name: string): void {
    const current = this.selected();
    this.selected.set(
      current.includes(name) ? current.filter((c) => c !== name) : [...current, name],
    );
  }

  protected useSuggestion(): void {
    const name = this.suggestion();
    if (name) {
      this.selected.set([...this.selected(), name]);
    }
  }
}
