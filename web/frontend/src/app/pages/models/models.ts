import { DatePipe } from '@angular/common';
import { ChangeDetectionStrategy, Component, inject, signal } from '@angular/core';
import { RouterLink } from '@angular/router';

import { ApiService } from '../../core/api.service';
import { ModelRecord } from '../../core/api.types';
import { formatValue } from '../../charts/scale';

@Component({
  selector: 'app-models',
  changeDetection: ChangeDetectionStrategy.OnPush,
  imports: [RouterLink, DatePipe],
  template: `
    <div class="stack">
      <header class="card__title">
        <h1>Models</h1>
        <p class="subtitle">
          Trained runs register automatically. You can also upload a checkpoint trained elsewhere.
        </p>
      </header>

      @if (error()) {
        <div class="banner banner--error">{{ error() }}</div>
      }

      @if (models().length === 0) {
        <p class="empty">
          No models yet — <a routerLink="/train">train one</a> or upload a checkpoint below.
        </p>
      } @else {
        <section class="card">
          <div class="table-wrap">
            <table>
              <thead>
                <tr>
                  <th scope="col">Name</th>
                  <th scope="col">Task</th>
                  <th scope="col">Targets</th>
                  <th scope="col">Checkpoints</th>
                  <th scope="col">Test metrics</th>
                  <th scope="col">Added</th>
                  <th scope="col"></th>
                </tr>
              </thead>
              <tbody>
                @for (m of models(); track m.id) {
                  <tr>
                    <td>
                      {{ m.name }}
                      <span class="pill">{{ m.source === 'hpopt' ? 'searched' : m.source }}</span>
                      @for (chip of featurizationChips(m); track chip) {
                        <span class="pill">{{ chip }}</span>
                      }
                    </td>
                    <td>{{ m.task_type }}</td>
                    <td class="mono">{{ m.target_columns.join(', ') || '—' }}</td>
                    <td class="num">{{ m.n_models }}</td>
                    <td>
                      @if (m.test_metrics) {
                        <span class="metrics">
                          @for (entry of metricEntries(m); track entry[0]) {
                            <span class="pill">{{ entry[0] }} {{ entry[1] }}</span>
                          }
                        </span>
                      } @else {
                        —
                      }
                    </td>
                    <td>{{ m.created_at | date: 'short' }}</td>
                    <td class="num">
                      <a class="btn btn--sm" [routerLink]="['/predict']" [queryParams]="{ model: m.id }">
                        Predict
                      </a>
                      <button class="btn btn--ghost btn--sm btn--danger" type="button" (click)="remove(m)">
                        Delete
                      </button>
                    </td>
                  </tr>
                }
              </tbody>
            </table>
          </div>
        </section>
      }

      <section class="card stack">
        <div class="card__title">
          <h2>Upload a checkpoint</h2>
          <p class="subtitle">
            A <code>.pt</code> or <code>.ckpt</code> file from chemprop v2. Tell the UI which columns it
            expects so predictions can be set up correctly.
          </p>
        </div>

        <div class="form-grid">
          <div class="field">
            <label for="up-name">Name</label>
            <input id="up-name" type="text" [value]="upName()" (input)="upName.set($any($event.target).value)" />
          </div>
          <div class="field">
            <label for="up-task">Task type</label>
            <select id="up-task" [value]="upTask()" (change)="upTask.set($any($event.target).value)">
              @for (t of taskTypes(); track t) {
                <option [value]="t">{{ t }}</option>
              }
            </select>
          </div>
          <div class="field">
            <label for="up-smiles">SMILES columns</label>
            <input id="up-smiles" type="text" placeholder="smiles"
              [value]="upSmiles()" (input)="upSmiles.set($any($event.target).value)" />
            <p class="field__hint">Comma separated, in the order the model was trained on.</p>
          </div>
          <div class="field">
            <label for="up-targets">Target columns</label>
            <input id="up-targets" type="text" placeholder="logP"
              [value]="upTargets()" (input)="upTargets.set($any($event.target).value)" />
          </div>
        </div>

        <div class="row">
          <input #modelFile class="visually-hidden" type="file" accept=".pt,.ckpt" (change)="onPick($event)" />
          <button class="btn" type="button" (click)="modelFile.click()" [disabled]="uploading()">
            Choose checkpoint
          </button>
          @if (uploading()) {
            <span class="subtitle">Uploading…</span>
          }
        </div>
      </section>
    </div>
  `,
  styles: `
    .form-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
      gap: 16px;
    }
    .metrics {
      display: inline-flex;
      gap: 4px;
      flex-wrap: wrap;
    }
  `,
})
export class ModelsPage {
  private readonly api = inject(ApiService);

  /** What a model needs at predict time, so the list says it before the predict form does. */
  protected featurizationChips(model: ModelRecord): string[] {
    const f = model.featurization;
    if (!f) {
      return [];
    }
    return [
      ...f.molecule_featurizers,
      ...f.descriptors_columns,
      ...Object.keys(f.attachments).map((k) => `${k.replace('_', ' ')} file`),
    ];
  }

  protected readonly models = signal<ModelRecord[]>([]);
  protected readonly error = signal('');
  protected readonly uploading = signal(false);
  protected readonly taskTypes = signal<string[]>([]);

  protected readonly upName = signal('');
  protected readonly upTask = signal('regression');
  protected readonly upSmiles = signal('smiles');
  protected readonly upTargets = signal('');

  constructor() {
    this.reload();
    this.api.meta().subscribe({ next: (m) => this.taskTypes.set(m.task_types) });
  }

  private reload(): void {
    this.api.models().subscribe({
      next: (m) => this.models.set(m),
      error: (e: Error) => this.error.set(e.message),
    });
  }

  protected metricEntries(model: ModelRecord): [string, string][] {
    return Object.entries(model.test_metrics ?? {}).map(([k, v]) => [
      k.replace(/^test\//, ''),
      formatValue(v, 3),
    ]);
  }

  protected onPick(event: Event): void {
    const input = event.target as HTMLInputElement;
    const file = input.files?.[0];
    input.value = '';
    if (!file) {
      return;
    }
    this.error.set('');
    this.uploading.set(true);
    this.api
      .uploadModel(file, {
        name: this.upName().trim() || file.name.replace(/\.(pt|ckpt)$/i, ''),
        task_type: this.upTask(),
        smiles_columns: splitList(this.upSmiles()),
        target_columns: splitList(this.upTargets()),
      })
      .subscribe({
        next: () => {
          this.uploading.set(false);
          this.upName.set('');
          this.upTargets.set('');
          this.reload();
        },
        error: (e: Error) => {
          this.uploading.set(false);
          this.error.set(e.message);
        },
      });
  }

  protected remove(model: ModelRecord): void {
    if (!confirm(`Delete "${model.name}"?`)) {
      return;
    }
    this.api.deleteModel(model.id).subscribe({
      next: () => this.reload(),
      error: (e: Error) => this.error.set(e.message),
    });
  }
}

function splitList(value: string): string[] {
  return value
    .split(',')
    .map((s) => s.trim())
    .filter(Boolean);
}
