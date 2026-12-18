import { ChangeDetectionStrategy, Component, computed, effect, inject, signal } from '@angular/core';
import { FormsModule } from '@angular/forms';
import { ActivatedRoute, Router, RouterLink } from '@angular/router';

import { ApiService } from '../../core/api.service';
import {
  Attachment,
  AttachmentKind,
  Dataset,
  DatasetDetail,
  Featurization,
  Meta,
  ModelRecord,
  PredictRequest,
  emptyFeaturization,
  isFeaturized,
} from '../../core/api.types';
import { ColumnPicker } from '../../shared/column-picker';
import { FeaturizationPanel } from '../../shared/featurization-panel';

@Component({
  selector: 'app-predict',
  changeDetection: ChangeDetectionStrategy.OnPush,
  imports: [FormsModule, RouterLink, ColumnPicker, FeaturizationPanel],
  template: `
    <form class="stack" (submit)="submit($event)">
      <header class="page-head">
        <div class="card__title">
          <h1>Predict</h1>
          <p class="subtitle">Run a trained model over a dataset of SMILES.</p>
        </div>
        <a class="btn" routerLink="/models">Models</a>
      </header>

      @if (error()) {
        <div class="banner banner--error">{{ error() }}</div>
      }

      @if (models().length === 0) {
        <p class="empty">
          No models available — <a routerLink="/train">train one</a> or upload a checkpoint on the
          <a routerLink="/models">models page</a>.
        </p>
      } @else if (datasets().length === 0) {
        <p class="empty">No datasets — <a routerLink="/datasets">upload a CSV</a> first.</p>
      } @else {
        <section class="card stack">
          <div class="form-grid">
            <div class="field">
              <label for="model">Model</label>
              <select id="model" name="model" [ngModel]="modelId()" (ngModelChange)="modelId.set($event)">
                @for (m of models(); track m.id) {
                  <option [value]="m.id">
                    {{ m.name }} — {{ m.task_type }}{{ m.n_models > 1 ? ' (' + m.n_models + ' checkpoints)' : '' }}
                  </option>
                }
              </select>
              @if (selectedModel(); as m) {
                <p class="field__hint">
                  Trained on
                  <span class="mono">{{ m.target_columns.join(', ') || 'unknown targets' }}</span>
                  @if (m.smiles_columns.length) {
                    · expects {{ m.smiles_columns.length }} SMILES column(s)
                  }
                </p>
              }
            </div>

            <div class="field">
              <label for="dataset">Dataset to score</label>
              <select id="dataset" name="dataset" [ngModel]="datasetId()" (ngModelChange)="datasetId.set($event)">
                @for (d of datasets(); track d.id) {
                  <option [value]="d.id">{{ d.name }} ({{ d.n_rows }} rows)</option>
                }
              </select>
            </div>

            <div class="field">
              <label for="name">Run name</label>
              <input id="name" name="name" type="text" [ngModel]="name()" (ngModelChange)="name.set($event)" />
            </div>

            <div class="field">
              <label for="unc">Uncertainty</label>
              <select id="unc" name="unc" [ngModel]="uncertainty()" (ngModelChange)="uncertainty.set($event)">
                @for (u of uncertaintyOptions(); track u) {
                  <option [value]="u">{{ u }}</option>
                }
              </select>
              <p class="field__hint">
                Only methods the selected model supports are listed. Ensemble needs several checkpoints.
              </p>
            </div>

            <div class="field">
              <label for="batch">Batch size</label>
              <input id="batch" name="batch" type="number" min="1" max="4096"
                [ngModel]="batchSize()" (ngModelChange)="batchSize.set(+$event)" />
            </div>

            <div class="field">
              <span class="label">Output</span>
              <label class="checkbox">
                <input type="checkbox" name="drop" [ngModel]="dropExtra()" (ngModelChange)="dropExtra.set($event)" />
                Keep only SMILES and predictions
              </label>
            </div>
          </div>

          @if (detail(); as d) {
            <app-column-picker
              label="SMILES columns"
              hint="Must match the order the model was trained on."
              [options]="d.profile"
              [(selected)]="smilesColumns"
              suggest="smiles"
            />
          }
        </section>

        @if (modelFeaturized() && detail(); as d) {
          <section class="card stack">
            <div class="card__title">
              <h2>Featurization</h2>
              <p class="subtitle">
                Fixed by the model: it can only read inputs built the way it was trained. Attach
                the matching files for this dataset.
              </p>
            </div>
            <app-featurization-panel
              [datasetId]="detail()!.id"
              [profile]="detail()!.profile"
              [usedColumns]="smilesColumns()"
              [featurizers]="meta()?.molecule_featurizers ?? []"
              [kinds]="meta()?.attachment_kinds ?? []"
              [required]="requiredAttachments()"
              [locked]="true"
              [(attachments)]="attachments"
              [(value)]="featurization"
            />
          </section>
        }

        @if (problems().length) {
          <section class="banner">
            <div>
              <strong>Before you start:</strong>
              <ul class="problems">
                @for (p of problems(); track p) {
                  <li>{{ p }}</li>
                }
              </ul>
            </div>
          </section>
        }

        <section class="card stack">
          <div class="card__header">
            <div class="card__title">
              <h2>Command</h2>
              <p class="subtitle">The exact command this run will execute.</p>
            </div>
            <button class="btn btn--sm" type="button" (click)="showCommand()" [disabled]="problems().length > 0">
              Preview
            </button>
          </div>
          @if (previewError()) {
            <div class="banner banner--error">{{ previewError() }}</div>
          }
          @if (preview().length) {
            <pre class="command">chemprop {{ preview().join(' ') }}</pre>
          }
        </section>

        <div class="row">
          <button class="btn btn--primary" type="submit" [disabled]="problems().length > 0 || submitting()">
            {{ submitting() ? 'Starting…' : 'Run prediction' }}
          </button>
        </div>
      }
    </form>
  `,
  styles: `
    .page-head {
      display: flex;
      align-items: flex-start;
      justify-content: space-between;
      gap: 16px;
      flex-wrap: wrap;
    }
    .form-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
      gap: 16px;
    }
    .problems {
      margin: 4px 0 0;
      padding-left: 18px;
    }
    .command {
      margin: 0;
      padding: 12px 14px;
      background: var(--surface-3);
      border-radius: var(--radius-sm);
      white-space: pre-wrap;
      overflow-wrap: anywhere;
      line-height: 1.6;
    }
  `,
})
export class PredictPage {
  private readonly api = inject(ApiService);
  private readonly router = inject(Router);
  private readonly route = inject(ActivatedRoute);

  protected readonly datasets = signal<Dataset[]>([]);
  protected readonly models = signal<ModelRecord[]>([]);
  protected readonly detail = signal<DatasetDetail | null>(null);
  protected readonly meta = signal<Meta | null>(null);
  protected readonly error = signal('');
  protected readonly submitting = signal(false);
  protected readonly preview = signal<string[]>([]);
  protected readonly previewError = signal('');

  protected readonly datasetId = signal('');
  protected readonly modelId = signal('');
  protected readonly name = signal('');
  protected readonly smilesColumns = signal<string[]>([]);
  protected readonly uncertainty = signal('none');
  protected readonly batchSize = signal(64);
  protected readonly dropExtra = signal(false);
  protected readonly featurization = signal<Featurization>(emptyFeaturization());
  protected readonly attachments = signal<Attachment[]>([]);

  protected readonly selectedModel = computed(() =>
    this.models().find((m) => m.id === this.modelId()),
  );

  protected readonly modelFeaturized = computed(() => {
    const stored = this.selectedModel()?.featurization;
    return stored ? isFeaturized(stored) : false;
  });

  /** Attachment kinds the model was trained with; the prediction set must supply them too. */
  protected readonly requiredAttachments = computed(
    () =>
      Object.keys(this.selectedModel()?.featurization?.attachments ?? {}) as AttachmentKind[],
  );

  protected readonly uncertaintyOptions = computed(() => {
    const task = this.selectedModel()?.task_type;
    const all = this.meta()?.uncertainty_by_task ?? {};
    const options = (task && all[task]) || ['none'];
    const checkpoints = this.selectedModel()?.n_models ?? 1;
    return checkpoints > 1 ? options : options.filter((o) => o !== 'ensemble');
  });

  protected readonly problems = computed(() => {
    const out: string[] = [];
    if (!this.modelId()) out.push('Choose a model.');
    if (!this.datasetId()) out.push('Choose a dataset.');
    if (!this.name().trim()) out.push('Give the run a name.');
    if (!this.smilesColumns().length) out.push('Choose at least one SMILES column.');
    const expected = this.selectedModel()?.smiles_columns.length ?? 0;
    if (expected && this.smilesColumns().length !== expected) {
      out.push(`This model expects ${expected} SMILES column(s).`);
    }
    for (const kind of this.requiredAttachments()) {
      if (!this.featurization().attachments[kind]) {
        out.push(`Attach the ${kind.replace('_', ' ')} file for this dataset.`);
      }
    }
    const missingColumns = this.featurization().descriptors_columns.filter(
      (c) => !(this.detail()?.columns ?? []).includes(c),
    );
    if (this.detail() && missingColumns.length) {
      out.push(
        `This dataset has no column(s) named ${missingColumns.join(', ')}, which the model needs.`,
      );
    }
    return out;
  });

  constructor() {
    this.api.meta().subscribe({ next: (m) => this.meta.set(m) });

    this.api.models().subscribe({
      next: (models) => {
        this.models.set(models);
        const params = this.route.snapshot.queryParamMap;
        const byId = params.get('model');
        const byJob = params.get('job');
        const match =
          (byId && models.find((m) => m.id === byId)) ||
          (byJob && models.find((m) => m.train_job_id === byJob)) ||
          models[0];
        if (match) {
          this.modelId.set(match.id);
          this.name.set(`${match.name} predictions`);
        }
      },
      error: (e: Error) => this.error.set(e.message),
    });

    this.api.datasets().subscribe({
      next: (d) => {
        this.datasets.set(d);
        if (d[0]) {
          this.datasetId.set(d[0].id);
        }
      },
      error: (e: Error) => this.error.set(e.message),
    });

    effect(() => {
      const id = this.datasetId();
      if (!id) {
        this.detail.set(null);
        return;
      }
      this.api.dataset(id).subscribe({
        next: (d) => {
          this.detail.set(d);
          this.attachments.set(d.attachments);
          const smiles = d.profile.find((c) => c.looks_like_smiles);
          this.smilesColumns.set(smiles ? [smiles.name] : []);
        },
        error: (e: Error) => this.error.set(e.message),
      });
    });

    // The featurization is the model's, not the user's: copy it over, minus the attachment ids,
    // which point at the training dataset's files and have to be re-chosen for this one.
    effect(() => {
      const stored = this.selectedModel()?.featurization;
      // Touch the dataset too, so switching datasets clears the stale attachment choices.
      this.datasetId();
      this.featurization.set(
        stored ? { ...stored, attachments: {} } : emptyFeaturization(),
      );
    });

    // Keep the uncertainty choice valid when the model changes.
    effect(() => {
      const options = this.uncertaintyOptions();
      if (!options.includes(this.uncertainty())) {
        this.uncertainty.set('none');
      }
    });
  }

  private request(): PredictRequest {
    return {
      name: this.name().trim(),
      dataset_id: this.datasetId(),
      model_id: this.modelId(),
      smiles_columns: this.smilesColumns(),
      uncertainty_method: this.uncertainty(),
      batch_size: this.batchSize(),
      num_workers: 0,
      drop_extra_columns: this.dropExtra(),
      featurization: this.featurization(),
    };
  }

  protected showCommand(): void {
    this.previewError.set('');
    this.preview.set([]);
    this.api.previewPredict(this.request()).subscribe({
      next: (r) => this.preview.set(r.argv),
      error: (e: Error) => this.previewError.set(e.message),
    });
  }

  protected submit(event: Event): void {
    event.preventDefault();
    if (this.problems().length) {
      return;
    }
    this.error.set('');
    this.submitting.set(true);
    this.api.submitPredict(this.request()).subscribe({
      next: (job) => this.router.navigate(['/jobs', job.id]),
      error: (e: Error) => {
        this.submitting.set(false);
        this.error.set(e.message);
      },
    });
  }
}
