import { ChangeDetectionStrategy, Component, computed, effect, inject, signal } from '@angular/core';
import { FormsModule } from '@angular/forms';
import { ActivatedRoute, Router, RouterLink } from '@angular/router';

import { ApiService } from '../../core/api.service';
import { Dataset, DatasetDetail, Meta, TrainRequest } from '../../core/api.types';
import { ColumnPicker } from '../../shared/column-picker';

const TASK_LABELS: Record<string, string> = {
  regression: 'Regression',
  'regression-mve': 'Regression · mean–variance estimation',
  'regression-evidential': 'Regression · evidential',
  'regression-quantile': 'Regression · quantile interval',
  classification: 'Binary classification',
  'classification-dirichlet': 'Binary classification · Dirichlet',
  multiclass: 'Multiclass classification',
  'multiclass-dirichlet': 'Multiclass · Dirichlet',
};

@Component({
  selector: 'app-train',
  changeDetection: ChangeDetectionStrategy.OnPush,
  imports: [FormsModule, RouterLink, ColumnPicker],
  templateUrl: './train.html',
  styleUrl: './train.scss',
})
export class TrainPage {
  private readonly api = inject(ApiService);
  private readonly router = inject(Router);
  private readonly route = inject(ActivatedRoute);

  protected readonly taskLabels = TASK_LABELS;
  protected readonly datasets = signal<Dataset[]>([]);
  protected readonly detail = signal<DatasetDetail | null>(null);
  protected readonly meta = signal<Meta | null>(null);
  protected readonly error = signal('');
  protected readonly submitting = signal(false);
  protected readonly preview = signal<string[]>([]);
  protected readonly previewError = signal('');
  protected readonly showAdvanced = signal(false);

  // form state
  protected readonly datasetId = signal('');
  protected readonly name = signal('');
  protected readonly smilesColumns = signal<string[]>([]);
  protected readonly targetColumns = signal<string[]>([]);
  protected readonly taskType = signal('regression');
  protected readonly metrics = signal<string[]>([]);
  protected readonly multiclassNumClasses = signal(3);

  protected readonly messageHiddenDim = signal(300);
  protected readonly depth = signal(3);
  protected readonly ffnHiddenDim = signal(300);
  protected readonly ffnNumLayers = signal(1);
  protected readonly dropout = signal(0);
  protected readonly aggregation = signal('mean');
  protected readonly batchNorm = signal(false);

  protected readonly epochs = signal(50);
  protected readonly warmupEpochs = signal(2);
  protected readonly batchSize = signal(64);
  protected readonly initLr = signal(0.0001);
  protected readonly maxLr = signal(0.001);
  protected readonly finalLr = signal(0.0001);
  protected readonly patience = signal<number | null>(null);
  protected readonly ensembleSize = signal(1);

  protected readonly splitType = signal('random');
  protected readonly splitTrain = signal(0.8);
  protected readonly splitVal = signal(0.1);
  protected readonly splitTest = signal(0.1);
  protected readonly dataSeed = signal(0);
  protected readonly numWorkers = signal(0);

  protected readonly availableMetrics = computed(
    () => this.meta()?.metrics_by_task[this.taskType()] ?? [],
  );

  protected readonly isMulticlass = computed(() => this.taskType().startsWith('multiclass'));

  protected readonly splitSum = computed(
    () => Math.round((this.splitTrain() + this.splitVal() + this.splitTest()) * 1000) / 1000,
  );

  /** Problems the user can see and fix before the request is made. */
  protected readonly problems = computed(() => {
    const out: string[] = [];
    if (!this.datasetId()) out.push('Choose a dataset.');
    if (!this.name().trim()) out.push('Give the run a name.');
    if (!this.smilesColumns().length) out.push('Choose at least one SMILES column.');
    if (!this.targetColumns().length) out.push('Choose at least one target column.');
    const overlap = this.smilesColumns().filter((c) => this.targetColumns().includes(c));
    if (overlap.length) out.push(`A column cannot be both SMILES and target: ${overlap.join(', ')}.`);
    if (this.splitSum() !== 1) out.push(`Split sizes must sum to 1 (currently ${this.splitSum()}).`);
    if (this.splitTrain() <= 0) out.push('The training split must be greater than 0.');
    if (this.epochs() <= this.warmupEpochs())
      out.push(`Epochs (${this.epochs()}) must be greater than warm-up epochs (${this.warmupEpochs()}).`);
    return out;
  });

  protected readonly canSubmit = computed(() => this.problems().length === 0 && !this.submitting());

  constructor() {
    this.api.datasets().subscribe({
      next: (d) => {
        this.datasets.set(d);
        const requested = this.route.snapshot.queryParamMap.get('dataset');
        const initial = requested && d.some((x) => x.id === requested) ? requested : (d[0]?.id ?? '');
        if (initial) {
          this.datasetId.set(initial);
        }
      },
      error: (e: Error) => this.error.set(e.message),
    });
    this.api.meta().subscribe({ next: (m) => this.meta.set(m) });

    // Load the chosen dataset's columns and pre-fill sensible picks.
    effect(() => {
      const id = this.datasetId();
      if (!id) {
        this.detail.set(null);
        return;
      }
      this.api.dataset(id).subscribe({
        next: (d) => {
          this.detail.set(d);
          const smiles = d.profile.find((c) => c.looks_like_smiles);
          this.smilesColumns.set(smiles ? [smiles.name] : []);
          this.targetColumns.set([]);
          if (!this.name().trim()) {
            this.name.set(d.name);
          }
        },
        error: (e: Error) => this.error.set(e.message),
      });
    });

    // Drop metrics that do not apply once the task type changes.
    effect(() => {
      const allowed = this.availableMetrics();
      const kept = this.metrics().filter((m) => allowed.includes(m));
      if (kept.length !== this.metrics().length) {
        this.metrics.set(kept);
      }
    });
  }

  protected toggleMetric(metric: string): void {
    const current = this.metrics();
    this.metrics.set(
      current.includes(metric) ? current.filter((m) => m !== metric) : [...current, metric],
    );
  }

  private request(): TrainRequest {
    return {
      name: this.name().trim(),
      dataset_id: this.datasetId(),
      smiles_columns: this.smilesColumns(),
      target_columns: this.targetColumns(),
      task_type: this.taskType(),
      message_hidden_dim: this.messageHiddenDim(),
      depth: this.depth(),
      ffn_hidden_dim: this.ffnHiddenDim(),
      ffn_num_layers: this.ffnNumLayers(),
      dropout: this.dropout(),
      aggregation: this.aggregation(),
      batch_norm: this.batchNorm(),
      epochs: this.epochs(),
      warmup_epochs: this.warmupEpochs(),
      batch_size: this.batchSize(),
      init_lr: this.initLr(),
      max_lr: this.maxLr(),
      final_lr: this.finalLr(),
      patience: this.patience(),
      ensemble_size: this.ensembleSize(),
      split_type: this.splitType(),
      split_sizes: [this.splitTrain(), this.splitVal(), this.splitTest()],
      data_seed: this.dataSeed(),
      multiclass_num_classes: this.multiclassNumClasses(),
      metrics: this.metrics(),
      num_workers: this.numWorkers(),
      save_test_predictions: true,
    };
  }

  protected showCommand(): void {
    this.previewError.set('');
    this.preview.set([]);
    this.api.previewTrain(this.request()).subscribe({
      next: (r) => this.preview.set(r.argv),
      error: (e: Error) => this.previewError.set(e.message),
    });
  }

  protected submit(event: Event): void {
    event.preventDefault();
    if (!this.canSubmit()) {
      return;
    }
    this.error.set('');
    this.submitting.set(true);
    this.api.submitTrain(this.request()).subscribe({
      next: (job) => this.router.navigate(['/jobs', job.id]),
      error: (e: Error) => {
        this.submitting.set(false);
        this.error.set(e.message);
      },
    });
  }
}
