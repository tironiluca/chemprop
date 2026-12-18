import { DatePipe } from '@angular/common';
import {
  ChangeDetectionStrategy,
  Component,
  DestroyRef,
  computed,
  effect,
  inject,
  input,
  signal,
} from '@angular/core';
import { RouterLink } from '@angular/router';

import { LossChart } from '../../charts/loss-chart';
import { ParityChart } from '../../charts/parity-chart';
import { ResidualChart } from '../../charts/residual-chart';
import { formatValue } from '../../charts/scale';
import { TrialsChart } from '../../charts/trials-chart';
import { ApiService } from '../../core/api.service';
import { HpoptResults, Job, TablePreview, TrainingResults } from '../../core/api.types';
import { StatusBadge } from '../../shared/ui';

const POLL_MS = 2500;

@Component({
  selector: 'app-job-detail',
  changeDetection: ChangeDetectionStrategy.OnPush,
  imports: [
    RouterLink,
    DatePipe,
    StatusBadge,
    ParityChart,
    ResidualChart,
    LossChart,
    TrialsChart,
  ],
  templateUrl: './job-detail.html',
  styleUrl: './job-detail.scss',
})
export class JobDetailPage {
  private readonly api = inject(ApiService);
  private readonly destroyRef = inject(DestroyRef);

  readonly id = input.required<string>();

  protected readonly job = signal<Job | null>(null);
  protected readonly log = signal('');
  protected readonly epoch = signal<number | null>(null);
  protected readonly results = signal<TrainingResults | null>(null);
  protected readonly search = signal<HpoptResults | null>(null);
  protected readonly resultsError = signal('');
  protected readonly predictions = signal<(TablePreview & { n_rows: number }) | null>(null);
  protected readonly error = signal('');
  protected readonly formatValue = formatValue;

  private timer: ReturnType<typeof setInterval> | null = null;

  protected readonly isActive = computed(() => {
    const status = this.job()?.status;
    return status === 'queued' || status === 'running';
  });

  protected readonly metricEntries = computed(() =>
    Object.entries(this.results()?.metrics ?? {}).map(
      ([k, v]) => [k.replace(/^test\//, ''), formatValue(v, 4)] as const,
    ),
  );

  protected readonly downloadUrl = computed(() => this.api.predictionsDownloadUrl(this.id()));

  protected readonly kindLabel = computed(
    () =>
      ({
        train: 'Training run',
        predict: 'Prediction run',
        hpopt: 'Hyperparameter search',
      })[this.job()?.kind ?? 'train'],
  );

  /** The winning hyperparameters, as flag-style rows the user can copy into a CLI call. */
  protected readonly bestConfigRows = computed(() => {
    const config = this.search()?.best_config ?? {};
    const searched = new Set(this.search()?.searched_parameters ?? []);
    return Object.entries(config)
      .map(([key, value]) => ({
        key,
        value: Array.isArray(value) ? value.join(' ') : String(value),
        searched: searched.has(key.replace(/-/g, '_')),
      }))
      .sort((a, b) => Number(b.searched) - Number(a.searched) || a.key.localeCompare(b.key));
  });

  constructor() {
    effect(() => {
      const id = this.id();
      this.stopPolling();
      this.results.set(null);
      this.search.set(null);
      this.predictions.set(null);
      this.resultsError.set('');
      this.refresh(id);
      this.timer = setInterval(() => this.refresh(id), POLL_MS);
    });

    this.destroyRef.onDestroy(() => this.stopPolling());
  }

  private stopPolling(): void {
    if (this.timer !== null) {
      clearInterval(this.timer);
      this.timer = null;
    }
  }

  private refresh(id: string): void {
    this.api.jobLog(id).subscribe({
      next: (l) => {
        this.log.set(l.log);
        this.epoch.set(l.progress.epoch);
      },
      error: (e: Error) => this.error.set(e.message),
    });

    this.api.job(id).subscribe({
      next: (job) => {
        const previous = this.job()?.status;
        this.job.set(job);
        if (job.status !== 'queued' && job.status !== 'running') {
          this.stopPolling();
          if (job.status === 'succeeded' && previous !== 'succeeded') {
            this.loadOutput(job);
          }
        }
      },
      error: (e: Error) => this.error.set(e.message),
    });
  }

  private loadOutput(job: Job): void {
    if (job.kind === 'train') {
      this.api.trainingResults(job.id).subscribe({
        next: (r) => this.results.set(r),
        error: (e: Error) => this.resultsError.set(e.message),
      });
    } else if (job.kind === 'hpopt') {
      this.api.hpoptResults(job.id).subscribe({
        next: (r) => this.search.set(r),
        error: (e: Error) => this.resultsError.set(e.message),
      });
    } else {
      this.api.predictions(job.id).subscribe({
        next: (p) => this.predictions.set(p),
        error: (e: Error) => this.resultsError.set(e.message),
      });
    }
  }

  protected cancel(): void {
    const job = this.job();
    if (!job || !confirm(`Cancel "${job.name}"?`)) {
      return;
    }
    this.api.cancelJob(job.id).subscribe({
      next: (updated) => this.job.set(updated),
      error: (e: Error) => this.error.set(e.message),
    });
  }
}
