import { DatePipe } from '@angular/common';
import { ChangeDetectionStrategy, Component, computed, inject, signal } from '@angular/core';
import { RouterLink } from '@angular/router';

import { ApiService } from '../../core/api.service';
import { Job, JobKind } from '../../core/api.types';
import { StatusBadge } from '../../shared/ui';

@Component({
  selector: 'app-jobs',
  changeDetection: ChangeDetectionStrategy.OnPush,
  imports: [RouterLink, DatePipe, StatusBadge],
  template: `
    <div class="stack">
      <header class="page-head">
        <div class="card__title">
          <h1>Runs</h1>
          <p class="subtitle">Queued, running and finished jobs on this server</p>
        </div>
        <div class="row">
          @for (f of filters; track f.value) {
            <button
              class="btn btn--sm"
              type="button"
              [class.btn--primary]="kind() === f.value"
              (click)="kind.set(f.value)"
            >
              {{ f.label }}
            </button>
          }
          <button class="btn btn--sm" type="button" (click)="reload()">Refresh</button>
        </div>
      </header>

      @if (error()) {
        <div class="banner banner--error">{{ error() }}</div>
      }

      @if (visible().length === 0) {
        <p class="empty">Nothing here yet.</p>
      } @else {
        <section class="card">
          <div class="table-wrap">
            <table>
              <thead>
                <tr>
                  <th scope="col">Name</th>
                  <th scope="col">Kind</th>
                  <th scope="col">Status</th>
                  <th scope="col">Created</th>
                  <th scope="col">Finished</th>
                  <th scope="col">Detail</th>
                </tr>
              </thead>
              <tbody>
                @for (job of visible(); track job.id) {
                  <tr>
                    <td><a [routerLink]="['/jobs', job.id]">{{ job.name }}</a></td>
                    <td><span class="pill">{{ job.kind === 'hpopt' ? 'search' : job.kind }}</span></td>
                    <td><app-status-badge [status]="job.status" /></td>
                    <td>{{ job.created_at | date: 'short' }}</td>
                    <td>{{ job.finished_at ? (job.finished_at | date: 'short') : '—' }}</td>
                    <td class="error-cell">{{ job.error ?? '' }}</td>
                  </tr>
                }
              </tbody>
            </table>
          </div>
        </section>
      }
    </div>
  `,
  styles: `
    .page-head {
      display: flex;
      align-items: flex-start;
      justify-content: space-between;
      gap: 16px;
      flex-wrap: wrap;
    }
    .error-cell {
      max-width: 380px;
      overflow: hidden;
      text-overflow: ellipsis;
      color: var(--text-secondary);
      font-size: 12px;
    }
  `,
})
export class JobsPage {
  private readonly api = inject(ApiService);

  protected readonly filters: { label: string; value: JobKind | 'all' }[] = [
    { label: 'All', value: 'all' },
    { label: 'Training', value: 'train' },
    { label: 'Prediction', value: 'predict' },
    { label: 'Search', value: 'hpopt' },
  ];

  protected readonly jobs = signal<Job[]>([]);
  protected readonly kind = signal<JobKind | 'all'>('all');
  protected readonly error = signal('');

  protected readonly visible = computed(() => {
    const k = this.kind();
    return k === 'all' ? this.jobs() : this.jobs().filter((j) => j.kind === k);
  });

  constructor() {
    this.reload();
  }

  protected reload(): void {
    this.api.jobs().subscribe({
      next: (j) => this.jobs.set(j),
      error: (e: Error) => this.error.set(e.message),
    });
  }
}
