import { DatePipe } from '@angular/common';
import { ChangeDetectionStrategy, Component, inject, signal } from '@angular/core';
import { RouterLink } from '@angular/router';

import { ApiService } from '../../core/api.service';
import { Job, Meta, Stats } from '../../core/api.types';
import { Stat, StatusBadge } from '../../shared/ui';

@Component({
  selector: 'app-dashboard',
  changeDetection: ChangeDetectionStrategy.OnPush,
  imports: [RouterLink, DatePipe, Stat, StatusBadge],
  template: `
    <div class="stack">
      <header class="page-head">
        <div class="card__title">
          <h1>Overview</h1>
          <p class="subtitle">
            @if (meta(); as m) {
              Chemprop {{ m.chemprop_version }} · {{ m.job_slots }} job
              {{ m.job_slots === 1 ? 'slot' : 'slots' }}
            } @else {
              Molecular property prediction
            }
          </p>
        </div>
        <div class="row">
          <a class="btn" routerLink="/datasets">Upload data</a>
          <a class="btn btn--primary" routerLink="/train">New training run</a>
        </div>
      </header>

      @if (error()) {
        <div class="banner banner--error">{{ error() }}</div>
      }

      @if (stats(); as s) {
        <section class="card stats">
          <app-stat label="Datasets" [value]="s.datasets" />
          <app-stat label="Models" [value]="s.models" />
          <app-stat label="Running" [value]="s.running" [hint]="s.queued ? s.queued + ' queued' : ''" />
          <app-stat label="Completed" [value]="s.succeeded" />
          <app-stat label="Failed" [value]="s.failed" />
        </section>
      }

      <section class="card">
        <div class="card__header">
          <div class="card__title">
            <h2>Recent runs</h2>
            <p class="subtitle">Training and prediction jobs, newest first</p>
          </div>
          <a class="btn btn--sm" routerLink="/jobs">All runs</a>
        </div>

        @if (jobs().length === 0) {
          <p class="empty">
            No runs yet. Upload a dataset, then start a training run to see it here.
          </p>
        } @else {
          <div class="table-wrap">
            <table>
              <thead>
                <tr>
                  <th scope="col">Name</th>
                  <th scope="col">Kind</th>
                  <th scope="col">Status</th>
                  <th scope="col">Started</th>
                  <th scope="col"></th>
                </tr>
              </thead>
              <tbody>
                @for (job of jobs().slice(0, 8); track job.id) {
                  <tr>
                    <td><a [routerLink]="['/jobs', job.id]">{{ job.name }}</a></td>
                    <td><span class="pill">{{ job.kind }}</span></td>
                    <td><app-status-badge [status]="job.status" /></td>
                    <td>{{ (job.started_at ?? job.created_at) | date: 'short' }}</td>
                    <td class="num"><a [routerLink]="['/jobs', job.id]">Open</a></td>
                  </tr>
                }
              </tbody>
            </table>
          </div>
        }
      </section>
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
    .stats {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(130px, 1fr));
      gap: 20px;
    }
  `,
})
export class DashboardPage {
  private readonly api = inject(ApiService);

  protected readonly stats = signal<Stats | null>(null);
  protected readonly meta = signal<Meta | null>(null);
  protected readonly jobs = signal<Job[]>([]);
  protected readonly error = signal('');

  constructor() {
    this.api.stats().subscribe({ next: (s) => this.stats.set(s), error: this.fail });
    this.api.meta().subscribe({ next: (m) => this.meta.set(m), error: this.fail });
    this.api.jobs().subscribe({ next: (j) => this.jobs.set(j), error: this.fail });
  }

  private readonly fail = (e: Error) => this.error.set(e.message);
}
