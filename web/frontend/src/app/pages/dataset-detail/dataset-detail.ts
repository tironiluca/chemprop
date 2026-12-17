import { DecimalPipe } from '@angular/common';
import { ChangeDetectionStrategy, Component, effect, inject, input, signal } from '@angular/core';
import { RouterLink } from '@angular/router';

import { ApiService } from '../../core/api.service';
import { DatasetDetail } from '../../core/api.types';

@Component({
  selector: 'app-dataset-detail',
  changeDetection: ChangeDetectionStrategy.OnPush,
  imports: [RouterLink, DecimalPipe],
  template: `
    @if (error()) {
      <div class="banner banner--error">{{ error() }}</div>
    }

    @if (dataset(); as d) {
      <div class="stack">
        <header class="page-head">
          <div class="card__title">
            <h1>{{ d.name }}</h1>
            <p class="subtitle">
              <span class="mono">{{ d.filename }}</span> · {{ d.n_rows | number }} rows ·
              {{ d.columns.length }} columns
            </p>
          </div>
          <div class="row">
            <a class="btn" routerLink="/datasets">Back</a>
            <a class="btn btn--primary" [routerLink]="['/train']" [queryParams]="{ dataset: d.id }">
              Train on this data
            </a>
          </div>
        </header>

        <section class="card">
          <div class="card__header">
            <div class="card__title">
              <h2>Columns</h2>
              <p class="subtitle">
                Chemprop needs a SMILES column and at least one target column. Missing values in a
                target are treated as unlabelled, not as zero.
              </p>
            </div>
          </div>
          <div class="table-wrap">
            <table>
              <thead>
                <tr>
                  <th scope="col">Column</th>
                  <th scope="col">Looks like</th>
                  <th scope="col">Distinct</th>
                  <th scope="col">Missing</th>
                  <th scope="col">Example</th>
                </tr>
              </thead>
              <tbody>
                @for (c of d.profile; track c.name) {
                  <tr>
                    <td class="mono">{{ c.name }}</td>
                    <td>
                      <span class="pill">{{ c.looks_like_smiles ? 'SMILES' : c.kind }}</span>
                    </td>
                    <td class="num">{{ c.n_unique | number }}</td>
                    <td class="num">{{ c.n_missing | number }}</td>
                    <td class="mono example">{{ c.example }}</td>
                  </tr>
                }
              </tbody>
            </table>
          </div>
        </section>

        <section class="card">
          <div class="card__header">
            <div class="card__title">
              <h2>Preview</h2>
              <p class="subtitle">First {{ d.preview.rows.length }} rows as uploaded</p>
            </div>
          </div>
          <div class="table-wrap">
            <table>
              <thead>
                <tr>
                  @for (col of d.preview.columns; track col) {
                    <th scope="col">{{ col }}</th>
                  }
                </tr>
              </thead>
              <tbody>
                @for (row of d.preview.rows; track $index) {
                  <tr>
                    @for (cell of row; track $index) {
                      <td class="mono example">{{ cell }}</td>
                    }
                  </tr>
                }
              </tbody>
            </table>
          </div>
        </section>
      </div>
    }
  `,
  styles: `
    .page-head {
      display: flex;
      align-items: flex-start;
      justify-content: space-between;
      gap: 16px;
      flex-wrap: wrap;
    }
    .table-wrap {
      max-height: 480px;
    }
    .example {
      max-width: 340px;
      overflow: hidden;
      text-overflow: ellipsis;
    }
  `,
})
export class DatasetDetailPage {
  private readonly api = inject(ApiService);

  readonly id = input.required<string>();

  protected readonly dataset = signal<DatasetDetail | null>(null);
  protected readonly error = signal('');

  constructor() {
    effect(() => {
      const id = this.id();
      this.api.dataset(id).subscribe({
        next: (d) => this.dataset.set(d),
        error: (e: Error) => this.error.set(e.message),
      });
    });
  }
}
