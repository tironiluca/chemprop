import { DatePipe, DecimalPipe } from '@angular/common';
import { ChangeDetectionStrategy, Component, inject, signal } from '@angular/core';
import { RouterLink } from '@angular/router';

import { ApiService } from '../../core/api.service';
import { Dataset } from '../../core/api.types';

@Component({
  selector: 'app-datasets',
  changeDetection: ChangeDetectionStrategy.OnPush,
  imports: [RouterLink, DatePipe, DecimalPipe],
  template: `
    <div class="stack">
      <header class="card__title">
        <h1>Datasets</h1>
        <p class="subtitle">
          CSV files with a header row: one column of SMILES, plus the columns you want to model.
        </p>
      </header>

      <section
        class="card dropzone"
        [class.dropzone--over]="dragOver()"
        (dragover)="onDragOver($event)"
        (dragleave)="dragOver.set(false)"
        (drop)="onDrop($event)"
      >
        <div class="dropzone__body">
          <p class="dropzone__title">Drop a CSV here, or choose a file</p>
          <p class="subtitle">Up to {{ maxMb() }} MB. The header row names the columns.</p>
          <div class="row">
            <input
              #fileInput
              class="visually-hidden"
              type="file"
              accept=".csv,text/csv"
              (change)="onPick($event)"
            />
            <button class="btn" type="button" (click)="fileInput.click()" [disabled]="uploading()">
              Choose file
            </button>
            @if (uploading()) {
              <span class="subtitle">Uploading {{ pendingName() }}…</span>
            }
          </div>
        </div>
      </section>

      @if (error()) {
        <div class="banner banner--error">{{ error() }}</div>
      }

      @if (datasets().length === 0) {
        <p class="empty">No datasets yet.</p>
      } @else {
        <section class="card">
          <div class="table-wrap">
            <table>
              <thead>
                <tr>
                  <th scope="col">Name</th>
                  <th scope="col">File</th>
                  <th scope="col">Rows</th>
                  <th scope="col">Columns</th>
                  <th scope="col">Added</th>
                  <th scope="col"></th>
                </tr>
              </thead>
              <tbody>
                @for (d of datasets(); track d.id) {
                  <tr>
                    <td><a [routerLink]="['/datasets', d.id]">{{ d.name }}</a></td>
                    <td class="mono">{{ d.filename }}</td>
                    <td class="num">{{ d.n_rows | number }}</td>
                    <td>{{ d.columns.length }}</td>
                    <td>{{ d.created_at | date: 'short' }}</td>
                    <td class="num">
                      <button class="btn btn--ghost btn--sm btn--danger" type="button" (click)="remove(d)">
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
    </div>
  `,
  styles: `
    .dropzone {
      border-style: dashed;
      border-width: 1.5px;
      border-color: var(--border-strong);
    }
    .dropzone--over {
      border-color: var(--series-1);
      background: color-mix(in srgb, var(--series-1) 5%, var(--surface-1));
    }
    .dropzone__body {
      display: flex;
      flex-direction: column;
      gap: 8px;
      align-items: flex-start;
    }
    .dropzone__title {
      margin: 0;
      font-weight: 600;
    }
  `,
})
export class DatasetsPage {
  private readonly api = inject(ApiService);

  protected readonly datasets = signal<Dataset[]>([]);
  protected readonly error = signal('');
  protected readonly uploading = signal(false);
  protected readonly pendingName = signal('');
  protected readonly dragOver = signal(false);
  protected readonly maxMb = signal(200);

  constructor() {
    this.reload();
    this.api.meta().subscribe({ next: (m) => this.maxMb.set(m.max_upload_mb) });
  }

  private reload(): void {
    this.api.datasets().subscribe({
      next: (d) => this.datasets.set(d),
      error: (e: Error) => this.error.set(e.message),
    });
  }

  protected onDragOver(event: DragEvent): void {
    event.preventDefault();
    this.dragOver.set(true);
  }

  protected onDrop(event: DragEvent): void {
    event.preventDefault();
    this.dragOver.set(false);
    const file = event.dataTransfer?.files?.[0];
    if (file) {
      this.upload(file);
    }
  }

  protected onPick(event: Event): void {
    const input = event.target as HTMLInputElement;
    const file = input.files?.[0];
    if (file) {
      this.upload(file);
    }
    input.value = '';
  }

  private upload(file: File): void {
    this.error.set('');
    this.uploading.set(true);
    this.pendingName.set(file.name);
    const name = file.name.replace(/\.csv$/i, '');
    this.api.uploadDataset(file, name).subscribe({
      next: () => {
        this.uploading.set(false);
        this.reload();
      },
      error: (e: Error) => {
        this.uploading.set(false);
        this.error.set(e.message);
      },
    });
  }

  protected remove(dataset: Dataset): void {
    if (!confirm(`Delete "${dataset.name}"? The uploaded file is removed from disk.`)) {
      return;
    }
    this.api.deleteDataset(dataset.id).subscribe({
      next: () => this.reload(),
      error: (e: Error) => this.error.set(e.message),
    });
  }
}
