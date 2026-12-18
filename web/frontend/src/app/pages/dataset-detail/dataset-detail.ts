import { DecimalPipe } from '@angular/common';
import { ChangeDetectionStrategy, Component, effect, inject, input, signal } from '@angular/core';
import { RouterLink } from '@angular/router';

import { ApiService } from '../../core/api.service';
import { Attachment, AttachmentKind, DatasetDetail } from '../../core/api.types';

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
              <h2>Feature files</h2>
              <p class="subtitle">
                Optional <span class="mono">.npz</span> archives of extra descriptors or atom and
                bond features, aligned to this file's {{ d.n_rows | number }} rows. Pick them on the
                training form.
              </p>
            </div>
          </div>

          <div class="attach-row">
            <div class="field attach-kind">
              <label for="kind">Kind</label>
              <select id="kind" [value]="kind()" (change)="kind.set($any($event.target).value)">
                <option value="descriptors">Datapoint descriptors — one 2D array</option>
                <option value="atom_features">Atom features — one array per row</option>
                <option value="atom_descriptors">Atom descriptors — one array per row</option>
                <option value="bond_features">Bond features — one array per row</option>
                <option value="bond_descriptors">Bond descriptors — one array per row</option>
              </select>
            </div>
            <label class="btn btn--primary upload">
              {{ uploading() ? 'Checking…' : 'Attach .npz' }}
              <input
                type="file"
                accept=".npz"
                class="visually-hidden"
                [disabled]="uploading()"
                (change)="upload($any($event.target))"
              />
            </label>
          </div>

          @if (uploadError()) {
            <div class="banner banner--error">{{ uploadError() }}</div>
          }

          @if (attachments().length === 0) {
            <p class="empty">No feature files attached.</p>
          } @else {
            <div class="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th scope="col">File</th>
                    <th scope="col">Kind</th>
                    <th scope="col">Rows</th>
                    <th scope="col">Features</th>
                    <th scope="col"></th>
                  </tr>
                </thead>
                <tbody>
                  @for (a of attachments(); track a.id) {
                    <tr>
                      <td class="mono example">{{ a.filename }}</td>
                      <td><span class="pill">{{ a.kind.replace('_', ' ') }}</span></td>
                      <td class="num">{{ a.n_rows | number }}</td>
                      <td class="num">{{ a.n_features ?? '—' }}</td>
                      <td>
                        <button class="btn btn--ghost btn--sm" type="button" (click)="remove(a)">
                          Remove
                        </button>
                      </td>
                    </tr>
                  }
                </tbody>
              </table>
            </div>
          }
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
    .upload {
      cursor: pointer;
    }
    .attach-kind {
      flex: 1 1 320px;
      max-width: 420px;
    }
    .attach-row {
      display: flex;
      align-items: flex-end;
      gap: 12px;
      flex-wrap: wrap;
      margin: 14px 0 18px;
    }
  `,
})
export class DatasetDetailPage {
  private readonly api = inject(ApiService);

  readonly id = input.required<string>();

  protected readonly dataset = signal<DatasetDetail | null>(null);
  protected readonly attachments = signal<Attachment[]>([]);
  protected readonly kind = signal<AttachmentKind>('descriptors');
  protected readonly uploading = signal(false);
  protected readonly uploadError = signal('');
  protected readonly error = signal('');

  constructor() {
    effect(() => {
      const id = this.id();
      this.api.dataset(id).subscribe({
        next: (d) => {
          this.dataset.set(d);
          this.attachments.set(d.attachments);
        },
        error: (e: Error) => this.error.set(e.message),
      });
    });
  }

  protected upload(input: HTMLInputElement): void {
    const file = input.files?.[0];
    if (!file) {
      return;
    }
    this.uploadError.set('');
    this.uploading.set(true);
    this.api.uploadAttachment(this.id(), file, this.kind()).subscribe({
      next: (attachment) => {
        this.uploading.set(false);
        input.value = '';
        this.attachments.set([...this.attachments(), attachment]);
      },
      error: (e: Error) => {
        this.uploading.set(false);
        input.value = '';
        this.uploadError.set(e.message);
      },
    });
  }

  protected remove(attachment: Attachment): void {
    if (!confirm(`Remove "${attachment.filename}"?`)) {
      return;
    }
    this.api.deleteAttachment(attachment.id).subscribe({
      next: () => this.attachments.set(this.attachments().filter((a) => a.id !== attachment.id)),
      error: (e: Error) => this.uploadError.set(e.message),
    });
  }
}
