import { ChangeDetectionStrategy, Component, computed, inject, input, model, signal } from '@angular/core';

import { ApiService } from '../core/api.service';
import {
  Attachment,
  AttachmentKind,
  AttachmentKindInfo,
  ColumnProfile,
  Featurization,
} from '../core/api.types';

const FEATURIZER_LABELS: Record<string, string> = {
  rdkit_2d: 'RDKit 2D (200 physicochemical descriptors)',
  v1_rdkit_2d: 'RDKit 2D, v1 selection',
  v1_rdkit_2d_normalized: 'RDKit 2D, v1 selection, normalised',
  morgan_binary: 'Morgan fingerprint, binary',
  morgan_count: 'Morgan fingerprint, counts',
  charge: 'Formal charge',
};

const SCALING_KEYS: Record<AttachmentKind, keyof Featurization> = {
  descriptors: 'no_descriptor_scaling',
  atom_features: 'no_atom_feature_scaling',
  atom_descriptors: 'no_atom_descriptor_scaling',
  bond_features: 'no_bond_feature_scaling',
  bond_descriptors: 'no_bond_descriptor_scaling',
};

/**
 * Extra descriptors and features for one dataset.
 *
 * A model can only be used on inputs featurized the way it was trained, so `locked` renders the
 * same choices read-only: the predict form shows what the model needs and only lets the matching
 * `.npz` files be picked for the new dataset.
 */
@Component({
  selector: 'app-featurization-panel',
  changeDetection: ChangeDetectionStrategy.OnPush,
  template: `
    <div class="feat">
      <div class="feat__group">
        <span class="label">Molecule featurizers</span>
        <p class="field__hint">
          Computed from the SMILES themselves — nothing to upload. RDKit 2D adds a broad
          physicochemical block, which is what usually helps on small datasets.
        </p>
        <div class="feat__options">
          @for (f of featurizers(); track f) {
            <label
              class="option"
              [class.option--on]="value().molecule_featurizers.includes(f)"
              [class.option--locked]="locked()"
            >
              <input
                type="checkbox"
                [checked]="value().molecule_featurizers.includes(f)"
                [disabled]="locked()"
                (change)="toggleFeaturizer(f)"
              />
              <span class="option__name">{{ f }}</span>
              <span class="option__kind">{{ describe(f) }}</span>
            </label>
          }
        </div>
      </div>

      <div class="feat__group">
        <span class="label">Descriptor columns in this file</span>
        <p class="field__hint">
          Numeric columns that are measured per row rather than per molecule — temperature,
          pressure, a process parameter. They are concatenated to the learned representation.
        </p>
        @if (numericColumns().length === 0) {
          <p class="field__hint">No spare numeric columns in this dataset.</p>
        } @else {
          <div class="feat__options">
            @for (c of numericColumns(); track c.name) {
              <label
                class="option"
                [class.option--on]="value().descriptors_columns.includes(c.name)"
                [class.option--locked]="locked()"
              >
                <input
                  type="checkbox"
                  [checked]="value().descriptors_columns.includes(c.name)"
                  [disabled]="locked()"
                  (change)="toggleColumn(c.name)"
                />
                <span class="option__name">{{ c.name }}</span>
                <span class="option__kind">{{ c.kind }}</span>
              </label>
            }
          </div>
        }
      </div>

      <div class="feat__group">
        <span class="label">Uploaded feature files</span>
        <p class="field__hint">
          NumPy archives aligned to this file's rows. Datapoint descriptors are one 2D array
          (<code>np.savez(f, X_d)</code>); atom and bond files hold one array per row
          (<code>np.savez(f, *arrays)</code>).
        </p>
        @for (k of kinds(); track k.kind) {
          @if (!locked() || required().includes(k.kind)) {
            <div class="attach" [class.attach--needed]="required().includes(k.kind) && !value().attachments[k.kind]">
              <div class="attach__row">
                <label class="attach__label" [attr.for]="'att-' + k.kind">{{ k.label }}</label>
                <select
                  class="input"
                  [id]="'att-' + k.kind"
                  [value]="value().attachments[k.kind] ?? ''"
                  (change)="chooseAttachment(k.kind, $any($event.target).value)"
                >
                  <option value="">None</option>
                  @for (a of byKind(k.kind); track a.id) {
                    <option [value]="a.id">
                      {{ a.filename }} — {{ a.n_rows }} × {{ a.n_features ?? '?' }}
                    </option>
                  }
                </select>
                <label class="attach__upload btn btn--ghost btn--sm">
                  Upload .npz
                  <input
                    type="file"
                    accept=".npz"
                    class="visually-hidden"
                    [disabled]="uploading() !== null"
                    (change)="upload(k.kind, $any($event.target))"
                  />
                </label>
              </div>
              @if (uploading() === k.kind) {
                <p class="field__hint">Checking the file against this dataset…</p>
              }
              @if (value().attachments[k.kind]) {
                <label class="checkbox attach__scaling">
                  <input
                    type="checkbox"
                    [checked]="scalingOff(k.kind)"
                    [disabled]="locked()"
                    (change)="toggleScaling(k.kind)"
                  />
                  Skip scaling for these values
                </label>
              }
              @if (required().includes(k.kind) && !value().attachments[k.kind]) {
                <p class="field__error">The model needs this file for the prediction set.</p>
              }
            </div>
          }
        }
        @if (error()) {
          <p class="field__error">{{ error() }}</p>
        }
      </div>
    </div>
  `,
  styles: `
    .feat {
      display: flex;
      flex-direction: column;
      gap: 18px;
    }
    .feat__group {
      display: flex;
      flex-direction: column;
      gap: 6px;
    }
    .feat__options {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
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
    /* Fixed by the model: still readable, but plainly not a control. */
    .option--locked {
      cursor: default;
      border-style: dashed;
    }
    .option__name {
      font-family: var(--font-mono);
      font-size: 12px;
    }
    .option__kind {
      font-size: 11px;
      color: var(--text-secondary);
    }
    .attach {
      display: flex;
      flex-direction: column;
      gap: 6px;
      padding: 10px 12px;
      border: 1px solid var(--border);
      border-radius: 8px;
      background: var(--surface-2);
    }
    .attach--needed {
      border-color: var(--status-critical);
    }
    .attach__row {
      display: grid;
      grid-template-columns: minmax(130px, 1fr) minmax(0, 2fr) auto;
      align-items: center;
      gap: 10px;
    }
    .attach__label {
      font-size: 13px;
      font-weight: 500;
    }
    .attach__upload {
      cursor: pointer;
      white-space: nowrap;
    }
    .attach__scaling {
      font-size: 12px;
    }
    @media (max-width: 720px) {
      .attach__row {
        grid-template-columns: 1fr;
      }
    }
  `,
})
export class FeaturizationPanel {
  private readonly api = inject(ApiService);

  readonly datasetId = input.required<string>();
  readonly profile = input.required<ColumnProfile[]>();
  /** Columns already taken by SMILES or targets; they cannot double as descriptors. */
  readonly usedColumns = input<string[]>([]);
  readonly featurizers = input.required<string[]>();
  readonly kinds = input.required<AttachmentKindInfo[]>();
  readonly attachments = model.required<Attachment[]>();
  readonly value = model.required<Featurization>();
  /** Read-only mode: the featurization comes from a trained model and cannot be changed. */
  readonly locked = input(false);
  /** Attachment kinds the model was trained with, which the prediction set must supply too. */
  readonly required = input<AttachmentKind[]>([]);

  protected readonly uploading = signal<AttachmentKind | null>(null);
  protected readonly error = signal<string | null>(null);

  protected readonly numericColumns = computed(() => {
    const used = new Set(this.usedColumns());
    return this.profile().filter(
      (c) => !used.has(c.name) && (c.kind === 'numeric' || c.kind === 'binary'),
    );
  });

  protected describe(featurizer: string): string {
    return FEATURIZER_LABELS[featurizer] ?? '';
  }

  protected byKind(kind: AttachmentKind): Attachment[] {
    return this.attachments().filter((a) => a.kind === kind);
  }

  protected scalingOff(kind: AttachmentKind): boolean {
    return this.value()[SCALING_KEYS[kind]] === true;
  }

  protected toggleFeaturizer(name: string): void {
    if (this.locked()) {
      return;
    }
    const current = this.value().molecule_featurizers;
    this.patch({
      molecule_featurizers: current.includes(name)
        ? current.filter((f) => f !== name)
        : [...current, name],
    });
  }

  protected toggleColumn(name: string): void {
    if (this.locked()) {
      return;
    }
    const current = this.value().descriptors_columns;
    this.patch({
      descriptors_columns: current.includes(name)
        ? current.filter((c) => c !== name)
        : [...current, name],
    });
  }

  protected toggleScaling(kind: AttachmentKind): void {
    if (this.locked()) {
      return;
    }
    this.patch({ [SCALING_KEYS[kind]]: !this.scalingOff(kind) } as Partial<Featurization>);
  }

  protected chooseAttachment(kind: AttachmentKind, id: string): void {
    const next = { ...this.value().attachments };
    if (id) {
      next[kind] = id;
    } else {
      delete next[kind];
    }
    this.patch({ attachments: next });
  }

  protected upload(kind: AttachmentKind, input: HTMLInputElement): void {
    const file = input.files?.[0];
    if (!file) {
      return;
    }
    this.error.set(null);
    this.uploading.set(kind);
    this.api.uploadAttachment(this.datasetId(), file, kind).subscribe({
      next: (attachment) => {
        this.uploading.set(null);
        input.value = '';
        this.attachments.set([...this.attachments(), attachment]);
        this.chooseAttachment(kind, attachment.id);
      },
      error: (e: Error) => {
        this.uploading.set(null);
        input.value = '';
        this.error.set(e.message);
      },
    });
  }

  private patch(changes: Partial<Featurization>): void {
    this.value.set({ ...this.value(), ...changes });
  }
}
