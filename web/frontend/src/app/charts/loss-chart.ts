import {
  ChangeDetectionStrategy,
  Component,
  computed,
  ElementRef,
  inject,
  input,
  signal,
} from '@angular/core';

import { EpochPoint } from '../core/api.types';
import { formatTick, formatValue, linearScale, paddedExtent, ticks } from './scale';

const M = { top: 14, right: 72, bottom: 40, left: 56 };
const WIDTH = 620;
const HEIGHT = 280;

interface Series {
  name: string;
  color: string;
  path: string;
  last: { x: number; y: number; value: number } | null;
}

/** Training and validation loss per epoch. A crosshair finds the epoch; one tooltip lists both. */
@Component({
  selector: 'app-loss-chart',
  changeDetection: ChangeDetectionStrategy.OnPush,
  template: `
    <figure class="chart">
      <figcaption class="chart__head">
        <span class="chart__titles">
          <span class="chart__title">Loss per epoch</span>
          <span class="chart__subtitle">{{ subtitle() }}</span>
        </span>
      </figcaption>

      <svg
        [attr.viewBox]="'0 0 ' + width + ' ' + height"
        role="img"
        aria-label="Line chart of training and validation loss per epoch"
        (pointermove)="onPointerMove($event)"
        (pointerleave)="hoverIndex.set(null)"
      >
        @for (t of yTicks(); track t) {
          <line class="grid-line" [attr.x1]="m.left" [attr.x2]="width - m.right" [attr.y1]="y()(t)" [attr.y2]="y()(t)" />
        }

        <line class="axis-line" [attr.x1]="m.left" [attr.x2]="width - m.right" [attr.y1]="height - m.bottom" [attr.y2]="height - m.bottom" />
        <line class="axis-line" [attr.x1]="m.left" [attr.x2]="m.left" [attr.y1]="m.top" [attr.y2]="height - m.bottom" />

        @for (t of xTicks(); track t) {
          <text class="tick-label" [attr.x]="x()(t)" [attr.y]="height - m.bottom + 16" text-anchor="middle">{{ t }}</text>
        }
        @for (t of yTicks(); track t) {
          <text class="tick-label" [attr.x]="m.left - 8" [attr.y]="y()(t) + 4" text-anchor="end">
            {{ formatTick(t, ySpan()) }}
          </text>
        }

        <text class="axis-title" [attr.x]="(m.left + width - m.right) / 2" [attr.y]="height - 4" text-anchor="middle">
          Epoch
        </text>

        @if (hoverIndex() !== null) {
          <line
            class="axis-line"
            [attr.x1]="x()(epochs()[hoverIndex()!].epoch)"
            [attr.x2]="x()(epochs()[hoverIndex()!].epoch)"
            [attr.y1]="m.top"
            [attr.y2]="height - m.bottom"
          />
        }

        @for (s of series(); track s.name) {
          <path [attr.d]="s.path" fill="none" [attr.stroke]="s.color" stroke-width="2" stroke-linejoin="round" stroke-linecap="round" />
          @if (s.last) {
            <circle [attr.cx]="s.last.x" [attr.cy]="s.last.y" r="4" [attr.fill]="s.color" stroke="var(--surface-1)" stroke-width="2" />
            <text class="tick-label" [attr.x]="s.last.x + 10" [attr.y]="s.last.y + 4">
              {{ s.name }} {{ formatValue(s.last.value, 3) }}
            </text>
          }
        }
      </svg>

      @if (hoverIndex() !== null) {
        <div class="tooltip" [style.left.px]="tooltipLeft()" [style.top.px]="tooltipTop()">
          <div class="tooltip__row">
            <span class="tooltip__name">Epoch</span>
            <span class="tooltip__value">{{ epochs()[hoverIndex()!].epoch }}</span>
          </div>
          @for (s of hoverRows(); track s.name) {
            <div class="tooltip__row">
              <span>
                <span class="tooltip__key" [style.background]="s.color"></span>
                <span class="tooltip__name">{{ s.name }}</span>
              </span>
              <span class="tooltip__value">{{ formatValue(s.value, 4) }}</span>
            </div>
          }
        </div>
      }

      <details class="chart__table">
        <summary>View as table</summary>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th scope="col">Epoch</th>
                <th scope="col">Train loss</th>
                <th scope="col">Validation loss</th>
              </tr>
            </thead>
            <tbody>
              @for (e of epochs(); track e.epoch) {
                <tr>
                  <td class="num">{{ e.epoch }}</td>
                  <td class="num">{{ formatValue(e.train_loss_epoch) }}</td>
                  <td class="num">{{ formatValue(e.val_loss) }}</td>
                </tr>
              }
            </tbody>
          </table>
        </div>
      </details>
    </figure>
  `,
  styleUrl: './chart.scss',
})
export class LossChart {
  private readonly host = inject(ElementRef<HTMLElement>);

  readonly epochs = input.required<EpochPoint[]>();
  readonly modelLabel = input<string>('');

  protected readonly m = M;
  protected readonly width = WIDTH;
  protected readonly height = HEIGHT;
  protected readonly formatTick = formatTick;
  protected readonly formatValue = formatValue;
  protected readonly hoverIndex = signal<number | null>(null);
  protected readonly tooltipLeft = signal(0);
  protected readonly tooltipTop = signal(0);

  protected readonly subtitle = computed(() => {
    const n = this.epochs().length;
    const label = this.modelLabel();
    return label ? `${label} · ${n} epochs` : `${n} epochs`;
  });

  private readonly xDomain = computed<[number, number]>(() => {
    const es = this.epochs();
    return [es.length ? es[0].epoch : 0, es.length ? es[es.length - 1].epoch : 1];
  });

  private readonly yDomain = computed<[number, number]>(() => {
    const values = this.epochs().flatMap((e) =>
      [e.train_loss_epoch, e.val_loss].filter((v): v is number => typeof v === 'number'),
    );
    const [lo, hi] = paddedExtent(values);
    return [Math.min(0, lo), hi];
  });

  protected readonly ySpan = computed(() => this.yDomain()[1] - this.yDomain()[0]);
  protected readonly x = computed(() => linearScale(this.xDomain(), [M.left, WIDTH - M.right]));
  protected readonly y = computed(() => linearScale(this.yDomain(), [HEIGHT - M.bottom, M.top]));
  protected readonly xTicks = computed(() => {
    const [lo, hi] = this.xDomain();
    return ticks(lo, hi, 6).filter((t) => Number.isInteger(t));
  });
  protected readonly yTicks = computed(() => ticks(this.yDomain()[0], this.yDomain()[1], 4));

  protected readonly series = computed<Series[]>(() => {
    const x = this.x();
    const y = this.y();
    const defs: { name: string; color: string; pick: (e: EpochPoint) => number | null | undefined }[] = [
      { name: 'Train', color: 'var(--series-1)', pick: (e) => e.train_loss_epoch },
      { name: 'Validation', color: 'var(--series-2)', pick: (e) => e.val_loss },
    ];

    return defs
      .map(({ name, color, pick }): Series | null => {
        const pts = this.epochs()
          .map((e) => ({ epoch: e.epoch, value: pick(e) }))
          .filter((p): p is { epoch: number; value: number } => typeof p.value === 'number');
        if (!pts.length) {
          return null;
        }
        const path = pts.map((p, i) => `${i ? 'L' : 'M'}${x(p.epoch)},${y(p.value)}`).join(' ');
        const tail = pts[pts.length - 1];
        return {
          name,
          color,
          path,
          last: { x: x(tail.epoch), y: y(tail.value), value: tail.value },
        };
      })
      .filter((s): s is Series => s !== null);
  });

  protected readonly hoverRows = computed(() => {
    const i = this.hoverIndex();
    if (i === null) {
      return [];
    }
    const e = this.epochs()[i];
    return [
      { name: 'Train', color: 'var(--series-1)', value: e.train_loss_epoch },
      { name: 'Validation', color: 'var(--series-2)', value: e.val_loss },
    ].filter((r) => typeof r.value === 'number') as { name: string; color: string; value: number }[];
  });

  protected onPointerMove(event: PointerEvent): void {
    const es = this.epochs();
    if (!es.length) {
      return;
    }
    const svg = event.currentTarget as SVGSVGElement;
    const rect = svg.getBoundingClientRect();
    const px = (event.clientX - rect.left) * (WIDTH / rect.width);
    const epoch = this.x().invert(px);

    let best = 0;
    for (let i = 1; i < es.length; i++) {
      if (Math.abs(es[i].epoch - epoch) < Math.abs(es[best].epoch - epoch)) {
        best = i;
      }
    }
    this.hoverIndex.set(best);

    const hostRect = (this.host.nativeElement as HTMLElement).getBoundingClientRect();
    this.tooltipLeft.set(Math.min(event.clientX - hostRect.left + 14, hostRect.width - 180));
    this.tooltipTop.set(event.clientY - hostRect.top + 14);
  }
}
