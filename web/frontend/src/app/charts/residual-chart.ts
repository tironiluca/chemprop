import {
  ChangeDetectionStrategy,
  Component,
  computed,
  ElementRef,
  inject,
  input,
  signal,
} from '@angular/core';

import { formatTick, formatValue, linearScale, ticks } from './scale';

const M = { top: 14, right: 16, bottom: 40, left: 48 };
const WIDTH = 460;
const HEIGHT = 220;
const MAX_BAR = 24;
const GAP = 2;

interface Bar {
  x: number;
  y: number;
  w: number;
  h: number;
  /** Rounded at the data end, square where it meets the baseline. */
  path: string;
  center: number;
  count: number;
}

/** Distribution of (predicted − observed). One series, so no legend; each bar is its own hit target. */
@Component({
  selector: 'app-residual-chart',
  changeDetection: ChangeDetectionStrategy.OnPush,
  template: `
    <figure class="chart">
      <figcaption class="chart__head">
        <span class="chart__titles">
          <span class="chart__title">Error distribution</span>
          <span class="chart__subtitle">Predicted − observed, {{ total() }} molecules</span>
        </span>
      </figcaption>

      <svg
        [attr.viewBox]="'0 0 ' + width + ' ' + height"
        role="img"
        aria-label="Histogram of prediction error"
        (pointerleave)="hovered.set(null)"
      >
        @for (t of yTicks(); track t) {
          <line class="grid-line" [attr.x1]="m.left" [attr.x2]="width - m.right" [attr.y1]="y()(t)" [attr.y2]="y()(t)" />
        }

        <!-- zero error: the line a reader checks the bulk against -->
        <line class="reference-line" [attr.x1]="x()(0)" [attr.x2]="x()(0)" [attr.y1]="m.top" [attr.y2]="height - m.bottom" />
        <text class="reference-label" [attr.x]="x()(0) + 5" [attr.y]="m.top - 3">no error</text>

        <line class="axis-line" [attr.x1]="m.left" [attr.x2]="width - m.right" [attr.y1]="height - m.bottom" [attr.y2]="height - m.bottom" />

        @for (b of bars(); track b.center) {
          <path
            [attr.d]="b.path"
            fill="var(--series-1)"
            [attr.fill-opacity]="hovered()?.center === b.center ? 1 : 0.82"
          />
          <rect
            [attr.x]="b.x - 2"
            [attr.y]="m.top"
            [attr.width]="b.w + 4"
            [attr.height]="height - m.bottom - m.top"
            fill="transparent"
            (pointerenter)="onEnter(b, $event)"
          />
        }

        @for (t of xTicks(); track t) {
          <text class="tick-label" [attr.x]="x()(t)" [attr.y]="height - m.bottom + 16" text-anchor="middle">
            {{ formatTick(t, xSpan()) }}
          </text>
        }
        @for (t of yTicks(); track t) {
          <text class="tick-label" [attr.x]="m.left - 8" [attr.y]="y()(t) + 4" text-anchor="end">{{ t }}</text>
        }

        <text class="axis-title" [attr.x]="(m.left + width - m.right) / 2" [attr.y]="height - 4" text-anchor="middle">
          Error
        </text>
      </svg>

      @if (hovered(); as h) {
        <div class="tooltip" [style.left.px]="tooltipLeft()" [style.top.px]="tooltipTop()">
          <div class="tooltip__row">
            <span class="tooltip__name">Error ≈</span>
            <span class="tooltip__value">{{ formatValue(h.center, 3) }}</span>
          </div>
          <div class="tooltip__row">
            <span class="tooltip__name">Molecules</span>
            <span class="tooltip__value">{{ h.count }}</span>
          </div>
        </div>
      }

      <details class="chart__table">
        <summary>View as table</summary>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th scope="col">Error (bin centre)</th>
                <th scope="col">Molecules</th>
              </tr>
            </thead>
            <tbody>
              @for (b of bars(); track b.center) {
                <tr>
                  <td class="num">{{ formatValue(b.center, 3) }}</td>
                  <td class="num">{{ b.count }}</td>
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
export class ResidualChart {
  private readonly host = inject(ElementRef<HTMLElement>);

  readonly bins = input.required<number[]>();
  readonly counts = input.required<number[]>();

  protected readonly m = M;
  protected readonly width = WIDTH;
  protected readonly height = HEIGHT;
  protected readonly formatTick = formatTick;
  protected readonly formatValue = formatValue;
  protected readonly hovered = signal<Bar | null>(null);
  protected readonly tooltipLeft = signal(0);
  protected readonly tooltipTop = signal(0);

  protected readonly total = computed(() => this.counts().reduce((s, c) => s + c, 0));

  private readonly xDomain = computed<[number, number]>(() => {
    const bins = this.bins();
    if (!bins.length) {
      return [-1, 1];
    }
    const step = bins.length > 1 ? bins[1] - bins[0] : 1;
    return [bins[0] - step / 2, bins[bins.length - 1] + step / 2];
  });

  protected readonly xSpan = computed(() => this.xDomain()[1] - this.xDomain()[0]);
  protected readonly x = computed(() => linearScale(this.xDomain(), [M.left, WIDTH - M.right]));
  protected readonly y = computed(() =>
    linearScale([0, Math.max(1, ...this.counts())], [HEIGHT - M.bottom, M.top]),
  );
  protected readonly xTicks = computed(() => ticks(this.xDomain()[0], this.xDomain()[1], 5));
  protected readonly yTicks = computed(() =>
    ticks(0, Math.max(1, ...this.counts()), 3).filter((t) => Number.isInteger(t)),
  );

  protected readonly bars = computed<Bar[]>(() => {
    const bins = this.bins();
    const counts = this.counts();
    if (!bins.length) {
      return [];
    }
    const x = this.x();
    const y = this.y();
    const slot = (WIDTH - M.left - M.right) / bins.length;
    const w = Math.min(MAX_BAR, Math.max(1, slot - GAP));
    const baseline = HEIGHT - M.bottom;

    return bins.map((center, i) => {
      const count = counts[i] ?? 0;
      const top = count > 0 ? y(count) : baseline;
      const left = x(center) - w / 2;
      const h = Math.max(0, baseline - top);
      const r = Math.min(4, w / 2, h);
      const path = h
        ? `M${left},${baseline} L${left},${top + r} Q${left},${top} ${left + r},${top}` +
          ` L${left + w - r},${top} Q${left + w},${top} ${left + w},${top + r}` +
          ` L${left + w},${baseline} Z`
        : '';
      return { x: left, y: top, w, h, path, center, count };
    });
  });

  protected onEnter(bar: Bar, event: PointerEvent): void {
    this.hovered.set(bar);
    const hostRect = (this.host.nativeElement as HTMLElement).getBoundingClientRect();
    this.tooltipLeft.set(Math.min(event.clientX - hostRect.left + 14, hostRect.width - 150));
    this.tooltipTop.set(event.clientY - hostRect.top + 14);
  }
}
