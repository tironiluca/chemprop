import {
  ChangeDetectionStrategy,
  Component,
  computed,
  ElementRef,
  inject,
  input,
  signal,
} from '@angular/core';

import { ParityPoint } from '../core/api.types';
import { formatTick, formatValue, linearScale, paddedExtent, ticks } from './scale';

interface PlacedPoint extends ParityPoint {
  cx: number;
  cy: number;
}

const M = { top: 12, right: 18, bottom: 44, left: 56 };
const WIDTH = 460;
const HEIGHT = 360;

/**
 * Observed vs predicted for one target. One series, so no legend: the title says what is plotted.
 * Hover uses a nearest-point search rather than per-dot hit areas, which an 8px dot cannot carry.
 */
@Component({
  selector: 'app-parity-chart',
  changeDetection: ChangeDetectionStrategy.OnPush,
  template: `
    <figure class="chart">
      <figcaption class="chart__head">
        <span class="chart__titles">
          <span class="chart__title">{{ target() }}</span>
          <span class="chart__subtitle">Observed vs predicted · {{ points().length }} test molecules</span>
        </span>
        @if (rSquared() !== null) {
          <span class="pill">R² {{ formatValue(rSquared(), 3) }}</span>
        }
      </figcaption>

      <svg
        [attr.viewBox]="'0 0 ' + width + ' ' + height"
        role="img"
        [attr.aria-label]="
          'Scatter plot of observed against predicted ' + target() + ' for ' + points().length + ' molecules'
        "
        (pointermove)="onPointerMove($event)"
        (pointerleave)="hovered.set(null)"
      >
        <!-- gridlines -->
        @for (t of yTicks(); track t) {
          <line class="grid-line" [attr.x1]="m.left" [attr.x2]="width - m.right" [attr.y1]="y()(t)" [attr.y2]="y()(t)" />
        }

        <!-- 1:1 reference -->
        <line
          class="reference-line"
          [attr.x1]="x()(refFrom())"
          [attr.y1]="y()(refFrom())"
          [attr.x2]="x()(refTo())"
          [attr.y2]="y()(refTo())"
        />
        <!-- named in the top margin, where no mark can collide with it -->
        <text class="reference-label" [attr.x]="width - m.right" [attr.y]="m.top - 3" text-anchor="end">
          perfect fit (1:1)
        </text>

        <!-- axes -->
        <line class="axis-line" [attr.x1]="m.left" [attr.x2]="width - m.right" [attr.y1]="height - m.bottom" [attr.y2]="height - m.bottom" />
        <line class="axis-line" [attr.x1]="m.left" [attr.x2]="m.left" [attr.y1]="m.top" [attr.y2]="height - m.bottom" />

        @for (t of xTicks(); track t) {
          <text class="tick-label" [attr.x]="x()(t)" [attr.y]="height - m.bottom + 16" text-anchor="middle">
            {{ formatTick(t, span()) }}
          </text>
        }
        @for (t of yTicks(); track t) {
          <text class="tick-label" [attr.x]="m.left - 8" [attr.y]="y()(t) + 4" text-anchor="end">
            {{ formatTick(t, span()) }}
          </text>
        }

        <text class="axis-title" [attr.x]="(m.left + width - m.right) / 2" [attr.y]="height - 6" text-anchor="middle">
          Observed
        </text>
        <text
          class="axis-title"
          [attr.transform]="'rotate(-90) translate(' + -(m.top + height - m.bottom) / 2 + ',' + 14 + ')'"
          text-anchor="middle"
        >
          Predicted
        </text>

        <!-- points: 8px dots with a 2px surface ring so overlaps stay legible -->
        <g>
          @for (p of placed(); track $index) {
            <circle
              [attr.cx]="p.cx"
              [attr.cy]="p.cy"
              r="4"
              [attr.fill]="'var(--series-1)'"
              [attr.fill-opacity]="pointOpacity()"
              stroke="var(--surface-1)"
              stroke-width="2"
            />
          }
        </g>

        @if (hovered(); as h) {
          <circle [attr.cx]="h.cx" [attr.cy]="h.cy" r="7" fill="none" stroke="var(--series-1)" stroke-width="2" />
        }
      </svg>

      @if (hovered(); as h) {
        <div class="tooltip" [style.left.px]="tooltipLeft()" [style.top.px]="tooltipTop()">
          <div class="tooltip__row">
            <span><span class="tooltip__key" style="background: var(--series-1)"></span>
              <span class="tooltip__name">Observed</span></span>
            <span class="tooltip__value">{{ formatValue(h.observed) }}</span>
          </div>
          <div class="tooltip__row">
            <span><span class="tooltip__key" style="background: var(--series-1)"></span>
              <span class="tooltip__name">Predicted</span></span>
            <span class="tooltip__value">{{ formatValue(h.predicted) }}</span>
          </div>
          <div class="tooltip__row">
            <span class="tooltip__name">Error</span>
            <span class="tooltip__value">{{ formatValue(h.predicted - h.observed) }}</span>
          </div>
          @if (h.smiles) {
            <div class="tooltip__smiles">{{ h.smiles }}</div>
          }
        </div>
      }

      <details class="chart__table">
        <summary>View as table</summary>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th scope="col">SMILES</th>
                <th scope="col">Observed</th>
                <th scope="col">Predicted</th>
                <th scope="col">Error</th>
              </tr>
            </thead>
            <tbody>
              @for (p of points(); track $index) {
                <tr>
                  <td class="mono">{{ p.smiles }}</td>
                  <td class="num">{{ formatValue(p.observed) }}</td>
                  <td class="num">{{ formatValue(p.predicted) }}</td>
                  <td class="num">{{ formatValue(p.predicted - p.observed) }}</td>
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
export class ParityChart {
  private readonly host = inject(ElementRef<HTMLElement>);

  readonly target = input.required<string>();
  readonly points = input.required<ParityPoint[]>();

  protected readonly m = M;
  protected readonly width = WIDTH;
  protected readonly height = HEIGHT;
  protected readonly formatTick = formatTick;
  protected readonly formatValue = formatValue;

  protected readonly hovered = signal<PlacedPoint | null>(null);

  /** One shared domain for both axes, so the 1:1 line really is 45°. */
  private readonly domain = computed<[number, number]>(() => {
    const pts = this.points();
    return paddedExtent([...pts.map((p) => p.observed), ...pts.map((p) => p.predicted)]);
  });

  protected readonly span = computed(() => this.domain()[1] - this.domain()[0]);
  protected readonly x = computed(() => linearScale(this.domain(), [M.left, WIDTH - M.right]));
  protected readonly y = computed(() => linearScale(this.domain(), [HEIGHT - M.bottom, M.top]));
  protected readonly xTicks = computed(() => ticks(this.domain()[0], this.domain()[1], 5));
  protected readonly yTicks = computed(() => ticks(this.domain()[0], this.domain()[1], 5));
  protected readonly refFrom = computed(() => this.domain()[0]);
  protected readonly refTo = computed(() => this.domain()[1]);

  /** Dense scatter gets a wash; a handful of points stays solid. */
  protected readonly pointOpacity = computed(() => (this.points().length > 400 ? 0.45 : 0.85));

  protected readonly placed = computed<PlacedPoint[]>(() => {
    const x = this.x();
    const y = this.y();
    return this.points().map((p) => ({ ...p, cx: x(p.observed), cy: y(p.predicted) }));
  });

  protected readonly rSquared = computed(() => {
    const pts = this.points();
    if (pts.length < 3) {
      return null;
    }
    const mean = pts.reduce((s, p) => s + p.observed, 0) / pts.length;
    const ssTot = pts.reduce((s, p) => s + (p.observed - mean) ** 2, 0);
    const ssRes = pts.reduce((s, p) => s + (p.observed - p.predicted) ** 2, 0);
    return ssTot === 0 ? null : 1 - ssRes / ssTot;
  });

  protected readonly tooltipLeft = signal(0);
  protected readonly tooltipTop = signal(0);

  protected onPointerMove(event: PointerEvent): void {
    const svg = event.currentTarget as SVGSVGElement;
    const rect = svg.getBoundingClientRect();
    const scale = WIDTH / rect.width;
    const px = (event.clientX - rect.left) * scale;
    const py = (event.clientY - rect.top) * (HEIGHT / rect.height);

    let nearest: PlacedPoint | null = null;
    let best = Infinity;
    for (const p of this.placed()) {
      const d = (p.cx - px) ** 2 + (p.cy - py) ** 2;
      if (d < best) {
        best = d;
        nearest = p;
      }
    }
    // Only claim a point when the pointer is reasonably close (~24px of hit area).
    this.hovered.set(nearest && best <= 24 ** 2 ? nearest : null);

    if (nearest) {
      const hostRect = (this.host.nativeElement as HTMLElement).getBoundingClientRect();
      this.tooltipLeft.set(Math.min(event.clientX - hostRect.left + 14, hostRect.width - 170));
      this.tooltipTop.set(event.clientY - hostRect.top + 14);
    }
  }
}
