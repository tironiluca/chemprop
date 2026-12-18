import {
  ChangeDetectionStrategy,
  Component,
  computed,
  ElementRef,
  inject,
  input,
  signal,
} from '@angular/core';

import { HpoptTrial } from '../core/api.types';
import { formatTick, formatValue, linearScale, paddedExtent, ticks } from './scale';

const M = { top: 22, right: 18, bottom: 40, left: 54 };
const WIDTH = 620;
const ROW = 22;
const MIN_HEIGHT = 150;
const DOT = 9;

interface Dot {
  trial: HpoptTrial;
  cx: number;
  cy: number;
}

/**
 * Every trial of a hyperparameter search, ranked by the tracked metric.
 *
 * A dot plot rather than bars: the interesting differences between trials are small next to the
 * metric's absolute value, so a zero baseline would flatten them into one indistinguishable block.
 */
@Component({
  selector: 'app-trials-chart',
  changeDetection: ChangeDetectionStrategy.OnPush,
  template: `
    <figure class="chart">
      <figcaption class="chart__head">
        <span class="chart__titles">
          <span class="chart__title">Trials</span>
          <span class="chart__subtitle">
            {{ trials().length }} finished, ranked by {{ metric() }} · lower is better
          </span>
        </span>
      </figcaption>

      <svg
        [attr.viewBox]="'0 0 ' + width + ' ' + height()"
        role="img"
        [attr.aria-label]="'Dot plot of ' + trials().length + ' trials by ' + metric()"
        (pointerleave)="hovered.set(null)"
      >
        @for (t of xTicks(); track t) {
          <line
            class="grid-line"
            [attr.x1]="x()(t)"
            [attr.x2]="x()(t)"
            [attr.y1]="m.top"
            [attr.y2]="height() - m.bottom"
          />
        }

        <!-- the winning trial: the value every other one is read against -->
        @if (best() !== null) {
          <line
            class="reference-line"
            [attr.x1]="x()(best()!)"
            [attr.x2]="x()(best()!)"
            [attr.y1]="m.top"
            [attr.y2]="height() - m.bottom"
          />
          <text class="reference-label" [attr.x]="x()(best()!) + 5" [attr.y]="m.top - 6">best</text>
        }

        <line
          class="axis-line"
          [attr.x1]="m.left"
          [attr.x2]="width - m.right"
          [attr.y1]="height() - m.bottom"
          [attr.y2]="height() - m.bottom"
        />

        @for (d of dots(); track d.trial.trial_id) {
          <!-- a connector back to the axis, so a row reads as one trial even when dots cluster -->
          <line
            class="trial-stem"
            [attr.x1]="m.left"
            [attr.x2]="d.cx"
            [attr.y1]="d.cy"
            [attr.y2]="d.cy"
          />
          <circle
            [attr.cx]="d.cx"
            [attr.cy]="d.cy"
            [attr.r]="dot / 2"
            [attr.fill]="d.trial.rank === 1 ? 'var(--series-2)' : 'var(--series-1)'"
            stroke="var(--surface-1)"
            stroke-width="2"
            [attr.fill-opacity]="hovered()?.trial?.trial_id === d.trial.trial_id ? 1 : 0.88"
          />
          <rect
            [attr.x]="m.left"
            [attr.y]="d.cy - row / 2"
            [attr.width]="width - m.left - m.right"
            [attr.height]="row"
            fill="transparent"
            (pointerenter)="onEnter(d, $event)"
          />
        }

        @for (t of xTicks(); track t) {
          <text
            class="tick-label"
            [attr.x]="x()(t)"
            [attr.y]="height() - m.bottom + 16"
            text-anchor="middle"
          >
            {{ formatTick(t, xSpan()) }}
          </text>
        }
        @for (d of dots(); track d.trial.trial_id) {
          <text class="tick-label" [attr.x]="m.left - 8" [attr.y]="d.cy + 4" text-anchor="end">
            {{ d.trial.rank }}
          </text>
        }

        <text
          class="axis-title"
          [attr.x]="(m.left + width - m.right) / 2"
          [attr.y]="height() - 4"
          text-anchor="middle"
        >
          {{ metric() }}
        </text>
      </svg>

      @if (hovered(); as h) {
        <div class="tooltip" [style.left.px]="tooltipLeft()" [style.top.px]="tooltipTop()">
          <div class="tooltip__row">
            <span class="tooltip__name">Rank</span>
            <span class="tooltip__value">{{ h.trial.rank }}</span>
          </div>
          <div class="tooltip__row">
            <span class="tooltip__name">{{ metric() }}</span>
            <span class="tooltip__value">{{ formatValue(h.trial.metric, 4) }}</span>
          </div>
          @for (p of entries(h.trial); track p[0]) {
            <div class="tooltip__row">
              <span class="tooltip__name">{{ p[0] }}</span>
              <span class="tooltip__value">{{ p[1] }}</span>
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
                <th scope="col">Rank</th>
                <th scope="col">{{ metric() }}</th>
                <!-- Ray's training_iteration: how many times the trial reported, not epochs. -->
                <th scope="col">Iterations</th>
                @for (p of parameters(); track p) {
                  <th scope="col">{{ p }}</th>
                }
              </tr>
            </thead>
            <tbody>
              @for (t of trials(); track t.trial_id) {
                <tr>
                  <td class="num">{{ t.rank }}</td>
                  <td class="num">{{ formatValue(t.metric, 4) }}</td>
                  <td class="num">{{ t.iterations ?? '—' }}</td>
                  @for (p of parameters(); track p) {
                    <td class="num">{{ display(t.params[p]) }}</td>
                  }
                </tr>
              }
            </tbody>
          </table>
        </div>
      </details>
    </figure>
  `,
  styleUrl: './chart.scss',
  styles: `
    .trial-stem {
      stroke: var(--border-strong);
      stroke-width: 1;
    }
  `,
})
export class TrialsChart {
  private readonly host = inject(ElementRef<HTMLElement>);

  readonly trials = input.required<HpoptTrial[]>();
  readonly metric = input.required<string>();
  readonly parameters = input.required<string[]>();

  protected readonly m = M;
  protected readonly width = WIDTH;
  protected readonly row = ROW;
  protected readonly dot = DOT;
  protected readonly formatTick = formatTick;
  protected readonly formatValue = formatValue;
  protected readonly hovered = signal<Dot | null>(null);
  protected readonly tooltipLeft = signal(0);
  protected readonly tooltipTop = signal(0);

  protected readonly height = computed(() =>
    Math.max(MIN_HEIGHT, M.top + M.bottom + this.trials().length * ROW),
  );

  protected readonly best = computed(() => {
    const values = this.trials().map((t) => t.metric);
    return values.length ? Math.min(...values) : null;
  });

  private readonly xDomain = computed<[number, number]>(() =>
    paddedExtent(
      this.trials().map((t) => t.metric),
      0.12,
    ),
  );

  protected readonly xSpan = computed(() => this.xDomain()[1] - this.xDomain()[0]);
  protected readonly x = computed(() => linearScale(this.xDomain(), [M.left, WIDTH - M.right]));
  protected readonly xTicks = computed(() => ticks(this.xDomain()[0], this.xDomain()[1], 5));

  protected readonly dots = computed<Dot[]>(() => {
    const x = this.x();
    return this.trials().map((trial, i) => ({
      trial,
      cx: x(trial.metric),
      cy: M.top + ROW / 2 + i * ROW,
    }));
  });

  protected entries(trial: HpoptTrial): [string, string][] {
    return this.parameters().map((p) => [p, this.display(trial.params[p])]);
  }

  protected display(value: string | number | boolean | null | undefined): string {
    if (value === null || value === undefined) {
      return '—';
    }
    return typeof value === 'number' ? formatValue(value, 4) : String(value);
  }

  protected onEnter(dot: Dot, event: PointerEvent): void {
    this.hovered.set(dot);
    const hostRect = (this.host.nativeElement as HTMLElement).getBoundingClientRect();
    this.tooltipLeft.set(Math.min(event.clientX - hostRect.left + 14, hostRect.width - 190));
    this.tooltipTop.set(event.clientY - hostRect.top + 14);
  }
}
