import { HttpClient, HttpErrorResponse } from '@angular/common/http';
import { Injectable, inject } from '@angular/core';
import { Observable, throwError } from 'rxjs';
import { catchError } from 'rxjs/operators';

import {
  Attachment,
  AttachmentKind,
  Dataset,
  DatasetDetail,
  HpoptRequest,
  HpoptResults,
  Job,
  JobKind,
  JobLog,
  Meta,
  ModelRecord,
  PredictRequest,
  Stats,
  TablePreview,
  TrainRequest,
  TrainingResults,
} from './api.types';

/** FastAPI reports problems as `{"detail": ...}`; turn that into one readable sentence. */
export function apiErrorMessage(error: unknown): string {
  if (!(error instanceof HttpErrorResponse)) {
    return 'Unexpected error';
  }
  if (error.status === 0) {
    return 'Cannot reach the Chemprop UI server';
  }
  const detail = error.error?.detail;
  if (typeof detail === 'string') {
    return detail;
  }
  if (Array.isArray(detail)) {
    // pydantic validation errors
    return detail
      .map((d: { loc?: (string | number)[]; msg?: string }) => {
        const field = (d.loc ?? []).filter((p) => p !== 'body').join('.');
        return field ? `${field}: ${d.msg}` : (d.msg ?? '');
      })
      .filter(Boolean)
      .join('; ');
  }
  return error.statusText || `Request failed (${error.status})`;
}

@Injectable({ providedIn: 'root' })
export class ApiService {
  private readonly http = inject(HttpClient);
  private readonly base = '/api';

  private wrap<T>(source: Observable<T>): Observable<T> {
    return source.pipe(catchError((e) => throwError(() => new Error(apiErrorMessage(e)))));
  }

  // auth
  authStatus() {
    return this.wrap(
      this.http.get<{ auth_required: boolean; authenticated: boolean }>(`${this.base}/auth/status`),
    );
  }

  login(token: string) {
    return this.wrap(this.http.post<{ ok: boolean }>(`${this.base}/auth/login`, { token }));
  }

  logout() {
    return this.wrap(this.http.post<{ ok: boolean }>(`${this.base}/auth/logout`, {}));
  }

  // meta
  meta() {
    return this.wrap(this.http.get<Meta>(`${this.base}/meta`));
  }

  stats() {
    return this.wrap(this.http.get<Stats>(`${this.base}/stats`));
  }

  // datasets
  datasets() {
    return this.wrap(this.http.get<Dataset[]>(`${this.base}/datasets`));
  }

  dataset(id: string) {
    return this.wrap(this.http.get<DatasetDetail>(`${this.base}/datasets/${id}`));
  }

  uploadDataset(file: File, name: string) {
    const body = new FormData();
    body.append('file', file, file.name);
    body.append('name', name);
    return this.wrap(this.http.post<Dataset>(`${this.base}/datasets`, body));
  }

  deleteDataset(id: string) {
    return this.wrap(this.http.delete<void>(`${this.base}/datasets/${id}`));
  }

  // descriptor and feature files attached to a dataset
  attachments(datasetId: string) {
    return this.wrap(
      this.http.get<Attachment[]>(`${this.base}/datasets/${datasetId}/attachments`),
    );
  }

  uploadAttachment(datasetId: string, file: File, kind: AttachmentKind) {
    const body = new FormData();
    body.append('file', file, file.name);
    body.append('kind', kind);
    return this.wrap(
      this.http.post<Attachment>(`${this.base}/datasets/${datasetId}/attachments`, body),
    );
  }

  deleteAttachment(id: string) {
    return this.wrap(this.http.delete<void>(`${this.base}/attachments/${id}`));
  }

  // models
  models() {
    return this.wrap(this.http.get<ModelRecord[]>(`${this.base}/models`));
  }

  uploadModel(file: File, fields: { name: string; task_type: string; smiles_columns: string[]; target_columns: string[] }) {
    const body = new FormData();
    body.append('file', file, file.name);
    body.append('name', fields.name);
    body.append('task_type', fields.task_type);
    body.append('smiles_columns', JSON.stringify(fields.smiles_columns));
    body.append('target_columns', JSON.stringify(fields.target_columns));
    return this.wrap(this.http.post<ModelRecord>(`${this.base}/models`, body));
  }

  deleteModel(id: string) {
    return this.wrap(this.http.delete<void>(`${this.base}/models/${id}`));
  }

  // jobs
  jobs(kind?: JobKind) {
    const url = kind ? `${this.base}/jobs?kind=${kind}` : `${this.base}/jobs`;
    return this.wrap(this.http.get<Job[]>(url));
  }

  job(id: string) {
    return this.wrap(this.http.get<Job>(`${this.base}/jobs/${id}`));
  }

  jobLog(id: string, tail = 400) {
    return this.wrap(this.http.get<JobLog>(`${this.base}/jobs/${id}/log?tail=${tail}`));
  }

  cancelJob(id: string) {
    return this.wrap(this.http.post<Job>(`${this.base}/jobs/${id}/cancel`, {}));
  }

  deleteJob(id: string) {
    return this.wrap(this.http.delete<void>(`${this.base}/jobs/${id}`));
  }

  trainingResults(id: string) {
    return this.wrap(this.http.get<TrainingResults>(`${this.base}/jobs/${id}/results`));
  }

  hpoptResults(id: string) {
    return this.wrap(this.http.get<HpoptResults>(`${this.base}/jobs/${id}/hpopt`));
  }

  predictions(id: string) {
    return this.wrap(
      this.http.get<TablePreview & { n_rows: number }>(`${this.base}/jobs/${id}/predictions`),
    );
  }

  predictionsDownloadUrl(id: string) {
    return `${this.base}/jobs/${id}/predictions?download=true`;
  }

  // submission
  submitTrain(req: TrainRequest) {
    return this.wrap(this.http.post<Job>(`${this.base}/train`, req));
  }

  submitPredict(req: PredictRequest) {
    return this.wrap(this.http.post<Job>(`${this.base}/predict`, req));
  }

  submitHpopt(req: HpoptRequest) {
    return this.wrap(this.http.post<Job>(`${this.base}/hpopt`, req));
  }

  /** Build the command without queueing anything, so the preview is the real command line. */
  previewTrain(req: TrainRequest) {
    return this.wrap(this.http.post<{ argv: string[] }>(`${this.base}/train?dry_run=true`, req));
  }

  previewPredict(req: PredictRequest) {
    return this.wrap(this.http.post<{ argv: string[] }>(`${this.base}/predict?dry_run=true`, req));
  }

  previewHpopt(req: HpoptRequest) {
    return this.wrap(this.http.post<{ argv: string[] }>(`${this.base}/hpopt?dry_run=true`, req));
  }
}
