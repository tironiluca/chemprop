export type JobKind = 'train' | 'predict' | 'hpopt';
export type JobStatus = 'queued' | 'running' | 'succeeded' | 'failed' | 'cancelled';

export interface Dataset {
  id: string;
  name: string;
  filename: string;
  n_rows: number;
  columns: string[];
  created_at: string;
}

export interface ColumnProfile {
  name: string;
  kind: 'numeric' | 'binary' | 'text';
  n_missing: number;
  n_unique: number;
  looks_like_smiles: boolean;
  example: string | null;
}

export interface TablePreview {
  columns: string[];
  rows: (string | number | null)[][];
}

export type AttachmentKind =
  | 'descriptors'
  | 'atom_features'
  | 'atom_descriptors'
  | 'bond_features'
  | 'bond_descriptors';

export interface Attachment {
  id: string;
  dataset_id: string;
  kind: AttachmentKind;
  filename: string;
  n_rows: number;
  n_features: number | null;
  created_at: string;
}

export interface DatasetDetail extends Dataset {
  preview: TablePreview;
  profile: ColumnProfile[];
  attachments: Attachment[];
}

/** Extra descriptors and features layered on top of the learned representation. */
export interface Featurization {
  molecule_featurizers: string[];
  descriptors_columns: string[];
  /** attachment kind -> attachment id */
  attachments: Partial<Record<AttachmentKind, string>>;
  no_descriptor_scaling: boolean;
  no_atom_feature_scaling: boolean;
  no_atom_descriptor_scaling: boolean;
  no_bond_feature_scaling: boolean;
  no_bond_descriptor_scaling: boolean;
}

export function emptyFeaturization(): Featurization {
  return {
    molecule_featurizers: [],
    descriptors_columns: [],
    attachments: {},
    no_descriptor_scaling: false,
    no_atom_feature_scaling: false,
    no_atom_descriptor_scaling: false,
    no_bond_feature_scaling: false,
    no_bond_descriptor_scaling: false,
  };
}

export function isFeaturized(f: Featurization): boolean {
  return (
    f.molecule_featurizers.length > 0 ||
    f.descriptors_columns.length > 0 ||
    Object.keys(f.attachments).length > 0
  );
}

export interface ModelRecord {
  id: string;
  name: string;
  source: 'trained' | 'uploaded' | 'hpopt';
  task_type: string | null;
  smiles_columns: string[];
  target_columns: string[];
  n_models: number;
  featurization: Featurization | null;
  test_metrics: Record<string, number> | null;
  train_job_id: string | null;
  created_at: string;
}

export interface Job {
  id: string;
  kind: JobKind;
  name: string;
  status: JobStatus;
  params: Record<string, unknown>;
  argv: string[];
  dataset_id: string | null;
  model_id: string | null;
  error: string | null;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
}

export interface JobLog {
  status: JobStatus;
  log: string;
  progress: { epoch: number | null };
}

export interface ParityPoint {
  observed: number;
  predicted: number;
  smiles: string;
}

export interface ParitySeries {
  target: string;
  n: number;
  points: ParityPoint[];
  residuals: { bins: number[]; counts: number[] };
}

export interface EpochPoint {
  epoch: number;
  train_loss_epoch?: number | null;
  val_loss?: number | null;
}

export interface TrainingResults {
  job: Job;
  task_type: string;
  metrics: Record<string, number>;
  n_models: number;
  series: ParitySeries[];
  curves: { model: string; epochs: EpochPoint[] }[];
}

export interface AttachmentKindInfo {
  kind: AttachmentKind;
  label: string;
  per_datapoint: boolean;
}

export interface Meta {
  chemprop_version: string;
  task_types: string[];
  metrics_by_task: Record<string, string[]>;
  uncertainty_by_task: Record<string, string[]>;
  split_types: string[];
  aggregations: string[];
  molecule_featurizers: string[];
  attachment_kinds: AttachmentKindInfo[];
  search_parameters: string[];
  search_algorithms: string[];
  trial_schedulers: string[];
  hpopt_available: boolean;
  hpopt_concurrency_cap: boolean;
  max_upload_mb: number;
  job_slots: number;
}

export interface Stats {
  datasets: number;
  models: number;
  running: number;
  queued: number;
  failed: number;
  succeeded: number;
}

export interface TrainRequest {
  name: string;
  dataset_id: string;
  smiles_columns: string[];
  target_columns: string[];
  task_type: string;
  message_hidden_dim: number;
  depth: number;
  ffn_hidden_dim: number;
  ffn_num_layers: number;
  dropout: number;
  aggregation: string;
  batch_norm: boolean;
  epochs: number;
  warmup_epochs: number;
  batch_size: number;
  init_lr: number;
  max_lr: number;
  final_lr: number;
  patience: number | null;
  ensemble_size: number;
  split_type: string;
  split_sizes: [number, number, number];
  data_seed: number;
  multiclass_num_classes: number;
  metrics: string[];
  num_workers: number;
  save_test_predictions: boolean;
  featurization: Featurization;
}

export interface HpoptRequest extends TrainRequest {
  search_parameter_keywords: string[];
  raytune_num_samples: number;
  raytune_search_algorithm: string;
  raytune_trial_scheduler: string;
  raytune_num_cpus: number | null;
  raytune_num_gpus: number | null;
  raytune_max_concurrent_trials: number | null;
  raytune_grace_period: number;
  raytune_reduction_factor: number;
  hyperopt_n_initial_points: number | null;
  hyperopt_random_state_seed: number | null;
}

export interface HpoptTrial {
  rank: number;
  trial_id: string;
  metric: number;
  iterations: number | null;
  seconds: number | null;
  params: Record<string, string | number | boolean | null>;
}

export interface HpoptResults {
  job: Job;
  model_id: string | null;
  n_requested: number | null;
  tracking_metric: string;
  n_trials: number;
  n_complete: number;
  searched_parameters: string[];
  best_config: Record<string, unknown>;
  trials: HpoptTrial[];
}

export interface PredictRequest {
  name: string;
  dataset_id: string;
  model_id: string;
  smiles_columns: string[];
  uncertainty_method: string;
  batch_size: number;
  num_workers: number;
  drop_extra_columns: boolean;
  featurization: Featurization;
}
