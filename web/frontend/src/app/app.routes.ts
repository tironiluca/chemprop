import { Routes } from '@angular/router';

export const routes: Routes = [
  { path: '', pathMatch: 'full', redirectTo: 'dashboard' },
  {
    path: 'dashboard',
    title: 'Overview · Chemprop',
    loadComponent: () => import('./pages/dashboard/dashboard').then((m) => m.DashboardPage),
  },
  {
    path: 'datasets',
    title: 'Datasets · Chemprop',
    loadComponent: () => import('./pages/datasets/datasets').then((m) => m.DatasetsPage),
  },
  {
    path: 'datasets/:id',
    title: 'Dataset · Chemprop',
    loadComponent: () =>
      import('./pages/dataset-detail/dataset-detail').then((m) => m.DatasetDetailPage),
  },
  {
    path: 'train',
    title: 'Train · Chemprop',
    loadComponent: () => import('./pages/train/train').then((m) => m.TrainPage),
  },
  {
    path: 'models',
    title: 'Models · Chemprop',
    loadComponent: () => import('./pages/models/models').then((m) => m.ModelsPage),
  },
  {
    path: 'predict',
    title: 'Predict · Chemprop',
    loadComponent: () => import('./pages/predict/predict').then((m) => m.PredictPage),
  },
  {
    path: 'jobs',
    title: 'Runs · Chemprop',
    loadComponent: () => import('./pages/jobs/jobs').then((m) => m.JobsPage),
  },
  {
    path: 'jobs/:id',
    title: 'Run · Chemprop',
    loadComponent: () => import('./pages/job-detail/job-detail').then((m) => m.JobDetailPage),
  },
  { path: '**', redirectTo: 'dashboard' },
];
