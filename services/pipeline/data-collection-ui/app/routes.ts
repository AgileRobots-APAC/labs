import { index, prefix, route, type RouteConfig } from '@react-router/dev/routes'

export default [
  index('routes/index.tsx'),
  route('/collect', 'routes/data-collection/index.tsx'),
  route('/inference', 'routes/inference/index.tsx'),
  route('/training', 'routes/training/index.tsx', [
    index('routes/training/overview.tsx'),
    route('new', 'routes/training/new.tsx'),
    route('jobs/:job_id', 'routes/training/job.tsx'),
    route('artifacts', 'routes/training/artifacts.tsx'),
  ]),
  route('/episodes', 'routes/episodes/index.tsx', [route(':episode_id', 'routes/episodes/episode/index.tsx')]),
  ...prefix('/api', [
    route('annotations', 'routes/api/annotations.ts'),
    route('episode', 'routes/api/episode.ts'),
    route('teleop', 'routes/api/teleop.ts'),
    route('follower-reset', 'routes/api/follower-reset.ts'),
    route('record-start', 'routes/api/record-start.ts'),
    route('record-stop', 'routes/api/record-stop.ts'),
    route('review', 'routes/api/review.ts'),
    route('task', 'routes/api/task.ts'),
    ...prefix('inference', [
      route('load', 'routes/api/inference/load.ts'),
      route('control', 'routes/api/inference/control.ts'),
      route('instruction', 'routes/api/inference/instruction.ts'),
    ]),
    ...prefix('training', [
      route('submit', 'routes/api/training/submit.ts'),
      route('job', 'routes/api/training/job.ts'),
      route('model', 'routes/api/training/model.ts'),
      route('datasets', 'routes/api/training/datasets.ts'),
      route('stream', 'routes/api/training/stream.ts'),
    ]),
  ]),
] satisfies RouteConfig
