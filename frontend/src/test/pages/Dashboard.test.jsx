
import {
  beforeEach,
  describe,
  expect,
  it,
  vi,
} from 'vitest'

import {
  act,
  render,
  screen,
  waitFor,
  within,
} from '@testing-library/react'

import userEvent from '@testing-library/user-event'

import Dashboard from '../../pages/Dashboard'

import {
  trainBisectApi,
  getErrorMessage,
} from '../../api/client'

vi.mock('../../api/client', async (importOriginal) => ({
  ...await importOriginal(),
  trainBisectApi: {
    getHealth: vi.fn(),
    getDashboard: vi.fn(),
    getRun: vi.fn(),
    getStatus: vi.fn(),
    getMetrics: vi.fn(),
    getAnomalies: vi.fn(),
    getReport: vi.fn(),
    compareRuns: vi.fn(),
    bisect: vi.fn(),
  },

  getErrorMessage: vi.fn(),
}))

vi.mock('../../components/TrainingChart', () => ({
  default: ({ metrics, anomalies }) => (
    <section data-testid="training-chart">
      <span>Chart metrics: {metrics.length}</span>
      <span>Chart anomalies: {anomalies.length}</span>
    </section>
  ),
}))

const primaryRun = {
  run_id: 'bisection_demo',
  has_metrics: true,
  has_anomalies: true,
  has_report: true,
  checkpoint_count: 5,
}

const secondaryRun = {
  run_id: 'fault_injection',
  has_metrics: true,
  has_anomalies: false,
  has_report: false,
  checkpoint_count: 2,
}

const dashboardData = {
  summary: {
    total_runs: 2,
    runs_with_metrics: 2,
    runs_with_anomalies: 1,
    runs_with_reports: 1,
    total_checkpoints: 7,
  },

  runs: [
    primaryRun,
    secondaryRun,
  ],

  supported_experiments: [
    'bisection_demo',
    'fault_injection',
  ],
}

const metrics = [
  {
    run_id: 'bisection_demo',
    step: 1,
    loss: 0.8,
  },
  {
    run_id: 'bisection_demo',
    step: 100,
    loss: 0.3,
  },
]

const anomalies = [
  {
    step: 73,
    anomaly_type: 'non_finite_loss',
    severity: 'critical',
    affected_target: 'loss',
    observed_value: null,
  },
]

const report = {
  first_failing_step: 73,
  last_healthy_step: 72,
}

function deferred() {
  let resolve
  let reject

  const promise = new Promise((res, rej) => {
    resolve = res
    reject = rej
  })

  return { promise, resolve, reject }
}

async function waitForRun() {
  return screen.findByRole('heading', {
    name: 'Selected Run Information',
  })
}

function expectSummary(title, value) {
  const card = screen
    .getByText(title)
    .closest('.metric-card')

  expect(
    within(card).getByRole('heading')
  ).toHaveTextContent(String(value))
}

function expectRunInfo(label, value) {
  const section = screen
    .getByRole('heading', {
      name: 'Selected Run Information',
    })
    .closest('section')

  const item = within(section)
    .getByText(label)
    .parentElement

  expect(
    item.querySelector('strong')
  ).toHaveTextContent(String(value))
}

it('enables replay when a newly launched run publishes metrics and checkpoints', async () => {
  const runId = 'dashboard-new'
  const pending = { run_id: runId, has_metrics: false, has_anomalies: false, has_report: false, checkpoint_count: 0 }
  trainBisectApi.getDashboard.mockResolvedValue({ ...dashboardData, runs: [pending] })
  trainBisectApi.getRun.mockResolvedValue({ ...pending, has_metrics: true, checkpoint_count: 2 })
  trainBisectApi.getStatus.mockResolvedValue({ phase: 'stopped', experiment_id: 'digit-mlp', checkpoint_count: 2 })
  trainBisectApi.getMetrics.mockResolvedValue([{ run_id: runId, step: 6, loss: 1 }])

  render(<Dashboard />)
  const replay = await screen.findByRole('button', { name: 'Run Bisection' })
  expect(replay).toBeEnabled()
})

beforeEach(() => {
  Object.values(trainBisectApi).forEach((mock) => {
    mock.mockReset()
  })

  getErrorMessage.mockReset()

  getErrorMessage.mockImplementation(
    (error) => error.message
  )

  trainBisectApi.getHealth.mockResolvedValue({
    status: 'healthy',
    service: 'TrainBisect',
  })

  trainBisectApi.getDashboard.mockResolvedValue(
    dashboardData
  )

  trainBisectApi.getMetrics.mockImplementation(
    async (runId) => {
      if (runId === 'fault_injection') {
        return [
          {
            run_id: 'fault_injection',
            step: 20,
            loss: 0.5,
          },
        ]
      }

      return metrics
    }
  )

  trainBisectApi.getAnomalies.mockResolvedValue(
    anomalies
  )

  trainBisectApi.getReport.mockResolvedValue(report)
})

it('compares the selected run with another saved run', async () => {
  const user = userEvent.setup()
  trainBisectApi.compareRuns.mockResolvedValue({
    left: {
      run_id: primaryRun.run_id, first_failing_step: 73, replay_strategy: 'sequential',
      latest_global_gradient_norm: 5.0, latest_learning_rates: [0.002, null],
    },
    right: { run_id: secondaryRun.run_id, first_failing_step: null, recorded_steps: 20 },
  })
  render(<Dashboard />)
  await waitForRun()

  await user.click(screen.getByText('Compare training runs'))
  await user.selectOptions(screen.getByLabelText('Compare with'), secondaryRun.run_id)
  await user.click(screen.getByRole('button', { name: 'Compare' }))

  const table = await screen.findByRole('table', { name: 'Run comparison' })
  expect(trainBisectApi.compareRuns).toHaveBeenCalledWith(primaryRun.run_id, secondaryRun.run_id)
  expect(within(table).getByRole('columnheader', { name: secondaryRun.run_id })).toBeVisible()
  expect(within(table).getByRole('row', { name: /First verified failing step/ })).toHaveTextContent('73')
  expect(within(table).getByRole('row', { name: /Latest global gradient norm/ })).toHaveTextContent('5')
  expect(within(table).getByRole('row', { name: /Latest learning rates/ })).toHaveTextContent('Group 1 0.002, Group 2 N/A')
})

// --------------------------------------------------
// Dashboard initialization
// --------------------------------------------------

describe('Dashboard initialization', () => {
  it('renders the application heading', async () => {
    render(<Dashboard />)

    expect(
      screen.getByRole('heading', {
        name: 'TrainBisect',
      })
    ).toBeInTheDocument()

    await waitForRun()
  })

  it('renders the dashboard overview heading', async () => {
    render(<Dashboard />)

    expect(
      screen.getByRole('heading', {
        name: 'Dashboard Overview',
      })
    ).toBeInTheDocument()

    await waitForRun()
  })

  it('displays initial loading state', async () => {
    const request = deferred()

    trainBisectApi.getHealth.mockReturnValue(
      request.promise
    )

    render(<Dashboard />)

    expect(screen.getByRole('status')).toHaveTextContent(
      'Loading TrainBisect data...'
    )

    expect(
      screen.getByRole('button', {
        name: 'Refresh',
      })
    ).toBeDisabled()

    await act(async () => {
      request.resolve({ status: 'healthy' })
    })

    await waitForRun()
  })

  it('checks backend health before loading dashboard data', async () => {
    const request = deferred()

    trainBisectApi.getHealth.mockReturnValue(
      request.promise
    )

    render(<Dashboard />)

    expect(
      trainBisectApi.getHealth
    ).toHaveBeenCalledTimes(1)

    expect(
      trainBisectApi.getDashboard
    ).not.toHaveBeenCalled()

    await act(async () => {
      request.resolve({ status: 'healthy' })
    })

    await waitForRun()

    expect(
      trainBisectApi.getDashboard
    ).toHaveBeenCalledTimes(1)
  })

  it('displays a healthy backend connection', async () => {
    render(<Dashboard />)

    expect(
      await screen.findByText('Backend Connected')
    ).toBeInTheDocument()

    await waitForRun()
  })

  it('displays a nonhealthy backend status', async () => {
    trainBisectApi.getHealth.mockResolvedValue({
      status: 'unhealthy',
    })

    render(<Dashboard />)

    await waitForRun()

    expect(
      screen.getByText('Backend Disconnected')
    ).toBeInTheDocument()
  })

  it('renders all dashboard summary values', async () => {
    render(<Dashboard />)

    await waitForRun()

    expectSummary('Total Training Runs', 2)
    expectSummary('Runs with Metrics', 2)
    expectSummary('Runs with Anomaly Artifacts', 1)
    expectSummary('Diagnostic Reports', 1)
    expectSummary('Total Checkpoints', 7)
  })

  it('renders supported experiments', async () => {
    render(<Dashboard />)

    await waitForRun()

    const section = screen
      .getByRole('heading', {
        name: 'Supported Experiments',
      })
      .closest('section')

    expect(
      within(section).getByText('bisection_demo')
    ).toBeInTheDocument()

    expect(
      within(section).getByText('fault_injection')
    ).toBeInTheDocument()
  })

  it('handles a dashboard without runs or experiments', async () => {
    trainBisectApi.getDashboard.mockResolvedValue({
      summary: {
        total_runs: 0,
        runs_with_metrics: 0,
        runs_with_anomalies: 0,
        runs_with_reports: 0,
        total_checkpoints: 0,
      },
      runs: [],
      supported_experiments: [],
    })

    render(<Dashboard />)

    expect(
      await screen.findByText(/No training runs are available/)
    ).toBeInTheDocument()

    expect(
      screen.getByText('No registered experiments.')
    ).toBeInTheDocument()

    expect(
      trainBisectApi.getMetrics
    ).not.toHaveBeenCalled()
  })
})

// --------------------------------------------------
// Run selection and artifact loading
// --------------------------------------------------

describe('Dashboard artifact loading', () => {
  it('automatically selects the first available run', async () => {
    render(<Dashboard />)

    await waitForRun()

    expect(
      screen.getByLabelText('Select a training run')
    ).toHaveValue('bisection_demo')
  })

  it('requests all available artifacts', async () => {
    render(<Dashboard />)

    await waitForRun()

    expect(
      trainBisectApi.getMetrics
    ).toHaveBeenCalledWith('bisection_demo')

    expect(
      trainBisectApi.getAnomalies
    ).toHaveBeenCalledWith('bisection_demo')

    expect(
      trainBisectApi.getReport
    ).toHaveBeenCalledWith('bisection_demo')
  })

  it('displays the run loading state', async () => {
    const request = deferred()

    trainBisectApi.getMetrics.mockReturnValue(
      request.promise
    )

    render(<Dashboard />)

    expect(
      await screen.findByText('Loading run: bisection_demo')
    ).toBeInTheDocument()

    await act(async () => {
      request.resolve(metrics)
    })

    await waitForRun()
  })

  it('renders selected run information', async () => {
    render(<Dashboard />)

    await waitForRun()

    expectRunInfo('Run ID', 'bisection_demo')
    expectRunInfo('Experiment', 'bisection_demo')
    expectRunInfo('Recorded Steps', 2)
    expectRunInfo('Maximum Step', 100)
    expectRunInfo('Recorded Anomalies', 1)
    expectRunInfo('Checkpoints', 5)
  })

  it('passes artifact data to the training chart', async () => {
    render(<Dashboard />)

    await waitForRun()

    expect(
      screen.getByTestId('training-chart')
    ).toHaveTextContent('Chart metrics: 2')

    expect(
      screen.getByTestId('training-chart')
    ).toHaveTextContent('Chart anomalies: 1')
  })

  it('renders anomaly and diagnostic components', async () => {
    render(<Dashboard />)

    await waitForRun()

    expect(
      screen.getByText('Non Finite Loss')
    ).toBeInTheDocument()

    expect(
      screen.getByRole('button', {
        name: 'Export JSON',
      })
    ).toBeInTheDocument()
  })

  it('loads another run when selection changes', async () => {
    const user = userEvent.setup()

    render(<Dashboard />)

    await waitForRun()

    await user.selectOptions(
      screen.getByLabelText('Select a training run'),
      'fault_injection'
    )

    await waitForRun()

    expectRunInfo('Run ID', 'fault_injection')
    expectRunInfo('Maximum Step', 20)

    expect(
      trainBisectApi.getMetrics
    ).toHaveBeenCalledWith('fault_injection')
  })

  it('does not request unavailable artifacts', async () => {
    const user = userEvent.setup()

    render(<Dashboard />)

    await waitForRun()

    await user.selectOptions(
      screen.getByLabelText('Select a training run'),
      'fault_injection'
    )

    await waitForRun()

    expect(
      trainBisectApi.getAnomalies
    ).toHaveBeenCalledTimes(1)

    expect(
      trainBisectApi.getReport
    ).toHaveBeenCalledTimes(1)

    expectRunInfo('Recorded Anomalies', 'Unavailable')

    expect(
      screen.getByText('No diagnostic report available.')
    ).toBeInTheDocument()
  })

  it('hides run details when selection is cleared', async () => {
    const user = userEvent.setup()

    render(<Dashboard />)

    await waitForRun()

    await user.selectOptions(
      screen.getByLabelText('Select a training run'),
      ''
    )

    expect(
      screen.queryByRole('heading', {
        name: 'Selected Run Information',
      })
    ).not.toBeInTheDocument()
  })

  it('handles a run without metrics', async () => {
    trainBisectApi.getDashboard.mockResolvedValue({
      ...dashboardData,
      runs: [
        {
          ...primaryRun,
          has_metrics: false,
        },
      ],
    })

    render(<Dashboard />)

    await waitForRun()

    expect(
      trainBisectApi.getMetrics
    ).not.toHaveBeenCalled()

    expectRunInfo('Experiment', 'Unknown')
    expectRunInfo('Maximum Step', 0)
  })
})

// --------------------------------------------------
// Replay eligibility
// --------------------------------------------------

describe('Dashboard replay eligibility', () => {
  it('enables replay for a supported experiment', async () => {
    render(<Dashboard />)

    await waitForRun()

    expect(
      screen.getByRole('button', {
        name: 'Run Bisection',
      })
    ).toBeEnabled()

    expect(
      screen.getByLabelText('End Step')
    ).toHaveValue(100)
  })

  it('prevents replay for an unsupported experiment', async () => {
    trainBisectApi.getDashboard.mockResolvedValue({
      ...dashboardData,
      supported_experiments: [],
    })

    render(<Dashboard />)

    await waitForRun()

    expect(
      screen.getByText(/Replay prerequisites are unavailable/)
    ).toBeInTheDocument()
  })

  it('prevents replay for inconsistent experiment identifiers', async () => {
    trainBisectApi.getMetrics.mockResolvedValue([
      ...metrics,
      {
        run_id: 'different_experiment',
        step: 101,
        loss: 0.5,
      },
    ])

    render(<Dashboard />)

    await waitForRun()

    expect(
      screen.queryByRole('button', {
        name: 'Run Bisection',
      })
    ).not.toBeInTheDocument()
  })

  it('prevents replay without a valid experiment identifier', async () => {
    trainBisectApi.getMetrics.mockResolvedValue([
      { step: 10, loss: 0.5 },
    ])

    render(<Dashboard />)

    await waitForRun()

    expectRunInfo('Experiment', 'Unknown')

    expect(
      screen.getByText(/Replay prerequisites are unavailable/)
    ).toBeInTheDocument()
  })

  it('executes bisection through the dashboard', async () => {
    const user = userEvent.setup()

    trainBisectApi.bisect.mockResolvedValue({
      failure_found: true,
      first_failing_step: 73,
      last_healthy_step: 72,
      iterations: 7,
      replay_count: 9,
      replayed_steps: 22,
    })

    render(<Dashboard />)

    await waitForRun()

    await user.click(
      screen.getByRole('button', {
        name: 'Run Bisection',
      })
    )

    expect(
      await screen.findByText('Training Failure Localized')
    ).toBeInTheDocument()

    expect(
      trainBisectApi.bisect
    ).toHaveBeenCalledWith(
      'bisection_demo',
      0,
      100
    )

    expect(
      screen.getByTitle('First failing step: 73')
    ).toBeInTheDocument()
  })
})

// --------------------------------------------------
// Error handling and recovery
// --------------------------------------------------

describe('Dashboard error handling', () => {
  it('handles backend health failures', async () => {
    trainBisectApi.getHealth.mockRejectedValue(
      new Error('Backend unavailable')
    )

    render(<Dashboard />)

    expect(
      await screen.findByRole('alert')
    ).toHaveTextContent('Backend unavailable')

    expect(
      trainBisectApi.getDashboard
    ).not.toHaveBeenCalled()
  })

  it('handles dashboard request failures', async () => {
    trainBisectApi.getDashboard.mockRejectedValue(
      new Error('Dashboard request failed')
    )

    render(<Dashboard />)

    expect(
      await screen.findByRole('alert')
    ).toHaveTextContent('Dashboard request failed')
  })

  it('recovers from a dashboard failure using Retry', async () => {
    const user = userEvent.setup()

    trainBisectApi.getDashboard.mockRejectedValueOnce(
      new Error('Temporary failure')
    )

    render(<Dashboard />)

    expect(
      await screen.findByRole('alert')
    ).toHaveTextContent('Temporary failure')

    await user.click(
      screen.getByRole('button', {
        name: 'Retry',
      })
    )

    await waitForRun()

    expect(
      screen.queryByRole('alert')
    ).not.toBeInTheDocument()

    expect(
      trainBisectApi.getDashboard
    ).toHaveBeenCalledTimes(2)
  })

  it('handles partial metrics failures', async () => {
    trainBisectApi.getMetrics.mockRejectedValue(
      new Error('Metrics unavailable')
    )

    render(<Dashboard />)

    await waitForRun()

    expect(screen.getByRole('alert')).toHaveTextContent(
      'Metrics: Metrics unavailable'
    )

    expectRunInfo('Recorded Steps', 0)

    expect(
      screen.getByText('Non Finite Loss')
    ).toBeInTheDocument()
  })

  it('handles partial anomaly failures', async () => {
    trainBisectApi.getAnomalies.mockRejectedValue(
      new Error('Anomaly request failed')
    )

    render(<Dashboard />)

    await waitForRun()

    expect(screen.getByRole('alert')).toHaveTextContent(
      'Anomalies: Anomaly request failed'
    )

    expectRunInfo('Recorded Anomalies', 'Unavailable')

    expectRunInfo('Recorded Steps', 2)
  })

  it('handles partial diagnostic report failures', async () => {
    trainBisectApi.getReport.mockRejectedValue(
      new Error('Report unavailable')
    )

    render(<Dashboard />)

    await waitForRun()

    expect(screen.getByRole('alert')).toHaveTextContent(
      'Diagnostic report: Report unavailable'
    )

    expect(
      screen.getByText('No diagnostic report available.')
    ).toBeInTheDocument()
  })

  it('combines multiple artifact errors', async () => {
    trainBisectApi.getMetrics.mockRejectedValue(
      new Error('Metrics failed')
    )

    trainBisectApi.getAnomalies.mockRejectedValue(
      new Error('Anomalies failed')
    )

    trainBisectApi.getReport.mockRejectedValue(
      new Error('Report failed')
    )

    render(<Dashboard />)

    await waitForRun()

    const alert = screen.getByRole('alert')

    expect(alert).toHaveTextContent('Metrics: Metrics failed')

    expect(alert).toHaveTextContent(
      'Anomalies: Anomalies failed'
    )

    expect(alert).toHaveTextContent(
      'Diagnostic report: Report failed'
    )
  })

  it('retries failed artifact requests', async () => {
    const user = userEvent.setup()

    trainBisectApi.getMetrics.mockRejectedValueOnce(
      new Error('Temporary metrics failure')
    )

    render(<Dashboard />)

    await waitForRun()

    await user.click(
      screen.getByRole('button', {
        name: 'Retry',
      })
    )

    await waitForRun()

    expectRunInfo('Recorded Steps', 2)

    expect(
      screen.queryByRole('alert')
    ).not.toBeInTheDocument()

    expect(
      trainBisectApi.getMetrics
    ).toHaveBeenCalledTimes(2)
  })
})

// --------------------------------------------------
// Refresh and asynchronous state management
// --------------------------------------------------

describe('Dashboard refresh and asynchronous state', () => {
  it('refreshes dashboard information', async () => {
    const user = userEvent.setup()

    render(<Dashboard />)

    await waitForRun()

    await user.click(
      screen.getByRole('button', {
        name: 'Refresh',
      })
    )

    await waitForRun()

    expect(
      trainBisectApi.getHealth
    ).toHaveBeenCalledTimes(2)

    expect(
      trainBisectApi.getDashboard
    ).toHaveBeenCalledTimes(2)
  })

  it('preserves the selected run after refresh', async () => {
    const user = userEvent.setup()

    render(<Dashboard />)

    await waitForRun()

    await user.selectOptions(
      screen.getByLabelText('Select a training run'),
      'fault_injection'
    )

    await waitForRun()

    await user.click(
      screen.getByRole('button', {
        name: 'Refresh',
      })
    )

    await waitForRun()

    expect(
      screen.getByLabelText('Select a training run')
    ).toHaveValue('fault_injection')
  })

  it('selects the first remaining run when selection disappears', async () => {
    const user = userEvent.setup()

    render(<Dashboard />)

    await waitForRun()

    trainBisectApi.getDashboard.mockResolvedValue({
      ...dashboardData,
      runs: [secondaryRun],
    })

    await user.click(
      screen.getByRole('button', {
        name: 'Refresh',
      })
    )

    await waitForRun()

    expect(
      screen.getByLabelText('Select a training run')
    ).toHaveValue('fault_injection')
  })

  it('ignores stale artifacts after switching runs', async () => {
    const user = userEvent.setup()
    const oldRequest = deferred()

    trainBisectApi.getMetrics.mockReturnValueOnce(
      oldRequest.promise
    )

    render(<Dashboard />)

    await screen.findByText('Loading run: bisection_demo')

    await user.selectOptions(
      screen.getByLabelText('Select a training run'),
      'fault_injection'
    )

    await waitForRun()

    expectRunInfo('Maximum Step', 20)

    await act(async () => {
      oldRequest.resolve(metrics)
    })

    expectRunInfo('Run ID', 'fault_injection')
    expectRunInfo('Maximum Step', 20)
  })

  it('ignores health responses after unmounting', async () => {
    const request = deferred()

    trainBisectApi.getHealth.mockReturnValue(
      request.promise
    )

    const { unmount } = render(<Dashboard />)

    unmount()

    await act(async () => {
      request.resolve({ status: 'healthy' })
    })

    expect(
      trainBisectApi.getDashboard
    ).not.toHaveBeenCalled()
  })

  it('ignores dashboard responses after unmounting', async () => {
    const request = deferred()

    trainBisectApi.getDashboard.mockReturnValue(
      request.promise
    )

    const { unmount } = render(<Dashboard />)

    await waitFor(() => {
      expect(
        trainBisectApi.getDashboard
      ).toHaveBeenCalled()
    })

    unmount()

    await act(async () => {
      request.resolve(dashboardData)
    })

    expect(
      trainBisectApi.getMetrics
    ).not.toHaveBeenCalled()
  })

  it('ignores rejected health requests after unmounting', async () => {
    const request = deferred()

    trainBisectApi.getHealth.mockReturnValue(
      request.promise
    )

    const { unmount } = render(<Dashboard />)

    unmount()

    await act(async () => {
      request.reject(new Error('Late request failure'))
    })

    expect(getErrorMessage).not.toHaveBeenCalled()
  })
})
