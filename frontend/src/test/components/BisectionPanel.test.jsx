
import {
  beforeEach,
  describe,
  expect,
  it,
  vi,
} from 'vitest'

import {
  act,
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from '@testing-library/react'

import userEvent from '@testing-library/user-event'

import BisectionPanel from '../../components/BisectionPanel'

import {
  trainBisectApi,
  getErrorMessage,
} from '../../api/client'

// --------------------------------------------------
// Mock external dependencies
// --------------------------------------------------

vi.mock('../../api/client', () => ({
  trainBisectApi: {
    bisect: vi.fn(),
  },

  getErrorMessage: vi.fn(),
}))

vi.mock('../../components/FailureTimeline', () => ({
  default: ({ result, startStep, endStep }) => (
    <div data-testid="failure-timeline">
      {`${startStep}-${endStep}: ${result.failure_found}`}
    </div>
  ),
}))

// --------------------------------------------------
// Test fixtures
// --------------------------------------------------

const run = {
  run_id: 'bisection_demo',
  has_metrics: true,
  has_anomalies: true,
  has_report: true,
  checkpoint_count: 5,
}

const failureResult = {
  failure_found: true,
  first_failing_step: 73,
  last_healthy_step: 72,
  iterations: 7,
  replay_count: 9,
  replayed_steps: 22,
}

const healthyResult = {
  failure_found: false,
  first_failing_step: null,
  last_healthy_step: 100,
  iterations: 0,
  replay_count: 2,
  replayed_steps: 100,
}

function renderPanel(overrides = {}) {
  const props = {
    run,
    maximumStep: 100,
    experimentSupported: true,
    ...overrides,
  }

  return render(<BisectionPanel {...props} />)
}

function submitInterval(start, end) {
  fireEvent.change(
    screen.getByLabelText('Start Step'),
    {
      target: { value: String(start) },
    }
  )

  fireEvent.change(
    screen.getByLabelText('End Step'),
    {
      target: { value: String(end) },
    }
  )

  fireEvent.submit(
    screen.getByLabelText('Start Step').closest('form')
  )
}

function expectMetric(title, value) {
  const card = screen
    .getByText(title)
    .closest('.metric-card')

  expect(
    within(card).getByRole('heading')
  ).toHaveTextContent(String(value))
}

beforeEach(() => {
  trainBisectApi.bisect.mockReset()

  getErrorMessage.mockReset()

  getErrorMessage.mockImplementation(
    (error) => error.message
  )
})

// --------------------------------------------------
// Rendering and replay prerequisites
// --------------------------------------------------

describe('BisectionPanel rendering', () => {
  it('renders the failure localization heading', () => {
    renderPanel()

    expect(
      screen.getByRole('heading', {
        name: 'Failure Localization',
      })
    ).toBeInTheDocument()
  })

  it('initializes the start step to zero', () => {
    renderPanel()

    expect(
      screen.getByLabelText('Start Step')
    ).toHaveValue(0)
  })

  it('initializes the end step to the maximum step', () => {
    renderPanel()

    expect(
      screen.getByLabelText('End Step')
    ).toHaveValue(100)
  })

  it('displays the maximum recorded step', () => {
    renderPanel()

    expect(
      screen.getByText(/Maximum recorded step: 100/)
    ).toBeInTheDocument()
  })

  it.each([
    [
      'missing metrics',
      { run: { ...run, has_metrics: false } },
    ],
    [
      'missing checkpoints',
      { run: { ...run, checkpoint_count: 0 } },
    ],
    [
      'unsupported experiment',
      { experimentSupported: false },
    ],
    [
      'zero maximum step',
      { maximumStep: 0 },
    ],
  ])('prevents replay for %s', (_, overrides) => {
    renderPanel(overrides)

    expect(
      screen.getByText(
        /Replay prerequisites are unavailable/
      )
    ).toBeInTheDocument()

    expect(
      screen.queryByRole('button', {
        name: 'Run Bisection',
      })
    ).not.toBeInTheDocument()

    expect(
      trainBisectApi.bisect
    ).not.toHaveBeenCalled()
  })
})

// --------------------------------------------------
// Training interval validation
// --------------------------------------------------

describe('BisectionPanel validation', () => {
  it.each([
    ['', 100],
    [0, ''],
    [1.5, 100],
    [0, 99.5],
  ])('rejects invalid integer interval %s to %s', (start, end) => {
    renderPanel()

    submitInterval(start, end)

    expect(screen.getByRole('alert')).toHaveTextContent(
      'Training steps must be integers.'
    )

    expect(
      trainBisectApi.bisect
    ).not.toHaveBeenCalled()
  })

  it.each([
    [-1, 100],
    [50, 50],
    [80, 40],
  ])('rejects invalid boundaries %s to %s', (start, end) => {
    renderPanel()

    submitInterval(start, end)

    expect(screen.getByRole('alert')).toHaveTextContent(
      'Expected 0 <= start step < end step.'
    )

    expect(
      trainBisectApi.bisect
    ).not.toHaveBeenCalled()
  })

  it('rejects an end step beyond the maximum', () => {
    renderPanel()

    submitInterval(0, 101)

    expect(screen.getByRole('alert')).toHaveTextContent(
      'End step cannot exceed 100.'
    )

    expect(
      trainBisectApi.bisect
    ).not.toHaveBeenCalled()
  })
})

// --------------------------------------------------
// Bisection execution
// --------------------------------------------------

describe('BisectionPanel execution', () => {
  it('executes bisection and displays failure results', async () => {
    const user = userEvent.setup()

    trainBisectApi.bisect.mockResolvedValue(
      failureResult
    )

    renderPanel()

    await user.click(
      screen.getByRole('button', {
        name: 'Run Bisection',
      })
    )

    expect(
      trainBisectApi.bisect
    ).toHaveBeenCalledWith(
      'bisection_demo',
      0,
      100
    )

    expect(
      await screen.findByText('Training Failure Localized')
    ).toBeInTheDocument()

    expectMetric('First Failing Step', 73)
    expectMetric('Last Healthy Step', 72)
    expectMetric('Bisection Iterations', 7)
    expectMetric('Replay Invocations', 9)
    expectMetric('Replayed Steps', 22)

    expect(
      screen.getByTestId('failure-timeline')
    ).toHaveTextContent('0-100: true')
  })

  it('displays a healthy training interval', async () => {
    trainBisectApi.bisect.mockResolvedValue(
      healthyResult
    )

    renderPanel()

    submitInterval(0, 100)

    expect(
      await screen.findByText('No Failure Found')
    ).toBeInTheDocument()

    expectMetric('First Failing Step', '—')
    expectMetric('Last Healthy Step', 100)

    expect(
      screen.getByTestId('failure-timeline')
    ).toHaveTextContent('0-100: false')
  })

  it('displays loading state and prevents duplicate submissions', async () => {
    let resolveRequest

    trainBisectApi.bisect.mockReturnValue(
      new Promise((resolve) => {
        resolveRequest = resolve
      })
    )

    renderPanel()

    submitInterval(10, 100)

    expect(screen.getByRole('status')).toHaveTextContent(
      'Replaying training and verifying the failure...'
    )

    expect(
      screen.getByLabelText('Start Step')
    ).toBeDisabled()

    expect(
      screen.getByLabelText('End Step')
    ).toBeDisabled()

    expect(
      screen.getByRole('button', {
        name: 'Running Bisection...',
      })
    ).toBeDisabled()

    fireEvent.submit(
      screen.getByLabelText('Start Step').closest('form')
    )

    expect(
      trainBisectApi.bisect
    ).toHaveBeenCalledTimes(1)

    expect(
      trainBisectApi.bisect
    ).toHaveBeenCalledWith(
      'bisection_demo',
      10,
      100
    )

    await act(async () => {
      resolveRequest(failureResult)
    })

    expect(
      await screen.findByText('Training Failure Localized')
    ).toBeInTheDocument()

    expect(
      screen.queryByRole('status')
    ).not.toBeInTheDocument()

    expect(
      screen.getByLabelText('Start Step')
    ).toBeEnabled()

    expect(
      screen.getByRole('button', {
        name: 'Run Bisection',
      })
    ).toBeEnabled()

    expect(
      screen.getByTestId('failure-timeline')
    ).toHaveTextContent('10-100: true')
  })

  it('handles API failures and allows another execution', async () => {
    const error = new Error('Replay execution failed')

    trainBisectApi.bisect.mockRejectedValueOnce(error)

    renderPanel()

    submitInterval(0, 100)

    expect(
      await screen.findByRole('alert')
    ).toHaveTextContent('Replay execution failed')

    expect(getErrorMessage).toHaveBeenCalledWith(error)

    expect(
      screen.queryByTestId('failure-timeline')
    ).not.toBeInTheDocument()

    await waitFor(() => {
      expect(
        screen.getByRole('button', {
          name: 'Run Bisection',
        })
      ).toBeEnabled()
    })

    trainBisectApi.bisect.mockResolvedValueOnce(
      failureResult
    )

    submitInterval(0, 100)

    expect(
      await screen.findByText('Training Failure Localized')
    ).toBeInTheDocument()

    expect(
      screen.queryByRole('alert')
    ).not.toBeInTheDocument()

    expect(
      trainBisectApi.bisect
    ).toHaveBeenCalledTimes(2)
  })
})
