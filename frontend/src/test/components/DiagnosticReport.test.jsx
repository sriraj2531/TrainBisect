
import {
  afterEach,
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
} from '@testing-library/react'

import userEvent from '@testing-library/user-event'

import DiagnosticReport from '../../components/DiagnosticReport'

const report = {
  run_id: 'bisection_demo',
  first_failing_step: 73,
  last_healthy_step: 72,
  failure_found: true,
  details: {
    anomaly_type: 'non_finite_loss',
  },
}

function renderReport(overrides = {}) {
  return render(
    <DiagnosticReport
      report={report}
      runId="bisection_demo"
      {...overrides}
    />
  )
}

function mockDownload() {
  const createObjectURL = vi.fn(
    () => 'blob:trainbisect-report'
  )

  const revokeObjectURL = vi.fn()

  vi.stubGlobal(
    'URL',
    class extends URL {
      static createObjectURL = createObjectURL
      static revokeObjectURL = revokeObjectURL
    }
  )

  const anchors = []

  const click = vi
    .spyOn(HTMLAnchorElement.prototype, 'click')
    .mockImplementation(function () {
      anchors.push(this)
    })

  return {
    createObjectURL,
    revokeObjectURL,
    click,
    anchors,
  }
}

afterEach(() => {
  vi.clearAllTimers()
  vi.useRealTimers()
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})

describe('DiagnosticReport', () => {
  it('renders the verified window, milestones, actions, and ranked sample evidence', () => {
    renderReport({
      status: {
        investigation_stages: [{ stage: 'checkpoint_selected', step: 4 }],
        selected_checkpoint: 'checkpoint_000002.pt',
      },
      report: {
        detected_step: 4,
        localization_status: 'verified',
        localization: { last_healthy_step: 3, first_failing_step: 4 },
        investigation: { corrective_actions: ['Check the recorded target.'] },
        root_cause: {
          anomaly_type: 'non_finite_loss',
          ranked_samples: [{ rank: 1, sample_id: 33, suspicion_score: 50,
            loss: null, gradient_norm: null, explanation: 'Loss is non-finite.' }],
        },
      },
    })
    expect(screen.getByText('(3, 4]')).toBeVisible()
    expect(screen.getByText(/Checkpoint selected/)).toBeVisible()
    expect(screen.getByText('Check the recorded target.')).toBeVisible()
    expect(screen.getByRole('table', { name: 'Suspicious samples' })).toHaveTextContent('33')
  })

  it('reports a failed investigation without displaying an unverified window', () => {
    renderReport({
      status: { investigation_stages: [{ stage: 'investigation_finished', step: 4 }] },
      report: {
        detected_step: 4,
        localization_status: 'investigation_error',
        localization_note: 'The replay batch could not be loaded.',
      },
    })
    expect(screen.getByText(/Investigation failed/)).toBeVisible()
    expect(screen.getByText('The replay batch could not be loaded.')).toBeVisible()
    expect(screen.getAllByText('Unavailable')).toHaveLength(2)
  })

  it('shows replay evidence, investigation limits, and safe export links', async () => {
    const user = userEvent.setup()
    renderReport({
      runId: 'fault run',
      report: {
        replay_fidelity: { status: 'matched', basis: 'Recorded observations matched.' },
        replay_performance: { selected_strategy: 'sequential', replayed_steps: 75 },
        investigation_budget: { max_replayed_steps: 100, max_seconds: 3 },
        missing_evidence: ['No matched control'],
        root_cause: { ranked_causes: [{
          rank: 1, category: 'data_corruption', status: 'suspected',
          supporting_evidence: ['The suspect is localized to one batch.'],
          conflicting_evidence: ['Nearby batches also produced warnings.'],
        }] },
      },
    })
    expect(screen.getByText('Recorded observations matched.')).toBeVisible()
    expect(screen.getByText('No matched control')).toBeVisible()
    expect(screen.getByText('Replay Step Limit').parentElement).toHaveTextContent('100')
    await user.click(screen.getByText('1. Data Corruption (Suspected)'))
    expect(screen.getByText('Nearby batches also produced warnings.')).toBeVisible()
    for (const [format, label] of [['html', 'HTML'], ['markdown', 'Markdown']]) {
      expect(screen.getByRole('link', { name: `Export ${label}` })).toHaveAttribute(
        'href', `/api/runs/fault%20run/report/export?format=${format}`,
      )
    }
  })

  it('renders the report heading', () => {
    renderReport()

    expect(
      screen.getByRole('heading', {
        name: 'Diagnostic Report',
      })
    ).toBeInTheDocument()
  })

  it('handles a null report', () => {
    renderReport({ report: null })

    expect(
      screen.getByText('No diagnostic report available.')
    ).toBeInTheDocument()
  })

  it('handles an undefined report', () => {
    renderReport({ report: undefined })

    expect(
      screen.getByText('No diagnostic report available.')
    ).toBeInTheDocument()
  })

  it('hides export controls without a report', () => {
    renderReport({ report: null })

    expect(
      screen.queryByRole('button', {
        name: 'Export JSON',
      })
    ).not.toBeInTheDocument()
  })

  it('renders the report description', () => {
    renderReport()

    expect(
      screen.getByText(
        'Stored training diagnostic information.'
      )
    ).toBeInTheDocument()
  })

  it('renders the JSON export button', () => {
    renderReport()

    expect(
      screen.getByRole('button', {
        name: 'Export JSON',
      })
    ).toBeInTheDocument()
  })

  it('renders the expandable report', async () => {
    const user = userEvent.setup()

    renderReport()

    const summary = screen.getByText(
      'View complete diagnostic report'
    )

    await user.click(summary)

    expect(
      summary.closest('details')
    ).toHaveAttribute('open')
  })

  it('renders the complete formatted JSON content', () => {
    const { container } = renderReport()

    expect(
      container.querySelector('pre').textContent
    ).toBe(JSON.stringify(report, null, 2))
  })

  it('supports an empty report object', () => {
    const { container } = renderReport({
      report: {},
    })

    expect(
      container.querySelector('pre')
    ).toHaveTextContent('{}')
  })

  it('creates a JSON blob for export', () => {
    vi.useFakeTimers()

    const { createObjectURL } = mockDownload()

    renderReport()

    fireEvent.click(
      screen.getByRole('button', {
        name: 'Export JSON',
      })
    )

    expect(createObjectURL).toHaveBeenCalledTimes(1)

    const blob = createObjectURL.mock.calls[0][0]

    expect(blob).toBeInstanceOf(Blob)
    expect(blob.type).toBe('application/json')
    expect(blob.size).toBeGreaterThan(0)
  })

  it('uses the correct download filename', () => {
    vi.useFakeTimers()

    const { anchors, click } = mockDownload()

    renderReport()

    fireEvent.click(
      screen.getByRole('button', {
        name: 'Export JSON',
      })
    )

    expect(click).toHaveBeenCalledTimes(1)

    expect(anchors[0].download).toBe(
      'bisection_demo-diagnostic.json'
    )

    expect(anchors[0].href).toBe(
      'blob:trainbisect-report'
    )

    expect(anchors[0]).not.toBeInTheDocument()
  })

  it('releases the object URL after downloading', () => {
    vi.useFakeTimers()

    const { revokeObjectURL } = mockDownload()

    renderReport()

    fireEvent.click(
      screen.getByRole('button', {
        name: 'Export JSON',
      })
    )

    expect(revokeObjectURL).not.toHaveBeenCalled()

    act(() => {
      vi.advanceTimersByTime(1000)
    })

    expect(revokeObjectURL).toHaveBeenCalledWith(
      'blob:trainbisect-report'
    )
  })
})
