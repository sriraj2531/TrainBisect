
import { describe, expect, it, vi } from 'vitest'
import { render, screen } from '@testing-library/react'

import userEvent from '@testing-library/user-event'

import RunSelector from '../../components/RunSelector'

const runs = [
  {
    run_id: 'bisection_demo',
    has_metrics: true,
    has_anomalies: true,
    has_report: true,
    checkpoint_count: 5,
  },
  {
    run_id: 'fault_injection',
    has_metrics: true,
    has_anomalies: false,
    has_report: false,
    checkpoint_count: 0,
  },
]

function renderSelector(overrides = {}) {
  const props = {
    runs,
    selectedRunId: 'bisection_demo',
    onSelect: vi.fn(),
    ...overrides,
  }

  return {
    ...render(<RunSelector {...props} />),
    props,
  }
}

describe('RunSelector', () => {
  it('renders the section heading', () => {
    renderSelector()

    expect(
      screen.getByRole('heading', {
        name: 'Training Run Selection',
      })
    ).toBeInTheDocument()
  })

  it('displays an empty state when no runs exist', () => {
    renderSelector({
      runs: [],
      selectedRunId: '',
    })

    expect(
      screen.getByText(/No training runs are available/)
    ).toBeInTheDocument()
  })

  it('does not render a dropdown for an empty run list', () => {
    renderSelector({
      runs: [],
      selectedRunId: '',
    })

    expect(
      screen.queryByRole('combobox')
    ).not.toBeInTheDocument()
  })

  it('renders all available training runs', () => {
    renderSelector()

    expect(
      screen.getByRole('option', {
        name: 'bisection_demo',
      })
    ).toBeInTheDocument()

    expect(
      screen.getByRole('option', {
        name: 'fault_injection',
      })
    ).toBeInTheDocument()
  })

  it('renders the placeholder option', () => {
    renderSelector()

    expect(
      screen.getByRole('option', {
        name: 'Choose a training run',
      })
    ).toHaveValue('')
  })

  it('displays the selected run', () => {
    renderSelector()

    expect(
      screen.getByRole('combobox')
    ).toHaveValue('bisection_demo')
  })

  it('calls onSelect when the user changes runs', async () => {
    const user = userEvent.setup()

    const { props } = renderSelector()

    await user.selectOptions(
      screen.getByRole('combobox'),
      'fault_injection'
    )

    expect(props.onSelect).toHaveBeenCalledTimes(1)

    expect(props.onSelect).toHaveBeenCalledWith(
      'fault_injection'
    )
  })

  it('supports disabling the dropdown', () => {
    renderSelector({ disabled: true })

    expect(screen.getByRole('combobox')).toBeDisabled()
  })

  it('displays available training artifacts', () => {
    renderSelector()

    expect(screen.getByText('Metrics')).toHaveClass(
      'artifact-available'
    )

    expect(screen.getByText('Anomaly artifact')).toHaveClass(
      'artifact-available'
    )

    expect(screen.getByText('Diagnostic report')).toHaveClass(
      'artifact-available'
    )
  })

  it('displays unavailable training artifacts', () => {
    renderSelector({
      selectedRunId: 'fault_injection',
    })

    expect(screen.getByText('Anomaly artifact')).toHaveClass(
      'artifact-unavailable'
    )

    expect(screen.getByText('Diagnostic report')).toHaveClass(
      'artifact-unavailable'
    )
  })

  it('displays checkpoint availability', () => {
    const { rerender, props } = renderSelector()

    expect(screen.getByText('5 Checkpoints')).toHaveClass(
      'artifact-available'
    )

    rerender(
      <RunSelector
        {...props}
        selectedRunId="fault_injection"
      />
    )

    expect(screen.getByText('0 Checkpoints')).toHaveClass(
      'artifact-unavailable'
    )
  })

  it('hides artifact statuses without a selected run', () => {
    renderSelector({ selectedRunId: '' })

    expect(
      screen.queryByText('Metrics')
    ).not.toBeInTheDocument()

    expect(
      screen.queryByText('Diagnostic report')
    ).not.toBeInTheDocument()
  })
})
