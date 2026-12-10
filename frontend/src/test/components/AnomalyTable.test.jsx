
import { describe, expect, it } from 'vitest'

import {
  render,
  screen,
  within,
} from '@testing-library/react'

import userEvent from '@testing-library/user-event'

import AnomalyTable from '../../components/AnomalyTable'

const anomalies = [
  {
    step: 73,
    anomaly_type: 'non_finite_loss',
    affected_target: 'loss',
    severity: 'critical',
    observed_value: null,
    non_finite_values: {
      '/observed_value': 'NaN',
    },
    details: {
      reason: 'Non-finite loss detected',
    },
  },
  {
    step: 10,
    anomaly_type: 'gradient_spike',
    affected_target: 'layer.weight',
    severity: 'warning',
    observed_value: 12.34567,
  },
  {
    step: 40,
    anomaly_type: 'weight_explosion',
    affected_target: 'layer.bias',
    severity: 'error',
    observed_value: 500,
  },
]

function renderTable(records = anomalies) {
  return render(
    <AnomalyTable anomalies={records} />
  )
}

describe('AnomalyTable', () => {
  it('renders the section heading', () => {
    renderTable()

    expect(
      screen.getByRole('heading', {
        name: 'Detected Anomalies',
      })
    ).toBeInTheDocument()
  })

  it('displays the empty state', () => {
    renderTable([])

    expect(
      screen.getByText('No matching anomaly records.')
    ).toBeInTheDocument()

    expect(
      screen.queryByRole('table')
    ).not.toBeInTheDocument()
  })

  it('displays the total anomaly count', () => {
    renderTable()

    expect(
      screen.getByText('Showing 3 of 3 recorded anomalies')
    ).toBeInTheDocument()
  })

  it('renders all six table columns', () => {
    renderTable()

    const headers = screen
      .getAllByRole('columnheader')
      .map((header) => header.textContent)

    expect(headers).toEqual([
      'Step',
      'Anomaly Type',
      'Affected Target',
      'Severity',
      'Observed Value',
      'Details',
    ])
  })

  it('sorts anomalies by ascending training step', () => {
    renderTable()

    const rows = screen.getAllByRole('row').slice(1)

    const steps = rows.map((row) =>
      within(row).getAllByRole('cell')[0].textContent
    )

    expect(steps).toEqual(['10', '40', '73'])
  })

  it('formats anomaly types into readable labels', () => {
    renderTable()

    expect(
      screen.getByText('Non Finite Loss')
    ).toBeInTheDocument()

    expect(
      screen.getByText('Gradient Spike')
    ).toBeInTheDocument()

    expect(
      screen.getByText('Weight Explosion')
    ).toBeInTheDocument()
  })

  it('formats finite observed values', () => {
    renderTable()

    expect(
      screen.getByRole('cell', { name: '12.35' })
    ).toBeInTheDocument()
  })

  it('restores non-finite values from metadata', () => {
    renderTable()

    expect(
      screen.getByRole('cell', { name: 'NaN' })
    ).toBeInTheDocument()
  })

  it.each([
    ['warning', 'Gradient Spike'],
    ['error', 'Weight Explosion'],
    ['critical', 'Non Finite Loss'],
  ])('filters %s anomalies', async (severity, label) => {
    const user = userEvent.setup()

    renderTable()

    await user.selectOptions(
      screen.getByLabelText(
        'Filter anomalies by severity'
      ),
      severity
    )

    expect(
      screen.getByText('Showing 1 of 3 recorded anomalies')
    ).toBeInTheDocument()

    expect(
      screen.getByText(label)
    ).toBeInTheDocument()

    expect(
      screen.getAllByRole('row')
    ).toHaveLength(2)
  })

  it('restores all anomalies when the filter is reset', async () => {
    const user = userEvent.setup()

    renderTable()

    const filter = screen.getByLabelText(
      'Filter anomalies by severity'
    )

    await user.selectOptions(filter, 'warning')
    await user.selectOptions(filter, 'all')

    expect(
      screen.getAllByRole('row')
    ).toHaveLength(4)
  })

  it('handles filters with no matching records', async () => {
    const user = userEvent.setup()

    renderTable([anomalies[0]])

    await user.selectOptions(
      screen.getByLabelText(
        'Filter anomalies by severity'
      ),
      'warning'
    )

    expect(
      screen.getByText('No matching anomaly records.')
    ).toBeInTheDocument()

    expect(
      screen.getByText('Showing 0 of 1 recorded anomalies')
    ).toBeInTheDocument()
  })

  it('applies severity-specific classes', () => {
    const { container } = renderTable()

    expect(
      container.querySelector('.severity-warning')
    ).toHaveTextContent('Warning')

    expect(
      container.querySelector('.severity-error')
    ).toHaveTextContent('Error')

    expect(
      container.querySelector('.severity-critical')
    ).toHaveTextContent('Critical')
  })

  it('handles missing targets and details', () => {
    renderTable([
      {
        step: 1,
        anomaly_type: 'loss_spike',
        severity: 'warning',
      },
    ])

    expect(
      screen.getAllByRole('cell', { name: '—' })
    ).toHaveLength(2)

    expect(
      screen.getByRole('cell', { name: 'N/A' })
    ).toBeInTheDocument()
  })

  it('renders expandable diagnostic details', async () => {
    const user = userEvent.setup()

    renderTable()

    const summary = screen.getByText('View')

    await user.click(summary)

    expect(
      summary.closest('details')
    ).toHaveAttribute('open')

    expect(
      screen.getByText(/Non-finite loss detected/)
    ).toBeInTheDocument()
  })
})
