
import { describe, expect, it } from 'vitest'
import { render, screen } from '@testing-library/react'

import MetricCard from '../../components/MetricCard'

describe('MetricCard', () => {
  it('renders the metric title', () => {
    render(<MetricCard title="Total Runs" value={10} />)

    expect(screen.getByText('Total Runs')).toBeInTheDocument()
  })

  it('renders the metric value', () => {
    render(<MetricCard title="Total Runs" value={10} />)

    expect(
      screen.getByRole('heading', { name: '10' })
    ).toBeInTheDocument()
  })

  it('preserves zero values', () => {
    render(<MetricCard title="Anomalies" value={0} />)

    expect(screen.getByText('0')).toBeInTheDocument()
  })

  it('handles null values', () => {
    render(<MetricCard title="Failure Step" value={null} />)

    expect(screen.getByText('—')).toBeInTheDocument()
  })

  it('handles undefined values', () => {
    render(<MetricCard title="Failure Step" />)

    expect(screen.getByText('—')).toBeInTheDocument()
  })

  it('renders an optional description', () => {
    render(
      <MetricCard
        title="Checkpoints"
        value={5}
        description="Available checkpoints"
      />
    )

    expect(
      screen.getByText('Available checkpoints')
    ).toBeInTheDocument()
  })

  it('renders an optional icon', () => {
    render(
      <MetricCard
        title="Checkpoints"
        value={5}
        icon={<span data-testid="metric-icon">Icon</span>}
      />
    )

    expect(screen.getByTestId('metric-icon')).toBeInTheDocument()
  })

  it('applies the correct variant classes', () => {
    const { container, rerender } = render(
      <MetricCard title="Loss" value={1} />
    )

    expect(container.firstChild).toHaveClass('metric-default')

    rerender(
      <MetricCard title="Loss" value={1} variant="danger" />
    )

    expect(container.firstChild).toHaveClass('metric-danger')

    rerender(
      <MetricCard title="Loss" value={1} variant="success" />
    )

    expect(container.firstChild).toHaveClass('metric-success')
  })
})
