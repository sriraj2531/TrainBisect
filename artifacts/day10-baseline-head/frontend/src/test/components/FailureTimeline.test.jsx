
import { describe, expect, it } from 'vitest'
import { render, screen } from '@testing-library/react'

import FailureTimeline from '../../components/FailureTimeline'

const failureResult = {
  failure_found: true,
  first_failing_step: 73,
  last_healthy_step: 72,
}

const healthyResult = {
  failure_found: false,
  first_failing_step: null,
  last_healthy_step: 100,
}

function renderTimeline(overrides = {}) {
  return render(
    <FailureTimeline
      result={failureResult}
      startStep={0}
      endStep={100}
      {...overrides}
    />
  )
}

describe('FailureTimeline', () => {
  it('renders nothing without a result', () => {
    const { container } = renderTimeline({
      result: null,
    })

    expect(container).toBeEmptyDOMElement()
  })

  it('renders the timeline heading', () => {
    renderTimeline()

    expect(
      screen.getByRole('heading', {
        name: 'Failure Localization Timeline',
      })
    ).toBeInTheDocument()
  })

  it('renders interval boundary labels', () => {
    renderTimeline()

    expect(screen.getByText('Step 0')).toBeInTheDocument()
    expect(screen.getByText('Step 100')).toBeInTheDocument()
  })

  it('renders all legend labels', () => {
    renderTimeline()

    expect(
      screen.getByText('Healthy interval')
    ).toBeInTheDocument()

    expect(
      screen.getByText('First failing step')
    ).toBeInTheDocument()

    expect(
      screen.getByText('Remaining interval')
    ).toBeInTheDocument()
  })

  it('positions the failure marker correctly', () => {
    renderTimeline()

    expect(
      screen.getByTitle('First failing step: 73')
    ).toHaveStyle({ left: '73%' })
  })

  it('calculates the healthy interval width', () => {
    const { container } = renderTimeline()

    expect(
      container.querySelector('.timeline-healthy')
    ).toHaveStyle({ width: '72%' })
  })

  it('displays the localized failure message', () => {
    renderTimeline()

    expect(
      screen.getByText(
        'First failure localized at step 73.'
      )
    ).toBeInTheDocument()
  })

  it('displays a completely healthy interval', () => {
    const { container } = renderTimeline({
      result: healthyResult,
    })

    expect(
      container.querySelector('.timeline-healthy')
    ).toHaveStyle({ width: '100%' })

    expect(
      container.querySelector('.timeline-failure-marker')
    ).not.toBeInTheDocument()

    expect(
      screen.getByText(
        'No failure found within the searched interval.'
      )
    ).toBeInTheDocument()
  })

  it('calculates positions for nonzero starting steps', () => {
    const { container } = renderTimeline({
      startStep: 20,
      endStep: 100,
      result: {
        failure_found: true,
        first_failing_step: 60,
        last_healthy_step: 59,
      },
    })

    expect(
      screen.getByTitle('First failing step: 60')
    ).toHaveStyle({ left: '50%' })

    expect(
      container.querySelector('.timeline-healthy')
    ).toHaveStyle({ width: '48.75%' })
  })

  it('clamps positions below the interval to zero', () => {
    const { container } = renderTimeline({
      startStep: 20,
      result: {
        failure_found: true,
        first_failing_step: 10,
        last_healthy_step: 9,
      },
    })

    expect(
      screen.getByTitle('First failing step: 10')
    ).toHaveStyle({ left: '0%' })

    expect(
      container.querySelector('.timeline-healthy')
    ).toHaveStyle({ width: '0%' })
  })

  it('clamps positions above the interval to 100 percent', () => {
    const { container } = renderTimeline({
      result: {
        failure_found: true,
        first_failing_step: 120,
        last_healthy_step: 119,
      },
    })

    expect(
      screen.getByTitle('First failing step: 120')
    ).toHaveStyle({ left: '100%' })

    expect(
      container.querySelector('.timeline-healthy')
    ).toHaveStyle({ width: '100%' })
  })

  it('handles a missing last healthy step', () => {
    const { container } = renderTimeline({
      result: {
        ...failureResult,
        last_healthy_step: null,
      },
    })

    expect(
      container.querySelector('.timeline-healthy')
    ).toHaveStyle({ width: '0%' })
  })

  it('handles a missing first failing step', () => {
    const { container } = renderTimeline({
      result: {
        ...failureResult,
        first_failing_step: null,
      },
    })

    expect(
      container.querySelector('.timeline-failure-marker')
    ).not.toBeInTheDocument()
  })

  it('avoids division by zero for equal interval boundaries', () => {
    renderTimeline({
      startStep: 10,
      endStep: 10,
      result: {
        failure_found: true,
        first_failing_step: 10,
        last_healthy_step: null,
      },
    })

    expect(
      screen.getByTitle('First failing step: 10')
    ).toHaveStyle({ left: '0%' })
  })
})
