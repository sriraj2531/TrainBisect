
import { describe, expect, it } from 'vitest'
import { render, screen } from '@testing-library/react'

import LoadingSpinner from '../../components/LoadingSpinner'

describe('LoadingSpinner', () => {
  it('renders the default loading message', () => {
    render(<LoadingSpinner />)

    expect(
      screen.getByText('Loading TrainBisect data...')
    ).toBeInTheDocument()
  })

  it('renders a custom loading message', () => {
    render(
      <LoadingSpinner message="Loading training metrics..." />
    )

    expect(
      screen.getByText('Loading training metrics...')
    ).toBeInTheDocument()
  })

  it('provides an accessible status role', () => {
    render(<LoadingSpinner />)

    expect(screen.getByRole('status')).toBeInTheDocument()
  })

  it('renders the spinner icon', () => {
    const { container } = render(<LoadingSpinner />)

    expect(
      container.querySelector('svg.spinner')
    ).toBeInTheDocument()
  })
})
