
import { describe, expect, it, vi } from 'vitest'
import { render, screen } from '@testing-library/react'

import userEvent from '@testing-library/user-event'

import ErrorMessage from '../../components/ErrorMessage'

describe('ErrorMessage', () => {
  it('renders the error heading', () => {
    render(<ErrorMessage message="Network error" />)

    expect(
      screen.getByRole('heading', {
        name: 'Something went wrong',
      })
    ).toBeInTheDocument()
  })

  it('renders the supplied error message', () => {
    render(<ErrorMessage message="Backend unavailable" />)

    expect(
      screen.getByText('Backend unavailable')
    ).toBeInTheDocument()
  })

  it('provides an accessible alert role', () => {
    render(<ErrorMessage message="Request failed" />)

    expect(screen.getByRole('alert')).toBeInTheDocument()
  })

  it('renders a retry button when a callback is supplied', () => {
    render(
      <ErrorMessage
        message="Request failed"
        onRetry={vi.fn()}
      />
    )

    expect(
      screen.getByRole('button', { name: 'Retry' })
    ).toBeInTheDocument()
  })

  it('does not render retry without a callback', () => {
    render(<ErrorMessage message="Request failed" />)

    expect(
      screen.queryByRole('button', { name: 'Retry' })
    ).not.toBeInTheDocument()
  })

  it('invokes the retry callback when clicked', async () => {
    const user = userEvent.setup()
    const onRetry = vi.fn()

    render(
      <ErrorMessage
        message="Request failed"
        onRetry={onRetry}
      />
    )

    await user.click(
      screen.getByRole('button', { name: 'Retry' })
    )

    expect(onRetry).toHaveBeenCalledTimes(1)
  })
})
