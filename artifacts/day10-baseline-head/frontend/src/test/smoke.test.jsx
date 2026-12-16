
import { describe, expect, it, vi } from 'vitest'

import {
  render,
  screen,
} from '@testing-library/react'

import userEvent from '@testing-library/user-event'

describe('Frontend Testing Environment', () => {
  it('executes JavaScript tests correctly', () => {
    expect(2 + 3).toBe(5)
  })

  it('provides a simulated browser environment', () => {
    expect(document).toBeDefined()
    expect(window).toBeDefined()
  })

  it('renders React components correctly', () => {
    render(
      <h1>TrainBisect</h1>
    )

    expect(
      screen.getByRole('heading', {
        name: 'TrainBisect',
      })
    ).toBeInTheDocument()
  })

  it('supports user interactions', async () => {
    const user = userEvent.setup()

    const handleClick = vi.fn()

    render(
      <button onClick={handleClick}>
        Run Bisection
      </button>
    )

    await user.click(
      screen.getByRole('button', {
        name: 'Run Bisection',
      })
    )

    expect(handleClick).toHaveBeenCalledTimes(1)
  })

  it('provides ResizeObserver support', () => {
    const observer = new ResizeObserver(() => {})

    expect(observer.observe).toBeTypeOf('function')

    expect(observer.unobserve).toBeTypeOf('function')

    expect(observer.disconnect).toBeTypeOf('function')
  })
})
