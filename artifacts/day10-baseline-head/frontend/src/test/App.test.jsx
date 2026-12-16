
import { describe, expect, it, vi } from 'vitest'
import { render, screen } from '@testing-library/react'

import App from '../App'

vi.mock('../pages/Dashboard', () => ({
  default: () => (
    <main data-testid="dashboard">
      <h1>TrainBisect Dashboard</h1>
    </main>
  ),
}))

describe('App', () => {
  it('renders the dashboard component', () => {
    render(<App />)

    expect(
      screen.getByTestId('dashboard')
    ).toBeInTheDocument()
  })

  it('renders the application content exactly once', () => {
    render(<App />)

    expect(
      screen.getAllByRole('heading', {
        name: 'TrainBisect Dashboard',
      })
    ).toHaveLength(1)
  })
})
