
import { describe, expect, it } from 'vitest'
import { render, screen } from '@testing-library/react'

import Header from '../../components/Header'

describe('Header', () => {
  it('renders the application name', () => {
    render(<Header connected={true} />)

    expect(
      screen.getByRole('heading', { name: 'TrainBisect' })
    ).toBeInTheDocument()
  })

  it('renders the application description', () => {
    render(<Header connected={true} />)

    expect(
      screen.getByText('ML Training Failure Localization')
    ).toBeInTheDocument()
  })

  it('displays the connected backend status', () => {
    render(<Header connected={true} />)

    expect(
      screen.getByText('Backend Connected')
    ).toBeInTheDocument()

    expect(
      screen.getByText('Backend Connected').parentElement
    ).toHaveClass('connected')
  })

  it('displays the disconnected backend status', () => {
    render(<Header connected={false} />)

    expect(
      screen.getByText('Backend Disconnected')
    ).toBeInTheDocument()

    expect(
      screen.getByText('Backend Disconnected').parentElement
    ).toHaveClass('disconnected')
  })

  it('updates when the backend connection changes', () => {
    const { rerender } = render(
      <Header connected={false} />
    )

    expect(
      screen.getByText('Backend Disconnected')
    ).toBeInTheDocument()

    rerender(<Header connected={true} />)

    expect(
      screen.getByText('Backend Connected')
    ).toBeInTheDocument()

    expect(
      screen.queryByText('Backend Disconnected')
    ).not.toBeInTheDocument()
  })
})
