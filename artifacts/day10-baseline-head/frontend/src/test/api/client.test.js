
import {
  beforeEach,
  describe,
  expect,
  it,
  vi,
} from 'vitest'

const {
  mockGet,
  mockPost,
  mockCreate,
  mockIsAxiosError,
} = vi.hoisted(() => {
  const mockGet = vi.fn()
  const mockPost = vi.fn()

  return {
    mockGet,
    mockPost,

    mockCreate: vi.fn(() => ({
      get: mockGet,
      post: mockPost,
    })),

    mockIsAxiosError: vi.fn(),
  }
})

vi.mock('axios', () => ({
  default: {
    create: mockCreate,
    isAxiosError: mockIsAxiosError,
  },
}))

import {
  trainBisectApi,
  getErrorMessage,
} from '../../api/client'

beforeEach(() => {
  mockGet.mockReset()
  mockPost.mockReset()
  mockIsAxiosError.mockReset()
})

// --------------------------------------------------
// Axios configuration
// --------------------------------------------------

describe('Axios configuration', () => {
  it('creates an Axios instance with expected settings', () => {
    expect(mockCreate).toBeDefined()

    // Reimporting the module is required because the
    // instance is created during module initialization.
    return vi.resetModules() &&
      import('../../api/client').then(() => {
        expect(mockCreate).toHaveBeenCalledWith({
          baseURL:
            import.meta.env.VITE_API_BASE_URL || '',

          timeout: 30000,

          headers: {
            'Content-Type': 'application/json',
          },
        })
      })
  })
})

// --------------------------------------------------
// Health endpoint
// --------------------------------------------------

describe('getHealth', () => {
  it('retrieves backend health information', async () => {
    const data = {
      status: 'healthy',
      service: 'TrainBisect',
    }

    mockGet.mockResolvedValue({ data })

    const result = await trainBisectApi.getHealth()

    expect(mockGet).toHaveBeenCalledWith('/health')

    expect(result).toEqual(data)
  })

  it('propagates health request failures', async () => {
    const error = new Error('Backend unavailable')

    mockGet.mockRejectedValue(error)

    await expect(
      trainBisectApi.getHealth()
    ).rejects.toThrow('Backend unavailable')
  })
})

// --------------------------------------------------
// Dashboard endpoint
// --------------------------------------------------

describe('getDashboard', () => {
  it('retrieves dashboard overview information', async () => {
    const data = {
      summary: {
        total_runs: 1,
        runs_with_metrics: 1,
        runs_with_anomalies: 1,
        runs_with_reports: 1,
        total_checkpoints: 5,
      },

      runs: [
        {
          run_id: 'demo',
          has_metrics: true,
          has_anomalies: true,
          has_report: true,
          checkpoint_count: 5,
        },
      ],

      supported_experiments: ['demo'],
    }

    mockGet.mockResolvedValue({ data })

    const result =
      await trainBisectApi.getDashboard()

    expect(mockGet).toHaveBeenCalledWith(
      '/api/dashboard'
    )

    expect(result).toEqual(data)
  })

  it('handles an empty dashboard response', async () => {
    const data = {
      summary: {
        total_runs: 0,
        runs_with_metrics: 0,
        runs_with_anomalies: 0,
        runs_with_reports: 0,
        total_checkpoints: 0,
      },

      runs: [],
      supported_experiments: [],
    }

    mockGet.mockResolvedValue({ data })

    const result =
      await trainBisectApi.getDashboard()

    expect(result.runs).toEqual([])
    expect(result.summary.total_runs).toBe(0)
  })

  it('propagates dashboard request failures', async () => {
    mockGet.mockRejectedValue(
      new Error('Dashboard unavailable')
    )

    await expect(
      trainBisectApi.getDashboard()
    ).rejects.toThrow('Dashboard unavailable')
  })
})

// --------------------------------------------------
// Training runs
// --------------------------------------------------

describe('getRuns', () => {
  it('retrieves available training runs', async () => {
    const data = {
      total: 1,

      runs: [
        {
          run_id: 'demo',
          has_metrics: true,
          has_anomalies: false,
          has_report: false,
          checkpoint_count: 3,
        },
      ],
    }

    mockGet.mockResolvedValue({ data })

    const result = await trainBisectApi.getRuns()

    expect(mockGet).toHaveBeenCalledWith(
      '/api/runs'
    )

    expect(result).toEqual(data)
  })

  it('handles an empty training run list', async () => {
    const data = {
      total: 0,
      runs: [],
    }

    mockGet.mockResolvedValue({ data })

    const result = await trainBisectApi.getRuns()

    expect(result.total).toBe(0)
    expect(result.runs).toEqual([])
  })
})

describe('getRun', () => {
  it('retrieves a specific training run', async () => {
    const data = {
      run_id: 'demo',
      has_metrics: true,
      has_anomalies: true,
      has_report: true,
      checkpoint_count: 4,
    }

    mockGet.mockResolvedValue({ data })

    const result =
      await trainBisectApi.getRun('demo')

    expect(mockGet).toHaveBeenCalledWith(
      '/api/runs/demo'
    )

    expect(result).toEqual(data)
  })

  it('encodes spaces in training run identifiers', async () => {
    mockGet.mockResolvedValue({ data: {} })

    await trainBisectApi.getRun('demo run')

    expect(mockGet).toHaveBeenCalledWith(
      '/api/runs/demo%20run'
    )
  })

  it('encodes reserved URL characters', async () => {
    mockGet.mockResolvedValue({ data: {} })

    await trainBisectApi.getRun('demo#1?')

    expect(mockGet).toHaveBeenCalledWith(
      '/api/runs/demo%231%3F'
    )
  })

  it('propagates missing run errors', async () => {
    mockGet.mockRejectedValue(
      new Error('Training run not found')
    )

    await expect(
      trainBisectApi.getRun('missing')
    ).rejects.toThrow('Training run not found')
  })
})

// --------------------------------------------------
// Training metrics
// --------------------------------------------------

describe('getMetrics', () => {
  it('retrieves training metrics', async () => {
    const data = [
      {
        run_id: 'demo',
        step: 1,
        loss: 0.8,
      },

      {
        run_id: 'demo',
        step: 2,
        loss: 0.6,
      },
    ]

    mockGet.mockResolvedValue({ data })

    const result =
      await trainBisectApi.getMetrics('demo')

    expect(mockGet).toHaveBeenCalledWith(
      '/api/runs/demo/metrics'
    )

    expect(result).toEqual(data)
  })

  it('handles empty training metrics', async () => {
    mockGet.mockResolvedValue({
      data: [],
    })

    const result =
      await trainBisectApi.getMetrics('demo')

    expect(result).toEqual([])
  })

  it('propagates metrics request failures', async () => {
    mockGet.mockRejectedValue(
      new Error('Metrics unavailable')
    )

    await expect(
      trainBisectApi.getMetrics('demo')
    ).rejects.toThrow('Metrics unavailable')
  })
})

// --------------------------------------------------
// Anomaly records
// --------------------------------------------------

describe('getAnomalies', () => {
  it('retrieves anomaly records', async () => {
    const data = [
      {
        step: 73,
        anomaly_type: 'loss_spike',
      },
    ]

    mockGet.mockResolvedValue({ data })

    const result =
      await trainBisectApi.getAnomalies('demo')

    expect(mockGet).toHaveBeenCalledWith(
      '/api/runs/demo/anomalies'
    )

    expect(result).toEqual(data)
  })

  it('handles runs without anomaly records', async () => {
    mockGet.mockResolvedValue({
      data: [],
    })

    const result =
      await trainBisectApi.getAnomalies('demo')

    expect(result).toEqual([])
  })

  it('propagates anomaly request failures', async () => {
    mockGet.mockRejectedValue(
      new Error('Anomalies unavailable')
    )

    await expect(
      trainBisectApi.getAnomalies('demo')
    ).rejects.toThrow('Anomalies unavailable')
  })
})

// --------------------------------------------------
// Diagnostic reports
// --------------------------------------------------

describe('getReport', () => {
  it('retrieves a diagnostic report', async () => {
    const data = {
      first_failing_step: 73,
      last_healthy_step: 72,
    }

    mockGet.mockResolvedValue({ data })

    const result =
      await trainBisectApi.getReport('demo')

    expect(mockGet).toHaveBeenCalledWith(
      '/api/runs/demo/report'
    )

    expect(result).toEqual(data)
  })

  it('encodes run identifiers in report requests', async () => {
    mockGet.mockResolvedValue({ data: {} })

    await trainBisectApi.getReport('demo run')

    expect(mockGet).toHaveBeenCalledWith(
      '/api/runs/demo%20run/report'
    )
  })

  it('propagates missing report errors', async () => {
    mockGet.mockRejectedValue(
      new Error('Diagnostic report missing')
    )

    await expect(
      trainBisectApi.getReport('demo')
    ).rejects.toThrow('Diagnostic report missing')
  })
})

// --------------------------------------------------
// Bisection endpoint
// --------------------------------------------------

describe('bisect', () => {
  it('sends the correct bisection request', async () => {
    const data = {
      failure_found: true,
      first_failing_step: 73,
      last_healthy_step: 72,
      iterations: 7,
      replay_count: 9,
      replayed_steps: 22,
    }

    mockPost.mockResolvedValue({ data })

    const result =
      await trainBisectApi.bisect('demo', 0, 100)

    expect(mockPost).toHaveBeenCalledWith(
      '/api/runs/demo/bisect',

      {
        start_step: 0,
        end_step: 100,
      },

      {
        timeout: 0,
      }
    )

    expect(result).toEqual(data)
  })

  it('handles a healthy training interval', async () => {
    const data = {
      failure_found: false,
      first_failing_step: null,
      last_healthy_step: 50,
      iterations: 0,
      replay_count: 2,
      replayed_steps: 50,
    }

    mockPost.mockResolvedValue({ data })

    const result =
      await trainBisectApi.bisect('demo', 0, 50)

    expect(result.failure_found).toBe(false)

    expect(result.first_failing_step).toBeNull()

    expect(result.last_healthy_step).toBe(50)
  })

  it('supports a nonzero starting step', async () => {
    mockPost.mockResolvedValue({ data: {} })

    await trainBisectApi.bisect('demo', 20, 100)

    expect(mockPost).toHaveBeenCalledWith(
      '/api/runs/demo/bisect',

      {
        start_step: 20,
        end_step: 100,
      },

      {
        timeout: 0,
      }
    )
  })

  it('encodes run identifiers in bisection requests', async () => {
    mockPost.mockResolvedValue({ data: {} })

    await trainBisectApi.bisect(
      'demo run',
      0,
      100
    )

    expect(mockPost).toHaveBeenCalledWith(
      '/api/runs/demo%20run/bisect',

      {
        start_step: 0,
        end_step: 100,
      },

      {
        timeout: 0,
      }
    )
  })

  it('propagates bisection execution failures', async () => {
    mockPost.mockRejectedValue(
      new Error('Replay execution failed')
    )

    await expect(
      trainBisectApi.bisect('demo', 0, 100)
    ).rejects.toThrow('Replay execution failed')
  })
})

// --------------------------------------------------
// Error message extraction
// --------------------------------------------------

describe('getErrorMessage', () => {
  it('extracts backend error details', () => {
    mockIsAxiosError.mockReturnValue(true)

    const error = {
      response: {
        data: {
          detail: 'Training run not found',
        },
      },
    }

    expect(getErrorMessage(error)).toBe(
      'Training run not found'
    )
  })

  it('extracts FastAPI validation errors', () => {
    mockIsAxiosError.mockReturnValue(true)

    const error = {
      response: {
        data: {
          detail: [
            {
              msg: 'Invalid start step',
            },

            {
              msg: 'Invalid end step',
            },
          ],
        },
      },
    }

    expect(getErrorMessage(error)).toBe(
      'Invalid start step; Invalid end step'
    )
  })

  it('provides a fallback for validation errors', () => {
    mockIsAxiosError.mockReturnValue(true)

    const error = {
      response: {
        data: {
          detail: [{}],
        },
      },
    }

    expect(getErrorMessage(error)).toBe(
      'Validation error'
    )
  })

  it('handles network errors', () => {
    mockIsAxiosError.mockReturnValue(true)

    const error = {
      message: 'Network Error',
    }

    expect(getErrorMessage(error)).toBe(
      'Network Error'
    )
  })

  it('handles request timeouts', () => {
    mockIsAxiosError.mockReturnValue(true)

    const error = {
      message: 'timeout of 30000ms exceeded',
    }

    expect(getErrorMessage(error)).toBe(
      'timeout of 30000ms exceeded'
    )
  })

  it('handles unexpected backend detail formats', () => {
    mockIsAxiosError.mockReturnValue(true)

    const error = {
      message: 'Request failed',

      response: {
        data: {
          detail: {
            reason: 'Unknown error',
          },
        },
      },
    }

    expect(getErrorMessage(error)).toBe(
      'Request failed'
    )
  })

  it('handles standard JavaScript errors', () => {
    mockIsAxiosError.mockReturnValue(false)

    expect(
      getErrorMessage(
        new Error('Unexpected failure')
      )
    ).toBe('Unexpected failure')
  })

  it('handles string exceptions', () => {
    mockIsAxiosError.mockReturnValue(false)

    expect(
      getErrorMessage('Unknown failure')
    ).toBe('An unexpected error occurred.')
  })

  it('handles null exceptions', () => {
    mockIsAxiosError.mockReturnValue(false)

    expect(
      getErrorMessage(null)
    ).toBe('An unexpected error occurred.')
  })

  it('handles undefined exceptions', () => {
    mockIsAxiosError.mockReturnValue(false)

    expect(
      getErrorMessage(undefined)
    ).toBe('An unexpected error occurred.')
  })

  it('handles arbitrary exception objects', () => {
    mockIsAxiosError.mockReturnValue(false)

    expect(
      getErrorMessage({})
    ).toBe('An unexpected error occurred.')
  })
})
