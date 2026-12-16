import axios from 'axios'

const baseURL = import.meta.env.VITE_API_BASE_URL || ''
const api = axios.create({
  baseURL,
  timeout: 30000,

  headers: {
    'Content-Type': 'application/json',
  },
})

const runPath = (runId) =>
  `/api/runs/${encodeURIComponent(runId)}`

export function getReportExportUrl(runId, format) {
  return `${baseURL.replace(/\/+$/, '')}${runPath(runId)}/report/export?format=${encodeURIComponent(format)}`
}

export const trainBisectApi = {
  async getHealth() {
    const response = await api.get('/health')
    return response.data
  },

  async getDashboard() {
    const response = await api.get('/api/dashboard')
    return response.data
  },

  async getRuns(params) {
    const response = params ? await api.get('/api/runs', { params }) : await api.get('/api/runs')
    return response.data
  },

  async getRun(runId) {
    const response = await api.get(runPath(runId))
    return response.data
  },

  async startRun(configuration) {
    const response = await api.post('/api/runs', configuration)
    return response.data
  },

  async getBenchmark(benchmarkId) {
    const response = await api.get(`/api/benchmarks/${encodeURIComponent(benchmarkId)}`)
    return response.data
  },

  async compareRuns(runId, otherRunId) {
    const response = await api.get(`${runPath(runId)}/compare`, {
      params: { other_run_id: otherRunId },
    })
    return response.data
  },

  async getMetrics(runId) {
    const response = await api.get(
      `${runPath(runId)}/metrics`
    )

    return response.data
  },

  async getStatus(runId) {
    const response = await api.get(`${runPath(runId)}/status`)
    return response.data
  },

  async getAnomalies(runId) {
    const response = await api.get(
      `${runPath(runId)}/anomalies`
    )

    return response.data
  },

  async getReport(runId) {
    const response = await api.get(
      `${runPath(runId)}/report`
    )

    return response.data
  },

  async bisect(runId, startStep, endStep) {
    const response = await api.post(
      `${runPath(runId)}/bisect`,
      {
        start_step: startStep,
        end_step: endStep,
      },
      {
        timeout: 0,
      }
    )

    return response.data
  },
}

export function getErrorMessage(error) {
  if (axios.isAxiosError(error)) {
    const detail = error.response?.data?.detail

    if (typeof detail === 'string') {
      return detail
    }

    if (Array.isArray(detail)) {
      return detail
        .map((item) => item.msg || 'Validation error')
        .join('; ')
    }

    return error.message
  }

  if (error instanceof Error) {
    return error.message
  }

  return 'An unexpected error occurred.'
}
