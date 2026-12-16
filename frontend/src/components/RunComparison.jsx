import { useState } from 'react'
import { getErrorMessage, trainBisectApi } from '../api/client'
import { formatNumber } from '../utils/formatters'

function formatLearningRates(rates) {
  if (!rates?.length) return 'N/A'
  return rates.map((rate, index) => `Group ${index + 1} ${formatNumber(rate)}`).join(', ')
}

const fields = [
  ['Experiment', 'experiment_id'],
  ['Phase', 'phase'],
  ['Detector', 'detector_mode'],
  ['Recorded steps', 'recorded_steps'],
  ['Latest step', 'latest_step'],
  ['Latest loss', 'latest_loss'],
  ['Latest global gradient norm', 'latest_global_gradient_norm'],
  ['Latest learning rates', 'latest_learning_rates', formatLearningRates],
  ['Recorded anomalies', 'recorded_anomalies'],
  ['Checkpoints', 'checkpoint_count'],
  ['Detected step', 'detected_step'],
  ['Localization status', 'localization_status'],
  ['Last verified healthy step', 'last_healthy_step'],
  ['First verified failing step', 'first_failing_step'],
  ['Replay strategy', 'replay_strategy'],
  ['Replayed steps', 'replayed_steps'],
  ['Checkpoint restores', 'checkpoint_restorations'],
  ['Localization time (ms)', 'localization_duration_ms'],
]

function RunComparison({ runId, runs }) {
  const [otherRunId, setOtherRunId] = useState('')
  const [comparison, setComparison] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  async function compare(event) {
    event.preventDefault()
    if (!otherRunId || loading) return

    setComparison(null)
    setError('')
    setLoading(true)
    try {
      setComparison(await trainBisectApi.compareRuns(runId, otherRunId))
    } catch (error) {
      setError(getErrorMessage(error))
    } finally {
      setLoading(false)
    }
  }

  return (
    <details className="panel">
      <summary>Compare training runs</summary>
      <form className="comparison-controls" onSubmit={compare}>
        <label htmlFor="comparison-run">Compare with</label>
        <select
          id="comparison-run"
          className="form-control"
          value={otherRunId}
          disabled={loading}
          onChange={(event) => {
            setOtherRunId(event.target.value)
            setComparison(null)
            setError('')
          }}
        >
          <option value="">Choose another run</option>
          {runs.filter((run) => run.run_id !== runId).map((run) => (
            <option key={run.run_id} value={run.run_id}>{run.run_id}</option>
          ))}
        </select>
        <button className="primary-button" disabled={!otherRunId || loading}>
          {loading ? 'Comparing runs…' : 'Compare'}
        </button>
      </form>
      {error && <p role="alert">{error}</p>}
      {comparison && (
        <div className="table-container">
          <table className="data-table" aria-label="Run comparison">
            <thead>
              <tr>
                <th scope="col">Evidence</th>
                <th scope="col">{comparison.left.run_id}</th>
                <th scope="col">{comparison.right.run_id}</th>
              </tr>
            </thead>
            <tbody>
              {fields.map(([label, field, format = formatNumber]) => (
                <tr key={field}>
                  <th scope="row">{label}</th>
                  <td>{format(comparison.left[field])}</td>
                  <td>{format(comparison.right[field])}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </details>
  )
}

export default RunComparison
