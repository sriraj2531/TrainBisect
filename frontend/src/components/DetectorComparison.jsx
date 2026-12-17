import { useState } from 'react'
import { getErrorMessage, trainBisectApi } from '../api/client'

export default function DetectorComparison() {
  const [result, setResult] = useState(null)
  const [error, setError] = useState('')
  async function load(event) {
    if (!event.currentTarget.open || result) return
    try {
      setResult(await trainBisectApi.getBenchmark('day12-cpu'))
    } catch (problem) {
      setError(getErrorMessage(problem))
    }
  }
  return <details className="panel" onToggle={load}>
    <summary>Held-out CPU detector comparison</summary>
    {error && <p>{error}</p>}
    {result && <table className="data-table">
      <thead><tr><th>Detector</th><th>Stop precision</th><th>Stop recall</th><th>Clean false stops</th></tr></thead>
      <tbody>{result.detection.filter((row) => row.level === 'stop').map((row) => <tr key={row.detector}>
        <th scope="row">{row.detector.toUpperCase()}</th>
        {[row.precision, row.recall].map((value, index) => <td key={index}>{value == null ? 'Unavailable' : <>
          <meter min="0" max="1" value={value} aria-label={index === 0 ? 'Precision' : 'Recall'} /> {Math.round(value * 100)}%
        </>}</td>)}
        <td>{row.runs ? row.clean_alert_runs : 'Unavailable'}</td>
      </tr>)}</tbody>
    </table>}
  </details>
}
