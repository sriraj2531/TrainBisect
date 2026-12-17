import { useState } from 'react'
import { AlertTriangle } from 'lucide-react'

import {
  formatLabel,
  formatArtifactValue,
} from '../utils/formatters'

function AnomalyTable({ anomalies }) {
  const [severity, setSeverity] = useState('all')

  const filteredAnomalies = anomalies
    .filter(
      (anomaly) =>
        severity === 'all' ||
        anomaly.severity === severity
    )
    .sort((a, b) => a.step - b.step)

  return (
    <section className="panel">
      <h2 className="section-heading">
        <AlertTriangle size={22} />
        Detected Anomalies
      </h2>

      <div className="anomaly-toolbar">
        <p className="muted">
          Showing {filteredAnomalies.length} of{' '}
          {anomalies.length} recorded anomalies
        </p>

        <select
          className="form-control"
          aria-label="Filter anomalies by severity"
          value={severity}
          onChange={(event) =>
            setSeverity(event.target.value)
          }
        >
          <option value="all">All severities</option>
          <option value="warning">Warning</option>
          <option value="error">Error</option>
          <option value="critical">Critical</option>
        </select>
      </div>

      {filteredAnomalies.length === 0 ? (
        <div className="empty-state">
          No matching anomaly records.
        </div>
      ) : (
        <div className="table-container">
          <table className="data-table">
            <thead>
              <tr>
                <th>Step</th>
                <th>Anomaly Type</th>
                <th>Affected Target</th>
                <th>Severity</th>
                <th>Observed Value</th>
                <th>Details</th>
              </tr>
            </thead>

            <tbody>
              {filteredAnomalies.map(
                (anomaly, index) => (
                  <tr
                    key={`${anomaly.step}-${anomaly.anomaly_type}-${index}`}
                  >
                    <td>{anomaly.step}</td>

                    <td>
                      {formatLabel(
                        anomaly.anomaly_type
                      )}
                    </td>

                    <td>
                      {anomaly.affected_target ?? '—'}
                    </td>

                    <td>
                      <span
                        className={`severity-badge severity-${anomaly.severity}`}
                      >
                        {formatLabel(
                          anomaly.severity
                        )}
                      </span>
                    </td>

                    <td>
                      {formatArtifactValue(
                        anomaly,
                        'observed_value'
                      )}
                    </td>

                    <td>
                      {anomaly.details ? (
                        <details>
                          <summary>{anomaly.triggered_rules?.map(formatLabel).join(', ') || 'View'}</summary>

                          <pre>
                            {JSON.stringify(
                              anomaly.details,
                              null,
                              2
                            )}
                          </pre>
                        </details>
                      ) : (
                        '—'
                      )}
                    </td>
                  </tr>
                )
              )}
            </tbody>
          </table>
        </div>
      )}
    </section>
  )
}

export default AnomalyTable
