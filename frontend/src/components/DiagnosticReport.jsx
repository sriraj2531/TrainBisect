import { FileText, Download } from 'lucide-react'
import { formatNumber } from '../utils/formatters'

const stageLabels = {
  anomaly_detected: 'Anomaly detected',
  checkpoint_selected: 'Checkpoint selected',
  replay_started: 'Replay started',
  localizing: 'Localizing failure',
  verifying_replay: 'Verifying replay',
  root_cause: 'Investigating root cause',
}

function DiagnosticReport({ report, runId, status = null }) {
  const root = report?.root_cause
  const investigation = report?.investigation
  const localized = report?.localization_status === 'verified' ? report.localization : null
  const anomalyType = root?.anomaly_type ?? report?.anomalies?.[0]?.anomaly_type
  const timeline = status?.investigation_stages ?? []
  const samples = root?.ranked_samples?.filter((sample) => sample.suspicion_score > 0) ?? []
  const actions = investigation?.corrective_actions ?? root?.recommended_actions ?? []
  const finishedLabel = report?.localization_status === 'investigation_error' || report?.diagnosis_status === 'failed'
    ? 'Investigation failed'
    : 'Investigation finished'
  function downloadReport() {
    if (!report) return

    const content = JSON.stringify(
      report,
      null,
      2
    )

    const blob = new Blob(
      [content],
      {
        type: 'application/json',
      }
    )

    const url = URL.createObjectURL(blob)

    const link = document.createElement('a')

    link.href = url
    link.download = `${runId}-diagnostic.json`

    document.body.appendChild(link)
    link.click()
    link.remove()

    setTimeout(() => {
      URL.revokeObjectURL(url)
    }, 1000)
  }

  return (
    <section className="panel">
      <h2 className="section-heading">
        <FileText size={22} />
        Diagnostic Report
      </h2>

      {timeline.length > 0 && (
        <div aria-live="polite">
          <h3>Investigation Progress</h3>
          <ol>
            {timeline.map(({ stage, step }, index) => (
              <li key={`${stage}-${index}`}>
                {stage === 'investigation_finished' ? finishedLabel : stageLabels[stage] ?? stage} · step {step}
              </li>
            ))}
          </ol>
          {status.selected_checkpoint && <p>Selected checkpoint {status.selected_checkpoint}</p>}
          {status.phase === 'investigating' && <p>Investigation in progress.</p>}
        </div>
      )}

      {!report ? (
        <p className="muted">
          No diagnostic report available.
        </p>
      ) : (
        <>
          {Number.isInteger(report.detected_step) && (
            <div className="run-information">
              <div><span>Anomaly</span><strong>{anomalyType ?? 'Unavailable'}</strong></div>
              <div><span>Detected Step</span><strong>{report.detected_step}</strong></div>
              <div><span>Verified Window</span><strong>
                {localized
                  ? `(${localized.last_healthy_step}, ${localized.first_failing_step}]`
                  : 'Unavailable'}
              </strong></div>
              {investigation?.cause_evidence && (
                <div><span>Cause Evidence</span><strong>{investigation.cause_evidence}</strong></div>
              )}
            </div>
          )}
          {root?.suspected_root_cause && <p>{root.suspected_root_cause}</p>}
          {report.localization_note && <p className="muted">{report.localization_note}</p>}
          {investigation?.origin_definition && <p className="muted">{investigation.origin_definition}</p>}
          {root?.supporting_evidence?.length > 0 && (
            <>
              <h3>Supporting Evidence</h3>
              <ul>{root.supporting_evidence.map((item, index) => <li key={index}>{item}</li>)}</ul>
            </>
          )}
          {investigation?.evidence_basis?.length > 0 && (
            <ul>{investigation.evidence_basis.map((item, index) => <li key={index}>{item}</li>)}</ul>
          )}
          {actions.length > 0 && (
            <>
              <h3>Suggested Debugging Actions</h3>
              <ul>{actions.map((action, index) => <li key={index}>{action}</li>)}</ul>
            </>
          )}
          {samples.length > 0 && (
            <>
              <h3>Suspicious Samples</h3>
              <div className="table-container">
                <table aria-label="Suspicious samples">
                  <thead><tr>{['Rank', 'Sample ID', 'Loss', 'Gradient norm', 'Suspicion score', 'Evidence']
                    .map((heading) => <th key={heading}>{heading}</th>)}</tr></thead>
                  <tbody>{samples.map((sample) => (
                    <tr key={`${sample.rank}-${sample.sample_id}`}>
                      <td>{sample.rank}</td><td>{sample.sample_id}</td>
                      <td>{formatNumber(sample.loss)}</td><td>{formatNumber(sample.gradient_norm)}</td>
                      <td>{formatNumber(sample.suspicion_score)}</td><td>{sample.explanation}</td>
                    </tr>
                  ))}</tbody>
                </table>
              </div>
            </>
          )}

          <div className="report-toolbar">
            <p className="muted">
              Stored training diagnostic information.
            </p>

            <button
              className="primary-button"
              onClick={downloadReport}
            >
              <Download size={18} />
              Export JSON
            </button>
          </div>

          <details>
            <summary>
              View complete diagnostic report
            </summary>

            <pre>
              {JSON.stringify(report, null, 2)}
            </pre>
          </details>
        </>
      )}
    </section>
  )
}

export default DiagnosticReport
