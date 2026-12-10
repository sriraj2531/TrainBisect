import { Database, Check, X } from 'lucide-react'

function ArtifactStatus({ available, label }) {
  return (
    <span
      className={`artifact-status ${
        available
          ? 'artifact-available'
          : 'artifact-unavailable'
      }`}
    >
      {available ? (
        <Check size={16} />
      ) : (
        <X size={16} />
      )}

      {label}
    </span>
  )
}

function RunSelector({
  runs,
  selectedRunId,
  onSelect,
  disabled = false,
}) {
  const selectedRun = runs.find(
    (run) => run.run_id === selectedRunId
  )

  return (
    <section className="panel">
      <h2 className="section-heading">
        <Database size={22} />
        Training Run Selection
      </h2>

      {runs.length === 0 ? (
        <p className="muted">
          No training runs are available.
          Generate a training run to get started.
        </p>
      ) : (
        <>
          <label htmlFor="run-selector">
            Select a training run
          </label>

          <select
            id="run-selector"
            className="form-control"
            value={selectedRunId}
            disabled={disabled}
            onChange={(event) =>
              onSelect(event.target.value)
            }
          >
            <option value="">
              Choose a training run
            </option>

            {runs.map((run) => (
              <option
                key={run.run_id}
                value={run.run_id}
              >
                {run.run_id}
              </option>
            ))}
          </select>

          {selectedRun && (
            <div className="artifact-status-grid">
              <ArtifactStatus
                available={selectedRun.has_metrics}
                label="Metrics"
              />

              <ArtifactStatus
                available={selectedRun.has_anomalies}
                label="Anomaly artifact"
              />

              <ArtifactStatus
                available={selectedRun.has_report}
                label="Diagnostic report"
              />

              <ArtifactStatus
                available={
                  selectedRun.checkpoint_count > 0
                }
                label={`${selectedRun.checkpoint_count} Checkpoints`}
              />
            </div>
          )}
        </>
      )}
    </section>
  )
}

export default RunSelector