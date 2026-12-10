import { useState } from 'react'

import {
  Binary,
  Play,
  CheckCircle,
  AlertTriangle,
} from 'lucide-react'

import {
  trainBisectApi,
  getErrorMessage,
} from '../api/client'

import MetricCard from './MetricCard'
import FailureTimeline from './FailureTimeline'
import LoadingSpinner from './LoadingSpinner'
import ErrorMessage from './ErrorMessage'

function BisectionPanel({
  run,
  maximumStep,
  experimentSupported,
}) {
  const [startStep, setStartStep] = useState('0')

  const [endStep, setEndStep] = useState(
    String(maximumStep)
  )

  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [execution, setExecution] = useState(null)

  const canReplay =
    run.has_metrics &&
    run.checkpoint_count > 0 &&
    maximumStep > 0 &&
    experimentSupported

  async function handleSubmit(event) {
    event.preventDefault()

    if (loading || !canReplay) {
      return
    }

    setError('')
    setExecution(null)

    const start = Number(startStep)
    const end = Number(endStep)

    if (
      startStep.trim() === '' ||
      endStep.trim() === '' ||
      !Number.isInteger(start) ||
      !Number.isInteger(end)
    ) {
      setError('Training steps must be integers.')
      return
    }

    if (start < 0 || end <= start) {
      setError(
        'Expected 0 <= start step < end step.'
      )
      return
    }

    if (end > maximumStep) {
      setError(
        `End step cannot exceed ${maximumStep}.`
      )
      return
    }

    try {
      setLoading(true)

      const result = await trainBisectApi.bisect(
        run.run_id,
        start,
        end
      )

      setExecution({
        result,
        startStep: start,
        endStep: end,
      })
    } catch (err) {
      setError(getErrorMessage(err))
    } finally {
      setLoading(false)
    }
  }

  const result = execution?.result

  return (
    <section className="panel">
      <h2 className="section-heading">
        <Binary size={22} />
        Failure Localization
      </h2>

      {!canReplay ? (
        <div className="warning-message">
          <AlertTriangle size={20} />

          <span>
            Replay prerequisites are unavailable.
            A supported experiment, training metrics,
            and checkpoints are required.
          </span>
        </div>
      ) : (
        <>
          <p className="muted">
            Search for the first failing training step
            using checkpoint-assisted replay.
          </p>

          <p className="chart-note">
            Maximum recorded step: {maximumStep}.
            The starting step must be healthy.
            The backend verifies replay eligibility.
          </p>

          <form
            className="bisection-form"
            onSubmit={handleSubmit}
          >
            <div className="form-group">
              <label htmlFor="start-step">
                Start Step
              </label>

              <input
                id="start-step"
                className="form-control"
                type="number"
                min={0}
                max={maximumStep - 1}
                step={1}
                required
                disabled={loading}
                value={startStep}
                onChange={(event) =>
                  setStartStep(event.target.value)
                }
              />
            </div>

            <div className="form-group">
              <label htmlFor="end-step">
                End Step
              </label>

              <input
                id="end-step"
                className="form-control"
                type="number"
                min={1}
                max={maximumStep}
                step={1}
                required
                disabled={loading}
                value={endStep}
                onChange={(event) =>
                  setEndStep(event.target.value)
                }
              />
            </div>

            <button
              type="submit"
              className="primary-button"
              disabled={loading}
            >
              <Play size={18} />

              {loading
                ? 'Running Bisection...'
                : 'Run Bisection'}
            </button>
          </form>
        </>
      )}

      {loading && (
        <LoadingSpinner
          message="Replaying training and verifying the failure..."
        />
      )}

      {error && (
        <ErrorMessage message={error} />
      )}

      {result && (
        <div className="bisection-results">
          <div
            className={
              result.failure_found
                ? 'result-banner result-failure'
                : 'result-banner result-success'
            }
          >
            {result.failure_found ? (
              <AlertTriangle size={24} />
            ) : (
              <CheckCircle size={24} />
            )}

            <strong>
              {result.failure_found
                ? 'Training Failure Localized'
                : 'No Failure Found'}
            </strong>
          </div>

          <div className="metrics-grid">
            <MetricCard
              title="First Failing Step"
              value={result.first_failing_step}
              variant="danger"
            />

            <MetricCard
              title="Last Healthy Step"
              value={result.last_healthy_step}
              variant="success"
            />

            <MetricCard
              title="Bisection Iterations"
              value={result.iterations}
            />

            <MetricCard
              title="Replay Invocations"
              value={result.replay_count}
            />

            <MetricCard
              title="Replayed Steps"
              value={result.replayed_steps}
            />
          </div>

          <FailureTimeline
            result={result}
            startStep={execution.startStep}
            endStep={execution.endStep}
          />
        </div>
      )}
    </section>
  )
}

export default BisectionPanel