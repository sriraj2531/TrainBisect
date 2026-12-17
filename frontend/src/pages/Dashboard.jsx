import { useEffect, useState } from 'react'

import {
  Database,
  Activity,
  AlertTriangle,
  FileText,
  HardDrive,
  RefreshCw,
} from 'lucide-react'

import Header from '../components/Header'
import MetricCard from '../components/MetricCard'
import LoadingSpinner from '../components/LoadingSpinner'
import ErrorMessage from '../components/ErrorMessage'

import RunSelector from '../components/RunSelector'
import RunComparison from '../components/RunComparison'
import TrainingChart from '../components/TrainingChart'
import AnomalyTable from '../components/AnomalyTable'
import BisectionPanel from '../components/BisectionPanel'
import DiagnosticReport from '../components/DiagnosticReport'
import TrainingLauncher from '../components/TrainingLauncher'
import RuntimePanel from '../components/RuntimePanel'
import DetectorComparison from '../components/DetectorComparison'

import {
  trainBisectApi,
  getErrorMessage,
} from '../api/client'

import {
  detectorDescriptions,
  formatNumber,
  getGlobalGradientNorm,
  getMaximumStep,
} from '../utils/formatters'

function RunDetails({
  run,
  supportedExperiments,
}) {
  const [metrics, setMetrics] = useState([])
  const [anomalies, setAnomalies] = useState([])
  const [report, setReport] = useState(null)
  const [status, setStatus] = useState(null)

  const [loading, setLoading] = useState(true)
  const [errors, setErrors] = useState([])
  const [requestId, setRequestId] = useState(0)

  useEffect(() => {
    let active = true
    let pollTimer

    async function loadArtifacts() {
      const liveRun = run.run_id.startsWith('dashboard-') && trainBisectApi.getRun
        ? await trainBisectApi.getRun(run.run_id).catch(() => run)
        : run
      const requests = [
        liveRun.has_metrics
          ? trainBisectApi.getMetrics(run.run_id)
          : Promise.resolve([]),

        liveRun.has_anomalies
          ? trainBisectApi.getAnomalies(run.run_id)
          : Promise.resolve([]),

        liveRun.has_report
          ? trainBisectApi.getReport(run.run_id)
          : Promise.resolve(null),

        trainBisectApi.getStatus
          ? trainBisectApi.getStatus(run.run_id)
          : Promise.resolve(null),
      ]

      const results =
        await Promise.allSettled(requests)

      if (!active) return

      const artifactNames = [
        'Metrics',
        'Anomalies',
        'Diagnostic report',
        'Run status',
      ]

      const artifactErrors = []

      results.forEach((result, index) => {
        if (result.status === 'rejected') {
          artifactErrors.push(
            `${artifactNames[index]}: ${getErrorMessage(
              result.reason
            )}`
          )
        }
      })

      setMetrics(
        results[0].status === 'fulfilled'
          ? results[0].value
          : []
      )

      setAnomalies(
        results[1].status === 'fulfilled'
          ? results[1].value
          : []
      )

      const liveStatus = results[3].status === 'fulfilled' ? results[3].value : null
      let diagnosis =
        results[2].status === 'fulfilled'
          ? results[2].value
          : null
      if (liveStatus?.has_report && !liveRun.has_report) {
        try {
          diagnosis = await trainBisectApi.getReport(run.run_id)
        } catch (error) {
          artifactErrors.push(`Diagnostic report: ${getErrorMessage(error)}`)
        }
      }
      if (!active) return
      setReport(diagnosis)
      setStatus(liveStatus)

      setErrors(artifactErrors)
      setLoading(false)
      if (['running', 'investigating'].includes(liveStatus?.phase)) {
        pollTimer = setTimeout(loadArtifacts, 2000)
      }
    }

    void loadArtifacts()

    return () => {
      active = false
      clearTimeout(pollTimer)
    }
  }, [
    run,
    requestId,
  ])

  function retry() {
    setLoading(true)
    setErrors([])
    setRequestId((previous) => previous + 1)
  }

  if (loading) {
    return (
      <LoadingSpinner
        message={`Loading run: ${run.run_id}`}
      />
    )
  }

  const maximumStep = getMaximumStep(metrics)

  const experimentId = metrics[0]?.run_id
  const latest = metrics.reduce((best, metric) => !best || metric.step > best.step ? metric : best, null)
  const displayedDetector = detectorDescriptions[status?.detector_mode]
    ?? status?.detector_mode?.toUpperCase() ?? 'Unknown'

  const experimentSupported =
    (status?.experiment_id === 'digit-mlp' ||
      (typeof experimentId === 'string' && supportedExperiments.includes(experimentId))) &&
    metrics.every(
      (metric) => metric.run_id === experimentId
    )

  return (
    <>
      {errors.length > 0 && (
        <ErrorMessage
          message={errors.join(' | ')}
          onRetry={retry}
        />
      )}

      <section className="panel">
        <h2>Selected Run Information</h2>

        <div className="run-information">
          <div>
            <span>Run ID</span>
            <strong>{run.run_id}</strong>
          </div>

          <div>
            <span>Experiment</span>
            <strong>
              {status?.experiment_id ?? experimentId ?? 'Unknown'}
            </strong>
          </div>

          <div>
            <span>Recorded Steps</span>
            <strong>{metrics.length}</strong>
          </div>

          <div>
            <span>Maximum Step</span>
            <strong>{maximumStep}</strong>
          </div>

          <div>
            <span>Recorded Anomalies</span>
            <strong>
              {run.has_anomalies || anomalies.length
                ? errors.some((error) =>
                    error.startsWith('Anomalies:')
                  )
                  ? 'Unavailable'
                  : anomalies.length
                : 'Unavailable'}
            </strong>
          </div>

          <div>
            <span>Checkpoints</span>
            <strong>
              {status?.checkpoint_count ?? run.checkpoint_count}
            </strong>
          </div>
        </div>
        {status && (
          <div className="run-information">
            <div><span>Training Status</span><strong>{status.phase}</strong></div>
            <div><span>Detector</span><strong>{displayedDetector}</strong></div>
            {(latest?.monitoring_mode || status.monitoring_mode) &&
              <div><span>Monitoring mode</span><strong>{status.monitoring_mode ?? latest.monitoring_mode}</strong></div>}
            {status.fault_step && status.detected_step && status.detected_step >= status.fault_step &&
              <div><span>Detection latency</span><strong>{status.detected_step - status.fault_step} steps</strong></div>}
            <div><span>Current Epoch</span><strong>{latest?.epoch ?? status.current_epoch ?? 'Unavailable'}</strong></div>
            <div><span>Current Step</span><strong>{Math.max(maximumStep, status.current_step ?? 0)}</strong></div>
            <div><span>Latest Loss</span><strong>{formatNumber(latest?.loss)}</strong></div>
            <div><span>Latest Global Gradient Norm</span><strong>{formatNumber(getGlobalGradientNorm(latest))}</strong></div>
          </div>
        )}
        {status?.error && <p role="alert">Training failed ({status.error}).</p>}
        {status?.detector_mode === 'v5' && (
          <p className="muted">Day 7 recorded two false stops in ten clean V5 runs.</p>
        )}
      </section>

      <RuntimePanel status={status} />

      <TrainingChart
        metrics={metrics}
        anomalies={anomalies}
        report={report}
      />

      <AnomalyTable
        anomalies={anomalies}
      />

      <BisectionPanel
        key={`${run.run_id}-${maximumStep}`}
        run={{
          ...run,
          has_metrics: run.has_metrics || metrics.length > 0,
          checkpoint_count: status?.checkpoint_count ?? run.checkpoint_count,
        }}
        maximumStep={maximumStep}
        experimentSupported={experimentSupported}
      />

      <DiagnosticReport
        report={report}
        runId={run.run_id}
        status={status}
      />
    </>
  )
}

function Dashboard() {
  const [health, setHealth] = useState(null)

  const [dashboard, setDashboard] =
    useState(null)

  const [selectedRunId, setSelectedRunId] =
    useState('')

  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [requestId, setRequestId] = useState(0)

  useEffect(() => {
    let active = true

    async function loadDashboard() {
      try {
        const healthData =
          await trainBisectApi.getHealth()

        if (!active) return

        setHealth(healthData)

        const dashboardData =
          await trainBisectApi.getDashboard()

        if (!active) return

        setDashboard(dashboardData)

        setSelectedRunId((previous) => {
          const exists = dashboardData.runs.some(
            (run) => run.run_id === previous
          )

          return exists
            ? previous
            : dashboardData.runs[0]?.run_id ?? ''
        })
      } catch (err) {
        if (active) {
          setError(getErrorMessage(err))
        }
      } finally {
        if (active) {
          setLoading(false)
        }
      }
    }

    void loadDashboard()

    return () => {
      active = false
    }
  }, [requestId])

  function refreshDashboard() {
    setLoading(true)
    setError('')
    setHealth(null)

    setRequestId((previous) => previous + 1)
  }

  const summary = dashboard?.summary
  const runs = dashboard?.runs ?? []

  const selectedRun = runs.find(
    (run) => run.run_id === selectedRunId
  )

  const supportedExperiments =
    dashboard?.supported_experiments ?? []

  return (
    <div className="dashboard">
      <Header
        connected={health?.status === 'healthy'}
      />

      <main className="dashboard-content">
        <div className="dashboard-heading">
          <div className="page-heading">
            <h2>Dashboard Overview</h2>

            <p>
              Monitor, analyze and localize machine
              learning training failures.
            </p>
          </div>

          <button
            className="primary-button"
            disabled={loading}
            onClick={refreshDashboard}
          >
            <RefreshCw size={18} />
            Refresh
          </button>
        </div>

        {loading ? (
          <LoadingSpinner />
        ) : error ? (
          <ErrorMessage
            message={error}
            onRetry={refreshDashboard}
          />
        ) : (
          <>
            <div className="metrics-grid">
              <MetricCard
                title="Total Training Runs"
                value={summary?.total_runs}
                icon={<Database size={22} />}
              />

              <MetricCard
                title="Runs with Metrics"
                value={summary?.runs_with_metrics}
                icon={<Activity size={22} />}
              />

              <MetricCard
                title="Runs with Anomaly Artifacts"
                value={summary?.runs_with_anomalies}
                icon={<AlertTriangle size={22} />}
              />

              <MetricCard
                title="Diagnostic Reports"
                value={summary?.runs_with_reports}
                icon={<FileText size={22} />}
              />

              <MetricCard
                title="Total Checkpoints"
                value={summary?.total_checkpoints}
                icon={<HardDrive size={22} />}
              />
            </div>

            <section className="panel">
              <h2>Supported Experiments</h2>

              <div className="experiment-list">
                {supportedExperiments.length === 0 ? (
                  <p className="muted">
                    No registered experiments.
                  </p>
                ) : (
                  supportedExperiments.map(
                    (experiment) => (
                      <span
                        key={experiment}
                        className="experiment-tag"
                      >
                        {experiment}
                      </span>
                    )
                  )
                )}
              </div>
            </section>

            {trainBisectApi.startRun && <TrainingLauncher onStarted={(runId) => {
              setSelectedRunId(runId)
              refreshDashboard()
            }} />}
            {trainBisectApi.getBenchmark && <DetectorComparison />}

            <RunSelector
              runs={runs}
              selectedRunId={selectedRunId}
              onSelect={setSelectedRunId}
            />

            {selectedRun && runs.length > 1 && (
              <RunComparison key={`compare-${selectedRun.run_id}`} runId={selectedRun.run_id} runs={runs} />
            )}

            {selectedRun && (
              <RunDetails
                key={selectedRun.run_id}
                run={selectedRun}
                supportedExperiments={
                  supportedExperiments
                }
              />
            )}
          </>
        )}
      </main>

      <footer className="dashboard-footer">
        TrainBisect — Checkpoint-Assisted
        Training Failure Localization
      </footer>
    </div>
  )
}

export default Dashboard
