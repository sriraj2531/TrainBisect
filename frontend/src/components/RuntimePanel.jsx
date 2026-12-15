import { formatNumber } from '../utils/formatters'

export default function RuntimePanel({ status }) {
  const runtime = status?.runtime
  if (!runtime) return null
  const writes = runtime.checkpoint_writes ?? {}
  const storage = runtime.checkpoint_storage ?? {}
  const replay = runtime.replay ?? {}
  const ms = (seconds) => seconds == null ? 'Unavailable' : `${formatNumber(seconds * 1000)} ms`
  const values = [
    ['Checkpoint strategy', runtime.checkpoint_strategy?.replaceAll('_', ' ')],
    ['Checkpoint interval', runtime.checkpoint_interval],
    ['Pending writes', runtime.pending_writes],
    ['Committed storage', `${formatNumber((storage.bytes ?? 0) / 1024 ** 2)} MiB`],
    ['Earliest recoverable step', storage.earliest_recoverable_step],
    ['Collection (excluding forward hooks)', ms(runtime.metric_seconds)],
    ['Detector', ms(runtime.detector_seconds)],
    ['Logging', ms(runtime.logging_seconds)],
    ['Checkpoint blocking', ms(runtime.checkpoint_blocking_seconds)],
    ['Checkpoint capture', ms(writes.capture_seconds)],
    ['Device transfer', ms(writes.transfer_seconds)],
    ['Serialization', ms(writes.serialization_seconds)],
    ['Replay', replay.localization_duration_ms == null ? null : `${formatNumber(replay.localization_duration_ms)} ms`],
    ['Replayed steps', replay.replayed_steps],
    ['Investigation', ms(runtime.diagnosis_seconds)],
  ]
  return <section className="panel">
    <h2>Runtime and checkpoints</h2>
    <div className="run-information">
      {values.map(([label, value]) => <div key={label}><span>{label}</span><strong>{value ?? 'Unavailable'}</strong></div>)}
    </div>
    <details>
      <summary>Checkpoint timeline ({status.checkpoints?.length ?? 0})</summary>
      <ol>{status.checkpoints?.map((path) => <li key={path}>{path}</li>)}</ol>
      {runtime.interval_changes?.length > 0 && <ul>
        {runtime.interval_changes.map(({ step, interval }) => <li key={step}>Step {step} · every {interval} steps</li>)}
      </ul>}
    </details>
  </section>
}
