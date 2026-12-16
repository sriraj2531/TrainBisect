import { useState } from 'react'
import { getErrorMessage, trainBisectApi } from '../api/client'
import { detectorDescriptions } from '../utils/formatters'

const choices = {
  model: [['mlp', 'MLP'], ['cnn', 'CNN']],
  monitor: [['', 'Custom'], ['lite', 'Lite'], ['balanced', 'Balanced'], ['full', 'Full']],
  detector: Object.entries(detectorDescriptions),
  checkpoint: [['fixed_sync', 'Fixed synchronous'], ['fixed_async', 'Fixed asynchronous'],
    ['adaptive_sync', 'Adaptive synchronous'], ['adaptive_async', 'Adaptive asynchronous']],
  fault: [['', 'Healthy control'], ['nan', 'NaN input'], ['inf', 'Infinite input'], ['abnormal', 'Out-of-range input']],
  replay: [['binary', 'Verified binary search'], ['sequential', 'Sequential'], ['auto', 'Automatic']],
  diagnosis: [['on_demand', 'On-demand diagnosis'], ['localization', 'Localization only']],
}

function Choice({ name, label, ...props }) {
  return <label>{label}
    <select name={name} className="form-control" {...props}>
      {choices[name].map(([value, text]) => <option key={value} value={value}>{text}</option>)}
    </select>
  </label>
}

function NumericField({ name, label, initial, min = 1, step = 1, max }) {
  return <label>{label}
    <input name={name} className="form-control" type="number" defaultValue={initial} min={min} step={step} max={max} required />
  </label>
}

export default function TrainingLauncher({ onStarted }) {
  const [detector, setDetector] = useState('v3')
  const [preset, setPreset] = useState('')
  const [starting, setStarting] = useState(false)
  const [error, setError] = useState('')
  const usesRules = detector === 'v6' || detector === 'v7'

  async function start(event) {
    event.preventDefault()
    setStarting(true)
    setError('')
    const form = new FormData(event.currentTarget)
    const number = (key) => Number(form.get(key))
    const options = { model: form.get('model'), fault: form.get('fault') || null, replay_strategy: form.get('replay') }
    if (preset) {
      options.monitoring_preset = preset
    } else {
      Object.assign(options, {
        detector, checkpoint_strategy: form.get('checkpoint'), checkpoint_interval: number('checkpointInterval'),
        diagnostic_mode: form.get('diagnosis'),
      })
    }
    if (!preset && usesRules) {
      options.rules = {
        monitoring_interval: number('ruleInterval'), exploding_gradient: number('gradientLimit'),
        warning_persistence: number('persistence'), critical_persistence: Math.max(3, number('persistence')),
        input_range: [0, 1],
      }
    }
    if (!preset && detector === 'v7') {
      options.hybrid_monitoring = { statistics_interval: number('statisticsInterval'), adaptive: form.has('adaptive') }
    }
    try {
      const run = await trainBisectApi.startRun(options)
      onStarted(run.run_id)
    } catch (problem) {
      setError(getErrorMessage(problem))
    } finally {
      setStarting(false)
    }
  }

  return (
    <details className="panel">
      <summary>Start a training run</summary>
      <form onSubmit={start}>
        <p className="muted">Train a model on the built-in synthetic digit dataset.</p>
        <div className="run-information">
          <Choice name="model" label="Model" />
          <Choice name="monitor" label="Monitoring mode" value={preset} onChange={(event) => setPreset(event.target.value)} />
          {!preset && <>
            <Choice name="detector" label="Detector" value={detector} onChange={(event) => setDetector(event.target.value)} />
            <Choice name="checkpoint" label="Checkpoint strategy" />
            <NumericField name="checkpointInterval" label="Checkpoint interval" initial="8" max="150" />
            <Choice name="diagnosis" label="Diagnostics" />
          </>}
          <Choice name="fault" label="Injected fault" />
          <Choice name="replay" label="Replay strategy" />
          {!preset && usesRules && <>
            <NumericField name="ruleInterval" label="Rule interval" initial={detector === 'v7' ? 4 : 1} key={detector} />
            <NumericField name="gradientLimit" label="Exploding gradient norm" initial="1000" min="0.000001" step="any" />
            <NumericField name="persistence" label="Warning observations" initial="2" />
          </>}
          {!preset && detector === 'v7' && <>
            <NumericField name="statisticsInterval" label="Statistics interval" initial="4" />
            <label><input type="checkbox" name="adaptive" defaultChecked /> Adaptive monitoring</label>
          </>}
        </div>
        {error && <p role="alert">{error}</p>}
        <button type="submit" className="primary-button" disabled={starting}>{starting ? 'Starting…' : 'Start training'}</button>
      </form>
    </details>
  )
}
