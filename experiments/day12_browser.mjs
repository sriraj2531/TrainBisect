import { spawn } from 'node:child_process'
import { mkdtemp, readFile, writeFile } from 'node:fs/promises'
import { dirname, join, resolve } from 'node:path'
import { setTimeout as delay } from 'node:timers/promises'

const [chromePath, resultFile, url = 'http://127.0.0.1:5173'] = process.argv.slice(2)
if (!chromePath || !resultFile) throw new Error('Usage: node experiments/day12_browser.mjs <chrome> <results.json> [dashboard-url]')

async function waitFor(check, label) {
  const deadline = Date.now() + 45_000
  let lastError
  while (Date.now() < deadline) {
    try {
      const result = await check()
      if (result) return result
    } catch (error) {
      lastError = error
    }
    await delay(150)
  }
  throw Error(lastError ? `${label} (${lastError.message})` : label)
}

const profile = await mkdtemp(join(dirname(resolve(resultFile)), 'day12-chrome-'))
const chrome = spawn(chromePath, [
  '--headless=new', '--disable-gpu', '--disable-background-networking', '--no-first-run',
  '--no-default-browser-check', '--no-proxy-server', '--remote-debugging-port=0',
  `--user-data-dir=${profile}`, '--window-size=1440,1040', url,
], { stdio: 'ignore', windowsHide: true })
let socket
try {
  const port = await waitFor(async () => (await readFile(join(profile, 'DevToolsActivePort'), 'utf8')).split('\n')[0],
    'Chrome did not publish a DevTools port')
  const endpoint = `http://127.0.0.1:${port}`
  const version = await (await fetch(`${endpoint}/json/version`)).json()
  const page = await waitFor(async () => (await (await fetch(`${endpoint}/json/list`)).json())
    .find((entry) => entry.type === 'page' && entry.url.startsWith(url)),
    'Chrome did not open a page')
  socket = new WebSocket(page.webSocketDebuggerUrl)
  await new Promise((accept, reject) => {
    socket.addEventListener('open', accept, { once: true })
    socket.addEventListener('error', reject, { once: true })
  })
  let sequence = 0
  function evaluate(fn, ...args) {
    const id = ++sequence
    return new Promise((accept, reject) => {
      function listener({ data }) {
        const reply = JSON.parse(data)
        if (reply.id !== id) return
        clearTimeout(timer)
        socket.removeEventListener('message', listener)
        if (reply.error || reply.result.exceptionDetails) reject(Error(JSON.stringify(reply)))
        else accept(reply.result.result.value)
      }
      const timer = setTimeout(() => {
        socket.removeEventListener('message', listener)
        reject(Error('Browser evaluation timed out'))
      }, 5000)
      const expression = `(${fn})(...${JSON.stringify(args)})`
      socket.addEventListener('message', listener)
      socket.send(JSON.stringify({ id, method: 'Runtime.evaluate', params: { expression, returnByValue: true } }))
    })
  }

  function select(name, value) {
    const field = document.querySelector(`select[name="${name}"]`)
    field.value = value
    field.dispatchEvent(new Event('change', { bubbles: true }))
  }

  function value(label) {
    return Array.from(document.querySelectorAll('.run-information span')).find((entry) => entry.textContent === label)
      ?.nextElementSibling?.textContent
  }

  const scenarios = [
    { detector: 'v6', model: 'mlp', fault: '', phase: 'completed', strategy: 'fixed_async' },
    { detector: 'v7', model: 'cnn', fault: 'nan', phase: 'stopped', strategy: 'adaptive_async' },
    { preset: 'lite', detector: 'v3', model: 'mlp', fault: '', phase: 'completed', tier: 'lightweight' },
    { preset: 'balanced', detector: 'v3', model: 'cnn', fault: 'nan', phase: 'stopped', tier: 'diagnosis' },
    { preset: 'full', detector: 'v3', model: 'mlp', fault: '', phase: 'completed', tier: 'enhanced' },
  ]
  const results = []
  for (const scenario of scenarios) {
    const existing = new Set((await (await fetch(`${url}/api/runs`)).json()).runs.map((run) => run.run_id))
    await waitFor(() => evaluate(() => Boolean(document.querySelector('select[name="model"]'))), 'Run form unavailable')
    await evaluate(() => {
      document.querySelector('select[name="model"]').closest('details').open = true
      return true
    })
    await evaluate(select, 'monitor', scenario.preset ?? '')
    const options = [['model', scenario.model], ['fault', scenario.fault]]
    if (!scenario.preset) options.push(['detector', scenario.detector], ['checkpoint', scenario.strategy])
    for (const [name, option] of options) {
      await evaluate(select, name, option)
    }
    await evaluate(() => {
      document.querySelector('select[name="model"]').form.requestSubmit()
      return true
    })
    const runId = await waitFor(async () => {
      const run = await evaluate(value, 'Run ID')
      if (!run?.startsWith('dashboard-') || existing.has(run)) return false
      return run
    }, 'New run did not appear')
    await waitFor(async () => (await evaluate(value, 'Training Status')) === scenario.phase, 'Run did not reach the expected phase')
    const details = await evaluate((fault, tier, detector) => ({
      timeline: Boolean(Array.from(document.querySelectorAll('summary')).find((entry) => entry.textContent.startsWith('Checkpoint timeline'))),
      visualization: Boolean(document.querySelector('.recharts-wrapper')),
      evidence: !fault || document.body.innerText.includes(detector === 'v3' ? 'Non Finite Loss' : 'Nan Loss'),
      report: !fault || document.body.innerText.includes('Diagnostic Report'),
      tier: !tier || document.body.innerText.includes(`Current tier ${tier}`)
        && document.body.innerText.includes('Monitoring transitions'),
    }), scenario.fault, scenario.tier, scenario.detector)
    const status = await (await fetch(`${url}/api/runs/${runId}/status`)).json()
    if (Object.values(details).some((passed) => !passed) || status.detector_mode !== scenario.detector ||
        (scenario.strategy && status.runtime?.checkpoint_strategy !== scenario.strategy) ||
        (scenario.preset && (status.monitoring_preset !== scenario.preset || status.monitoring_tier !== scenario.tier))) {
      throw Error(`Dashboard checks failed for ${runId}: ${JSON.stringify({
        ...details, detector: status.detector_mode, strategy: status.runtime?.checkpoint_strategy,
      })}`)
    }
    let replay_step = null
    if (scenario.fault) {
      await evaluate(() => {
        const button = Array.from(document.querySelectorAll('button')).find((item) => item.textContent.includes('Run Bisection'))
        button.click()
        return true
      })
      await waitFor(() => evaluate(() => document.body.innerText.includes('First Failing Step')), 'Manual replay result unavailable')
      const report = await (await fetch(`${url}/api/runs/${runId}/report`)).json()
      replay_step = report.localization.first_failing_step
      if (report.localization_status !== 'verified' || replay_step !== status.fault_step) {
        throw Error(`Unexpected verified replay boundary: ${replay_step}`)
      }
    }
    results.push({ ...scenario, run_id: runId, replay_step, checks: details })
    console.log(`${scenario.preset ?? scenario.detector} ${scenario.phase} verified`)
  }
  await writeFile(resultFile, JSON.stringify({ browser: version.Browser, scenarios: results }, null, 2) + '\n')
} finally {
  socket?.close()
  chrome.kill()
}
