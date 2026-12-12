import { spawn } from 'node:child_process'
import { readFile, writeFile, mkdtemp } from 'node:fs/promises'
import { dirname, join, resolve } from 'node:path'
import { setTimeout as delay } from 'node:timers/promises'

const [chromePath, evaluationFile, resultFile, url = 'http://127.0.0.1:5173'] = process.argv.slice(2)
if (!resultFile || !evaluationFile || !chromePath) {
  throw new Error('Usage: node experiments/day8_dashboard.mjs <chrome> <evaluation.json> <browser-results.json> [dashboard-url]')
}
const evaluation = JSON.parse(await readFile(evaluationFile, 'utf8'))
const profile = await mkdtemp(join(dirname(resolve(resultFile)), 'day8-chrome-'))

async function waitFor(read, label) {
  let lastError
  const deadline = Date.now() + 12_000
  while (Date.now() < deadline) {
    try {
      const value = await read()
      if (value) return value
    } catch (error) {
      lastError = error
    }
    await delay(100)
  }
  throw new Error(lastError ? label + ': ' + lastError.message : label)
}

function connect(url) {
  const socket = new WebSocket(url)
  const pending = new Map()
  let nextId = 0
  socket.addEventListener('message', ({ data }) => {
    const { id, result, error } = JSON.parse(data)
    if (pending.has(id)) {
      pending.get(id)(error, result)
      pending.delete(id)
    }
  })
  const ready = new Promise((resolve, reject) => {
    socket.addEventListener('open', resolve, { once: true })
    socket.addEventListener('error', reject, { once: true })
  })
  async function call(method, params = {}) {
    await ready
    const id = ++nextId
    return new Promise((resolve, reject) => {
      const timeout = setTimeout(() => {
        pending.delete(id)
        reject(new Error('Chrome command timed out: ' + method))
      }, 5000)
      pending.set(id, (error, result) => {
        clearTimeout(timeout)
        if (error) reject(new Error(error.message))
        else resolve(result)
      })
      socket.send(JSON.stringify({ id, method, params }))
    })
  }
  async function evaluate(fn, ...args) {
    const expression = '(' + fn + ')(...' + JSON.stringify(args) + ')'
    const result = await call('Runtime.evaluate', { expression, returnByValue: true })
    if (result.exceptionDetails) throw new Error(result.exceptionDetails.text)
    return result.result.value
  }
  return { call, evaluate, close: () => socket.close() }
}

function select(selector, value) {
  const field = document.querySelector(selector)
  if (!field || field.disabled || !Array.from(field.options, (option) => option.value).includes(value)) return false
  field.value = value
  field.dispatchEvent(new Event('change', { bubbles: true }))
  return true
}

function inspect(row, runtime) {
  const section = (title) => Array.from(document.querySelectorAll('section')).find(
    (item) => item.querySelector('h2')?.textContent.trim() === title,
  )
  const overview = section('Selected Run Information')
  const report = section('Diagnostic Report')
  const chart = section('Training Metrics')
  const value = (root, label) => Array.from(root?.querySelectorAll('.run-information span') ?? []).find(
    (span) => span.textContent === label,
  )?.nextElementSibling?.textContent
  const text = (root) => root?.innerText ?? ''
  const detector = row.detector === 'v3' ? 'V3 · Stable' : 'V5 · Experimental high recall'
  const checks = {
    overview: value(overview, 'Run ID') === row.scenario
      && Number(value(overview, 'Current Step')) === runtime.current_step
      && Number(value(overview, 'Current Epoch')) === runtime.current_epoch
      && value(overview, 'Detector') === detector
      && value(overview, 'Training Status') === runtime.phase
      && Boolean(value(overview, 'Latest Loss'))
      && Boolean(value(overview, 'Latest Global Gradient Norm')),
    chart: Boolean(chart?.querySelector('.recharts-line')),
    detectionMarker: !row.report_generated || Boolean(chart?.querySelector('.recharts-reference-line')),
    verifiedWindow: row.window === null || Boolean(chart?.querySelector('.recharts-reference-area')),
    report: row.report_generated
      ? value(report, 'Detected Step') === String(row.detected_step)
        && value(report, 'Verified Window') === (row.window ? '(' + row.window.join(', ') + ']' : 'Unavailable')
        && text(report).includes('Investigation Progress')
        && text(report).includes(row.localization_status === 'investigation_error' ? 'Investigation failed' : 'Investigation finished')
        && Boolean(report?.querySelector('button'))
      : text(report).includes('No diagnostic report available.'),
    samples: (row.top_sample === null ? undefined : String(row.top_sample))
      === report?.querySelector('tbody tr td:nth-child(2)')?.textContent,
  }
  if (row.expected_cause) {
    checks.evidence = text(report).includes('Suggested Debugging Actions')
      && Boolean(value(report, 'Cause Evidence'))
  }
  return checks
}

const chrome = spawn(chromePath, [
  '--headless=new', '--disable-gpu', '--disable-background-networking', '--no-first-run',
  '--no-default-browser-check', '--no-proxy-server', '--remote-debugging-port=0', '--user-data-dir=' + profile,
  '--window-size=1440,1040', url,
], { stdio: 'ignore', windowsHide: true })
let chromeError
chrome.on('error', (error) => { chromeError = error })
let browser
try {
  const port = await waitFor(async () => {
    if (chromeError) throw chromeError
    return (await readFile(join(profile, 'DevToolsActivePort'), 'utf8')).split('\n')[0].trim()
  }, 'Chrome DevTools port unavailable')
  const endpoint = 'http://127.0.0.1:' + port
  const version = await (await fetch(endpoint + '/json/version')).json()
  const page = await waitFor(async () => {
    const entries = await (await fetch(endpoint + '/json/list')).json()
    return entries.find((entry) => entry.type === 'page')
  }, 'Chrome page missing')
  browser = connect(page.webSocketDebuggerUrl)
  const results = []
  for (const row of evaluation.scenarios) {
    try {
      const response = await fetch(url + '/api/runs/' + row.scenario + '/status')
      if (!response.ok) throw new Error('Run status HTTP ' + response.status)
      const runtime = await response.json()
      await waitFor(() => browser.evaluate(select, '#run-selector', row.scenario), 'Run selector unavailable')
      await waitFor(async () => {
        const checks = await browser.evaluate(inspect, row, runtime)
        const failed = Object.keys(checks).filter((key) => !checks[key])
        if (failed.length) throw new Error(failed.join(', '))
        return true
      }, 'Dashboard checks failed')
      await waitFor(() => browser.evaluate(select, '#metric-type', 'global_gradient_norm'), 'Global gradient menu unavailable')
      await waitFor(() => browser.evaluate(() =>
        document.querySelector('.recharts-line') && document.querySelector('.recharts-legend-wrapper')?.textContent.includes('Global Gradient Norm')
      ), 'Global gradient plot unavailable')
      results.push({ scenario: row.scenario, verified: true })
      console.log(row.scenario, 'verified')
    } catch (error) {
      results.push({ scenario: row.scenario, verified: false, error: error.message })
      console.error(row.scenario, error.message)
    }
  }
  await writeFile(resultFile, JSON.stringify({ browser: version.Browser, scenarios: results }, null, 2) + '\n')
  if (results.some((row) => !row.verified)) process.exitCode = 1
} finally {
  browser?.close()
  chrome.kill()
}
