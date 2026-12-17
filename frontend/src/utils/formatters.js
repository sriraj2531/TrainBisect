export function formatNumber(value, digits = 4) {
    if (value === null || value === undefined) {
      return 'N/A'
    }
  
    if (typeof value !== 'number') {
      return String(value)
    }
  
    if (!Number.isFinite(value)) {
      return String(value)
    }
  
    if (Number.isInteger(value)) {
      return String(value)
    }
  
    return Number(value.toPrecision(digits)).toString()
  }
  
  export function formatLabel(value) {
    if (!value) return 'Unknown'
  
    return String(value)
      .replace(/_/g, ' ')
      .replace(/\b\w/g, (character) =>
        character.toUpperCase()
      )
  }
  
  export function formatArtifactValue(record, field) {
    const nonFinite =
      record.non_finite_values?.[`/${field}`]
  
    if (nonFinite !== undefined) {
      return String(nonFinite)
    }
  
    return formatNumber(record[field])
  }
  
  export function getMaximumStep(metrics) {
    return metrics.reduce((maximum, metric) => {
      if (
        Number.isInteger(metric.step) &&
        metric.step > maximum
      ) {
        return metric.step
      }
  
      return maximum
    }, 0)
  }
  
  export function getParameterNames(metrics) {
    const names = new Set()
  
    for (const metric of metrics) {
      for (const name of Object.keys(
        metric.parameters ?? {}
      )) {
        names.add(name)
      }
    }
  
    return [...names].sort()
  }
export function getGlobalGradientNorm(metric) {
  const parameters = Object.entries(metric?.parameters ?? {})
  const markers = metric?.non_finite_values ?? {}
  if (markers['/global_grad_norm']) return null
  const norms = []
  for (const [name, parameter] of parameters) {
    const key = name.replaceAll('~', '~0').replaceAll('/', '~1')
    if (parameter?.gradient_has_nan || parameter?.gradient_has_inf ||
        markers[`/parameters/${key}/gradient_norm`]) return null
    if (Number.isFinite(parameter?.gradient_norm)) norms.push(parameter.gradient_norm)
  }
  if (Number.isFinite(metric?.global_grad_norm)) return metric.global_grad_norm
  const norm = norms.length ? Math.hypot(...norms) : null
  return Number.isFinite(norm) ? norm : null
}

export const detectorDescriptions = {
  v1: 'V1 · Legacy',
  v2: 'V2 · Adaptive statistical',
  v3: 'V3 · Stable',
  v5: 'V5 · Experimental high recall',
  v6: 'V6 · Lightweight rule-based',
  v7: 'V7 · Adaptive hybrid',
}
