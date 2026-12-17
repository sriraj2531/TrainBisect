
import {
  describe,
  expect,
  it,
} from 'vitest'

import {
  formatNumber,
  formatLabel,
  formatArtifactValue,
  getGlobalGradientNorm,
  getMaximumStep,
  getParameterNames,
} from '../../utils/formatters'

describe('getGlobalGradientNorm', () => {
  it('uses the recorded aggregate when parameter norms are absent or incomplete', () => {
    expect(getGlobalGradientNorm({ global_grad_norm: 7, parameters: {} })).toBe(7)
    expect(getGlobalGradientNorm({ global_grad_norm: 7, parameters: { head: { gradient_norm: 2 } } })).toBe(7)
  })

  it('preserves non-finite flags and computes legacy norms from parameters', () => {
    const parameters = { head: { gradient_norm: 3 }, body: { gradient_norm: 4 } }
    expect(getGlobalGradientNorm({ parameters })).toBe(5)
    expect(getGlobalGradientNorm({ parameters, non_finite_values: { '/global_grad_norm': 'inf' } })).toBeNull()
    expect(getGlobalGradientNorm({ global_grad_norm: 7, parameters: { head: { gradient_has_nan: true } } })).toBeNull()
  })
})

// --------------------------------------------------
// Number formatting
// --------------------------------------------------

describe('formatNumber', () => {
  it('handles null values', () => {
    expect(formatNumber(null)).toBe('N/A')
  })

  it('handles undefined values', () => {
    expect(formatNumber(undefined)).toBe('N/A')
  })

  it('preserves string values', () => {
    expect(formatNumber('unknown')).toBe('unknown')
  })

  it('converts boolean values to strings', () => {
    expect(formatNumber(true)).toBe('true')
  })

  it('formats positive integers', () => {
    expect(formatNumber(123)).toBe('123')
  })

  it('formats negative integers', () => {
    expect(formatNumber(-25)).toBe('-25')
  })

  it('preserves zero', () => {
    expect(formatNumber(0)).toBe('0')
  })

  it('uses four significant digits by default', () => {
    expect(formatNumber(1.234567)).toBe('1.235')
  })

  it('supports custom precision', () => {
    expect(formatNumber(1.234567, 3)).toBe('1.23')
  })

  it('formats small decimal values', () => {
    expect(formatNumber(0.000123456)).toBe('0.0001235')
  })

  it('handles NaN', () => {
    expect(formatNumber(NaN)).toBe('NaN')
  })

  it('handles positive infinity', () => {
    expect(formatNumber(Infinity)).toBe('Infinity')
  })

  it('handles negative infinity', () => {
    expect(formatNumber(-Infinity)).toBe('-Infinity')
  })
})

// --------------------------------------------------
// Label formatting
// --------------------------------------------------

describe('formatLabel', () => {
  it('handles undefined labels', () => {
    expect(formatLabel(undefined)).toBe('Unknown')
  })

  it('handles empty labels', () => {
    expect(formatLabel('')).toBe('Unknown')
  })

  it('formats a single word', () => {
    expect(formatLabel('loss')).toBe('Loss')
  })

  it('replaces underscores with spaces', () => {
    expect(formatLabel('gradient_norm')).toBe(
      'Gradient Norm'
    )
  })

  it('formats multiple words', () => {
    expect(formatLabel('first_failing_step')).toBe(
      'First Failing Step'
    )
  })
})

// --------------------------------------------------
// Artifact value formatting
// --------------------------------------------------

describe('formatArtifactValue', () => {
  it('formats ordinary numeric fields', () => {
    const record = {
      loss: 0.123456,
    }

    expect(
      formatArtifactValue(record, 'loss')
    ).toBe('0.1235')
  })

  it('handles missing fields', () => {
    expect(
      formatArtifactValue({}, 'loss')
    ).toBe('N/A')
  })

  it('uses non-finite metadata when available', () => {
    const record = {
      loss: null,

      non_finite_values: {
        '/loss': 'NaN',
      },
    }

    expect(
      formatArtifactValue(record, 'loss')
    ).toBe('NaN')
  })

  it('ignores unrelated non-finite metadata', () => {
    const record = {
      loss: 0.5,

      non_finite_values: {
        '/gradient_norm': 'Infinity',
      },
    }

    expect(
      formatArtifactValue(record, 'loss')
    ).toBe('0.5')
  })
})

// --------------------------------------------------
// Maximum training step
// --------------------------------------------------

describe('getMaximumStep', () => {
  it('returns zero for empty metrics', () => {
    expect(getMaximumStep([])).toBe(0)
  })

  it('returns the maximum recorded step', () => {
    expect(
      getMaximumStep([
        { step: 1 },
        { step: 2 },
        { step: 3 },
      ])
    ).toBe(3)
  })

  it('handles unsorted training steps', () => {
    expect(
      getMaximumStep([
        { step: 73 },
        { step: 1 },
        { step: 100 },
        { step: 20 },
      ])
    ).toBe(100)
  })

  it('ignores invalid training steps', () => {
    expect(
      getMaximumStep([
        { step: -5 },
        { step: 100.5 },
        { step: '200' },
        { step: NaN },
        { step: Infinity },
        {},
        { step: 10 },
      ])
    ).toBe(10)
  })
})

// --------------------------------------------------
// Model parameter names
// --------------------------------------------------

describe('getParameterNames', () => {
  it('returns an empty array for empty metrics', () => {
    expect(getParameterNames([])).toEqual([])
  })

  it('handles missing parameter information', () => {
    expect(
      getParameterNames([
        {},
        { parameters: null },
        { parameters: {} },
      ])
    ).toEqual([])
  })

  it('returns sorted parameter names', () => {
    expect(
      getParameterNames([
        {
          parameters: {
            'layer.weight': {},
            'layer.bias': {},
          },
        },
      ])
    ).toEqual([
      'layer.bias',
      'layer.weight',
    ])
  })

  it('removes duplicate parameter names', () => {
    expect(
      getParameterNames([
        {
          parameters: {
            weight: {},
            bias: {},
          },
        },
        {
          parameters: {
            weight: {},
            output: {},
          },
        },
      ])
    ).toEqual([
      'bias',
      'output',
      'weight',
    ])
  })
})
