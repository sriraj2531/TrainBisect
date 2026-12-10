
import { describe, expect, it, vi } from 'vitest'
import { render, screen } from '@testing-library/react'

import userEvent from '@testing-library/user-event'

import TrainingChart from '../../components/TrainingChart'

vi.mock('recharts', () => ({
  ResponsiveContainer: ({ children }) => (
    <div>{children}</div>
  ),

  LineChart: ({ data, children }) => (
    <div
      data-testid="line-chart"
      data-chart={JSON.stringify(data)}
    >
      {children}
    </div>
  ),

  Line: ({ dataKey, name, connectNulls }) => (
    <div
      data-testid="chart-line"
      data-key={dataKey}
      data-name={name}
      data-connect-nulls={String(connectNulls)}
    />
  ),

  ReferenceLine: ({ x }) => (
    <div
      data-testid="reference-line"
      data-step={x}
    />
  ),

  XAxis: () => null,
  YAxis: () => null,
  CartesianGrid: () => null,
  Legend: () => null,

  Tooltip: ({ formatter, labelFormatter }) => (
    <div data-testid="chart-tooltip">
      {formatter(1.234567)}
      {' | '}
      {labelFormatter(10)}
    </div>
  ),
}))

const metrics = [
  {
    step: 3,
    epoch: 1,
    loss: 0.3,
    parameters: {
      'layer.weight': {
        gradient_norm: 0.9,
        weight_norm: 4,
      },
      'layer.bias': {
        gradient_norm: 0.2,
        weight_norm: 1,
      },
    },
  },
  {
    step: 1,
    epoch: 1,
    loss: 0.8,
    parameters: {
      'layer.weight': {
        gradient_norm: 0.5,
        weight_norm: 3,
      },
      'layer.bias': {
        gradient_norm: 0.1,
        weight_norm: 0.8,
      },
    },
  },
  {
    step: 2,
    epoch: 1,
    loss: 0.5,
    parameters: {
      'layer.weight': {
        gradient_norm: 0.7,
        weight_norm: 3.5,
      },
    },
  },
]

function renderChart(overrides = {}) {
  return render(
    <TrainingChart
      metrics={metrics}
      {...overrides}
    />
  )
}

function getChartData() {
  return JSON.parse(
    screen
      .getByTestId('line-chart')
      .getAttribute('data-chart')
  )
}

async function selectMetric(user, metric) {
  await user.selectOptions(
    screen.getByLabelText('Metric'),
    metric
  )
}

describe('TrainingChart', () => {
  it('renders the training metrics heading', () => {
    renderChart()

    expect(
      screen.getByRole('heading', {
        name: 'Training Metrics',
      })
    ).toBeInTheDocument()
  })

  it('displays an empty metrics state', () => {
    renderChart({ metrics: [] })

    expect(
      screen.getByText('No training metrics available.')
    ).toBeInTheDocument()
  })

  it('hides metric controls for empty metrics', () => {
    renderChart({ metrics: [] })

    expect(
      screen.queryByLabelText('Metric')
    ).not.toBeInTheDocument()
  })

  it('selects training loss by default', () => {
    renderChart()

    expect(
      screen.getByLabelText('Metric')
    ).toHaveValue('loss')

    expect(
      screen.getByTestId('chart-line')
    ).toHaveAttribute('data-key', 'loss')
  })

  it('provides all three metric options', () => {
    renderChart()

    expect(
      screen.getByRole('option', {
        name: 'Training Loss',
      })
    ).toBeInTheDocument()

    expect(
      screen.getByRole('option', {
        name: 'Gradient Norm',
      })
    ).toBeInTheDocument()

    expect(
      screen.getByRole('option', {
        name: 'Weight Norm',
      })
    ).toBeInTheDocument()
  })

  it('sorts chart data by training step', () => {
    renderChart()

    expect(
      getChartData().map((record) => record.step)
    ).toEqual([1, 2, 3])
  })

  it('preserves finite loss values', () => {
    renderChart()

    expect(
      getChartData().map((record) => record.loss)
    ).toEqual([0.8, 0.5, 0.3])
  })

  it('preserves epoch information', () => {
    renderChart()

    expect(
      getChartData().map((record) => record.epoch)
    ).toEqual([1, 1, 1])
  })

  it('filters out non-integer training steps', () => {
    renderChart({
      metrics: [
        ...metrics,
        { step: 1.5, loss: 10 },
        { step: '4', loss: 10 },
        { step: NaN, loss: 10 },
        { loss: 10 },
      ],
    })

    expect(
      getChartData().map((record) => record.step)
    ).toEqual([1, 2, 3])
  })

  it('converts non-finite loss values to null', () => {
    renderChart({
      metrics: [
        { step: 1, loss: 0.5 },
        { step: 2, loss: NaN },
        { step: 3, loss: Infinity },
        { step: 4, loss: -Infinity },
        { step: 5, loss: null },
      ],
    })

    expect(
      getChartData().map((record) => record.loss)
    ).toEqual([0.5, null, null, null, null])
  })

  it('preserves zero as a valid loss value', () => {
    renderChart({
      metrics: [{ step: 1, loss: 0 }],
    })

    expect(getChartData()[0].loss).toBe(0)
  })

  it('displays an empty state without finite values', () => {
    renderChart({
      metrics: [
        { step: 1, loss: NaN },
        { step: 2, loss: Infinity },
      ],
    })

    expect(
      screen.getByText(/No finite values are available/)
    ).toBeInTheDocument()

    expect(
      screen.queryByTestId('line-chart')
    ).not.toBeInTheDocument()
  })

  it('does not connect missing chart values', () => {
    renderChart()

    expect(
      screen.getByTestId('chart-line')
    ).toHaveAttribute(
      'data-connect-nulls',
      'false'
    )
  })

  it('hides parameter selection for training loss', () => {
    renderChart()

    expect(
      screen.queryByLabelText('Model Parameter')
    ).not.toBeInTheDocument()
  })

  it('supports gradient norm selection', async () => {
    const user = userEvent.setup()

    renderChart()

    await selectMetric(user, 'gradient_norm')

    expect(
      screen.getByTestId('chart-line')
    ).toHaveAttribute('data-key', 'gradient_norm')

    expect(
      screen.getByLabelText('Model Parameter')
    ).toBeInTheDocument()
  })

  it('supports weight norm selection', async () => {
    const user = userEvent.setup()

    renderChart()

    await selectMetric(user, 'weight_norm')

    expect(
      screen.getByTestId('chart-line')
    ).toHaveAttribute('data-key', 'weight_norm')
  })

  it('selects the first sorted parameter by default', async () => {
    const user = userEvent.setup()

    renderChart()

    await selectMetric(user, 'gradient_norm')

    expect(
      screen.getByLabelText('Model Parameter')
    ).toHaveValue('layer.bias')
  })

  it('updates chart values when parameters change', async () => {
    const user = userEvent.setup()

    renderChart()

    await selectMetric(user, 'gradient_norm')

    await user.selectOptions(
      screen.getByLabelText('Model Parameter'),
      'layer.weight'
    )

    expect(
      getChartData().map(
        (record) => record.gradient_norm
      )
    ).toEqual([0.5, 0.7, 0.9])
  })

  it('represents missing parameter values as null', async () => {
    const user = userEvent.setup()

    renderChart()

    await selectMetric(user, 'gradient_norm')

    expect(
      getChartData().map(
        (record) => record.gradient_norm
      )
    ).toEqual([0.1, null, 0.2])
  })

  it('converts non-finite parameter norms to null', async () => {
    const user = userEvent.setup()

    renderChart({
      metrics: [
        {
          step: 1,
          loss: 1,
          parameters: {
            weight: {
              gradient_norm: 0.5,
              weight_norm: 1,
            },
          },
        },
        {
          step: 2,
          loss: 0.5,
          parameters: {
            weight: {
              gradient_norm: Infinity,
              weight_norm: NaN,
            },
          },
        },
      ],
    })

    await selectMetric(user, 'gradient_norm')

    expect(getChartData()[1].gradient_norm).toBeNull()

    await selectMetric(user, 'weight_norm')

    expect(getChartData()[1].weight_norm).toBeNull()
  })

  it('handles metrics without model parameters', async () => {
    const user = userEvent.setup()

    renderChart({
      metrics: [{ step: 1, loss: 0.5 }],
    })

    await selectMetric(user, 'gradient_norm')

    expect(
      screen.getByRole('option', {
        name: 'No parameters available',
      })
    ).toBeInTheDocument()

    expect(
      screen.getByText(/No finite values are available/)
    ).toBeInTheDocument()
  })

  it('deduplicates and sorts anomaly reference lines', () => {
    renderChart({
      anomalies: [
        { step: 3 },
        { step: 1 },
        { step: 3 },
        { step: 2 },
        { step: 1.5 },
        { step: '4' },
      ],
    })

    const steps = screen
      .getAllByTestId('reference-line')
      .map((line) => line.getAttribute('data-step'))

    expect(steps).toEqual(['1', '2', '3'])
  })

  it('handles an empty anomaly list', () => {
    renderChart()

    expect(
      screen.queryByTestId('reference-line')
    ).not.toBeInTheDocument()
  })

  it('formats tooltip values and training step labels', () => {
    renderChart()

    expect(
      screen.getByTestId('chart-tooltip')
    ).toHaveTextContent('1.235 | Step 10')
  })

  it('falls back when the selected parameter disappears', async () => {
    const user = userEvent.setup()

    const { rerender } = renderChart()

    await selectMetric(user, 'gradient_norm')

    await user.selectOptions(
      screen.getByLabelText('Model Parameter'),
      'layer.weight'
    )

    rerender(
      <TrainingChart
        metrics={[
          {
            step: 1,
            loss: 0.5,
            parameters: {
              replacement: {
                gradient_norm: 2,
              },
            },
          },
        ]}
      />
    )

    expect(
      screen.getByLabelText('Model Parameter')
    ).toHaveValue('replacement')

    expect(getChartData()[0].gradient_norm).toBe(2)
  })
})
