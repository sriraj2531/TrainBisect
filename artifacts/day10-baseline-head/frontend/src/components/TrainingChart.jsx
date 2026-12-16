import { useMemo, useState } from 'react'

import {
  ResponsiveContainer,
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ReferenceArea,
  ReferenceLine,
} from 'recharts'

import { Activity } from 'lucide-react'

import {
  formatNumber,
  getGlobalGradientNorm,
  getParameterNames,
} from '../utils/formatters'

function TrainingChart({
  metrics,
  anomalies = [],
  report = null,
}) {
  const [metricType, setMetricType] =
    useState('loss')

  const [selectedParameter, setSelectedParameter] =
    useState('')

  const parameterNames = useMemo(
    () => getParameterNames(metrics),
    [metrics]
  )

  const activeParameter =
    parameterNames.includes(selectedParameter)
      ? selectedParameter
      : parameterNames[0] ?? ''

  const chartData = useMemo(() => {
    return metrics
      .filter((metric) =>
        Number.isInteger(metric.step)
      )
      .map((metric) => {
        const parameter =
          metric.parameters?.[activeParameter]

        return {
          step: metric.step,
          epoch: metric.epoch,

          loss: Number.isFinite(metric.loss)
            ? metric.loss
            : null,
          global_gradient_norm: getGlobalGradientNorm(metric),

          gradient_norm: Number.isFinite(
            parameter?.gradient_norm
          )
            ? parameter.gradient_norm
            : null,

          weight_norm: Number.isFinite(
            parameter?.weight_norm
          )
            ? parameter.weight_norm
            : null,
        }
      })
      .sort((a, b) => a.step - b.step)
  }, [metrics, activeParameter])

  const anomalySteps = useMemo(() => {
    return [
      ...new Set(
        anomalies
          .map((anomaly) => anomaly.step)
          .filter(Number.isInteger)
      ),
    ].sort((a, b) => a - b)
  }, [anomalies])

  const metricLabels = {
    loss: 'Training Loss',
    gradient_norm: 'Gradient Norm',
    global_gradient_norm: 'Global Gradient Norm',
    weight_norm: 'Weight Norm',
  }

  const metricColors = {
    loss: '#38bdf8',
    gradient_norm: '#a78bfa',
    global_gradient_norm: '#a78bfa',
    weight_norm: '#4ade80',
  }

  const hasValues = chartData.some(
    (record) =>
      Number.isFinite(record[metricType])
  )
  const origin = report?.localization_status === 'verified' ? report.localization : null

  return (
    <section className="panel">
      <h2 className="section-heading">
        <Activity size={22} />
        Training Metrics
      </h2>

      {metrics.length === 0 ? (
        <p className="muted">
          No training metrics available.
        </p>
      ) : (
        <>
          <div className="chart-controls">
            <div className="form-group">
              <label htmlFor="metric-type">
                Metric
              </label>

              <select
                id="metric-type"
                className="form-control"
                value={metricType}
                onChange={(event) =>
                  setMetricType(event.target.value)
                }
              >
                <option value="loss">
                  Training Loss
                </option>

                <option value="gradient_norm">
                  Gradient Norm
                </option>
                <option value="global_gradient_norm">
                  Global Gradient Norm
                </option>

                <option value="weight_norm">
                  Weight Norm
                </option>
              </select>
            </div>

            {['gradient_norm', 'weight_norm'].includes(metricType) && (
              <div className="form-group">
                <label htmlFor="parameter">
                  Model Parameter
                </label>

                <select
                  id="parameter"
                  className="form-control"
                  value={activeParameter}
                  onChange={(event) =>
                    setSelectedParameter(
                      event.target.value
                    )
                  }
                >
                  {parameterNames.length === 0 && (
                    <option value="">
                      No parameters available
                    </option>
                  )}

                  {parameterNames.map((name) => (
                    <option key={name} value={name}>
                      {name}
                    </option>
                  ))}
                </select>
              </div>
            )}
          </div>

          {!hasValues ? (
            <p className="muted">
              No finite values are available
              for this metric.
            </p>
          ) : (
            <div className="chart-container">
              <ResponsiveContainer
                width="100%"
                height={350}
              >
                <LineChart
                  data={chartData}
                  margin={{
                    top: 15,
                    right: 20,
                    bottom: 15,
                    left: 10,
                  }}
                >
                  <CartesianGrid
                    stroke="#334155"
                    strokeDasharray="3 3"
                  />

                  <XAxis
                    dataKey="step"
                    type="number"
                    domain={['dataMin', 'dataMax']}
                    stroke="#94a3b8"
                    label={{
                      value: 'Training Step',
                      position: 'insideBottom',
                      offset: -10,
                      fill: '#94a3b8',
                    }}
                  />

                  <YAxis
                    stroke="#94a3b8"
                    tickFormatter={formatNumber}
                  />

                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#0f172a',
                      border: '1px solid #334155',
                      borderRadius: '8px',
                    }}
                    labelStyle={{
                      color: '#e2e8f0',
                    }}
                    formatter={(value) =>
                      formatNumber(value)
                    }
                    labelFormatter={(step) =>
                      `Step ${step}`
                    }
                  />

                  <Legend verticalAlign="top" />
                  {Number.isInteger(origin?.last_healthy_step) && Number.isInteger(origin?.first_failing_step) && (
                    <ReferenceArea x1={origin.last_healthy_step} x2={origin.first_failing_step}
                      fill="#fbbf24" fillOpacity={0.12} />
                  )}
                  {Number.isInteger(report?.detected_step) && (
                    <ReferenceLine x={report.detected_step} stroke="#fbbf24" strokeWidth={2} />
                  )}

                  <Line
                    type="linear"
                    dataKey={metricType}
                    name={metricLabels[metricType]}
                    stroke={metricColors[metricType]}
                    strokeWidth={2}
                    dot={false}
                    activeDot={{ r: 5 }}
                    connectNulls={false}
                    isAnimationActive={false}
                  />

                  {anomalySteps.map((step) => (
                    <ReferenceLine
                      key={step}
                      x={step}
                      stroke="#f87171"
                      strokeDasharray="5 5"
                    />
                  ))}
                </LineChart>
              </ResponsiveContainer>
            </div>
          )}

          <p className="chart-note">
            Red dashed lines indicate recorded anomaly
            steps. Missing or non-finite metric values
            are not plotted as zero.
          </p>
        </>
      )}
    </section>
  )
}

export default TrainingChart
