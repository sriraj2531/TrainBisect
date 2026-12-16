function FailureTimeline({
    result,
    startStep,
    endStep,
  }) {
    if (!result) {
      return null
    }
  
    const range = Math.max(endStep - startStep, 1)
  
    const getPosition = (step) =>
      Math.min(
        100,
        Math.max(
          0,
          ((step - startStep) / range) * 100
        )
      )
  
    const failurePosition =
      result.failure_found &&
      result.first_failing_step !== null
        ? getPosition(result.first_failing_step)
        : null
  
    const healthyPosition = !result.failure_found
      ? 100
      : result.last_healthy_step !== null
        ? getPosition(result.last_healthy_step)
        : 0
  
    return (
      <div className="timeline-container">
        <h3>Failure Localization Timeline</h3>
  
        <div className="timeline-track">
          <div
            className="timeline-healthy"
            style={{
              width: `${healthyPosition}%`,
            }}
          />
  
          {failurePosition !== null && (
            <div
              className="timeline-failure-marker"
              style={{
                left: `${failurePosition}%`,
              }}
              title={`First failing step: ${result.first_failing_step}`}
            />
          )}
        </div>
  
        <div className="timeline-labels">
          <span>Step {startStep}</span>
          <span>Step {endStep}</span>
        </div>
  
        <div className="timeline-legend">
          <span>
            <i className="legend-healthy" />
            Healthy interval
          </span>
  
          <span>
            <i className="legend-failure" />
            First failing step
          </span>
  
          <span>
            <i className="legend-unknown" />
            Remaining interval
          </span>
        </div>
  
        <p className="timeline-message">
          {result.failure_found
            ? `First failure localized at step ${result.first_failing_step}.`
            : 'No failure found within the searched interval.'}
        </p>
      </div>
    )
  }
  
  export default FailureTimeline