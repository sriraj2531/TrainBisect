function MetricCard({
    title,
    value,
    icon,
    description,
    variant = 'default',
  }) {
    return (
      <div className={`metric-card metric-${variant}`}>
        <div className="metric-header">
          <span>{title}</span>
          {icon}
        </div>
  
        <h2>{value ?? '—'}</h2>
  
        {description && (
          <p>{description}</p>
        )}
      </div>
    )
  }
  
  export default MetricCard