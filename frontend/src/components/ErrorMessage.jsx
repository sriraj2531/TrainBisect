import { AlertCircle, RefreshCw } from 'lucide-react'

function ErrorMessage({ message, onRetry }) {
  return (
    <div className="error-container" role="alert">
      <AlertCircle size={28} />

      <h3>Something went wrong</h3>

      <p>{message}</p>

      {onRetry && (
        <button onClick={onRetry}>
          <RefreshCw size={16} />
          Retry
        </button>
      )}
    </div>
  )
}

export default ErrorMessage