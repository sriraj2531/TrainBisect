import { LoaderCircle } from 'lucide-react'

function LoadingSpinner({
  message = 'Loading TrainBisect data...',
}) {
  return (
    <div className="loading-container" role="status">
      <LoaderCircle
        size={40}
        className="spinner"
      />

      <p>{message}</p>
    </div>
  )
}

export default LoadingSpinner