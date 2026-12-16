import { Activity, Circle } from 'lucide-react'

function Header({ connected }) {
  return (
    <header className="header">
      <div className="brand">
        <Activity size={34} />

        <div>
          <h1>TrainBisect</h1>
          <p>ML Training Failure Localization</p>
        </div>
      </div>

      <div
        className={`connection-status ${
          connected ? 'connected' : 'disconnected'
        }`}
      >
        <Circle size={10} fill="currentColor" />

        <span>
          {connected
            ? 'Backend Connected'
            : 'Backend Disconnected'}
        </span>
      </div>
    </header>
  )
}

export default Header