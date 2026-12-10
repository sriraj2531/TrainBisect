import { FileText, Download } from 'lucide-react'

function DiagnosticReport({ report, runId }) {
  function downloadReport() {
    if (!report) return

    const content = JSON.stringify(
      report,
      null,
      2
    )

    const blob = new Blob(
      [content],
      {
        type: 'application/json',
      }
    )

    const url = URL.createObjectURL(blob)

    const link = document.createElement('a')

    link.href = url
    link.download = `${runId}-diagnostic.json`

    document.body.appendChild(link)
    link.click()
    link.remove()

    setTimeout(() => {
      URL.revokeObjectURL(url)
    }, 1000)
  }

  return (
    <section className="panel">
      <h2 className="section-heading">
        <FileText size={22} />
        Diagnostic Report
      </h2>

      {!report ? (
        <p className="muted">
          No diagnostic report available.
        </p>
      ) : (
        <>
          <div className="report-toolbar">
            <p className="muted">
              Stored training diagnostic information.
            </p>

            <button
              className="primary-button"
              onClick={downloadReport}
            >
              <Download size={18} />
              Export JSON
            </button>
          </div>

          <details>
            <summary>
              View complete diagnostic report
            </summary>

            <pre>
              {JSON.stringify(report, null, 2)}
            </pre>
          </details>
        </>
      )}
    </section>
  )
}

export default DiagnosticReport