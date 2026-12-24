function formatBytes(bytes) {
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 ** 2) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / 1024 ** 2).toFixed(1)} MB`
}

function formatLabel(name) {
  return name.replaceAll('_', ' ')
}

function formatConfidence(value) {
  return `${Math.round(value * 100)}%`
}

function DetectionBox({ detection, imageWidth, imageHeight, rank }) {
  const { x1, y1, x2, y2 } = detection.box
  const left = (x1 / imageWidth) * 100
  const top = (y1 / imageHeight) * 100

  return (
    <>
      <div
        className={rank === 1 ? 'detection-box detection-box--lead' : 'detection-box'}
        style={{
          left: `${left}%`,
          top: `${top}%`,
          width: `${((x2 - x1) / imageWidth) * 100}%`,
          height: `${((y2 - y1) / imageHeight) * 100}%`,
        }}
      />
      <span
        className="detection-tag"
        style={{
          left: `${left}%`,
          top: `${top}%`,
          transform: `translate(-${left}%, ${top < 15 ? 0 : -100}%)`,
        }}
      >
        <span className="detection-rank">{rank}</span>
        <span className="detection-label">
          {formatLabel(detection.class_name)} {formatConfidence(detection.confidence)}
        </span>
      </span>
    </>
  )
}

export function ImagePreview({ selection, detections, result, onLoad, onError }) {
  const { file, url } = selection
  return (
    <figure className="preview-figure">
      <div className="preview-figure__frame">
        <img src={url} alt={file.name} onLoad={onLoad} onError={onError} />
        <div className="preview-figure__overlay" aria-hidden="true">
          {detections.map((detection, index) => (
            <DetectionBox
              key={index}
              detection={detection}
              imageWidth={result.image_width}
              imageHeight={result.image_height}
              rank={index + 1}
            />
          ))}
        </div>
      </div>
      <figcaption className="preview-caption">
        <span>{file.name}</span>
        <span>{formatBytes(file.size)}</span>
      </figcaption>
    </figure>
  )
}

function Metric({ label, children }) {
  return (
    <div className="metric">
      <dt>{label}</dt>
      <dd>{children}</dd>
    </div>
  )
}

export function Summary({ result, detections, running }) {
  if (!result) {
    return <p className="drawer-empty">{running ? 'Analyzing image…' : 'Results will appear here.'}</p>
  }

  const { total, top_label: topLabel } = result.summary
  const remaining = total - detections.length

  return (
    <>
      <dl className="metric-grid">
        <Metric label="Detections">{total}</Metric>
        <Metric label="Latency">{result.inference_ms.toFixed(1)} ms</Metric>
        <Metric label="Image">{result.image_width} × {result.image_height}</Metric>
        <Metric label="Top label">{topLabel ? formatLabel(topLabel) : '—'}</Metric>
      </dl>
      {total === 0 ? (
        <p className="drawer-empty" role="status">No objects detected.</p>
      ) : (
        <section>
          <h3>{remaining > 0 ? `Top ${detections.length} of ${total} detections` : 'Detections'}</h3>
          <ol className="detection-list">
            {detections.map(({ class_name, confidence, box }, index) => (
              <li key={index} className="detection-row">
                <div>
                  <strong><span className="detection-rank">{index + 1}. </span>{formatLabel(class_name)}</strong>
                  <span>
                    {Math.round(box.x1)}, {Math.round(box.y1)} to {Math.round(box.x2)}, {Math.round(box.y2)}
                  </span>
                </div>
                <strong>{formatConfidence(confidence)}</strong>
              </li>
            ))}
          </ol>
        </section>
      )}
    </>
  )
}
