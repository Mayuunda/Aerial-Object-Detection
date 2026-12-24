import { useEffect, useRef, useState } from 'react'
import { fetchModels, hasApi, inferImage } from './lib/api'
import { ImagePreview, Summary } from './components/Results'

const IMAGE_TYPES = ['image/jpeg', 'image/png', 'image/webp']
const MAX_FILE_SIZE = 15 * 1024 * 1024

function validateFile(file) {
  if (!file.size) return 'This file is empty.'
  if (file.size > MAX_FILE_SIZE) return 'Choose an image up to 15 MB.'
  const supported = file.type ? IMAGE_TYPES.includes(file.type) : /\.(jpe?g|png|webp)$/i.test(file.name)
  if (!supported) {
    return 'Choose a JPG, PNG or WebP image.'
  }
  return ''
}

export default function App() {
  const [models, setModels] = useState([])
  const [modelId, setModelId] = useState('')
  const [connectionError, setConnectionError] = useState('')
  const [selection, setSelection] = useState(null)
  const [imageReady, setImageReady] = useState(false)
  const [running, setRunning] = useState(false)
  const [result, setResult] = useState(null)
  const [error, setError] = useState('')
  const fileInput = useRef(null)
  const runButton = useRef(null)
  const activeRun = useRef(null)

  useEffect(() => {
    if (!hasApi || connectionError || models.length) return

    const controller = new AbortController()
    fetchModels(controller.signal)
      .then((available) => {
        if (controller.signal.aborted) return
        setModels(available)
        const preferred = available.find((model) => model.id === 'merged-3class')
        setModelId((preferred || available[0]).id)
      })
      .catch((error) => {
        if (!controller.signal.aborted) setConnectionError(error.message)
      })

    return () => controller.abort()
  }, [connectionError, models])

  useEffect(() => {
    return () => {
      activeRun.current?.abort()
      if (selection) URL.revokeObjectURL(selection.url)
    }
  }, [selection])

  const model = models.find((model) => model.id === modelId)
  const detections = result?.detections.slice(0, 8) || []
  const canRun = imageReady && Boolean(model) && !running
  const offline = !hasApi || Boolean(connectionError)

  useEffect(() => {
    if (error && canRun) runButton.current.focus()
  }, [error, canRun])

  function getStatus() {
    if (offline) return 'Offline'
    if (!model) return 'Connecting…'
    if (running) return 'Analyzing…'
    if (error) return 'Error'
    if (result) return 'Complete'
    if (imageReady) return 'Ready'
    return selection ? 'Loading image…' : 'Choose an image'
  }

  function clearRun() {
    activeRun.current?.abort()
    activeRun.current = null
    setRunning(false)
    setResult(null)
    setError('')
  }

  function chooseFile(file) {
    clearRun()
    setImageReady(false)
    const message = validateFile(file)
    if (message) {
      setSelection(null)
      setError(message)
      return
    }
    setSelection({ file, url: URL.createObjectURL(file) })
  }

  function handleDrop(event) {
    event.preventDefault()
    const files = event.dataTransfer.files
    if (files.length > 1) {
      reset()
      setError('Choose one image at a time.')
    } else if (files.length === 1) {
      chooseFile(files[0])
    }
  }

  function reset() {
    clearRun()
    setSelection(null)
    setImageReady(false)
    fileInput.current.focus()
  }

  async function runDetection() {
    if (!canRun) return
    clearRun()
    const controller = new AbortController()
    activeRun.current = controller
    setRunning(true)

    try {
      const response = await inferImage({ file: selection.file, modelId, signal: controller.signal })
      if (!controller.signal.aborted) setResult(response)
    } catch (error) {
      if (!controller.signal.aborted) setError(error.message)
    } finally {
      if (!controller.signal.aborted) {
        activeRun.current = null
        setRunning(false)
      }
    }
  }

  return (
    <main className="workspace">
      <section
        className="panel preview-pane"
        onDragOver={(event) => event.preventDefault()}
        onDrop={handleDrop}
      >
        <div className="panel__header">
          <h1>Aerial Object Detection</h1>
          <span className="phase-chip" role="status">{getStatus()}</span>
        </div>

        <div className="upload-bar">
          <label className="file-picker">
            <input
              ref={fileInput}
              type="file"
              accept={IMAGE_TYPES.join(',')}
              onChange={(event) => {
                const file = event.target.files[0]
                if (file) chooseFile(file)
                event.target.value = ''
              }}
            />
            <strong>Choose image</strong>
            <span>JPG, PNG or WebP up to 15 MB</span>
          </label>
          <div className="action-row">
            <button ref={runButton} className="button button--primary" onClick={runDetection} disabled={!canRun}>
              {running ? 'Running…' : error && imageReady ? 'Retry' : 'Run'}
            </button>
            <button className="button" onClick={reset}>Reset</button>
          </div>
        </div>

        {error && <p className="banner" role="alert">{error}</p>}
        <div className="preview-stage" aria-busy={running}>
          {selection ? (
            <ImagePreview
              key={selection.url}
              selection={selection}
              detections={detections}
              result={result}
              onLoad={() => setImageReady(true)}
              onError={() => {
                reset()
                setError('This image could not be opened. Choose another file.')
              }}
            />
          ) : (
            <div className="upload-empty">
              <h2>Drop an image here</h2>
              <p>{offline ? 'You can preview images on this device.' : 'Choose a model and select Run to see detections.'}</p>
            </div>
          )}
        </div>
      </section>

      <aside className="panel drawer">
        <h2>Summary</h2>
        {!hasApi && <p className="banner">Detection is unavailable on this site.</p>}
        {connectionError && (
          <div className="banner" role="alert">
            <span>{connectionError}</span>
            <button className="button" onClick={() => setConnectionError('')}>Reconnect</button>
          </div>
        )}
        <label className="select-field">
          <span>Model</span>
          <select
            value={modelId}
            disabled={!model}
            onChange={(event) => {
              clearRun()
              setModelId(event.target.value)
            }}
          >
            {!model && <option value="">{offline ? 'Unavailable' : 'Loading models…'}</option>}
            {models.map((model) => (
              <option key={model.id} value={model.id}>{model.label}</option>
            ))}
          </select>
        </label>
        {model && <p className="model-info">{model.description} Input size {model.image_size} px.</p>}
        <Summary result={result} detections={detections} running={running} />
      </aside>
    </main>
  )
}
