const local = ['localhost', '127.0.0.1', '[::1]'].includes(window.location.hostname)
const apiUrl = import.meta.env.VITE_API_URL?.trim().replace(/\/+$/, '') ||
  (local ? 'http://127.0.0.1:8000' : '')

export const hasApi = Boolean(apiUrl)

async function request(path, options) {
  const controller = new AbortController()
  const cancel = () => controller.abort()
  const timer = setTimeout(cancel, 15_000)
  options.signal.addEventListener('abort', cancel)
  let response
  let payload

  try {
    response = await fetch(apiUrl + path, { ...options, signal: controller.signal })
    payload = await response.json()
  } catch (error) {
    if (options.signal.aborted) throw error
    if (controller.signal.aborted) throw new Error('The detector took too long to respond.')
    if (error instanceof SyntaxError) throw new Error('The detector returned an invalid response.')
    throw new Error('Could not reach the detector.')
  } finally {
    clearTimeout(timer)
    options.signal.removeEventListener('abort', cancel)
  }

  if (!response.ok) {
    const detail = payload?.detail
    throw new Error(typeof detail === 'string' ? detail : 'The detector could not process the request.')
  }
  return payload
}

export async function fetchModels(signal) {
  const models = await request('/models', { signal })
  if (!Array.isArray(models) || !models.length) {
    throw new Error('No models are available.')
  }
  if (models.some((model) => !model?.id || !model.label || !model.image_size)) {
    throw new Error('The detector returned an incomplete model list.')
  }
  return models
}

export async function inferImage({ file, modelId, signal }) {
  const body = new FormData()
  body.append('file', file)
  body.append('model_id', modelId)

  const result = await request('/infer/image', { method: 'POST', body, signal })
  if (
    !Array.isArray(result?.detections) ||
    result.summary?.total !== result.detections.length ||
    !result.image_width || !result.image_height ||
    !Number.isFinite(result.inference_ms) ||
    result.detections.some((detection) => !detection?.box || !detection.class_name || !Number.isFinite(detection.confidence))
  ) {
    throw new Error('The detector returned an incomplete result.')
  }
  return result
}
