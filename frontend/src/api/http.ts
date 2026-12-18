
import type {
  AdaptationInput,
  AdaptationJob,
  ApiEnvelope,
  DetectionResult,
  ExternalAdaptationInput,
  HistoryItem,
  LoginResponse,
  Motor,
  MotorInput,
  PasswordInput,
  Profile,
  SystemInfo,
  ValidationRow,
} from '../types'

const baseUrl = (import.meta.env.VITE_API_URL || '').replace(/\/$/, '')

/**
 * Common API request function.
 * Automatically attaches the saved authentication token.
 */
async function request<T>(
  path: string,
  init?: RequestInit
): Promise<T> {
  const token = localStorage.getItem('mfd-token')

  if (path !== '/auth/login' && !token) {
    throw new Error('Authentication required. Please sign in again.')
  }

  const headers = new Headers(init?.headers)
  if (!headers.has('Accept')) {
    headers.set('Accept', 'application/json')
  }
  if (token && path !== '/auth/login') {
    headers.set('Authorization', `Bearer ${token}`)
  }

  const response = await fetch(`${baseUrl}${path}`, {
    ...init,
    headers,
  })

  const text = await response.text()
  let payload: any = null

  if (text) {
    try {
      payload = JSON.parse(text)
    } catch {
      payload = null
    }
  }

  if (!response.ok) {
    if (response.status === 401) {
      localStorage.removeItem('mfd-session')
      localStorage.removeItem('mfd-token')
      window.dispatchEvent(new Event('mfd-unauthorized'))
    }

    throw new Error(
      payload?.errors?.[0]?.message ||
      payload?.detail ||
      (text || `Request failed with ${response.status}`)
    )
  }

  return (payload ?? ({} as T)) as T
}

/**
 * Authentication
 */
export async function httpLogin(
  role: 'USER' | 'ADMIN',
  name: string,
  email: string,
  password?: string
): Promise<LoginResponse> {
  return request('/auth/login', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({
      role,
      name,
      email,
      password,
    }),
  })
}

/**
 * Profile
 */
export async function httpGetProfile(): Promise<
  ApiEnvelope<{ profile: Profile }>
> {
  return request('/profile')
}

export async function httpUpdateProfile(
  input: Partial<
    Pick<Profile, 'displayName' | 'email' | 'avatarColor' | 'preferences'>
  >
): Promise<ApiEnvelope<{ profile: Profile }>> {
  return request('/profile', {
    method: 'PUT',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify(input),
  })
}

export async function httpChangePassword(
  input: PasswordInput
): Promise<ApiEnvelope<{ changed: boolean }>> {
  return request('/profile/password', {
    method: 'PUT',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify(input),
  })
}

/**
 * Motor management
 */
export async function httpGetMotors(): Promise<
  ApiEnvelope<{ motors: Motor[] }>
> {
  return request('/motors')
}

export async function httpGetMotor(
  id: string
): Promise<ApiEnvelope<{ motor: Motor }>> {
  return request(`/motors/${encodeURIComponent(id)}`)
}

export async function httpCreateMotor(
  input: MotorInput
): Promise<ApiEnvelope<{ motor: Motor }>> {
  return request('/motors', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify(input),
  })
}

export async function httpUpdateMotor(
  id: string,
  input: Partial<MotorInput>
): Promise<ApiEnvelope<{ motor: Motor }>> {
  return request(`/motors/${encodeURIComponent(id)}`, {
    method: 'PUT',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify(input),
  })
}

export async function httpDeleteMotor(
  id: string
): Promise<ApiEnvelope<{ deleted: boolean }>> {
  return request(`/motors/${encodeURIComponent(id)}`, {
    method: 'DELETE',
  })
}

/**
 * Fault detection
 */
export async function httpDetect(
  motorId: string,
  condition: string,
  file: File
): Promise<DetectionResult> {
  const form = new FormData()

  form.append('motor_id', motorId)
  form.append('condition', condition)
  form.append('file', file, file.name)

  return request('/detect', {
    method: 'POST',
    body: form,
  })
}

export async function httpDetectExternal(
  motorId: string,
  condition: string,
  file: File,
  signalColumn: string,
  samplingRate: number,
  skiprows: number
): Promise<DetectionResult> {
  const form = new FormData()

  form.append('motor_id', motorId)
  form.append('condition', condition)
  form.append('signal_column', signalColumn)
  form.append('sampling_rate', String(samplingRate))
  form.append('skiprows', String(skiprows))
  form.append('file', file, file.name)

  return request('/detect-external', {
    method: 'POST',
    body: form,
  })
}

/**
 * Detection history
 */
export async function httpGetHistory(): Promise<
  ApiEnvelope<{ history: HistoryItem[] }>
> {
  return request('/history')
}

export async function httpGetHistoryItem(
  id: string
): Promise<ApiEnvelope<{ historyItem: HistoryItem }>
> {
  return request(`/history/${encodeURIComponent(id)}`)
}

export async function httpSaveHistory(
  result: DetectionResult,
  motorId: string,
  motorName: string,
  condition: string
): Promise<ApiEnvelope<{ historyItem: HistoryItem }>> {
  return request('/history', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({
      result,
      motor_id: motorId,
      motor_name: motorName,
      condition,
    }),
  })
}

export async function httpDeleteHistory(
  id: string
): Promise<ApiEnvelope<{ deleted: boolean }>> {
  return request(`/history/${encodeURIComponent(id)}`, {
    method: 'DELETE',
  })
}

/**
 * Standard adaptation
 */
export async function httpStartAdaptation(
  input: AdaptationInput
): Promise<ApiEnvelope<{ jobId: string }>> {
  const form = new FormData()

  form.append('motor_id', input.motorId)
  form.append('condition', input.condition)
  form.append('percentile', String(input.percentile))

  input.referenceFiles.forEach(file =>
    form.append('reference_files', file, file.name)
  )

  input.calibrationFiles.forEach(file =>
    form.append('calibration_files', file, file.name)
  )

  return request('/adaptation', {
    method: 'POST',
    body: form,
  })
}

export async function httpGetAdaptation(
  jobId: string
): Promise<AdaptationJob> {
  return request(`/adaptation/${encodeURIComponent(jobId)}`)
}

export async function httpCancelAdaptation(
  jobId: string
): Promise<ApiEnvelope<{ cancelled: boolean }>> {
  return request(`/adaptation/${encodeURIComponent(jobId)}`, {
    method: 'DELETE',
  })
}

export async function httpSaveAdaptation(
  jobId: string,
  overwrite = false
): Promise<
  ApiEnvelope<{
    saved: boolean
    motorId: string
    condition: string
  }>
> {
  return request(
    `/adaptation/${encodeURIComponent(jobId)}/save?overwrite=${overwrite ? 'true' : 'false'}`,
    { method: 'POST' }
  )
}

/**
 * External CSV adaptation
 */
export async function httpStartExternalAdaptation(
  input: ExternalAdaptationInput
): Promise<ApiEnvelope<{ jobId: string }>> {
  const form = new FormData()

  form.append('motor_id', input.motorId)
  form.append('condition', input.condition)
  form.append('signal_column', input.signalColumn)
  form.append('sampling_rate', String(input.samplingRate))
  form.append('skiprows', String(input.skiprows))
  form.append('percentile', String(input.percentile))

  input.referenceFiles.forEach(file =>
    form.append('reference_files', file, file.name)
  )

  input.calibrationFiles.forEach(file =>
    form.append('calibration_files', file, file.name)
  )

  return request('/adaptation-external', {
    method: 'POST',
    body: form,
  })
}

export async function httpGetExternalAdaptation(
  jobId: string
): Promise<AdaptationJob> {
  return request(`/adaptation-external/${encodeURIComponent(jobId)}`)
}

export async function httpSaveExternalAdaptation(
  jobId: string,
  overwrite = false
): Promise<
  ApiEnvelope<{
    saved: boolean
    motorId: string
    condition: string
  }>
> {
  return request(
    `/adaptation-external/${encodeURIComponent(jobId)}/save?overwrite=${overwrite ? 'true' : 'false'}`,
    { method: 'POST' }
  )
}

/**
 * Validation results
 */
export async function httpGetValidation(): Promise<
  ApiEnvelope<{ rows: ValidationRow[] }>
> {
  return request('/validation')
}

/**
 * System information
 */
export async function httpGetSystemInfo(): Promise<
  ApiEnvelope<{ info: SystemInfo }>
> {
  return request('/system-info')
}
