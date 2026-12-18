import * as demo from './mock'
import * as http from './http'
import type { AdaptationInput, AdaptationJob, ApiEnvelope, DetectionResult, ExternalAdaptationInput, HistoryItem, LoginResponse, Motor, MotorInput, PasswordInput, Profile, SystemInfo, ValidationRow } from '../types'
export const USE_MOCK = String(import.meta.env.VITE_USE_MOCK ?? 'true').toLowerCase() !== 'false'
export const login = (role: 'USER' | 'ADMIN', name: string, email: string, password?: string): Promise<LoginResponse> => USE_MOCK ? demo.mockLogin(role, name, email, password) : http.httpLogin(role, name, email, password)
export const getProfile = (): Promise<ApiEnvelope<{ profile: Profile }>> => USE_MOCK ? demo.mockGetProfile() : http.httpGetProfile()
export const updateProfile = (input: Partial<Pick<Profile, 'displayName'|'email'|'avatarColor'|'preferences'>>): Promise<ApiEnvelope<{ profile: Profile }>> => USE_MOCK ? demo.mockUpdateProfile(input) : http.httpUpdateProfile(input)
export const changePassword = (input: PasswordInput): Promise<ApiEnvelope<{ changed: boolean }>> => USE_MOCK ? demo.mockChangePassword(input) : http.httpChangePassword(input)
export const getMotors = (): Promise<ApiEnvelope<{ motors: Motor[] }>> => USE_MOCK ? demo.mockGetMotors() : http.httpGetMotors()
export const getMotor = (id: string): Promise<ApiEnvelope<{ motor: Motor }>> => USE_MOCK ? demo.mockGetMotor(id) : http.httpGetMotor(id)
export const createMotor = (input: MotorInput): Promise<ApiEnvelope<{ motor: Motor }>> => USE_MOCK ? demo.mockCreateMotor(input) : http.httpCreateMotor(input)
export const updateMotor = (id: string, input: Partial<MotorInput>): Promise<ApiEnvelope<{ motor: Motor }>> => USE_MOCK ? demo.mockUpdateMotor(id, input) : http.httpUpdateMotor(id, input)
export const deleteMotor = (id: string): Promise<ApiEnvelope<{ deleted: boolean }>> => USE_MOCK ? demo.mockDeleteMotor(id) : http.httpDeleteMotor(id)
export const detect = (motorId: string, condition: string, file: File): Promise<DetectionResult> => USE_MOCK ? demo.mockDetect(motorId, condition, file) : http.httpDetect(motorId, condition, file)
export const detectExternal = (motorId: string, condition: string, file: File, signalColumn: string, samplingRate: number, skiprows: number): Promise<DetectionResult> => USE_MOCK ? demo.mockDetect(motorId, condition, file) : http.httpDetectExternal(motorId, condition, file, signalColumn, samplingRate, skiprows)
export const getHistory = (): Promise<ApiEnvelope<{ history: HistoryItem[] }>> => USE_MOCK ? demo.mockGetHistory() : http.httpGetHistory()
export const getHistoryItem = (id: string): Promise<ApiEnvelope<{ historyItem: HistoryItem }>> => USE_MOCK ? demo.mockGetHistoryItem(id) : http.httpGetHistoryItem(id)
export const saveHistory = (result: DetectionResult, motorId: string, motorName: string, condition: string): Promise<ApiEnvelope<{ historyItem: HistoryItem }>> => USE_MOCK ? demo.mockSaveHistory(result, motorId, motorName, condition) : http.httpSaveHistory(result, motorId, motorName, condition)
export const deleteHistory = (id: string): Promise<ApiEnvelope<{ deleted: boolean }>> => USE_MOCK ? demo.mockDeleteHistory(id) : http.httpDeleteHistory(id)
export const startAdaptation = (input: AdaptationInput): Promise<ApiEnvelope<{ jobId: string }>> => USE_MOCK ? demo.mockStartAdaptation(input) : http.httpStartAdaptation(input)
export const getAdaptation = (jobId: string): Promise<AdaptationJob> => USE_MOCK ? demo.mockGetAdaptation(jobId) : http.httpGetAdaptation(jobId)
export const cancelAdaptation = (jobId: string): Promise<ApiEnvelope<{ cancelled: boolean }>> => USE_MOCK ? demo.mockCancelAdaptation(jobId) : http.httpCancelAdaptation(jobId)
export const saveAdaptation = (jobId: string, overwrite = false): Promise<ApiEnvelope<{ saved: boolean; motorId: string; condition: string }>> => USE_MOCK ? demo.mockSaveAdaptation(jobId, overwrite) : http.httpSaveAdaptation(jobId, overwrite)
export const startExternalAdaptation = (input: ExternalAdaptationInput): Promise<ApiEnvelope<{ jobId: string }>> => USE_MOCK ? demo.mockStartExternalAdaptation(input) : http.httpStartExternalAdaptation(input)
export const getExternalAdaptation = (jobId: string): Promise<AdaptationJob> => USE_MOCK ? demo.mockGetAdaptation(jobId) : http.httpGetExternalAdaptation(jobId)
export const saveExternalAdaptation = (jobId: string, overwrite = false): Promise<ApiEnvelope<{ saved: boolean; motorId: string; condition: string }>> => USE_MOCK ? demo.mockSaveAdaptation(jobId, overwrite) : http.httpSaveExternalAdaptation(jobId, overwrite)
export const getValidation = (): Promise<ApiEnvelope<{ rows: ValidationRow[] }>> => USE_MOCK ? demo.mockGetValidation() : http.httpGetValidation()
export const getSystemInfo = (): Promise<ApiEnvelope<{ info: SystemInfo }>> => USE_MOCK ? demo.mockGetSystemInfo() : http.httpGetSystemInfo()
export const resetMockData = () => { if (USE_MOCK) demo.resetMockData() }
export const apiModeLabel = USE_MOCK ? 'Demo data' : 'Live API'
