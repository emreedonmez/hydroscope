import { replayDiagnostic } from './model'
import type { Benchmark, Case, RecordRow, Replay, Request, Response, Signal, Simulation, SimulationRequest } from './model'

declare const __REPLAY__: boolean
export const replayMode = __REPLAY__
const api = '/api/v1'
let replayPromise: Promise<Replay> | undefined

async function fetchJson<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch(path, options)
  if (!response.ok) {
    const data = await response.json().catch(() => ({}))
    throw new Error(data.error || `Request failed (${response.status})`)
  }
  return response.json()
}
function replay() {
  replayPromise ??= fetchJson<Replay>(new URL('replay.json', document.baseURI).href).catch(error => {
    replayPromise = undefined
    throw error
  })
  return replayPromise
}
async function replayCase(cycle: number) {
  const file = await replay()
  const item = file.cases.find(item => item.cycle === cycle)
  if (!item) throw new Error('This cycle is unavailable in replay.')
  return { item, file }
}
function post<T>(path: string, request: object) {
  return fetchJson<T>(api + path, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(request),
  })
}
export async function session(): Promise<{ cases: Case[]; model: string; count: number }> {
  if (replayMode) {
    const { cases, model } = await replay()
    return { cases, model, count: cases.length }
  }
  const { model, test_cases } = await fetchJson<{ model: string; test_cases: number }>(api + '/dataset')
  const pages = await Promise.all(Array.from({ length: Math.ceil(test_cases / 100) }, (_, page) =>
    fetchJson<Case[]>(api + `/cases?limit=100&offset=${page * 100}`)
  ))
  return { cases: pages.flat(), model, count: test_cases }
}
export async function diagnosis(request: Request): Promise<Response> {
  if (!replayMode) return post<Response>('/diagnostics', request)
  const { item, file } = await replayCase(request.cycle)
  return {
    model: file.model, cycle: request.cycle, record_id: null,
    diagnosis: replayDiagnostic(item.states, request, file.policy.min_gain),
  }
}
export async function telemetry(cycle: number, channel: string): Promise<Signal> {
  if (replayMode) return (await replayCase(cycle)).item.telemetry[channel]
  return fetchJson<Signal>(api + `/cases/${cycle}/telemetry/${encodeURIComponent(channel)}?points=900`)
}
export async function simulate(request: SimulationRequest): Promise<Simulation> {
  if (replayMode) return (await replayCase(request.cycle)).item.robustness[request.kind]
  return post<Simulation>('/robustness', request)
}
export async function benchmarks(): Promise<Benchmark> {
  if (!replayMode) return fetchJson<Benchmark>(api + '/benchmarks')
  const { default: benchmark } = await import('../../benchmarks/results.json?url')
  return fetchJson<Benchmark>(benchmark)
}
export async function history(): Promise<RecordRow[]> {
  return replayMode ? [] : fetchJson<RecordRow[]>(api + '/history')
}
export const report = (id: string) => api + `/history/${encodeURIComponent(id)}/report`
