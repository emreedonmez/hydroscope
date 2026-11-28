import { describe, expect, it } from 'vitest'
import benchmark from '../../benchmarks/results.json'
import replay from '../public/replay.json'
import { groups, replayDiagnostic } from './model'
import type { Replay, Request } from './model'

const file = replay as unknown as Replay
const sample = file.cases[0]
const request: Request = { cycle: sample.cycle, budget: 8, adaptive: true, initial: [], unavailable: [] }

describe('recorded-case acquisition', () => {
  it('contains all masks and normalized recorded predictions', () => {
    expect(file.model).toBe(benchmark.model_sha256)
    for (const item of file.cases) {
      expect(Object.keys(item.states)).toHaveLength(16)
      for (const state of Object.values(item.states)) {
        for (const component of state.components) {
          expect(component.classes.reduce((sum, item) => sum + item.probability, 0)).toBeCloseTo(1)
        }
      }
    }
  })

  it('respects cost and offline restrictions at every step', () => {
    const options: Request = { ...request, budget: 3, unavailable: ['pressure'] }
    const result = replayDiagnostic(sample.states, options, file.policy.min_gain)
    expect(result.cost).toBeLessThanOrEqual(3)
    for (const step of result.trace) {
      expect(step.observed).not.toContain('pressure')
      expect(step.acquire).not.toBe('pressure')
      expect(step.cost).toBeLessThanOrEqual(3)
    }
    expect(replayDiagnostic(sample.states, options, file.policy.min_gain)).toEqual(result)
  })

  it('matches the exported Python diagnosis on all default cases', () => {
    for (const item of file.cases) {
      const actual = replayDiagnostic(item.states, { ...request, cycle: item.cycle }, file.policy.min_gain)
      const expected = item.robustness.noise.before
      expect(actual.trace.map(step => [step.mask, step.acquire])).toEqual(expected.trace.map(step => [step.mask, step.acquire]))
      expect(actual.components).toEqual(expected.components)
    }
  })

  it('rejects invalid starting states and supports selected sensors', () => {
    const initial = groups.map(group => group.key)
    expect(() => replayDiagnostic(sample.states, { ...request, initial, budget: 1 }, file.policy.min_gain)).toThrow('within budget')
    const manual = replayDiagnostic(sample.states, { ...request, initial, adaptive: false }, file.policy.min_gain)
    expect(manual.mask).toBe(15)
    expect(manual.trace).toHaveLength(1)
  })
})
