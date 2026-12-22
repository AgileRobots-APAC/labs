import type { PolicyReadiness } from '@/api/inference/schemas'

export type TopicGroup = { reason: string; topics: string[] }

export function unavailableTopicGroups(readiness: PolicyReadiness | undefined): TopicGroup[] {
  if (!readiness) return []
  const groups = [
    { reason: 'No publisher', topics: readiness.missing_topics },
    { reason: 'Stale', topics: readiness.stale_topics.map(([topic, age]) => `${topic} (${age}s)`) },
  ]
  return groups.filter(({ topics }) => topics.length > 0)
}

// Unknown readiness (service offline, or a model without a contract) shows nothing rather than a guess
export function inputsLabel(readiness: PolicyReadiness | undefined): string | null {
  if (!readiness) return null
  const count = readiness.missing_topics.length + readiness.stale_topics.length
  if (count === 0) return 'Inputs ready'
  return `${count} input ${count === 1 ? 'topic' : 'topics'} unavailable`
}
