// A finished stage loads the policy, so a stage left behind by a closed or switched picker must not be re-submitted
export function stageToPoll<T extends { type: string }>(
  staging: T | undefined,
  { polling, selectedType }: { polling: boolean; selectedType: string | null },
): T | null {
  return polling && staging?.type === selectedType ? staging : null
}
