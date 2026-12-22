import { data } from 'react-router'

import usePollLoader from '@/api/polling/usePollLoader'
import Container from '@/components/Container'
import EngineState from '@/components/inference/EngineState'
import InferenceActions from '@/components/inference/InferenceActions'
import Instruction from '@/components/inference/Instruction'
import ModelSelect from '@/components/inference/ModelSelect'
import SystemStatus from '@/components/SystemStatus'
import { WebsocketCanvas } from '@/components/WebsocketCanvas/WebsocketCanvas'
import { readHandoff, withHandoff } from '@/inference/handoff'
import compareDeviceDirectionNames from '@/utils/compareDeviceDirectionNames'
import mapKnownDeviceName from '@/utils/mapKnownDeviceNames'
import snakeCaseToTitleCase from '@/utils/snakeCaseToTitleCase'
import tryFetch from '@/utils/tryFetch'
import unwrapOrThrow from '@/utils/unwrapOrThrow'

import type { Route } from './+types/index'

export function meta() {
  return [{ title: 'Franka Inference' }, { name: 'description', content: 'Run a policy on the station' }]
}

const OFFLINE_STATE = 'IDLE'

export async function loader({
  request,
  context: { INFERENCE_CLIENT: inference, DATA_COLLECTION_CLIENT: client, DATA_COLLECTION_BROWSER_URL: url },
}: Route.LoaderArgs) {
  const devices = await unwrapOrThrow(client.GET('/api/v1/devices'))

  const byDirection = <T extends { id: string }>(list: T[]) =>
    list.toSorted((a, b) => compareDeviceDirectionNames(a.id, b.id))

  const named = (device: (typeof devices)[number]) => ({
    name: mapKnownDeviceName(device.id) ?? snakeCaseToTitleCase(device.id),
    id: device.id,
    status: device.status,
  })

  const cameras = byDirection(
    devices
      .filter((device) => device.type.includes('CAMERA'))
      .map((device) => ({
        ...named(device),
        type: device.type as 'ZED_CAMERA' | 'REALSENSE_CAMERA',
        wsUrl: `${url.href}api/v1/ws/cameras/${device.id}`,
      })),
  )
  const teleop = byDirection(
    devices
      .filter((device) => device.type === 'TELEOP_ROBOT')
      .map((device) => ({ ...named(device), type: device.type })),
  )
  const robots = byDirection(
    devices
      .filter((device) => device.type === 'ROBOT_OBSERVER')
      .map((device) => ({ ...named(device), type: device.type })),
  )

  const [status, readiness, policyList] = await Promise.all([
    tryFetch(inference.GET('/inference/status')),
    tryFetch(inference.GET('/readyz')),
    tryFetch(inference.GET('/inference/policies')),
  ])

  const policies = policyList?.policies ?? []
  const search = new URL(request.url).searchParams
  const requestedType = search.get('type')
  const selectedType =
    (requestedType && policies.some((p) => p.type === requestedType) ? requestedType : null) ??
    status?.policy_type ??
    policies[0]?.type ??
    null

  const available = selectedType
    ? await tryFetch(inference.GET('/inference/checkpoints/available', { params: { query: { type: selectedType } } }))
    : null

  const listed = withHandoff(available?.checkpoints ?? [], readHandoff(search, selectedType))

  const inputs = readiness?.policies ?? {}
  const activePolicy = readiness?.active_policy

  return data({
    offline: status === null,
    state: status?.state ?? OFFLINE_STATE,
    policyType: status?.policy_type ?? null,
    checkpoint: status?.checkpoint ?? null,
    instruction: status?.instruction ?? '',
    pauseReason: status?.pause_reason ?? null,
    ready: readiness?.ready ?? false,
    inputs,
    activeInputs: activePolicy ? inputs[activePolicy] : undefined,
    policies,
    selectedType,
    checkpoints: listed.checkpoints,
    handoffRef: listed.handoffRef,
    cameras,
    teleop,
    robots,
  })
}

export default function Inference({
  loaderData: {
    offline,
    state,
    policyType,
    checkpoint,
    instruction,
    pauseReason,
    ready,
    inputs,
    activeInputs,
    policies,
    selectedType,
    checkpoints,
    handoffRef,
    cameras,
    teleop,
    robots,
  },
}: Route.ComponentProps) {
  usePollLoader(500)

  return (
    <main className='screen:gap-5 screen:p-5 flex h-full min-h-0 w-full flex-col gap-3 p-3'>
      <div className='grid grid-cols-6 gap-3'>
        <div className='col-span-2'>
          <EngineState
            state={state}
            policyType={policyType}
            checkpoint={checkpoint}
            ready={ready}
            inputs={activeInputs}
            offline={offline}
            pauseReason={pauseReason}
          />
        </div>
        <div className='col-span-4'>
          <SystemStatus teleop={teleop} cameras={cameras} robots={robots} />
        </div>
      </div>
      <div className='screen:gap-6 bg-pastel-grey-100 screen:p-5 flex w-full flex-row justify-around gap-3 overflow-auto rounded-sm p-3'>
        {cameras.map(({ name, wsUrl, status }) => (
          <WebsocketCanvas key={wsUrl} status={status} name={name} url={wsUrl} />
        ))}
      </div>
      <ModelSelect
        policies={policies}
        selectedType={selectedType}
        checkpoints={checkpoints}
        readiness={inputs}
        activePolicyType={policyType}
        activeCheckpoint={checkpoint}
        handoffRef={handoffRef}
        locked={state !== 'IDLE' && state !== 'PAUSED'}
      />
      <Instruction instruction={instruction} disabled={offline} />
      <Container className='shrink-0' spacing='compact' title='Controls'>
        <div className='flex w-full shrink-0 flex-row gap-9'>
          <InferenceActions state={state} ready={ready} />
        </div>
      </Container>
    </main>
  )
}
