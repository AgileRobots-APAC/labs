import { useEffect } from 'react'
import { useFetcher } from 'react-router'

import type { DatasetCatalog } from '@/api/training/schemas'

const DATASETS = '/api/training/datasets'
const EMPTY: DatasetCatalog = { datasets: [], unavailable: [] }

// Listed when the form opens and on refresh; the resource route opts out of every revalidation
export default function useDatasetCatalog() {
  const { data, state, load } = useFetcher<DatasetCatalog>()
  useEffect(() => {
    void load(DATASETS)
  }, [load])
  return {
    catalog: data ?? EMPTY,
    listed: data !== undefined,
    listing: state !== 'idle',
    refresh: () => void load(DATASETS),
  }
}
