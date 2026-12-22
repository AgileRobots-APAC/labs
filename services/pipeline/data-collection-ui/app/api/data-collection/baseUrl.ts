import { loadServiceTarget } from '../serviceUrl'

const CONFIG_FILE = process.env.DATA_COLLECTION_CONFIG_FILE ?? '/workspace/config_data_collection.yml'

export const DATA_COLLECTION_TARGET = loadServiceTarget(CONFIG_FILE, 'data_collection', '0.0.0.0:3001')
