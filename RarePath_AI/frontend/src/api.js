import axios from 'axios'

const api = axios.create({ baseURL: 'http://localhost:5000' })

export const getHealth   = ()               => api.get('/api/health')
export const getDisease  = (orphaId)        => api.get(`/api/disease/${orphaId}`)
export const getGraph    = ()               => api.get('/api/graph')
export const predictDrugs = (diseaseId, topK) =>
  api.post('/api/predict', { disease_id: diseaseId, top_k: topK })
