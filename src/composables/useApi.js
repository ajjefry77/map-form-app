import { ref } from 'vue'

const BASE = import.meta.env.VITE_API_URL || 'http://localhost:3001/api'

export function useApi() {
  const loading = ref(false)
  const error = ref(null)

  async function request(method, endpoint, body = null) {
    loading.value = true
    error.value = null

    try {
      const opts = { method, headers: { 'Content-Type': 'application/json' } }

      const token = sessionStorage.getItem('token')
      if (token) {
        opts.headers['Authorization'] = `Bearer ${token}`
      }

      if (body) {
        if (body instanceof FormData) {
          delete opts.headers['Content-Type']
          opts.body = body
        } else {
          opts.body = JSON.stringify(body)
        }
      }

      const res = await fetch(`${BASE}${endpoint}`, opts)

      if (res.status === 401) {
        sessionStorage.removeItem('token')
        window.location.href = '/login'
        throw new Error('نشست شما منقضی شده، دوباره وارد شوید')
      }

      const json = await res.json()
      if (!json.success && json.success !== undefined) {
        throw new Error(json.error || 'خطای سرور')
      }
      if (json.error && !json.success) {
        throw new Error(json.error)
      }

      return json.data !== undefined ? json.data : json
    } catch (e) {
      error.value = e.message
      throw e
    } finally {
      loading.value = false
    }
  }

  return {
    loading,
    error,
    get: (ep) => request('GET', ep),
    post: (ep, body) => request('POST', ep, body),
    put: (ep, body) => request('PUT', ep, body),
  }
}
