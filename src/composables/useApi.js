// src/composables/useApi.js
import { ref } from 'vue'

const BASE = import.meta.env.VITE_API_URL || 'http://87.107.146.117:3001/api'

export function useApi() {
  const loading = ref(false)
  const error = ref(null)

  async function request(method, endpoint, body = null) {
    loading.value = true
    error.value = null

    try {
      const opts = { method, headers: {} }

      // ←←← اضافه کنید: Token
      const token = localStorage.getItem('token')
      if (token) {
        opts.headers['Authorization'] = `Bearer ${token}`
      }

      if (body) {
        if (body instanceof FormData) {
          opts.body = body
        } else {
          opts.headers['Content-Type'] = 'application/json'
          opts.body = JSON.stringify(body)
        }
      }

      const res = await fetch(`${BASE}${endpoint}`, opts)
      const json = await res.json()

      if (!json.success) throw new Error(json.error || 'خطای سرور')

      return json.data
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
  }
}