import { ref } from 'vue'
import { useApi } from './useApi.js'
import { useRouter } from 'vue-router'

const token = ref(localStorage.getItem('token') || null)

export function useAuth() {
  const { post } = useApi()
  const router = useRouter()
  const loading = ref(false)
  const error = ref(null)

  async function login(phone, password) {
    loading.value = true
    error.value = null
    try {
      const data = await post('/auth/login', { phone, password })
      token.value = data.token
      localStorage.setItem('token', data.token)
      router.push('/')
      return data
    } catch (e) {
      error.value = e.message
      throw e
    } finally {
      loading.value = false
    }
  }

  function logout() {
    token.value = null
    localStorage.removeItem('token')
    router.push('/login')
  }

  // Interceptor برای همه درخواست‌ها
  const originalRequest = useApi().request
  // (برای سادگی فعلاً token را دستی در header بگذارید - پایین‌تر توضیح دادم)

  return { login, logout, token, loading, error }
}