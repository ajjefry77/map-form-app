import { ref, computed } from 'vue'
import { useApi } from './useApi.js'
import { useRouter } from 'vue-router'

const user = ref(null)
const token = ref(sessionStorage.getItem('token') || null)

export function useAuth() {
  const { post, get } = useApi()
  const router = useRouter()
  const loading = ref(false)
  const error = ref(null)

  const isLoggedIn = computed(() => !!token.value)
  const isAdmin = computed(() => {
    const roles = user.value?.Roles || user.value?.roles || []
    return roles.some(r => r.name === 'admin')
  })

  async function login(phone, password) {
    loading.value = true
    error.value = null
    try {
      const data = await post('/login', { username: phone, password })
      token.value = data.token
      user.value = data.user
      sessionStorage.setItem('token', data.token)
      router.push('/')
    } catch (e) {
      error.value = e.message
      throw e
    } finally {
      loading.value = false
    }
  }

  async function checkAuth() {
    if (!token.value) return false
    try {
      const data = await get('/users/me')
      user.value = data
      return true
    } catch {
      token.value = null
      user.value = null
      sessionStorage.removeItem('token')
      return false
    }
  }

  function logout() {
    token.value = null
    user.value = null
    sessionStorage.removeItem('token')
    router.push('/login')
  }

  return { login, logout, checkAuth, token, user, isLoggedIn, isAdmin, loading, error }
}
