<!-- src/views/LoginView.vue -->
<template>
  <div class="auth-page">
    <div class="auth-card">
      <h1>ورود به سامانه</h1>
      <form @submit.prevent="handleLogin">
        <input v-model="phone" placeholder="شماره تماس" dir="ltr" />
        <input v-model="password" type="password" placeholder="رمز عبور" />
        <p v-if="error" class="error">{{ error }}</p>
        <button :disabled="loading" type="submit">
          {{ loading ? 'در حال ورود...' : 'ورود' }}
        </button>
      </form>
    </div>
  </div>
</template>

<script setup>
import { ref } from 'vue'
import { useAuth } from '../composables/useAuth.js'

const phone = ref('')
const password = ref('')
const { login, loading, error } = useAuth()

async function handleLogin() {
  try {
    await login(phone.value.trim(), password.value)
  } catch (e) {
    // error از composable نمایش داده می‌شود
  }
}
</script>