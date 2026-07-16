<template>
  <div class="auth-page">
    <div class="auth-card">
      <div class="auth-logo">🗺️</div>
      <h1>ورود به سامانه</h1>
      <form @submit.prevent="handleLogin">
        <div class="field-group">
          <label class="field-label">شماره تماس</label>
          <input v-model="phone" placeholder="09123456789" dir="ltr" class="input" />
        </div>
        <div class="field-group">
          <label class="field-label">رمز عبور</label>
          <input v-model="password" type="password" placeholder="رمز عبور" class="input" />
        </div>
        <p v-if="error" class="error-msg">{{ error }}</p>
        <button :disabled="loading" type="submit" class="btn btn-primary auth-btn">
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

<style scoped>
.auth-page {
  min-height: 100vh;
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 20px;
  background: radial-gradient(circle at 15% 0%, rgba(245,158,11,.06), transparent 35%),
              radial-gradient(circle at 85% 15%, rgba(62,207,142,.05), transparent 35%),
              var(--bg);
}

.auth-card {
  width: 100%;
  max-width: 400px;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius-lg);
  padding: 36px 28px;
  box-shadow: 0 1px 0 rgba(255,255,255,.02) inset, 0 8px 24px rgba(0,0,0,.18);
}

.auth-logo {
  text-align: center;
  font-size: 48px;
  margin-bottom: 16px;
}

.auth-card h1 {
  text-align: center;
  font-size: 22px;
  font-weight: 700;
  margin-bottom: 28px;
}

.auth-card form {
  display: flex;
  flex-direction: column;
  gap: 16px;
}

.field-group {
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.auth-card .error-msg {
  color: var(--danger);
  font-size: 13px;
  text-align: center;
  background: rgba(255,85,114,.1);
  padding: 8px 12px;
  border-radius: 8px;
  border: 1px solid rgba(255,85,114,.2);
}

.auth-btn {
  width: 100%;
  padding: 12px;
  font-size: 15px;
  font-weight: 600;
  justify-content: center;
  margin-top: 4px;
}
</style>
