<template>
  <div class="select-page">
    <div class="select-hero">
      <div class="hero-icon">🗺️</div>
      <h1 class="hero-title">ثبت موقعیت</h1>
      <p class="hero-sub">یک فرم فعال را انتخاب کنید</p>
    </div>

    <div v-if="loading" class="state-msg">
      <div class="spinner-lg"></div>
      <p>در حال بارگذاری فرم‌ها...</p>
    </div>

    <div v-else-if="error" class="state-msg error">
      <span class="state-icon">⚠️</span>
      <p>{{ error }}</p>
      <button class="btn btn-ghost" @click="load" style="margin-top:12px">تلاش مجدد</button>
    </div>

    <div v-else-if="!forms.length" class="state-msg">
      <span class="state-icon">📋</span>
      <p>هیچ فرم فعالی وجود ندارد</p>
    </div>

    <div v-else class="forms-list">
      <button
        v-for="form in forms" :key="form.id"
        class="form-item"
        @click="$router.push(`/submit/${form.id}`)"
      >
        <div class="form-item-icon">📝</div>
        <div class="form-item-body">
          <div class="form-item-title">{{ form.title }}</div>
          <div class="form-item-desc" v-if="form.description">{{ form.description }}</div>
        </div>
        <span class="form-item-arrow">←</span>
      </button>
    </div>
  </div>
</template>

<script setup>
import { ref, onMounted } from 'vue'
import { useApi } from '../composables/useApi.js'

const { get, loading, error } = useApi()
const forms = ref([])

async function load() {
  const all = await get('/forms')
  forms.value = all.filter(f => f.is_active)
}
onMounted(load)
</script>

<style scoped>
.select-page {
  min-height: 100vh; display: flex; flex-direction: column;
  align-items: center; padding: 40px 20px;
  background: radial-gradient(circle at 15% 0%, rgba(245,158,11,.06), transparent 35%),
              radial-gradient(circle at 85% 15%, rgba(62,207,142,.05), transparent 35%),
              var(--bg);
}

.select-hero { text-align: center; margin-bottom: 36px; }
.hero-icon { font-size: 48px; margin-bottom: 12px; }
.hero-title { font-size: 28px; font-weight: 700; margin-bottom: 6px; }
.hero-sub { color: var(--text-muted); font-size: 15px; }

.forms-list { width: 100%; max-width: 480px; display: flex; flex-direction: column; gap: 10px; }

.form-item {
  display: flex; align-items: center; gap: 14px;
  padding: 16px 18px; background: var(--surface);
  border: 1px solid var(--border); border-radius: var(--radius-lg);
  cursor: pointer; font-family: var(--font); text-align: right;
  transition: all .18s; width: 100%; color: var(--text);
}
.form-item:hover { border-color: var(--accent); background: var(--surface2); transform: translateY(-1px); box-shadow: var(--shadow); }
.form-item-icon { font-size: 24px; flex-shrink: 0; }
.form-item-body { flex: 1; }
.form-item-title { font-size: 15px; font-weight: 600; }
.form-item-desc { font-size: 13px; color: var(--text-muted); margin-top: 2px; }
.form-item-arrow { color: var(--text-muted); font-size: 18px; }

.state-msg {
  display: flex; flex-direction: column; align-items: center;
  gap: 10px; color: var(--text-muted); margin-top: 40px; text-align: center;
}
.state-icon { font-size: 36px; }
.state-msg.error { color: var(--danger); }
.spinner-lg {
  width: 36px; height: 36px; border: 3px solid var(--border);
  border-top-color: var(--accent); border-radius: 50%;
  animation: spin .8s linear infinite;
}
@keyframes spin { to { transform: rotate(360deg); } }
</style>
