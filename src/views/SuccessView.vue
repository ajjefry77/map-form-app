<template>
  <div class="success-page">
    <div class="success-card">
      <div class="success-anim">✅</div>
      <h1>اطلاعات ثبت شد!</h1>
      <p>پاسخ شما با موفقیت در سیستم ذخیره گردید.</p>
      <div class="success-actions">
        <button class="btn btn-primary" @click="$router.push('/')">ثبت اطلاعات جدید</button>
      </div>
    </div>
  </div>
</template>

<style scoped>
.success-page {
  height: 100vh; display: flex; align-items: center; justify-content: center;
  background: radial-gradient(ellipse at center, #0d2d1a 0%, var(--bg) 70%);
}
.success-card {
  text-align: center; padding: 48px 40px;
  background: var(--surface); border: 1px solid var(--border);
  border-radius: var(--radius-lg); max-width: 400px; width: 90%;
  box-shadow: var(--shadow);
}
.success-anim { font-size: 56px; margin-bottom: 16px; animation: pop .4s ease; }
@keyframes pop { 0% { transform: scale(0); } 80% { transform: scale(1.1); } 100% { transform: scale(1); } }
h1 { font-size: 24px; margin-bottom: 8px; }
p { color: var(--text-muted); margin-bottom: 24px; }
.success-actions { display: flex; gap: 10px; justify-content: center; }
</style>
