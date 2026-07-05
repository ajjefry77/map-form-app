import { createRouter, createWebHistory } from 'vue-router'
import FormSelectView from '../views/FormSelectView.vue'
import MapFormView from '../views/MapFormView.vue'
import SuccessView from '../views/SuccessView.vue'
import LoginView from '../views/LoginView.vue'   // ← اضافه کنید

export default createRouter({
  history: createWebHistory(),
  routes: [
    { path: '/login', component: LoginView },
    { 
      path: '/', 
      component: FormSelectView,
      meta: { requiresAuth: true } 
    },
    { 
      path: '/submit/:id', 
      component: MapFormView,
      meta: { requiresAuth: true } 
    },
    { path: '/success', component: SuccessView },
  ]
})