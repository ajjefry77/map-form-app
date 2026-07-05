// composables/useFormValidator.js
import { ref } from 'vue'

export function useFormValidator(fields) {
  const errors = ref({})

  function validate(formData) {
    errors.value = {}
    let valid = true

    for (const field of fields.value) {
      if (field.type === 'location') {
        const v = formData[field.id]
        if (field.required && (!v || !v.lat || !v.lng)) {
          errors.value[field.id] = `«${field.label}» الزامی است`
          valid = false
        }
        continue
      }

      const val = formData[field.id]
      const empty = val === undefined || val === null || val === '' ||
        (Array.isArray(val) && val.length === 0)

      if (field.required && empty) {
        errors.value[field.id] = `«${field.label}» الزامی است`
        valid = false
      }
      if (!empty && field.type === 'email' && !/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(val)) {
        errors.value[field.id] = 'ایمیل معتبر نیست'
        valid = false
      }
      if (!empty && field.type === 'phone' && !/^[0-9+\-\s()]{7,15}$/.test(val)) {
        errors.value[field.id] = 'شماره تلفن معتبر نیست'
        valid = false
      }
    }
    return valid
  }

  function clearError(id) { delete errors.value[id] }

  return { errors, validate, clearError }
}
