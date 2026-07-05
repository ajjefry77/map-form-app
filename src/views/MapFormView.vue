<template>
  <div class="mfv-layout">

    <!-- ═══════ TOP BAR ═══════ -->
    <header class="mfv-topbar">
      <button class="btn-icon" @click="$router.push('/')">←</button>
      <div class="mfv-topbar-info">
        <span class="mfv-form-title">{{ form?.title || '...' }}</span>
        <span class="badge badge-active" v-if="form?.is_active">● فعال</span>
      </div>
      <!-- GPS button top-right on mobile -->
      <button class="btn-icon gps-top-btn" :disabled="locating" @click="getGPSAndSet" title="موقعیت من">
        <span v-if="locating" class="spinner-sm-dark"></span>
        <span v-else>📍</span>
      </button>
    </header>

    <!-- ═══════ MAP (full screen behind sheet) ═══════ -->
    <div class="map-wrap" v-if="form">
      <div ref="mapEl" class="main-map"></div>

      <!-- map overlays -->
      <div class="map-crosshair" v-if="pickMode">+</div>

      <div class="map-coords-pill" v-if="currentLocation">
        {{ currentLocation.lat }}, {{ currentLocation.lng }}
      </div>
      <div class="map-no-loc-pill" v-else>
        📌 روی نقشه کلیک کنید
      </div>

      <!-- Pick mode toggle -->
      <button
        class="pick-mode-btn"
        :class="{ active: pickMode }"
        @click="pickMode = !pickMode"
        title="انتخاب از روی نقشه"
      >
        {{ pickMode ? '✕ لغو انتخاب' : '🎯 انتخاب از نقشه' }}
      </button>
    </div>

    <!-- ═══════ BOTTOM SHEET ═══════ -->
    <div
      class="sheet"
      :class="sheetClass"
      :style="sheetStyle"
      ref="sheetEl"
    >
      <!-- Drag handle -->
      <div
        class="sheet-handle-area"
        @mousedown="startDrag"
        @touchstart.passive="startDrag"
      >
        <div class="sheet-handle"></div>
        <div class="sheet-header">
          <span class="sheet-title">{{ form?.title || '' }}</span>
          <div class="sheet-snaps">
            <button
              v-for="s in snapLabels" :key="s.snap"
              class="snap-btn" :class="{ active: currentSnap === s.snap }"
              @click="snapTo(s.snap)"
            >{{ s.label }}</button>
          </div>
        </div>
      </div>

      <!-- Form content -->
      <div class="sheet-body" ref="sheetBodyEl">
        <div v-if="!form && loading" class="sheet-loading">
          <div class="spinner-lg"></div>
          <p>بارگذاری فرم...</p>
        </div>

        <template v-if="form">
          <!-- Coords quick-edit (always shown) -->
          <div class="coords-bar">
            <div class="coord-item">
              <span class="coord-label">عرض (Lat)</span>
              <input
                class="input coord-input"
                type="number" step="0.000001"
                :value="coordLat"
                @input="coordLat = $event.target.value"
                @blur="applyManualCoords"
                placeholder="35.689"
              />
            </div>
            <div class="coord-item">
              <span class="coord-label">طول (Lng)</span>
              <input
                class="input coord-input"
                type="number" step="0.000001"
                :value="coordLng"
                @input="coordLng = $event.target.value"
                @blur="applyManualCoords"
                placeholder="51.389"
              />
            </div>
            <button class="btn-icon gps-inline-btn" :disabled="locating" @click="getGPSAndSet">
              <span v-if="locating" class="spinner-sm-dark"></span>
              <span v-else>📍</span>
            </button>
          </div>
          <p v-if="geoError" class="field-error" style="margin:4px 0 10px">{{ geoError }}</p>
          <p v-if="coordError" class="field-error" style="margin:4px 0 10px">{{ coordError }}</p>

          <div class="sheet-divider"></div>

          <!-- Dynamic fields (excluding location — handled above) -->
          <div v-for="field in nonLocationFields" :key="field.id" class="field-group">

            <template v-if="['text','email','phone','number','date'].includes(field.type)">
              <label class="field-label">
                {{ field.label }}<span v-if="field.required" class="required-star">*</span>
              </label>
              <input
                :type="field.type === 'phone' ? 'tel' : field.type"
                :placeholder="field.placeholder"
                v-model="formData[field.id]"
                class="input" :class="{ error: validationErrors[field.id] }"
              />
              <p v-if="field.helpText" class="field-help">{{ field.helpText }}</p>
              <p v-if="validationErrors[field.id]" class="field-error">{{ validationErrors[field.id] }}</p>
            </template>

            <template v-else-if="field.type === 'textarea'">
              <label class="field-label">
                {{ field.label }}<span v-if="field.required" class="required-star">*</span>
              </label>
              <textarea :placeholder="field.placeholder" v-model="formData[field.id]"
                class="textarea" :class="{ error: validationErrors[field.id] }" />
              <p v-if="validationErrors[field.id]" class="field-error">{{ validationErrors[field.id] }}</p>
            </template>

            <template v-else-if="field.type === 'select'">
              <label class="field-label">
                {{ field.label }}<span v-if="field.required" class="required-star">*</span>
              </label>
              <select v-model="formData[field.id]" class="select-native">
                <option value="" disabled>انتخاب کنید...</option>
                <option v-for="opt in field.options" :key="opt" :value="opt">{{ opt }}</option>
              </select>
              <p v-if="validationErrors[field.id]" class="field-error">{{ validationErrors[field.id] }}</p>
            </template>

            <template v-else-if="field.type === 'radio'">
              <label class="field-label">
                {{ field.label }}<span v-if="field.required" class="required-star">*</span>
              </label>
              <div class="radio-group">
                <label v-for="opt in field.options" :key="opt" class="radio-label">
                  <input type="radio" :name="field.id" :value="opt" v-model="formData[field.id]" />
                  {{ opt }}
                </label>
              </div>
              <p v-if="validationErrors[field.id]" class="field-error">{{ validationErrors[field.id] }}</p>
            </template>

            <template v-else-if="field.type === 'checkbox'">
              <label class="field-label">
                {{ field.label }}<span v-if="field.required" class="required-star">*</span>
              </label>
              <div class="checkbox-group">
                <label v-for="opt in field.options" :key="opt" class="checkbox-label">
                  <input type="checkbox" :value="opt"
                    :checked="(formData[field.id] || []).includes(opt)"
                    @change="toggleCheckbox(field.id, opt, $event)" />
                  {{ opt }}
                </label>
              </div>
              <p v-if="validationErrors[field.id]" class="field-error">{{ validationErrors[field.id] }}</p>
            </template>

            <template v-else-if="field.type === 'file' || field.type === 'image'">
              <label class="field-label">
                {{ field.label }}
                <span v-if="field.required" class="required-star">*</span>
              </label>

              <input
                  type="file"
                  :accept="field.type === 'image' ? 'image/*' : undefined"
                  @change="onFileChange(field.id, $event)"
                  class="input"
              />

              <p v-if="formData[field.id]?.name" class="field-help">
                {{ formData[field.id].name }}
              </p>

              <p v-if="validationErrors[field.id]" class="field-error">
                {{ validationErrors[field.id] }}
              </p>
            </template>

          </div>

          <!-- Submit -->
          <div class="submit-section">
            <div v-if="submitError" class="submit-error">⚠️ {{ submitError }}</div>
            <button class="btn btn-success submit-btn" :disabled="submitting" @click="handleSubmit">
              <span v-if="submitting" class="spinner-sm"></span>
              {{ submitting ? 'در حال ارسال...' : '✅ ارسال اطلاعات' }}
            </button>
          </div>
        </template>
      </div>
    </div>

  </div>
</template>

<script setup>
import { ref, reactive, computed, onMounted, onUnmounted, nextTick } from 'vue'
import { useRoute, useRouter } from 'vue-router'
//import mapboxgl from 'mapbox-gl'
import { useApi } from '../composables/useApi.js'
import { useGeolocation } from '../composables/useGeolocation.js'

const route  = useRoute()
const router = useRouter()
const { get, post, loading } = useApi()

// ─── Data ───────────────────────────────────────────────
const form            = ref(null)
const formData        = reactive({})
const validationErrors = reactive({})
const submitting      = ref(false)
const submitError     = ref(null)
const currentLocation = ref(null)
const coordLat        = ref('')
const coordLng        = ref('')
const coordError      = ref(null)
const pickMode        = ref(false)

// ─── Map ────────────────────────────────────────────────
const mapEl  = ref(null)
let   map    = null
let   marker = null

function initMap() {
  mapboxgl.accessToken = import.meta.env.VITE_MAPBOX_TOKEN

  mapboxgl.setRTLTextPlugin(
      'https://api.mapbox.com/mapbox-gl-js/plugins/mapbox-gl-rtl-text/v0.3.0/mapbox-gl-rtl-text.js',
      (err) => console.log(err),
      false
  );

  console.log(mapboxgl.getRTLTextPluginStatus());
  console.log(mapboxgl.version)
  map = new mapboxgl.Map({
    container: mapEl.value,
    style: 'mapbox://styles/aseman1005/ckgamsxfo131a1arvafwa8e5n',
    center: [51.389, 35.6892],
    zoom: 11,
    attributionControl: false,
  })

  map.addControl(new mapboxgl.NavigationControl({ showCompass: false }), 'bottom-right')

  // ★ FIX: click registered directly on map instance after load
  map.on('load', () => {
    map.on('click', (e) => {
      if (!pickMode.value) return
      const lat = +e.lngLat.lat.toFixed(6)
      const lng = +e.lngLat.lng.toFixed(6)
      placeLocation(lat, lng)
      pickMode.value = false        // exit pick mode after selecting
    })
  })
}

function onFileChange(fieldId, e) {
  const file = e.target.files?.[0] || null
  formData[fieldId] = file
}

function placeMarker(lat, lng) {
  if (marker) marker.remove()

  const el = document.createElement('div')
  el.innerHTML = `
    <div style="
      width:22px;height:32px;
      background:#3b82f6;
      border-radius:50% 50% 50% 0;
      transform:rotate(-45deg);
      border:3px solid #fff;
      box-shadow:0 2px 8px rgba(0,0,0,.5);
      position:relative;
    ">
      <div style="
        position:absolute;top:50%;left:50%;
        transform:translate(-50%,-50%);
        width:8px;height:8px;
        background:#fff;border-radius:50%;
      "></div>
    </div>
  `

  marker = new mapboxgl.Marker({ element: el, draggable: true, anchor: 'bottom' })
    .setLngLat([lng, lat])
    .addTo(map)

  marker.on('dragend', () => {
    const pos = marker.getLngLat()
    placeLocation(+pos.lat.toFixed(6), +pos.lng.toFixed(6))
  })
}

function placeLocation(lat, lng) {
  currentLocation.value = { lat, lng }
  coordLat.value = lat
  coordLng.value = lng
  coordError.value = null

  // update location field in formData
  const locField = form.value?.fields?.find(f => f.type === 'location')
  if (locField) formData[locField.id] = { lat, lng }

  placeMarker(lat, lng)
  map?.flyTo({ center: [lng, lat], zoom: Math.max(map.getZoom(), 14), speed: 1.4 })
}

// ─── GPS ────────────────────────────────────────────────
const { locating, geoError, locate } = useGeolocation()

function getGPSAndSet() {
  locate(({ lat, lng }) => {
    placeLocation(lat, lng)
  })
}

// ─── Manual coord input ──────────────────────────────────
function applyManualCoords() {
  const lat = parseFloat(coordLat.value)
  const lng = parseFloat(coordLng.value)
  if (isNaN(lat) || isNaN(lng)) return
  if (lat < -90 || lat > 90 || lng < -180 || lng > 180) {
    coordError.value = 'مختصات نامعتبر است'
    return
  }
  placeLocation(+lat.toFixed(6), +lng.toFixed(6))
}

// ─── Computed ────────────────────────────────────────────
const nonLocationFields = computed(() =>
  (form.value?.fields || []).filter(f => f.type !== 'location')
)

// ─── Bottom Sheet ─────────────────────────────────────────
// Snap positions as % of window height from bottom (0 = bottom, 1 = full)
const SNAPS = { min: 0, mid: 0.45, max: 0.88 }
const snapLabels = [
  { snap: 'min', label: 'کوچک' },
  { snap: 'mid', label: 'نیمه' },
  { snap: 'max', label: 'کامل' },
]

const currentSnap  = ref('mid')
const dragY        = ref(null)   // current translate-Y override during drag (null = use snap)
const dragging     = ref(false)
const sheetEl      = ref(null)
const sheetBodyEl  = ref(null)

// Heights
const HANDLE_H   = 60   // px — the handle area that always shows
const windowH    = ref(window.innerHeight)

function snapHeight(snap) {
  return Math.round(windowH.value * SNAPS[snap])
}

const sheetStyle = computed(() => {
  const h = dragging.value && dragY.value !== null
    ? Math.max(HANDLE_H, Math.min(dragY.value, windowH.value * 0.93))
    : snapHeight(currentSnap.value)
  return { height: `${Math.max(HANDLE_H, h)}px` }
})

const sheetClass = computed(() => ({
  'sheet--min': currentSnap.value === 'min' && !dragging.value,
  'sheet--mid': currentSnap.value === 'mid' && !dragging.value,
  'sheet--max': currentSnap.value === 'max' && !dragging.value,
  'sheet--dragging': dragging.value,
}))

function snapTo(snap) {
  currentSnap.value = snap
  dragging.value    = false
  dragY.value       = null
}

// ── Drag ──
let dragStartClientY = 0
let dragStartHeight  = 0

function startDrag(e) {
  dragging.value    = true
  dragStartClientY  = e.type === 'touchstart' ? e.touches[0].clientY : e.clientY
  dragStartHeight   = sheetEl.value?.offsetHeight || snapHeight(currentSnap.value)
  dragY.value       = dragStartHeight

  window.addEventListener('mousemove', onDrag)
  window.addEventListener('mouseup',   endDrag)
  window.addEventListener('touchmove', onDrag, { passive: false })
  window.addEventListener('touchend',  endDrag)
}

function onDrag(e) {
  if (!dragging.value) return
  if (e.cancelable) e.preventDefault()
  const clientY = e.type === 'touchmove' ? e.touches[0].clientY : e.clientY
  const delta   = dragStartClientY - clientY          // positive = dragging up = bigger
  dragY.value   = dragStartHeight + delta
}

function endDrag() {
  window.removeEventListener('mousemove', onDrag)
  window.removeEventListener('mouseup',   endDrag)
  window.removeEventListener('touchmove', onDrag)
  window.removeEventListener('touchend',  endDrag)

  if (dragY.value === null) { dragging.value = false; return }

  // Find nearest snap
  const current = dragY.value
  let best = 'mid'
  let bestDist = Infinity
  for (const [snap, ratio] of Object.entries(SNAPS)) {
    const d = Math.abs(snapHeight(snap) - current)
    if (d < bestDist) { bestDist = d; best = snap }
  }
  currentSnap.value = best
  dragging.value    = false
  dragY.value       = null
}

window.addEventListener('resize', () => { windowH.value = window.innerHeight })

// ─── Lifecycle ───────────────────────────────────────────
onMounted(async () => {
  form.value = await get(`/forms/${route.params.id}`)
  await nextTick()
  initMap()
})

onUnmounted(() => {
  marker?.remove()
  map?.remove()
  window.removeEventListener('resize', () => {})
})

// ─── Helpers ─────────────────────────────────────────────
function toggleCheckbox(fieldId, opt, e) {
  if (!formData[fieldId]) formData[fieldId] = []
  if (e.target.checked) formData[fieldId].push(opt)
  else formData[fieldId] = formData[fieldId].filter(v => v !== opt)
}

async function handleSubmit() {
  // validate
  const errs = {}
  let ok = true
  for (const field of form.value?.fields || []) {
    if (field.type === 'location') {
      const v = formData[field.id]
      if (field.required && (!v?.lat || !v?.lng)) {
        errs[field.id] = 'موقعیت جغرافیایی الزامی است'
        ok = false
      }
    } else {
      const val = formData[field.id]
      const empty = val === undefined || val === null || val === '' ||
        (Array.isArray(val) && val.length === 0)

      if (field.type === 'file' || field.type === 'image') {
        if (field.required && !(formData[field.id] instanceof File)) {
          errs[field.id] = `«${field.label}» الزامی است`
          ok = false
        }
        continue
      }

      if (field.required && empty) {
        errs[field.id] = `«${field.label}» الزامی است`
        ok = false
      }
    }
  }

  // Also check location from coordLat/Lng if no location field
  if (!currentLocation.value) {
    const hasLocField = form.value?.fields?.some(f => f.type === 'location')
    if (!hasLocField && !currentLocation.value) {
      coordError.value = 'لطفاً یک موقعیت انتخاب کنید'
      ok = false
    }
  }

  Object.keys(validationErrors).forEach(k => delete validationErrors[k])
  Object.assign(validationErrors, errs)

  if (!ok) {
    snapTo('mid')
    return
  }

  submitting.value  = true
  submitError.value = null
  try {
    const payload = { ...formData }
    if (!payload._location && currentLocation.value) {
      payload._location = currentLocation.value
    }
    await post(`/forms/${route.params.id}/submit`, { data: payload })
    router.push('/success')
  } catch (e) {
    submitError.value = e.message
  } finally {
    submitting.value = false
  }
}
</script>

<style scoped>
/* ── Layout ── */
.mfv-layout {
  position: fixed; inset: 0;
  display: flex; flex-direction: column;
  overflow: hidden; background: var(--bg);
}

/* ── Topbar ── */
.mfv-topbar {
  height: 52px; flex-shrink: 0; z-index: 200;
  background: rgba(22,27,34,0.92); backdrop-filter: blur(10px);
  border-bottom: 1px solid var(--border);
  display: flex; align-items: center; justify-content: space-between;
  padding: 0 14px;
}
.mfv-topbar-info { display: flex; align-items: center; gap: 8px; }
.mfv-form-title { font-weight: 600; font-size: 15px; }
.gps-top-btn { font-size: 18px; }

/* ── Map ── */
.map-wrap {
  position: absolute; inset: 52px 0 0 0;
  z-index: 0;
}
.main-map { width: 100%; height: 100%; }

.map-coords-pill,
.map-no-loc-pill {
  position: absolute; bottom: 50%; left: 50%; transform: translateX(-50%);
  padding: 5px 14px; border-radius: 20px; font-size: 12px;
  background: rgba(13,17,23,0.82); backdrop-filter: blur(6px);
  border: 1px solid var(--border); pointer-events: none; white-space: nowrap;
}
.map-coords-pill { color: var(--text); font-family: monospace; bottom: calc(45vh + 18px); }
.map-no-loc-pill { color: var(--text-muted); bottom: calc(45vh + 18px); }

.map-crosshair {
  position: absolute; top: 50%; left: 50%;
  transform: translate(-50%, -50%);
  font-size: 36px; color: #fff; pointer-events: none;
  text-shadow: 0 0 10px rgba(59,130,246,.8);
}

.pick-mode-btn {
  position: absolute; top: 14px; left: 14px;
  background: rgba(22,27,34,0.9); backdrop-filter: blur(8px);
  border: 1px solid var(--border); border-radius: 20px;
  color: var(--text); font-family: var(--font); font-size: 13px; font-weight: 500;
  padding: 7px 16px; cursor: pointer; transition: all .18s;
  z-index: 5;
}
.pick-mode-btn:hover { border-color: var(--accent); }
.pick-mode-btn.active {
  background: var(--accent); border-color: var(--accent); color: #fff;
}

/* ── Bottom Sheet ── */
.sheet {
  position: absolute; bottom: 0; left: 0; right: 0; z-index: 100;
  background: var(--surface);
  border-top: 1px solid var(--border);
  border-radius: 20px 20px 0 0;
  display: flex; flex-direction: column;
  box-shadow: 0 -8px 40px rgba(0,0,0,0.5);
  will-change: height;
}
/* smooth snap transitions */
.sheet--min, .sheet--mid, .sheet--max {
  transition: height 0.32s cubic-bezier(.32,1,.23,1);
}
.sheet--dragging { transition: none; }

/* Handle area */
.sheet-handle-area {
  flex-shrink: 0; cursor: grab; user-select: none;
  padding: 10px 16px 8px;
}
.sheet-handle-area:active { cursor: grabbing; }
.sheet-handle {
  width: 40px; height: 4px; border-radius: 2px;
  background: var(--border); margin: 0 auto 10px;
}
.sheet-header {
  display: flex; align-items: center; justify-content: space-between;
}
.sheet-title { font-size: 14px; font-weight: 600; color: var(--text); }
.sheet-snaps { display: flex; gap: 6px; }
.snap-btn {
  font-family: var(--font); font-size: 11px; padding: 3px 10px;
  border-radius: 12px; border: 1px solid var(--border);
  background: transparent; color: var(--text-muted); cursor: pointer; transition: all .15s;
}
.snap-btn.active { background: var(--accent-dim); border-color: var(--accent); color: var(--accent); }

/* Sheet body */
.sheet-body {
  flex: 1; overflow-y: auto; padding: 0 16px 32px;
}

/* Coords bar */
.coords-bar {
  display: flex; gap: 8px; align-items: flex-end; margin-bottom: 4px;
}
.coord-item { flex: 1; display: flex; flex-direction: column; gap: 3px; }
.coord-label { font-size: 11px; color: var(--text-muted); }
.coord-input { font-size: 13px; padding: 7px 10px; }
.coord-input::-webkit-inner-spin-button,
.coord-input::-webkit-outer-spin-button { -webkit-appearance: none; }
.gps-inline-btn { flex-shrink: 0; width: 36px; height: 36px; font-size: 16px; margin-bottom: 1px; }

.sheet-divider { height: 1px; background: var(--border); margin: 14px 0; }
.sheet-loading { display: flex; flex-direction: column; align-items: center; gap: 12px; padding: 40px 0; color: var(--text-muted); }

/* Fields */
.field-group { margin-bottom: 18px; }

/* Submit */
.submit-section { margin-top: 8px; padding-top: 16px; border-top: 1px solid var(--border); }
.submit-btn { width: 100%; justify-content: center; padding: 12px; font-size: 15px; }
.submit-error {
  color: var(--danger); font-size: 13px; margin-bottom: 10px;
  padding: 8px 12px; background: rgba(239,68,68,.1);
  border-radius: 8px; border: 1px solid rgba(239,68,68,.2);
}

/* Spinners */
.spinner-sm {
  width: 16px; height: 16px; border: 2px solid rgba(255,255,255,.3);
  border-top-color: #fff; border-radius: 50%; animation: spin .7s linear infinite;
  display: inline-block;
}
.spinner-sm-dark {
  width: 14px; height: 14px; border: 2px solid var(--border);
  border-top-color: var(--accent); border-radius: 50%; animation: spin .7s linear infinite;
  display: inline-block;
}
.spinner-lg {
  width: 36px; height: 36px; border: 3px solid var(--border);
  border-top-color: var(--accent); border-radius: 50%; animation: spin .8s linear infinite;
}
@keyframes spin { to { transform: rotate(360deg); } }
</style>
