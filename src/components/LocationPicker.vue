<template>
  <div class="loc-picker" :class="{ 'loc-picker--expanded': expanded }">
    <!-- Compact preview row (when map is collapsed) -->
    <div class="loc-bar">
      <div class="loc-coords" :class="{ 'loc-coords--set': hasLocation }">
        <div class="coord-row">
          <span class="coord-label">عرض جغرافیایی</span>
          <input
            class="input coord-input"
            :class="{ error: !!locError }"
            type="number" step="0.000001" placeholder="مثال: ۳۵٫۶۸۹۲"
            :value="localLat"
            @input="onLatInput($event.target.value)"
            @blur="applyManual"
          />
        </div>
        <div class="coord-row">
          <span class="coord-label">طول جغرافیایی</span>
          <input
            class="input coord-input"
            :class="{ error: !!locError }"
            type="number" step="0.000001" placeholder="مثال: ۵۱٫۳۸۹"
            :value="localLng"
            @input="onLngInput($event.target.value)"
            @blur="applyManual"
          />
        </div>
      </div>

      <div class="loc-actions">
        <button class="btn-icon" :disabled="locating" title="موقعیت GPS" @click="getGPS">
          <span v-if="locating" class="spinner"></span>
          <span v-else>📍</span>
        </button>
        <button class="btn-icon" :class="{ active: expanded }" title="انتخاب از نقشه" @click="toggleMap">
          🗺️
        </button>
      </div>
    </div>

    <p v-if="locError" class="field-error" style="margin-top:5px">{{ locError }}</p>
    <p v-if="accuracy && hasLocation" class="field-help">دقت GPS: ~{{ accuracy }} متر</p>

    <!-- Map panel -->
    <div class="map-panel" v-show="expanded">
      <div class="map-hint">
        <span>📌 روی نقشه کلیک کنید یا پین را بکشید</span>
        <button class="btn btn-ghost" style="padding:4px 10px;font-size:12px" @click="expanded = false">بستن</button>
      </div>
      <div ref="mapContainer" class="map-container"></div>
    </div>
  </div>
</template>

<script setup>
import { ref, watch, onMounted, nextTick } from 'vue'
import { useGeolocation } from '../composables/useGeolocation.js'
import { useMapbox } from '../composables/useMapbox.js'

const props = defineProps({
  modelValue: { type: Object, default: null }, // { lat, lng }
  fieldId: String,
})
const emit = defineEmits(['update:modelValue'])

const mapContainer = ref(null)
const expanded = ref(false)
const localLat = ref(props.modelValue?.lat ?? '')
const localLng = ref(props.modelValue?.lng ?? '')
const hasLocation = ref(!!(props.modelValue?.lat && props.modelValue?.lng))
const locError = ref(null)

const { lat: gLat, lng: gLng, accuracy, locating, geoError, locate } = useGeolocation()
const { initMap, setMarker, flyTo, onMapClick, mapReady } = useMapbox()

let mapInited = false

function applyCoords(lat, lng) {
  localLat.value = lat
  localLng.value = lng
  hasLocation.value = true
  locError.value = null
  emit('update:modelValue', { lat, lng })
}

function onLatInput(v) { localLat.value = v }
function onLngInput(v) { localLng.value = v }

function applyManual() {
  const lat = parseFloat(localLat.value)
  const lng = parseFloat(localLng.value)
  if (isNaN(lat) || isNaN(lng)) return
  if (lat < -90 || lat > 90 || lng < -180 || lng > 180) {
    locError.value = 'مختصات نامعتبر است'
    return
  }
  applyCoords(+lat.toFixed(6), +lng.toFixed(6))
  if (mapInited) {
    setMarker({ lat, lng }, onMarkerDrag)
    flyTo({ lat, lng })
  }
}

function getGPS() {
  locate(({ lat, lng }) => {
    applyCoords(lat, lng)
    if (mapInited) {
      setMarker({ lat, lng }, onMarkerDrag)
      flyTo({ lat, lng })
    }
    expanded.value = true
    if (!mapInited) nextTick(initMapOnce)
  })
}

function onMarkerDrag({ lat, lng }) {
  applyCoords(lat, lng)
}

function toggleMap() {
  expanded.value = !expanded.value
  if (expanded.value && !mapInited) nextTick(initMapOnce)
}

function initMapOnce() {
  if (!mapContainer.value || mapInited) return
  mapInited = true

  const center = hasLocation.value
    ? { lat: localLat.value, lng: localLng.value }
    : { lat: 35.6892, lng: 51.389 }

  initMap(mapContainer.value, { ...center })

  watch(mapReady, (ready) => {
    if (!ready) return
    if (hasLocation.value) {
      setMarker({ lat: +localLat.value, lng: +localLng.value }, onMarkerDrag)
    }
    onMapClick(({ lat, lng }) => {
      applyCoords(lat, lng)
      setMarker({ lat, lng }, onMarkerDrag)
    })
  }, { immediate: true })
}

// Sync external modelValue changes
watch(() => props.modelValue, (v) => {
  if (v?.lat) localLat.value = v.lat
  if (v?.lng) localLng.value = v.lng
  hasLocation.value = !!(v?.lat && v?.lng)
})

// Pass through geo error
watch(geoError, (e) => { if (e) locError.value = e })
</script>

<style scoped>
.loc-picker { display: flex; flex-direction: column; gap: 0; }

.loc-bar { display: flex; gap: 8px; align-items: flex-start; }
.loc-coords { flex: 1; display: flex; gap: 8px; }
.loc-coords--set .coord-input { border-color: #22c55e44; }
.coord-row { flex: 1; display: flex; flex-direction: column; gap: 4px; }
.coord-label { font-size: 11px; color: var(--text-muted); }
.coord-input { font-size: 13px; padding: 7px 10px; }
/* hide number spin buttons */
.coord-input::-webkit-inner-spin-button,
.coord-input::-webkit-outer-spin-button { -webkit-appearance: none; }

.loc-actions { display: flex; flex-direction: column; gap: 6px; padding-top: 18px; }
.btn-icon { width: 36px; height: 36px; font-size: 16px; }
.btn-icon.active { border-color: var(--accent); background: var(--accent-dim); }

.spinner {
  width: 14px; height: 14px; border: 2px solid var(--border);
  border-top-color: var(--accent); border-radius: 50%;
  animation: spin .7s linear infinite; display: inline-block;
}
@keyframes spin { to { transform: rotate(360deg); } }

.map-panel {
  margin-top: 10px; border-radius: var(--radius); overflow: hidden;
  border: 1px solid var(--border);
}
.map-hint {
  display: flex; justify-content: space-between; align-items: center;
  padding: 8px 12px; background: var(--surface2);
  font-size: 12px; color: var(--text-muted); border-bottom: 1px solid var(--border);
}
.map-container { width: 100%; height: 320px; }

/* Global marker styles (not scoped) */
</style>

<style>
.custom-marker { position: relative; width: 0; height: 0; }
.marker-pin {
  position: absolute; bottom: 0; left: 50%; transform: translateX(-50%);
  width: 22px; height: 32px;
  background: #3b82f6;
  border-radius: 50% 50% 50% 0;
  transform: translateX(-50%) rotate(-45deg);
  border: 3px solid #fff;
  box-shadow: 0 2px 8px rgba(0,0,0,0.5);
}
.marker-pin::after {
  content: ''; position: absolute;
  top: 50%; left: 50%; transform: translate(-50%,-50%);
  width: 8px; height: 8px;
  background: #fff; border-radius: 50%;
}
.marker-pulse {
  position: absolute; bottom: -4px; left: 50%; transform: translateX(-50%);
  width: 16px; height: 16px; border-radius: 50%;
  background: rgba(59,130,246,0.3);
  animation: pulse 2s ease-out infinite;
}
@keyframes pulse {
  0% { transform: translateX(-50%) scale(1); opacity: 1; }
  100% { transform: translateX(-50%) scale(2.5); opacity: 0; }
}
</style>
