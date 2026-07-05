// composables/useMapbox.js
import { ref, onUnmounted } from 'vue'
import mapboxgl from 'mapbox-gl'

export function useMapbox() {
  const map = ref(null)
  const marker = ref(null)
  const mapReady = ref(false)

  function initMap(container, { lng = 51.389, lat = 35.6892, zoom = 12 } = {}) {
    mapboxgl.accessToken = import.meta.env.VITE_MAPBOX_TOKEN

    map.value = new mapboxgl.Map({
      container,
      style: 'mapbox://styles/mapbox/dark-v11',
      center: [lng, lat],
      zoom,
      attributionControl: false,
    })

    map.value.addControl(new mapboxgl.NavigationControl({ showCompass: false }), 'bottom-left')

    map.value.on('load', () => {
      mapReady.value = true
    })

    return map.value
  }

  // Place/move draggable marker
  function setMarker(lngLat, onDragEnd) {
    if (marker.value) marker.value.remove()

    const el = document.createElement('div')
    el.className = 'custom-marker'
    el.innerHTML = `
      <div class="marker-pin"></div>
      <div class="marker-pulse"></div>
    `

    marker.value = new mapboxgl.Marker({ element: el, draggable: true, anchor: 'bottom' })
      .setLngLat([lngLat.lng, lngLat.lat])
      .addTo(map.value)

    marker.value.on('dragend', () => {
      const pos = marker.value.getLngLat()
      onDragEnd?.({ lat: +pos.lat.toFixed(6), lng: +pos.lng.toFixed(6) })
    })
  }

  function flyTo(lngLat, zoom = 15) {
    map.value?.flyTo({ center: [lngLat.lng, lngLat.lat], zoom, speed: 1.4 })
  }

  function onMapClick(cb) {
    map.value?.on('click', (e) => {
      cb({ lat: +e.lngLat.lat.toFixed(6), lng: +e.lngLat.lng.toFixed(6) })
    })
  }

  onUnmounted(() => {
    marker.value?.remove()
    map.value?.remove()
  })

  return { map, marker, mapReady, initMap, setMarker, flyTo, onMapClick }
}
