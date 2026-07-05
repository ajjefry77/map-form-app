# 🗺️ Map Form App

اپلیکیشن ثبت موقعیت جغرافیایی با فرم‌های داینامیک

---

## 📋 پیش‌نیاز

بک‌اند فرم‌ساز قبلی روی پورت `3001` در حال اجرا باشد.

---

## ⚙️ راه‌اندازی

```bash
cp .env.example .env
# مقدار VITE_MAPBOX_TOKEN را از mapbox.com دریافت و در .env قرار دهید

npm install
npm run dev   # پورت 5174
```

---

## 🔑 دریافت Mapbox Token

1. ثبت‌نام در [mapbox.com](https://mapbox.com)
2. از داشبورد → **Tokens** → **Create a token**
3. مقدار `pk.eyJ1...` را در `.env` قرار دهید

---

## 🧩 نوع فیلد Location در فرم‌ساز

برای اینکه فیلد موقعیت در فرم نمایش داده شود، در فرم‌ساز قبلی (`useFormBuilder.js`) این آیتم را به آرایه `FIELD_TYPES` اضافه کنید:

```js
{ type: 'location', label: 'موقعیت جغرافیایی', icon: '📍' }
```

و در `createField()` برای این نوع فیلد case خاصی نیاز نیست — فقط base object کافی است.

---

## 🗂️ ساختار

```
src/
├── composables/
│   ├── useApi.js           # HTTP helper
│   ├── useGeolocation.js   # GPS / getCurrentPosition
│   ├── useMapbox.js        # Mapbox GL init, marker, flyTo, click
│   └── useFormValidator.js # اعتبارسنجی همه فیلدها از جمله location
├── components/
│   └── LocationPicker.vue  # ورودی lat/lng + GPS + نقشه تعاملی
└── views/
    ├── FormSelectView.vue  # لیست فرم‌های فعال
    ├── MapFormView.vue     # layout دو ستونه: نقشه | فرم
    └── SuccessView.vue     # صفحه موفقیت
```

---

## ✨ ویژگی‌ها

- **نقشه تمام‌صفحه** در کنار فرم
- **GPS**: دریافت موقعیت از گوشی با یک دکمه
- **Editable inputs**: تایپ مستقیم lat/lng
- **کلیک روی نقشه** برای انتخاب موقعیت
- **پین قابل کشیدن** (draggable marker)
- نقشه side و LocationPicker همیشه sync هستند
- موبایل: نقشه بالا، فرم پایین (stack layout)
