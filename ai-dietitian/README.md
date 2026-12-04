# 🥗 AI Diyetisyen & Makro Optimizasyon Platformu

Modern **Health & Fitness Dashboard** estetiğinde geliştirilmiş; **Mifflin-St Jeor** bilimsel metabolizma hesaplamalarını, **PuLP (MILP)** doğrusal programlama tabanlı Türk mutfağı optimizasyonunu ve **Google Gemini 3.5 Flash** yapay zeka diyetisyen koçunu birleştiren Python + Streamlit web uygulamasıdır.

## 🚀 Öne Çıkan Özellikler

1. **Bilimsel Metabolizma & Makro Motoru (`calculator.py`)**
   - **Mifflin-St Jeor (1990)** denklemi ile BMR ve fiziksel aktivite çarpanlarıyla TDEE hesabı.
   - **Güvenlik Tabanları:** Kadınlarda minimum `1.200 kcal`, erkeklerde minimum `1.500 kcal` koruması.
   - **12 Haftalık Adaptif Kilo Projeksiyonu:** `7.700 kcal = 1 kg` kuralı ve metabolik adaptasyon simülasyonu.

2. **PuLP MILP Türk Yemeği Optimizasyonu (`calculator.py`)**
   - `TURK_YEMEK_KALORI.xlsx` veri setindeki Türk yemekleri üzerinden Karma Tamsayılı Doğrusal Programlama (MILP) ile hedef kalori ve proteine en yakın porsiyon kombinasyonunu çözer.

3. **Google Gemini 3.5 Flash Yapay Zeka Entegrasyonu (`ai_coach.py`)**
   - Pydantic JSON şeması ile yapılandırılmış 4 öğünlü Türk mutfağı menüsü üretir ve `±%5` kalori toleransını doğrular.
   - API anahtarı girilmediğinde otomatik olarak **Fallback Demo Motoru**'na geçer.

4. **İnteraktif Dashboard & Kalan Makro Takibi (`app.py`)**
   - Plotly donut makro grafiği, 12 haftalık alan dolgulu ağırlık projeksiyon grafiği, "Yedim ✓" işaretleyicileri, canlı ilerleme çubukları ve AI Diyetisyen sohbet asistanı.

## 🔑 Gemini API Anahtarı Yapılandırması

Güvenliğiniz açısından proje dosyalarının içine sabit bir API anahtarı eklenmedi; anahtarınızı dışarıdan kolayca tanımlayabilirsiniz.

* 🖥️ **Uygulama İçinden (Kenar Çubuğu):** Uygulamayı çalıştırdıktan sonra sol kenar çubuğundaki API anahtarı kutusuna kendi Gemini API anahtarınızı girebilirsiniz.
* 💻 **Ortam Değişkeni (`GEMINI_API_KEY`):** Dilerseniz anahtarınızı terminal üzerinden de tanımlayabilirsiniz:
  * **PowerShell:** `$env:GEMINI_API_KEY="API_ANAHTARIN"`
  * **Bash:** `export GEMINI_API_KEY="API_ANAHTARIN"`
* 🧪 **Anahtar Olmadan Kullanım:** Henüz bir API anahtarınız yoksa endişelenmeyin; uygulama otomatik olarak **Fallback Demo Motoru** ile çalışmaya devam eder.

## 🛠️ Kurulum ve Çalıştırma

```bash
# 1. Bağımlılıkları yükleyin
pip install -r requirements.txt

# 2. Birim testlerini çalıştırın
pytest -v

# 3. Uygulamayı başlatın
streamlit run app.py