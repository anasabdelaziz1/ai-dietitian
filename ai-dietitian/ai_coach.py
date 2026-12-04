import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

from google import genai
from google.genai import types
from google.genai.errors import ClientError

GEMINI_MODEL = "gemini-3.5-flash"


def resolve_api_key(sidebar_key: Optional[str]) -> Optional[str]:
    """Kenar çubuğundaki anahtarı veya ortam değişkenindeki GEMINI_API_KEY değerini döndürür."""
    if sidebar_key and sidebar_key.strip():
        return sidebar_key.strip()
    env_key = os.getenv("GEMINI_API_KEY", "").strip()
    return env_key or None


def _get_attr(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _extract_json_object(text: str) -> Dict[str, Any]:
    """Model yanıtındaki JSON bloğunu güvenli şekilde ayrıştırır."""
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned, re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        cleaned = cleaned[start : end + 1]
    return json.loads(cleaned)


def build_demo_menu(
    profile: Any,
    targets: Any,
    status_msg: str = "Fallback Demo Motoru Aktif",
    preferences: Optional[List[str]] = None,
    allergies: str = "",
) -> Dict[str, Any]:
    """API anahtarı olmadığında veya kota/bağlantı hatasında dengeli Türk mutfağı demo menüsü üretir."""
    prefs = preferences or _get_attr(profile, "preferences", []) or []
    allergy_text = (allergies or _get_attr(profile, "allergies", "") or "").strip()

    cal_target = int(
        round(
            float(
                _get_attr(
                    targets,
                    "calories",
                    _get_attr(targets, "target_calories", 2000),
                )
                or 2000
            )
        )
    )
    pro_target = float(
        _get_attr(targets, "protein_g", _get_attr(targets, "target_protein_g", 130)) or 130
    )
    carb_target = float(
        _get_attr(targets, "carbs_g", _get_attr(targets, "target_carbs_g", 210)) or 210
    )
    fat_target = float(
        _get_attr(targets, "fat_g", _get_attr(targets, "target_fat_g", 60)) or 60
    )

    is_vegan = "Vegan" in prefs
    is_vegetarian = ("Vejetaryen" in prefs) or is_vegan
    is_low_carb = "Düşük Karbonhidrat" in prefs

    if is_vegan:
        meals = [
            {
                "meal_type": "Kahvaltı",
                "title": "Yulaflı Chia Puding & Cevizli Taze Meyve Kasesi",
                "items": [
                    {"name": "Yulaf ezmesi", "grams": 65},
                    {"name": "Şekersiz badem/soya sütü", "grams": 220},
                    {"name": "Chia tohumu", "grams": 15},
                    {"name": "Ceviz içi", "grams": 12},
                ],
                "prep_tip": "Yulaf ve chia tohumunu bir gece önceden bitkisel sütte bekletin.",
            },
            {
                "meal_type": "Öğle Yemeği",
                "title": "Zeytinyağlı Nohutlu Kinoa Salatası & Yeşillik",
                "items": [
                    {"name": "Haşlanmış nohut", "grams": 140},
                    {"name": "Haşlanmış kinoa", "grams": 110},
                    {"name": "Zeytinyağı", "grams": 10},
                    {"name": "Roka, domates, salatalık", "grams": 150},
                ],
                "prep_tip": "Limon ve nar ekşisini servis öncesi ekleyerek tazeliğini koruyun.",
            },
            {
                "meal_type": "Akşam Yemeği",
                "title": "Fırın Tofu & Sebzeli Bulgur/Kinoa Tabağı",
                "items": [
                    {"name": "Sert tofu", "grams": 170},
                    {"name": "Haşlanmış bulgur veya kinoa", "grams": 100 if is_low_carb else 130},
                    {"name": "Kabak, biber, brokoli", "grams": 180},
                    {"name": "Zeytinyağı", "grams": 10},
                ],
                "prep_tip": "Tofuyu sarımsak, karabiber ve kırmızı toz biberle marine edip fırınlayın.",
            },
            {
                "meal_type": "Ara Öğün",
                "title": "Kavrulmamış Badem & Yeşil Çay",
                "items": [
                    {"name": "Çiğ badem", "grams": 20},
                    {"name": "Yeşil çay", "grams": 250},
                ],
                "prep_tip": "Porsiyonu avuç içi yerine tartarak ölçün.",
            },
        ]
    elif is_vegetarian:
        meals = [
            {
                "meal_type": "Kahvaltı",
                "title": "Lor Peynirli Sebzeli Omlet & Tam Tahıl Dilimi",
                "items": [
                    {"name": "Yumurta", "grams": 120},
                    {"name": "Yağsız lor peyniri", "grams": 70},
                    {"name": "Tam buğday ekmeği", "grams": 30 if is_low_carb else 60},
                    {"name": "Domates, maydanoz, salatalık", "grams": 140},
                ],
                "prep_tip": "Tavayı az yağlayıp kısık ateşte pişirerek yumurtayı yumuşak bırakın.",
            },
            {
                "meal_type": "Öğle Yemeği",
                "title": "Mercimekli Bowl & Süzme Yoğurt",
                "items": [
                    {"name": "Haşlanmış yeşil mercimek", "grams": 150},
                    {"name": "Süzme yoğurt", "grams": 120},
                    {"name": "Haşlanmış karabuğday/bulgur", "grams": 80 if is_low_carb else 120},
                    {"name": "Mevsim yeşillikleri", "grams": 130},
                ],
                "prep_tip": "Yoğurdu nane ve dereotuyla harmanlayarak ferah bir öğün elde edin.",
            },
            {
                "meal_type": "Akşam Yemeği",
                "title": "Fırın Mantarlı & Peynirli Sebze Güveç",
                "items": [
                    {"name": "Kültür mantarı", "grams": 180},
                    {"name": "Süzme peynir veya lor", "grams": 80},
                    {"name": "Kapya biber, kabak, soğan", "grams": 160},
                    {"name": "Zeytinyağı", "grams": 10},
                ],
                "prep_tip": "Sebzeleri eşit boyda doğrayarak aynı sürede pişmelerini sağlayın.",
            },
            {
                "meal_type": "Ara Öğün",
                "title": "Ceviz & Kefir / Yoğurt",
                "items": [
                    {"name": "Kefir veya sade yoğurt", "grams": 200},
                    {"name": "Ceviz içi", "grams": 15},
                ],
                "prep_tip": "Akşam geç saatlere kalmadan tüketmeye özen gösterin.",
            },
        ]
    else:
        meals = [
            {
                "meal_type": "Kahvaltı",
                "title": "Yumurtalı Lor Tabağı & Tam Buğday / Yulaf",
                "items": [
                    {"name": "Yumurta (2 adet)", "grams": 110},
                    {"name": "Lor peyniri", "grams": 60},
                    {"name": "Tam buğday ekmeği veya yulaf", "grams": 35 if is_low_carb else 65},
                    {"name": "Salatalık, domates, zeytin", "grams": 140},
                ],
                "prep_tip": "Güne yüksek proteinle başlamak gün içi tokluk süresini uzatır.",
            },
            {
                "meal_type": "Öğle Yemeği",
                "title": "Izgara Tavuk Göğsü, Bulgur Pilavı & Cacık",
                "items": [
                    {"name": "Izgara tavuk göğsü", "grams": 160},
                    {"name": "Bulgur pilavı", "grams": 80 if is_low_carb else 140},
                    {"name": "Yoğurtlu cacık / salatalık", "grams": 150},
                    {"name": "Zeytinyağı", "grams": 8},
                ],
                "prep_tip": "Tavuk göğsünü ince dilimleyerek fırın veya döküm tavada kurutmadan pişirin.",
            },
            {
                "meal_type": "Akşam Yemeği",
                "title": "Fırın Somon veya Hindi Sote & Buharda Sebze",
                "items": [
                    {"name": "Somon veya hindi göğsü", "grams": 160},
                    {"name": "Brokoli, havuç, kabak", "grams": 180},
                    {"name": "Haşlanmış patates/kinoa", "grams": 70 if is_low_carb else 110},
                    {"name": "Zeytinyağı", "grams": 8},
                ],
                "prep_tip": "Limon, kekik ve sarımsak ile fırınlayarak ekstra yağ kullanımını azaltın.",
            },
            {
                "meal_type": "Ara Öğün",
                "title": "Süzme Yoğurt & Çiğ Kuruyemiş",
                "items": [
                    {"name": "Yağsız yoğurt / kefir", "grams": 180},
                    {"name": "Çiğ badem veya fındık", "grams": 15},
                ],
                "prep_tip": "Antrenman veya öğleden sonraki enerji düşüşü için ideal bir ara öğündür.",
            },
        ]

    weights = [0.24, 0.34, 0.30, 0.12]
    for idx, meal in enumerate(meals):
        w = weights[idx] if idx < len(weights) else (1.0 / len(meals))
        m_cal = int(round(cal_target * w))
        m_pro = round(pro_target * w, 1)
        m_carb = round(carb_target * w, 1)
        m_fat = round(fat_target * w, 1)
        meal["calories"] = m_cal
        meal["protein_g"] = m_pro
        meal["carbs_g"] = m_carb
        meal["fat_g"] = m_fat

    extra_note = ""
    if prefs:
        extra_note += f" Tercihler ({', '.join(prefs)}) gözetildi."
    if allergy_text:
        extra_note += f" Hariç tutulan/alerji notu: '{allergy_text}'."

    return {
        "meals": meals,
        "coach_note": (
            f"[{status_msg} — {GEMINI_MODEL}] Günlük {cal_target:,} kcal ve {pro_target:.0f}g protein "
            f"hedefinize göre dengeli Türk mutfağı menüsü hazırlandı.{extra_note}"
        ),
    }


def generate_daily_menu(
    api_key: Optional[str],
    profile: Any,
    targets: Any,
    preferences: Optional[List[str]] = None,
    allergies: str = "",
) -> Tuple[Dict[str, Any], Optional[str]]:
    """Google Gemini 3.5 Flash ile günlük menü üretir; hata durumunda Fallback Demo Motoruna geçer."""
    resolved_key = resolve_api_key(api_key)
    if not resolved_key:
        return (
            build_demo_menu(
                profile=profile,
                targets=targets,
                status_msg="Demo Mod (API Anahtarı Girilmedi)",
                preferences=preferences,
                allergies=allergies,
            ),
            None,
        )

    gender = _get_attr(profile, "gender", _get_attr(profile, "sex", "Belirtilmemiş"))
    age = _get_attr(profile, "age", 25)
    height_cm = _get_attr(profile, "height_cm", _get_attr(profile, "height", 174))
    weight_kg = _get_attr(profile, "weight_kg", _get_attr(profile, "weight", 70))
    goal = _get_attr(profile, "goal", "Kilo Verme")
    activity = _get_attr(profile, "activity_level", _get_attr(profile, "activity", "Orta Aktif"))

    cal_target = _get_attr(targets, "calories", _get_attr(targets, "target_calories", 2000))
    pro_target = _get_attr(targets, "protein_g", _get_attr(targets, "target_protein_g", 130))
    carb_target = _get_attr(targets, "carbs_g", _get_attr(targets, "target_carbs_g", 210))
    fat_target = _get_attr(targets, "fat_g", _get_attr(targets, "target_fat_g", 60))

    prefs = preferences or _get_attr(profile, "preferences", []) or []
    allergy_str = (allergies or _get_attr(profile, "allergies", "") or "").strip() or "Yok"

    prompt = f"""
Sen uzman bir beslenme planlama asistanısın. Türk mutfağına uygun, pratik ve dengeli bir günlük öğün planı oluştur.

Kullanıcı Profili:
- Cinsiyet: {gender}, Yaş: {age}, Boy: {height_cm} cm, Kilo: {weight_kg} kg
- Aktivite: {activity}, Hedef: {goal}
- Diyet Tercihleri: {", ".join(prefs) if prefs else "Standart"}
- Alerjiler / Hariç Tutulacaklar: {allergy_str}

Günlük Hedefler:
- Kalori: {cal_target} kcal
- Protein: {pro_target} g
- Karbonhidrat: {carb_target} g
- Yağ: {fat_target} g

Yanıtı YALNIZCA geçerli bir JSON nesnesi olarak şu yapıda döndür:
{{
  "meals": [
    {{
      "meal_type": "Kahvaltı",
      "title": "Öğün Başlığı",
      "calories": 450,
      "protein_g": 30,
      "carbs_g": 45,
      "fat_g": 15,
      "items": [{{"name": "Besin adı", "grams": 120}}],
      "prep_tip": "Kısa hazırlık önerisi"
    }}
  ],
  "coach_note": "Genel günlük öneri notu"
}}
"""

    try:
        client = genai.Client(api_key=resolved_key)
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.4,
            ),
        )
        raw_text = response.text or ""
        parsed = _extract_json_object(raw_text)
        if isinstance(parsed, dict) and isinstance(parsed.get("meals"), list) and parsed["meals"]:
            parsed.setdefault(
                "coach_note",
                f"Google {GEMINI_MODEL} ile günlük makro hedeflerinize uygun menü oluşturuldu.",
            )
            return parsed, None
        raise ValueError("Model yanıtında geçerli 'meals' listesi bulunamadı.")
    except ClientError as exc:
        err_msg = f"Gemini ClientError ({GEMINI_MODEL}): {exc}"
        return (
            build_demo_menu(
                profile=profile,
                targets=targets,
                status_msg="Fallback Demo Motoru",
                preferences=preferences,
                allergies=allergies,
            ),
            err_msg,
        )
    except Exception as exc:
        err_msg = f"Gemini ({GEMINI_MODEL}) hatası: {exc}"
        return (
            build_demo_menu(
                profile=profile,
                targets=targets,
                status_msg="Fallback Demo Motoru",
                preferences=preferences,
                allergies=allergies,
            ),
            err_msg,
        )


def chat_with_coach(
    api_key: Optional[str],
    prompt: str,
    profile: Any = None,
    targets: Any = None,
    remaining: Optional[Dict[str, Any]] = None,
    history: Optional[List[Dict[str, str]]] = None,
) -> str:
    """Kullanıcının kalan makrolarına göre Google Gemini 3.5 Flash sohbet yanıtı döndürür."""
    resolved_key = resolve_api_key(api_key)
    if not resolved_key:
        return "API anahtarınızı kontrol edin (Demo/Fallback mod aktif; kalan makrolarınıza göre porsiyon seçimi yapabilirsiniz)."

    rem = remaining or {}
    rem_cal = rem.get("remaining_calories", _get_attr(targets, "calories", 2000))
    rem_pro = rem.get("remaining_protein_g", _get_attr(targets, "protein_g", 130))
    rem_carb = rem.get("remaining_carbs_g", _get_attr(targets, "carbs_g", 210))
    rem_fat = rem.get("remaining_fat_g", _get_attr(targets, "fat_g", 60))

    goal = _get_attr(profile, "goal", "Kilo Verme")
    allergies = _get_attr(profile, "allergies", "") or "Yok"

    context_lines = [
        f"Kullanıcı Hedefi: {goal} | Alerji/Hariç: {allergies}",
        f"Kalan Günlük Makrolar: {rem_cal} kcal | {rem_pro} g Protein | {rem_carb} g Karbonhidrat | {rem_fat} g Yağ",
    ]
    if history:
        recent = history[-4:]
        hist_txt = "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in recent)
        context_lines.append(f"Son Konuşmalar:\n{hist_txt}")

    full_prompt = (
        "Sen yardımcı, net ve pratik bir beslenme asistanısın. Tıbbi tanı koymadan, "
        "kullanıcının kalan kalori ve makro bütçesine uygun Türk mutfağı alternatifleri öner.\n\n"
        + "\n".join(context_lines)
        + f"\n\nKullanıcı Sorusu: {prompt}"
    )

    try:
        client = genai.Client(api_key=resolved_key)
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=full_prompt,
            config=types.GenerateContentConfig(temperature=0.5),
        )
        return (response.text or "").strip() or "Yanıt üretilemedi."
    except ClientError as exc:
        return f"ClientError ({GEMINI_MODEL}): {exc}"
    except Exception as exc:
        return f"bağlantı hatası ({GEMINI_MODEL}): {exc}"