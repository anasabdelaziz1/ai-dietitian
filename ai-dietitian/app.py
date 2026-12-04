import inspect
from dataclasses import asdict, is_dataclass
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import calculator
import ai_coach
from ai_coach import (
    build_demo_menu,
    chat_with_coach,
    generate_daily_menu,
    resolve_api_key,
)
from calculator import (
    calculate_bmr,
    calculate_targets,
    calculate_tdee,
    optimize_turkish_meals_pulp,
    project_weight_12_weeks,
    remaining_macros,
)

GEMINI_MODEL_NAME = getattr(ai_coach, "GEMINI_MODEL", "gemini-3.5-flash")

GOAL_OPTIONS = [
    "Kilo Verme",
    "Hızlı Kilo Verme",
    "Kilo Koruma",
    "Kas Kazanımı (Lean Bulk)",
]

_raw_activities = getattr(
    calculator,
    "ACTIVITY_LEVELS",
    getattr(
        calculator,
        "ACTIVITY_MULTIPLIERS",
        [
            "Hareketsiz (Masa Başı)",
            "Az Hareketli (Haftada 1-2 Gün)",
            "Orta Hareketli (Haftada 3-4 Gün)",
            "Çok Hareketli (Haftada 5-6 Gün)",
            "Aşırı Aktif (Günlük Ağır Egzersiz)",
        ],
    ),
)
ACTIVITY_OPTIONS = (
    list(_raw_activities.keys()) if isinstance(_raw_activities, dict) else list(_raw_activities)
)

st.set_page_config(
    page_title="AI Diyetisyen | Akıllı Beslenme & PuLP Optimizasyon",
    page_icon="🥗",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
    }
    .hero-card {
        background: linear-gradient(135deg, #ECFDF5 0%, #F0FDF4 45%, #FFFFFF 100%);
        border: 1px solid #A7F3D0;
        border-radius: 18px;
        padding: 22px 28px;
        margin-bottom: 18px;
        box-shadow: 0 4px 14px rgba(16, 185, 129, 0.08);
    }
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 16px 18px;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
        height: 100%;
    }
    .kpi-title {
        font-size: 11.5px;
        font-weight: 700;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.6px;
    }
    .kpi-value {
        font-size: 25px;
        font-weight: 800;
        color: #0F172A;
        margin: 6px 0 4px 0;
    }
    .kpi-sub {
        font-size: 12px;
        color: #64748B;
    }
    .meal-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 5px solid #10B981;
        border-radius: 14px;
        padding: 16px 20px;
        margin-bottom: 10px;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.03);
    }
    .macro-pill {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 12px;
        font-weight: 600;
        margin-right: 6px;
        margin-bottom: 4px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _to_dict(obj) -> dict:
    if obj is None:
        return {}
    if isinstance(obj, dict):
        return obj
    if is_dataclass(obj) and not isinstance(obj, type):
        return asdict(obj)
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    if hasattr(obj, "__dict__"):
        return dict(obj.__dict__)
    return {}


def _call_compatible(func, candidates: dict, fallback=None):
    sig = inspect.signature(func)
    kwargs = {k: v for k, v in candidates.items() if k in sig.parameters}
    try:
        return func(**kwargs)
    except TypeError:
        if fallback is not None:
            return fallback()
        raise


def _parse_excluded_keywords(raw_text: str, extra_text: str = "") -> list:
    parts = []
    for src in (raw_text, extra_text):
        if src:
            for token in src.replace(";", ",").split(","):
                cleaned = token.strip().lower()
                if cleaned and cleaned not in parts:
                    parts.append(cleaned)
    return parts


def build_profile(
    gender: str,
    age: int,
    height_cm: float,
    weight_kg: float,
    activity_level: str,
    goal: str,
    preferences: list,
    allergies: str,
):
    profile_cls = getattr(calculator, "UserProfile", None)
    payload = {
        "gender": gender,
        "sex": gender,
        "age": int(age),
        "height_cm": float(height_cm),
        "height": float(height_cm),
        "weight_kg": float(weight_kg),
        "weight": float(weight_kg),
        "activity_level": activity_level,
        "activity": activity_level,
        "goal": goal,
        "target_goal": goal,
        "preferences": preferences,
        "diet_preferences": preferences,
        "allergies": allergies,
    }
    if profile_cls is None:
        return payload
    return _call_compatible(profile_cls, payload, fallback=lambda: payload)


def get_targets(profile_obj, gender: str, weight_kg: float, activity_level: str) -> dict:
    raw_targets = calculate_targets(profile_obj)
    data = _to_dict(raw_targets)

    bmr = data.get("bmr")
    if bmr is None:
        bmr = calculate_bmr(profile_obj)

    tdee = data.get("tdee")
    if tdee is None:
        tdee = calculate_tdee(float(bmr), activity_level)

    calories = int(
        round(data.get("calories", data.get("target_calories", data.get("daily_calories", tdee))))
    )
    protein_g = int(
        round(data.get("protein_g", data.get("protein", data.get("target_protein_g", weight_kg * 1.8))))
    )
    carbs_g = int(
        round(
            data.get(
                "carbs_g",
                data.get("carbs", data.get("carbohydrates_g", (calories * 0.45) / 4)),
            )
        )
    )
    fat_g = int(
        round(data.get("fat_g", data.get("fat", data.get("target_fat_g", (calories * 0.25) / 9))))
    )

    default_floor = 1200 if gender == "Kadın" else 1500
    floor_applied = bool(data.get("floor_applied", data.get("safety_floor_applied", False)))
    safety_floor = int(round(data.get("safety_floor", data.get("min_calories", default_floor))))

    return {
        "bmr": int(round(float(bmr))),
        "tdee": int(round(float(tdee))),
        "calories": calories,
        "protein_g": protein_g,
        "carbs_g": carbs_g,
        "fat_g": fat_g,
        "floor_applied": floor_applied,
        "safety_floor": safety_floor,
        "_raw": raw_targets,
    }


def get_projection(profile_obj, targets: dict, start_weight: float) -> list:
    raw_proj = _call_compatible(
        project_weight_12_weeks,
        {
            "profile": profile_obj,
            "user_profile": profile_obj,
            "weight_kg": start_weight,
            "start_weight": start_weight,
            "tdee": targets["tdee"],
            "target_calories": targets["calories"],
            "calories": targets["calories"],
            "targets": targets["_raw"],
        },
        fallback=lambda: project_weight_12_weeks(
            start_weight, targets["tdee"], targets["calories"]
        ),
    )

    if isinstance(raw_proj, pd.DataFrame):
        rows = raw_proj.to_dict(orient="records")
    elif isinstance(raw_proj, dict):
        rows = raw_proj.get("points", raw_proj.get("data", []))
    else:
        rows = list(raw_proj or [])

    normalized = []
    for idx, row in enumerate(rows):
        d = _to_dict(row)
        label = d.get("label") or d.get("week_label") or (
            "Başlangıç" if idx == 0 else f"{d.get('week', idx)}. Hafta"
        )
        weight_val = d.get("weight_kg", d.get("weight", d.get("projected_weight", start_weight)))
        normalized.append({"label": str(label), "weight_kg": round(float(weight_val), 1)})

    if not normalized:
        return [
            {
                "label": "Başlangıç" if wk == 0 else f"{wk}. Hafta",
                "weight_kg": round(float(start_weight), 1),
            }
            for wk in range(13)
        ]
    return normalized


def _normalize_menu(payload) -> dict:
    d = _to_dict(payload)
    meals_raw = d.get("meals", d.get("menu", d.get("items", [])))
    if isinstance(meals_raw, dict):
        meals_raw = [{"meal_type": k, **_to_dict(v)} for k, v in meals_raw.items()]

    meals = []
    for idx, meal in enumerate(meals_raw or []):
        m = _to_dict(meal)
        raw_items = m.get("items", m.get("foods", m.get("ingredients", [])))
        items = []
        for item in raw_items or []:
            if isinstance(item, dict):
                items.append(
                    {
                        "name": str(
                            item.get("name") or item.get("food") or item.get("besin") or "Besin"
                        ),
                        "grams": item.get("grams")
                        or item.get("gram")
                        or item.get("portion_g")
                        or item.get("amount")
                        or 100,
                    }
                )
            else:
                items.append({"name": str(item), "grams": "-"})

        meals.append(
            {
                "meal_type": str(
                    m.get("meal_type") or m.get("meal") or m.get("ogun") or f"Öğün {idx + 1}"
                ),
                "title": str(
                    m.get("title") or m.get("name") or m.get("baslik") or "Dengeli Öğün"
                ),
                "calories": int(round(float(m.get("calories", m.get("kcal", 0)) or 0))),
                "protein_g": round(float(m.get("protein_g", m.get("protein", 0)) or 0), 1),
                "carbs_g": round(
                    float(m.get("carbs_g", m.get("carbs", m.get("carbohydrates_g", 0))) or 0), 1
                ),
                "fat_g": round(float(m.get("fat_g", m.get("fat", 0)) or 0), 1),
                "items": items,
                "prep_tip": str(
                    m.get("prep_tip")
                    or m.get("tip")
                    or m.get("note")
                    or "Porsiyonları pişirmeden önce tartmak makro takibini kolaylaştırır."
                ),
            }
        )

    coach_note = (
        d.get("coach_note")
        or d.get("note")
        or d.get("summary")
        or "Günlük su hedefini ve protein alımını öğünlere dengeli dağıtın."
    )
    return {"meals": meals, "coach_note": str(coach_note)}


def get_menu_plan(api_key, profile_obj, targets: dict, preferences: list, allergies: str):
    api_err = None
    if api_key:
        try:
            res = _call_compatible(
                generate_daily_menu,
                {
                    "api_key": api_key,
                    "model": GEMINI_MODEL_NAME,
                    "model_name": GEMINI_MODEL_NAME,
                    "profile": profile_obj,
                    "user_profile": profile_obj,
                    "targets": targets["_raw"],
                    "preferences": preferences,
                    "allergies": allergies,
                },
            )
            menu_obj, api_err = res if isinstance(res, tuple) and len(res) == 2 else (res, None)
            normalized = _normalize_menu(menu_obj)
            if normalized["meals"]:
                return normalized, api_err
        except Exception as exc:
            api_err = str(exc)

    demo_res = _call_compatible(
        build_demo_menu,
        {
            "profile": profile_obj,
            "user_profile": profile_obj,
            "targets": targets["_raw"],
            "status_msg": api_err or f"Demo Mod ({GEMINI_MODEL_NAME} Hazır)",
            "preferences": preferences,
            "allergies": allergies,
        },
    )
    if isinstance(demo_res, tuple):
        demo_res = demo_res[0]
    return _normalize_menu(demo_res), api_err


def get_pulp_plan(
    targets: dict,
    min_dishes: int,
    max_dishes: int,
    excluded_keywords: list = None,
) -> dict:
    try:
        res = _to_dict(
            _call_compatible(
                optimize_turkish_meals_pulp,
                {
                    "target_calories": targets["calories"],
                    "target_protein_g": targets["protein_g"],
                    "target_protein": targets["protein_g"],
                    "min_items": min_dishes,
                    "min_dishes": min_dishes,
                    "max_items": max_dishes,
                    "max_dishes": max_dishes,
                    "excluded_keywords": excluded_keywords or [],
                },
            )
        )
    except Exception as exc:
        return {
            "status": "Error",
            "error": str(exc),
            "items": [],
            "total_calories": 0,
            "total_protein": 0.0,
            "calorie_diff": -targets["calories"],
            "protein_diff": round(-float(targets["protein_g"]), 1),
        }

    items = res.get("items", res.get("selected_meals", res.get("meals", [])))
    if isinstance(items, pd.DataFrame):
        items = items.to_dict(orient="records")
    norm_items = [_to_dict(item) for item in (items or [])]

    tot_cal = int(
        round(
            float(
                res.get(
                    "total_calories",
                    sum(_to_dict(x).get("Kalori", _to_dict(x).get("calories", 0)) for x in norm_items),
                )
                or 0
            )
        )
    )
    tot_pro = round(
        float(
            res.get(
                "total_protein",
                res.get(
                    "total_protein_g",
                    sum(
                        _to_dict(x).get("Protein", _to_dict(x).get("protein_g", 0))
                        for x in norm_items
                    ),
                ),
            )
            or 0
        ),
        1,
    )
    return {
        "status": res.get("status", "Optimal" if norm_items else "NoSolution"),
        "error": None,
        "items": norm_items,
        "total_calories": tot_cal,
        "total_protein": tot_pro,
        "calorie_diff": int(round(float(res.get("calorie_diff", tot_cal - targets["calories"])))),
        "protein_diff": round(
            float(res.get("protein_diff", tot_pro - targets["protein_g"])), 1
        ),
    }


def get_remaining(targets: dict, consumed_meals: list) -> dict:
    try:
        raw_rem = _call_compatible(
            remaining_macros,
            {
                "targets": targets["_raw"],
                "consumed_meals": consumed_meals,
                "meals": consumed_meals,
                "consumed": consumed_meals,
            },
        )
    except Exception:
        raw_rem = None

    d = _to_dict(raw_rem)
    c_cal = sum(m["calories"] for m in consumed_meals)
    c_pro = round(sum(m["protein_g"] for m in consumed_meals), 1)
    c_carb = round(sum(m["carbs_g"] for m in consumed_meals), 1)
    c_fat = round(sum(m["fat_g"] for m in consumed_meals), 1)

    consumed_calories = int(round(float(d.get("consumed_calories", d.get("eaten_calories", c_cal)) or 0)))
    consumed_protein_g = round(
        float(d.get("consumed_protein_g", d.get("eaten_protein_g", c_pro)) or 0), 1
    )
    consumed_carbs_g = round(
        float(d.get("consumed_carbs_g", d.get("eaten_carbs_g", c_carb)) or 0), 1
    )
    consumed_fat_g = round(float(d.get("consumed_fat_g", d.get("eaten_fat_g", c_fat)) or 0), 1)

    return {
        "consumed_calories": consumed_calories,
        "consumed_protein_g": consumed_protein_g,
        "consumed_carbs_g": consumed_carbs_g,
        "consumed_fat_g": consumed_fat_g,
        "remaining_calories": int(
            round(float(d.get("remaining_calories", targets["calories"] - consumed_calories)))
        ),
        "remaining_protein_g": round(
            float(d.get("remaining_protein_g", targets["protein_g"] - consumed_protein_g)), 1
        ),
        "remaining_carbs_g": round(
            float(d.get("remaining_carbs_g", targets["carbs_g"] - consumed_carbs_g)), 1
        ),
        "remaining_fat_g": round(
            float(d.get("remaining_fat_g", targets["fat_g"] - consumed_fat_g)), 1
        ),
    }


def fallback_coach_reply(question: str, targets: dict, rem: dict) -> str:
    q = question.lower()
    if any(k in q for k in ["kebap", "dışarı", "disari", "restoran", "dışarda", "disarda"]):
        suggestion = (
            "- **Izgara Tavuk Şiş veya Yağsız Kuşbaşı Şiş (~180g):** Yaklaşık `360–420 kcal` ve `42g Protein`.\n"
            "- **Yan Ürün Seçimi:** Lavaş/pideyi yarım porsiyonla sınırlayıp yanına **1 bardak ayran** ve **bol salata/köz biber** ekleyin."
        )
    elif any(k in q for k in ["tatlı", "tatli", "canım", "canim", "çikolata", "cikolata"]):
        suggestion = (
            "- **1 Küçük Kase Sütlaç veya 2 Kare %70 Bitter Çikolata:** Yaklaşık `160–220 kcal`.\n"
            "- **Alternatif:** 1 kase tarçınlı yoğurt + 1 porsiyon taze meyve."
        )
    else:
        suggestion = (
            "- **Yüksek Proteinli Seçenek:** 150g ızgara tavuk/hindi göğsü + bol salata + 4 yemek kaşığı bulgur pilavı (~`450 kcal`, `38g Protein`).\n"
            "- **Pratik Seçenek:** 3 yumurtalı sebzeli omlet + 1 dilim tam buğday ekmeği (~`380 kcal`, `24g Protein`)."
        )

    return (
        f"**Kalan Makrolarınız:** `{rem['remaining_calories']:,} kcal` | "
        f"`{rem['remaining_protein_g']} g Protein` | `{rem['remaining_carbs_g']} g Karb` | `{rem['remaining_fat_g']} g Yağ`\n\n"
        f"{suggestion}\n\n"
        f"*Günlük hedefiniz: {targets['calories']:,} kcal ve {targets['protein_g']} g protein.*"
    )


def get_coach_reply(api_key, question: str, profile_obj, targets: dict, rem: dict) -> str:
    if not api_key:
        return fallback_coach_reply(question, targets, rem)
    try:
        reply = _call_compatible(
            chat_with_coach,
            {
                "api_key": api_key,
                "model": GEMINI_MODEL_NAME,
                "model_name": GEMINI_MODEL_NAME,
                "prompt": question,
                "message": question,
                "question": question,
                "user_message": question,
                "history": st.session_state.get("chat_history", []),
                "chat_history": st.session_state.get("chat_history", []),
                "profile": profile_obj,
                "targets": targets["_raw"],
                "remaining": rem,
                "remaining_macros": rem,
            },
        )
        if isinstance(reply, tuple):
            reply = reply[0]
        text = str(reply or "")
        if any(
            err in text
            for err in ["ClientError", "bağlantı hatası", "API anahtarınızı kontrol edin", "quota", "429"]
        ):
            return fallback_coach_reply(question, targets, rem)
        return text
    except Exception:
        return fallback_coach_reply(question, targets, rem)


# --- KENAR ÇUBUĞU ---
with st.sidebar:
    st.header("👤 Kişisel Profil & Hedef")
    gender = st.selectbox("Cinsiyet", ["Erkek", "Kadın"])
    age = st.number_input("Yaş", min_value=18, max_value=90, value=25, step=1)
    height_cm = st.number_input("Boy (cm)", min_value=130.0, max_value=220.0, value=174.0, step=1.0)
    weight_kg = st.number_input("Kilo (kg)", min_value=40.0, max_value=200.0, value=70.0, step=0.5)
    activity_level = st.selectbox(
        "Aktivite Düzeyi",
        ACTIVITY_OPTIONS,
        index=min(2, max(0, len(ACTIVITY_OPTIONS) - 1)),
        help="Günlük fiziksel aktivite ve haftalık egzersiz sıklığınız TDEE çarpanını belirler.",
    )
    goal = st.selectbox("Beslenme Hedefi", GOAL_OPTIONS, index=0)

    preferences = st.multiselect(
        "Diyet Tercihleri",
        ["Yüksek Protein", "Vejetaryen", "Vegan", "Düşük Karbonhidrat"],
    )
    allergies = st.text_input(
        "Alerjiler / Hariç Tutulacaklar",
        placeholder="Örn: yer fıstığı, deniz ürünleri, süt...",
    )

    st.divider()
    st.subheader("🔑 Yapay Zeka Ayarı")
    api_key_input = st.text_input(
        "Gemini API Key (Opsiyonel)",
        type="password",
        help=f"Model: {GEMINI_MODEL_NAME}. Boş bırakılırsa veya API kotası dolarsa Demo + PuLP modu otomatik çalışır.",
    )
    st.caption(f"Aktif Model Sabiti: `{GEMINI_MODEL_NAME}`")
    generate_btn = st.button("✨ Planı Oluştur", type="primary", use_container_width=True)


# --- HESAPLAMALAR & DURUM ---
profile_obj = build_profile(
    gender, age, height_cm, weight_kg, activity_level, goal, preferences, allergies
)
targets = get_targets(profile_obj, gender, weight_kg, activity_level)
projection = get_projection(profile_obj, targets, weight_kg)
water_liters = round(weight_kg * 0.033, 1)
resolved_key = resolve_api_key(api_key_input)

profile_sig = (
    gender,
    age,
    height_cm,
    weight_kg,
    activity_level,
    goal,
    tuple(preferences),
    allergies,
    bool(resolved_key),
    GEMINI_MODEL_NAME,
)
if "meal_plan" not in st.session_state or generate_btn or st.session_state.get("last_sig") != profile_sig:
    plan_data, api_err = get_menu_plan(resolved_key, profile_obj, targets, preferences, allergies)
    st.session_state["meal_plan"] = plan_data
    st.session_state["api_err"] = api_err
    st.session_state["last_sig"] = profile_sig
    st.session_state["consumed"] = {i: False for i in range(len(plan_data["meals"]))}

if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []


# --- ÜST BAŞLIK ---
mode_label = (
    f"Canlı {GEMINI_MODEL_NAME} + PuLP MILP Aktif"
    if (resolved_key and not st.session_state.get("api_err"))
    else f"Demo Mod ({GEMINI_MODEL_NAME} Hazır) + PuLP MILP Aktif"
)
st.markdown(
    f"""
    <div class="hero-card">
        <h1 style="margin:0; font-size:28px; color:#0F172A;">🥗 AI Diyetisyen & Makro Optimizasyon Platformu</h1>
        <p style="margin:6px 0 12px 0; color:#475569; font-size:15px;">
            BMR: <b>{targets['bmr']:,} kcal</b> • TDEE: <b>{targets['tdee']:,} kcal</b> • Hedef: <b>{goal}</b>
        </p>
        <span style="background:#FEF3C7; color:#92400E; padding:5px 14px; border-radius:999px; font-size:12px; font-weight:700;">
            ● {mode_label}
        </span>
    </div>
    """,
    unsafe_allow_html=True,
)

if targets["floor_applied"]:
    st.warning(
        f"⚠️ Güvenlik uyarısı: Hesaplanan kalori klinik alt sınırın altında kaldığı için günlük hedef **{targets['safety_floor']} kcal** düzeyine sabitlendi."
    )

if st.session_state.get("api_err"):
    st.info(
        f"ℹ️ Canlı {GEMINI_MODEL_NAME} bağlantısı kurulamadı ({st.session_state['api_err']}). Demo menü ve PuLP optimizasyon moduna geçildi."
    )


# --- 5 KPI KARTI ---
k1, k2, k3, k4, k5 = st.columns(5)
kpis = [
    (k1, "#10B981", "🔥 Günlük Kalori", f"{targets['calories']:,}", "kcal", f"Hedef: {goal}"),
    (k2, "#6366F1", "🥩 Protein Hedefi", f"{targets['protein_g']}", "g", f"{targets['protein_g'] * 4:,} kcal enerji"),
    (k3, "#0EA5E9", "🌾 Karbonhidrat", f"{targets['carbs_g']}", "g", f"{targets['carbs_g'] * 4:,} kcal enerji"),
    (k4, "#F59E0B", "🥑 Sağlıklı Yağ", f"{targets['fat_g']}", "g", f"{targets['fat_g'] * 9:,} kcal enerji"),
    (k5, "#06B6D4", "💧 Su Hedefi", f"{water_liters}", "L", f"~{round(water_liters / 0.2)} bardak / gün"),
]
for col, border_color, title, val, unit, sub in kpis:
    with col:
        st.markdown(
            f"""
            <div class="kpi-card" style="border-top:4px solid {border_color};">
                <div class="kpi-title">{title}</div>
                <div class="kpi-value">{val} <span style="font-size:14px; font-weight:600;">{unit}</span></div>
                <div class="kpi-sub">{sub}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.write("")


# --- GRAFİKLER VE ÖĞÜN/PULP SEKMELERİ ---
left_col, right_col = st.columns([1.05, 1.35], gap="large")

with left_col:
    st.subheader("📊 Günlük Makro Dağılımı")
    fig_donut = go.Figure(
        data=[
            go.Pie(
                labels=["Karbonhidrat", "Protein", "Yağ"],
                values=[targets["carbs_g"] * 4, targets["protein_g"] * 4, targets["fat_g"] * 9],
                hole=0.62,
                marker_colors=["#10B981", "#6366F1", "#F59E0B"],
                textinfo="percent",
                hovertemplate="%{label}: %{value} kcal (%{percent})<extra></extra>",
            )
        ]
    )
    fig_donut.update_layout(
        height=300,
        margin=dict(t=10, b=10, l=10, r=10),
        legend=dict(orientation="h", yanchor="bottom", y=-0.16, xanchor="center", x=0.5),
        annotations=[
            dict(
                text=f"<b>{targets['calories']:,}</b><br><span style='font-size:12px;color:#64748B;'>kcal / gün</span>",
                x=0.5,
                y=0.5,
                font_size=16,
                showarrow=False,
            )
        ],
    )
    st.plotly_chart(fig_donut, use_container_width=True)

    st.subheader("📈 12 Haftalık Adaptif Kilo Projeksiyonu")
    proj_df = pd.DataFrame(projection)
    fig_line = go.Figure(
        data=[
            go.Scatter(
                x=proj_df["label"],
                y=proj_df["weight_kg"],
                mode="lines+markers",
                line=dict(color="#10B981", width=3),
                marker=dict(size=6, color="#059669"),
                fill="tozeroy",
                fillcolor="rgba(16, 185, 129, 0.12)",
                hovertemplate="%{x}: <b>%{y:.1f} kg</b><extra></extra>",
            )
        ]
    )
    fig_line.update_layout(
        height=280,
        margin=dict(t=10, b=10, l=10, r=10),
        yaxis_title="Ağırlık (kg)",
        xaxis=dict(tickangle=-35),
    )
    st.plotly_chart(fig_line, use_container_width=True)
    end_w = proj_df.iloc[-1]["weight_kg"]
    st.caption(
        f"Başlangıç: **{weight_kg:.1f} kg** → 12. Hafta Tahmini: **{end_w:.1f} kg** ({round(end_w - weight_kg, 1):+.1f} kg)"
    )

meals = st.session_state["meal_plan"]["meals"]

with right_col:
    tab_ai, tab_pulp = st.tabs(
        ["🍽️ AI Günlük Öğün Planı", "🧮 PuLP Matematiksel Menü Optimizasyonu (Excel)"]
    )

    with tab_ai:
        for idx, meal in enumerate(meals):
            is_done = st.session_state["consumed"].get(idx, False)
            status_text = "✅ Tüketildi" if is_done else "⏳ Planlandı"
            status_color = "#059669" if is_done else "#64748B"
            items_html = "".join(
                f"<li><b>{it['name']}</b> — {it['grams']} g</li>" for it in meal["items"]
            )
            st.markdown(
                f"""
                <div class="meal-card">
                    <div style="display:flex; justify-content:space-between; align-items:center;">
                        <span style="background:#EEF2FF; color:#4338CA; padding:3px 10px; border-radius:8px; font-size:12px; font-weight:700;">
                            {meal['meal_type']}
                        </span>
                        <span style="font-size:12px; color:{status_color}; font-weight:600;">{status_text}</span>
                    </div>
                    <h4 style="margin:8px 0 8px 0; color:#0F172A;">{meal['title']}</h4>
                    <div style="margin-bottom:10px;">
                        <span class="macro-pill" style="background:#ECFDF5; color:#047857;">🔥 {meal['calories']} kcal</span>
                        <span class="macro-pill" style="background:#EEF2FF; color:#4338CA;">🥩 {meal['protein_g']}g Protein</span>
                        <span class="macro-pill" style="background:#FEF3C7; color:#B45309;">🌾 {meal['carbs_g']}g Karb</span>
                        <span class="macro-pill" style="background:#FEE2E2; color:#B91C1C;">🥑 {meal['fat_g']}g Yağ</span>
                    </div>
                    <ul style="margin:0 0 10px 18px; color:#334155; font-size:14px;">{items_html}</ul>
                    <div style="background:#F8FAFC; border-left:3px solid #10B981; padding:8px 12px; border-radius:6px; font-size:12.5px; color:#475569;">
                        💡 <b>Hazırlık İpucu:</b> {meal['prep_tip']}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.session_state["consumed"][idx] = st.checkbox(
                f"Yedim ✓ ({meal['meal_type']})", value=is_done, key=f"chk_{idx}"
            )

        st.success(f"📋 **Diyetisyen Notu:** {st.session_state['meal_plan']['coach_note']}")

        plan_csv = pd.DataFrame(
            [
                {
                    "Model": GEMINI_MODEL_NAME,
                    "Ogun": m["meal_type"],
                    "Baslik": m["title"],
                    "Kalori_kcal": m["calories"],
                    "Protein_g": m["protein_g"],
                    "Karbonhidrat_g": m["carbs_g"],
                    "Yag_g": m["fat_g"],
                    "Besinler": ", ".join(f"{x['name']} ({x['grams']}g)" for x in m["items"]),
                }
                for m in meals
            ]
        )
        st.download_button(
            "📥 Günlük Öğün Planını İndir (CSV)",
            data=plan_csv.to_csv(index=False).encode("utf-8-sig"),
            file_name="ai_diyetisyen_gunluk_plan.csv",
            mime="text/csv",
        )

    with tab_pulp:
        st.subheader("🧮 Karma Tamsayılı Doğrusal Programlama (MILP) ile Türk Yemeği Seçimi")
        st.caption(
            "TURK_YEMEK_KALORI.xlsx veri tabanındaki Türk yemekleri arasından hedef kalori ve protein değerlerinize en yakın kombinasyonu PuLP CBC çözücüsü ile hesaplar."
        )

        c_min, c_max = st.columns(2)
        min_dishes = c_min.slider("En Az Yemek Çeşidi", 4, 7, 5)
        max_dishes = c_max.slider("En Fazla Yemek Çeşidi", min_dishes, 9, 7)

        exclude_input = st.text_input(
            "İstenmeyen Yemek / Malzeme (Virgülle Ayır)",
            placeholder="Örn: pilav, börek, tavuk...",
            key="pulp_exclude_input",
        )
        refresh_pulp = st.button("🔄 Menüyü Yenile", use_container_width=True)

        excluded_kw = _parse_excluded_keywords(exclude_input, allergies)
        pulp_sig = (
            targets["calories"],
            targets["protein_g"],
            min_dishes,
            max_dishes,
            tuple(excluded_kw),
        )
        if "pulp_plan" not in st.session_state or refresh_pulp or st.session_state.get("pulp_sig") != pulp_sig:
            st.session_state["pulp_plan"] = get_pulp_plan(
                targets, min_dishes, max_dishes, excluded_keywords=excluded_kw
            )
            st.session_state["pulp_sig"] = pulp_sig

        pulp_res = st.session_state["pulp_plan"]
        if excluded_kw:
            st.caption(f"Hariç tutulan anahtar kelimeler: `{', '.join(excluded_kw)}`")

        if pulp_res.get("error"):
            st.warning(f"Optimizasyon uyarısı: {pulp_res['error']}")
        elif pulp_res["status"] == "Optimal" and pulp_res["items"]:
            st.success("✅ **Çözüm Durumu:** Optimal (CBC MILP Çözücüsü)")
            m1, m2 = st.columns(2)
            m1.metric(
                "Optimize Toplam Kalori",
                f"{pulp_res['total_calories']:,} kcal",
                f"{pulp_res['calorie_diff']:+d} kcal sapma",
            )
            m2.metric(
                "Optimize Toplam Protein",
                f"{pulp_res['total_protein']} g",
                f"{pulp_res['protein_diff']:+.1f} g sapma",
            )

            pulp_df = pd.DataFrame(pulp_res["items"]).rename(
                columns={
                    "food_name": "Seçilen Türk Yemeği",
                    "portion_desc": "Standart Porsiyon",
                    "portion_multiplier": "Porsiyon Çarpanı",
                    "calories": "Kalori (kcal)",
                    "protein_g": "Protein (g)",
                    "Yemek": "Seçilen Türk Yemeği",
                    "Porsiyon": "Standart Porsiyon",
                    "Carpan": "Porsiyon Çarpanı",
                    "Kalori": "Kalori (kcal)",
                    "Protein": "Protein (g)",
                }
            )
            st.dataframe(pulp_df, use_container_width=True, hide_index=True)
            st.download_button(
                "📥 PuLP Optimize Menüyü İndir (CSV)",
                data=pulp_df.to_csv(index=False).encode("utf-8-sig"),
                file_name="pulp_optimize_turk_menusu.csv",
                mime="text/csv",
            )
        else:
            st.warning("Seçilen kısıtlarla uygun çözüm bulunamadı; filtreyi veya yemek çeşidi aralığını genişletin.")


# --- GÜNLÜK KALAN MAKRO TAKİBİ ---
st.divider()
consumed_meals = [meals[i] for i, done in st.session_state["consumed"].items() if done]
rem = get_remaining(targets, consumed_meals)

st.subheader("🎯 Günlük Kalan Makro Takibi (İşaretlenen Öğünlere Göre)")
r1, r2 = st.columns(2)
with r1:
    st.markdown(
        f"**Kalori Dengesi** — Tüketilen: `{rem['consumed_calories']:,} / {targets['calories']:,} kcal` | **Kalan: {rem['remaining_calories']:,} kcal**"
    )
    st.progress(min(1.0, max(0.0, rem["consumed_calories"] / max(1, targets["calories"]))))

    st.markdown(
        f"**Protein Dengesi** — Tüketilen: `{rem['consumed_protein_g']} / {targets['protein_g']} g` | **Kalan: {rem['remaining_protein_g']} g**"
    )
    st.progress(min(1.0, max(0.0, rem["consumed_protein_g"] / max(1, targets["protein_g"]))))

with r2:
    st.markdown(
        f"**Karbonhidrat Dengesi** — Tüketilen: `{rem['consumed_carbs_g']} / {targets['carbs_g']} g` | **Kalan: {rem['remaining_carbs_g']} g**"
    )
    st.progress(min(1.0, max(0.0, rem["consumed_carbs_g"] / max(1, targets["carbs_g"]))))

    st.markdown(
        f"**Yağ Dengesi** — Tüketilen: `{rem['consumed_fat_g']} / {targets['fat_g']} g` | **Kalan: {rem['remaining_fat_g']} g**"
    )
    st.progress(min(1.0, max(0.0, rem["consumed_fat_g"] / max(1, targets["fat_g"]))))


# --- AI DİYETİSYEN ASİSTANI ---
st.divider()
st.subheader("💬 AI Diyetisyen Asistanı")
st.caption(f"Model: `{GEMINI_MODEL_NAME}` • Kalan makrolarınıza göre öğün değişimi, dışarıda yemek seçimi veya pratik tarif soruları sorabilirsiniz.")

for msg in st.session_state["chat_history"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

user_q = st.chat_input("Örn: Akşam dışarıda yiyeceğim, kalan makrolarıma göre ne seçmeliyim?")
if user_q:
    st.session_state["chat_history"].append({"role": "user", "content": user_q})
    with st.chat_message("user"):
        st.markdown(user_q)

    reply = get_coach_reply(resolved_key, user_q, profile_obj, targets, rem)
    st.session_state["chat_history"].append({"role": "assistant", "content": reply})
    with st.chat_message("assistant"):
        st.markdown(reply)


# --- TIBBİ SORUMLULUK REDDİ ---
st.warning(
    "⚠️ **Tıbbi Sorumluluk Reddi (Bilgilendirme Amaçlıdır):** Bu uygulama yalnızca genel beslenme planlaması ve eğitim amaçlı bilgilendirme sunar; kesinlikle tıbbi tavsiye, teşhis veya tedavi niteliği taşımaz. Hamilelik, emzirme, diyabet, böbrek/kalp gibi kronik hastalıklar, yeme bozukluğu geçmişi veya 18 yaş altı durumlarında herhangi bir diyet programına başlamadan önce mutlaka bir hekime veya uzman diyetisyene danışınız."
)