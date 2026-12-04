"""
Bilimsel Beslenme Hesaplama ve PuLP MILP Optimizasyon Motoru.

Bu modül tamamen saf Python/matematiksel kütüphanelerle yazılmıştır;
hiçbir Streamlit veya UI bağımlılığı içermez ve birim testlerle (pytest)
doğrudan test edilebilir.
"""

from pathlib import Path
import re
from typing import Dict, List, Literal, Optional
import pandas as pd
import pulp
from pydantic import BaseModel, Field, field_validator

# --- BİLİMSEL SABİTLER ---
BMR_WEIGHT_COEFF: float = 10.0
BMR_HEIGHT_COEFF: float = 6.25
BMR_AGE_COEFF: float = 5.0
BMR_MALE_OFFSET: float = 5.0
BMR_FEMALE_OFFSET: float = -161.0

ACTIVITY_MULTIPLIERS: Dict[str, float] = {
    "Hareketsiz (Masa başı, egzersiz yok)": 1.2,
    "Az Aktif (Haftada 1-3 gün hafif egzersiz)": 1.375,
    "Orta Aktif (Haftada 3-5 gün orta egzersiz)": 1.55,
    "Çok Aktif (Haftada 6-7 gün yoğun egzersiz)": 1.725,
    "Aşırı Aktif (Günde çift antrenman / ağır fiziksel iş)": 1.9,
}

GOAL_CALORIE_DELTAS: Dict[str, int] = {
    "Kilo Verme": -450,
    "Kilo Koruma": 0,
    "Kas Kazanımı": 325,
}

# Güvenlik Alt Sınırları (kcal)
MIN_CALORIES_FEMALE: int = 1200
MIN_CALORIES_MALE: int = 1500

# Hedefe Göre Protein Katsayıları (g / kg vücut ağırlığı)
PROTEIN_PER_KG: Dict[str, float] = {
    "Kilo Verme": 2.0,
    "Kilo Koruma": 1.6,
    "Kas Kazanımı": 1.9,
}

# Hedefe Göre Yağ Kalori Oranları
FAT_CALORIE_RATIO: Dict[str, float] = {
    "Kilo Verme": 0.27,
    "Kilo Koruma": 0.30,
    "Kas Kazanımı": 0.25,
}

# Makro Enerji Yoğunlukları (kcal / g)
KCAL_PER_GRAM_PROTEIN: float = 4.0
KCAL_PER_GRAM_CARB: float = 4.0
KCAL_PER_GRAM_FAT: float = 9.0

# 12 Haftalık Adaptif Kilo Projeksiyonu Sabitleri
PROJECTION_WEEKS: int = 12
DAYS_PER_WEEK: int = 7
KCAL_PER_KG_BODY_MASS: float = 7700.0
ADAPTATION_PER_KG_CHANGE: float = 15.0

# PuLP Optimizasyon Sabitleri
DEFAULT_EXCEL_FILENAME: str = "TURK_YEMEK_KALORI.xlsx"
MIN_CARB_GRAMS: int = 50


class UserProfile(BaseModel):
    """Kullanıcı profil ve hedef bilgilerini doğrulayan Pydantic veri modeli."""

    age: int = Field(..., ge=1, le=120, description="Yaş (1 - 120 arası)")
    gender: Literal["Erkek", "Kadın"]
    height_cm: float = Field(..., ge=50.0, le=260.0, description="Boy (50 - 260 cm)")
    weight_kg: float = Field(..., ge=20.0, le=350.0, description="Kilo (20 - 350 kg)")
    activity_level: str
    goal: Literal["Kilo Verme", "Kilo Koruma", "Kas Kazanımı"]
    diet_preferences: List[str] = Field(default_factory=list)
    allergies: str = Field(default="")

    @field_validator("activity_level")
    @classmethod
    def validate_activity_level(cls, value: str) -> str:
        """Aktivite düzeyinin tanımlı çarpanlar arasında olduğunu doğrular."""
        if value not in ACTIVITY_MULTIPLIERS:
            raise ValueError(f"Geçersiz aktivite düzeyi: {value}")
        return value


class NutritionTargets(BaseModel):
    """Hesaplanan bilimsel günlük kalori, makro hedefleri ve 12 haftalık projeksiyon."""

    bmr: int
    tdee: int
    target_calories: int
    protein_g: int
    carbs_g: int
    fat_g: int
    weekly_weight_projection: List[float]
    safety_floor_applied: bool = False
    below_bmr_warning: bool = False


class OptimizedMealRow(BaseModel):
    """PuLP MILP optimizasyonu ile seçilen tek bir Türk yemeği porsiyon satırı."""

    food_name: str
    portion_desc: str
    portion_multiplier: float
    calories: int
    protein_g: float


class PuLPOptimizationResult(BaseModel):
    """PuLP doğrusal programlama optimizasyon çıktısı."""

    status: str
    selected_meals: List[OptimizedMealRow]
    total_calories: int
    total_protein_g: float
    calorie_diff: int
    protein_diff: float


def calculate_bmr(profile: UserProfile) -> float:
    """
    Mifflin-St Jeor (1990) denklemi ile Bazal Metabolizma Hızını (BMR) hesaplar.
    Erkek: 10*kilo + 6.25*boy - 5*yaş + 5
    Kadın: 10*kilo + 6.25*boy - 5*yaş - 161
    """
    base = (
        (BMR_WEIGHT_COEFF * profile.weight_kg)
        + (BMR_HEIGHT_COEFF * profile.height_cm)
        - (BMR_AGE_COEFF * profile.age)
    )
    offset = BMR_MALE_OFFSET if profile.gender == "Erkek" else BMR_FEMALE_OFFSET
    return base + offset


def calculate_tdee(bmr: float, activity_level: str) -> float:
    """BMR değerini fiziksel aktivite çarpanı ile çarparak TDEE (kcal/gün) hesaplar."""
    multiplier = ACTIVITY_MULTIPLIERS[activity_level]
    return bmr * multiplier


def project_weight_12_weeks(
    initial_weight: float,
    initial_tdee: float,
    target_calories: int,
) -> List[float]:
    """
    Haftalık 7.700 kcal = 1 kg enerji dengesi ve metabolik adaptasyon modeliyle
    0. haftadan 12. haftaya kadar 13 noktalı kilo projeksiyonu üretir.
    """
    weights: List[float] = [round(initial_weight, 2)]
    current_weight = initial_weight

    for _ in range(PROJECTION_WEEKS):
        weight_change = current_weight - initial_weight
        adapted_tdee = initial_tdee + (weight_change * ADAPTATION_PER_KG_CHANGE)
        weekly_calorie_balance = (target_calories - adapted_tdee) * DAYS_PER_WEEK
        weekly_weight_delta = weekly_calorie_balance / KCAL_PER_KG_BODY_MASS
        current_weight = max(20.0, current_weight + weekly_weight_delta)
        weights.append(round(current_weight, 2))

    return weights


def calculate_targets(profile: UserProfile) -> NutritionTargets:
    """Kullanıcı profiline göre BMR, TDEE, güvenli kalori hedefi, makrolar ve 12 haftalık projeksiyonu döner."""
    bmr_exact = calculate_bmr(profile)
    tdee_exact = calculate_tdee(bmr_exact, profile.activity_level)

    raw_target = round(tdee_exact) + GOAL_CALORIE_DELTAS[profile.goal]
    safety_floor = MIN_CALORIES_FEMALE if profile.gender == "Kadın" else MIN_CALORIES_MALE

    safety_floor_applied = False
    if raw_target < safety_floor:
        target_calories = safety_floor
        safety_floor_applied = True
    else:
        target_calories = int(raw_target)

    below_bmr_warning = target_calories < round(bmr_exact)

    protein_g = round(profile.weight_kg * PROTEIN_PER_KG[profile.goal])
    protein_kcal = protein_g * KCAL_PER_GRAM_PROTEIN

    fat_kcal_target = target_calories * FAT_CALORIE_RATIO[profile.goal]
    fat_g = round(fat_kcal_target / KCAL_PER_GRAM_FAT)
    fat_kcal = fat_g * KCAL_PER_GRAM_FAT

    remaining_kcal = target_calories - (protein_kcal + fat_kcal)
    carbs_g = max(MIN_CARB_GRAMS, round(remaining_kcal / KCAL_PER_GRAM_CARB))

    reconciled_calories = int(
        round(
            (protein_g * KCAL_PER_GRAM_PROTEIN)
            + (carbs_g * KCAL_PER_GRAM_CARB)
            + (fat_g * KCAL_PER_GRAM_FAT)
        )
    )

    projection = project_weight_12_weeks(
        initial_weight=profile.weight_kg,
        initial_tdee=tdee_exact,
        target_calories=reconciled_calories,
    )

    return NutritionTargets(
        bmr=int(round(bmr_exact)),
        tdee=int(round(tdee_exact)),
        target_calories=reconciled_calories,
        protein_g=int(protein_g),
        carbs_g=int(carbs_g),
        fat_g=int(fat_g),
        weekly_weight_projection=projection,
        safety_floor_applied=safety_floor_applied,
        below_bmr_warning=below_bmr_warning,
    )


def remaining_macros(
    targets: NutritionTargets,
    consumed: Dict[str, float],
) -> Dict[str, int]:
    """Tüketilen öğün toplamlarını hedeflerden çıkararak kalan kalori ve makroları hesaplar."""
    rem_cal = max(0, int(round(targets.target_calories - consumed.get("calories", 0))))
    rem_pro = max(0, int(round(targets.protein_g - consumed.get("protein_g", 0))))
    rem_carb = max(0, int(round(targets.carbs_g - consumed.get("carbs_g", 0))))
    rem_fat = max(0, int(round(targets.fat_g - consumed.get("fat_g", 0))))

    return {
        "calories": rem_cal,
        "protein_g": rem_pro,
        "carbs_g": rem_carb,
        "fat_g": rem_fat,
    }


def _parse_numeric_cell(value: object) -> Optional[float]:
    """'300 kcal' veya '5,5 g' gibi hücre değerlerini temizleyip float sayıya çevirir."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = str(value).strip().replace(",", ".")
    match = re.search(r"[-+]?\d*\.?\d+", text)
    if not match:
        return None
    return float(match.group())


def load_turkish_food_database(excel_path: Optional[str] = None) -> pd.DataFrame:
    """
    TURK_YEMEK_KALORI.xlsx dosyasını okur, birim metinlerini ('kcal', 'g') ve
    en alttaki kaynak URL satırlarını temizleyerek temiz bir DataFrame döner.
    """
    path = Path(excel_path) if excel_path else Path(__file__).parent / DEFAULT_EXCEL_FILENAME
    if not path.exists():
        raise FileNotFoundError(f"Veri dosyası bulunamadı: {path}")

    raw_df = pd.read_excel(path, sheet_name=0)
    raw_df.columns = [str(col).strip().upper() for col in raw_df.columns]

    cleaned_rows: List[Dict[str, object]] = []
    for _, row in raw_df.iterrows():
        yemek = str(row.get("YEMEK", "")).strip()
        porsiyon = str(row.get("PORSİON", row.get("PORSİYON", ""))).strip()
        kalori = _parse_numeric_cell(row.get("KALORİ"))
        protein = _parse_numeric_cell(row.get("PROTEİN"))

        if not yemek or yemek.startswith("http") or kalori is None or protein is None:
            continue

        cleaned_rows.append(
            {
                "yemek": yemek,
                "porsiyon": porsiyon,
                "kalori": float(kalori),
                "protein": float(protein),
            }
        )

    return pd.DataFrame(cleaned_rows)


def optimize_turkish_meals_pulp(
    target_calories: int,
    target_protein_g: int,
    excel_path: Optional[str] = None,
    min_items: int = 5,
    max_items: int = 8,
    excluded_keywords: Optional[List[str]] = None,
) -> PuLPOptimizationResult:
    """
    PuLP kütüphanesi ile Karma Tamsayılı Doğrusal Programlama (MILP) modeli kurar.
    Amaç Fonksiyonu: Normalize edilmiş Kalori ve Protein sapmalarını minimize eder.
    """
    df = load_turkish_food_database(excel_path)

    if excluded_keywords:
        lowered = [kw.strip().lower() for kw in excluded_keywords if kw.strip()]
        if lowered:
            mask = ~df["yemek"].str.lower().apply(lambda name: any(kw in name for kw in lowered))
            df = df[mask].reset_index(drop=True)

    n = len(df)
    if n < min_items:
        raise ValueError("Filtreleme sonrası optimizasyon için yeterli yemek kalmadı.")

    prob = pulp.LpProblem("Turk_Mutfagi_MILP_Diyet_Optimizasyonu", pulp.LpMinimize)

    y = [pulp.LpVariable(f"secim_{i}", cat=pulp.LpBinary) for i in range(n)]
    half_portions = [
        pulp.LpVariable(f"yarim_porsiyon_{i}", lowBound=0, upBound=4, cat=pulp.LpInteger)
        for i in range(n)
    ]

    cal_pos = pulp.LpVariable("cal_pos", lowBound=0)
    cal_neg = pulp.LpVariable("cal_neg", lowBound=0)
    pro_pos = pulp.LpVariable("pro_pos", lowBound=0)
    pro_neg = pulp.LpVariable("pro_neg", lowBound=0)

    prob += (
        1.5 * (cal_pos + cal_neg) / max(1, target_calories)
        + 2.0 * (pro_pos + pro_neg) / max(1, target_protein_g)
    ), "Normalize_Makro_Sapma"

    total_cal_expr = pulp.lpSum(0.5 * df.loc[i, "kalori"] * half_portions[i] for i in range(n))
    total_pro_expr = pulp.lpSum(0.5 * df.loc[i, "protein"] * half_portions[i] for i in range(n))

    prob += total_cal_expr - cal_pos + cal_neg == target_calories, "Kalori_Dengesi"
    prob += total_pro_expr - pro_pos + pro_neg == target_protein_g, "Protein_Dengesi"

    for i in range(n):
        prob += half_portions[i] >= 2 * y[i], f"Min_Porsiyon_{i}"
        prob += half_portions[i] <= 4 * y[i], f"Max_Porsiyon_{i}"

    prob += pulp.lpSum(y) >= min_items, "Min_Yemek_Cesidi"
    prob += pulp.lpSum(y) <= max_items, "Max_Yemek_Cesidi"

    status_code = prob.solve(pulp.PULP_CBC_CMD(msg=False))
    status_str = pulp.LpStatus[status_code]

    selected_rows: List[OptimizedMealRow] = []
    tot_cal = 0
    tot_pro = 0.0

    for i in range(n):
        if pulp.value(y[i]) is not None and pulp.value(y[i]) > 0.5:
            mult = float(pulp.value(half_portions[i])) * 0.5
            row_cal = int(round(df.loc[i, "kalori"] * mult))
            row_pro = round(float(df.loc[i, "protein"]) * mult, 1)
            tot_cal += row_cal
            tot_pro += row_pro
            selected_rows.append(
                OptimizedMealRow(
                    food_name=str(df.loc[i, "yemek"]),
                    portion_desc=str(df.loc[i, "porsiyon"]),
                    portion_multiplier=mult,
                    calories=row_cal,
                    protein_g=row_pro,
                )
            )

    return PuLPOptimizationResult(
        status=status_str,
        selected_meals=selected_rows,
        total_calories=tot_cal,
        total_protein_g=round(tot_pro, 1),
        calorie_diff=tot_cal - target_calories,
        protein_diff=round(tot_pro - target_protein_g, 1),
    )