"""
calculator.py modülü için kapsamlı pytest birim testleri.
"""

import pytest
from calculator import (
    UserProfile,
    calculate_bmr,
    calculate_targets,
    calculate_tdee,
    optimize_turkish_meals_pulp,
    remaining_macros,
)


def test_bmr_male_from_reference_doc() -> None:
    """Erkek (28 yaş, 175 cm, 75 kg) -> 1708.75 kcal doğrulaması."""
    profile = UserProfile(
        age=28,
        gender="Erkek",
        height_cm=175.0,
        weight_kg=75.0,
        activity_level="Orta Aktif (Haftada 3-5 gün orta egzersiz)",
        goal="Kilo Koruma",
    )
    assert calculate_bmr(profile) == pytest.approx(1708.75, rel=1e-4)


def test_bmr_female_from_reference_doc() -> None:
    """Kadın (32 yaş, 165 cm, 62 kg) -> 1330.25 kcal doğrulaması."""
    profile = UserProfile(
        age=32,
        gender="Kadın",
        height_cm=165.0,
        weight_kg=62.0,
        activity_level="Hareketsiz (Masa başı, egzersiz yok)",
        goal="Kilo Koruma",
    )
    assert calculate_bmr(profile) == pytest.approx(1330.25, rel=1e-4)


def test_tdee_calculation() -> None:
    """TDEE = BMR * Aktivite Çarpanı doğrulaması."""
    tdee = calculate_tdee(1708.75, "Orta Aktif (Haftada 3-5 gün orta egzersiz)")
    assert tdee == pytest.approx(1708.75 * 1.55, rel=1e-4)


def test_safety_floor_female() -> None:
    """Kadınlarda kalori hedefi 1200 kcal güvenlik tabanının altına düşmemelidir."""
    profile = UserProfile(
        age=45,
        gender="Kadın",
        height_cm=155.0,
        weight_kg=48.0,
        activity_level="Hareketsiz (Masa başı, egzersiz yok)",
        goal="Kilo Verme",
    )
    targets = calculate_targets(profile)
    assert targets.safety_floor_applied is True
    assert targets.target_calories >= 1200


def test_weight_projection_12_weeks_direction() -> None:
    """Kilo Verme hedefinde 12. hafta ağırlığı başlangıç ağırlığından düşük olmalıdır."""
    profile = UserProfile(
        age=28,
        gender="Erkek",
        height_cm=178.0,
        weight_kg=85.0,
        activity_level="Orta Aktif (Haftada 3-5 gün orta egzersiz)",
        goal="Kilo Verme",
    )
    targets = calculate_targets(profile)
    assert len(targets.weekly_weight_projection) == 13
    assert targets.weekly_weight_projection[-1] < 85.0


def test_remaining_macros_and_pulp_optimizer() -> None:
    """Kalan makro hesabı ve PuLP MILP Türk mutfağı optimizasyonu testi."""
    profile = UserProfile(
        age=26,
        gender="Erkek",
        height_cm=180.0,
        weight_kg=80.0,
        activity_level="Orta Aktif (Haftada 3-5 gün orta egzersiz)",
        goal="Kilo Koruma",
    )
    targets = calculate_targets(profile)
    rem = remaining_macros(targets, {"calories": 600, "protein_g": 45, "carbs_g": 70, "fat_g": 15})
    assert rem["calories"] == targets.target_calories - 600

    pulp_res = optimize_turkish_meals_pulp(
        target_calories=targets.target_calories,
        target_protein_g=targets.protein_g,
        min_items=5,
        max_items=7,
    )
    assert pulp_res.status == "Optimal"
    assert 5 <= len(pulp_res.selected_meals) <= 7
    assert abs(pulp_res.calorie_diff) <= 100