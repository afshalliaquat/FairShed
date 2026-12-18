
from dataclasses import dataclass
from typing import Dict, List, Optional
import numpy as np


@dataclass
class FeederArea:

    area_id: str
    name: str
    category: str
    base_load_mw: float
    is_critical_exempt: bool = False
    max_daily_outage_hours: int = 4
    max_consecutive_outage_hours: int = 2
    priority_tier: int = 3
    disruption_cost_per_hour: float = 100.0

    def is_protected_at_hour(self, hour: int, is_ramadan: bool = True) -> bool:
        if self.is_critical_exempt:
            return True

        if is_ramadan:
            if hour in (18, 19):
                return True
            if hour == 4:
                return True

        return False


def get_default_city_feeders() -> List[FeederArea]:
    return [
        FeederArea(
            area_id="F01_HOSP",
            name="Allama Iqbal Med / Jinnah Hospital Feeder",
            category="hospital",
            base_load_mw=120.0,
            is_critical_exempt=True,
            max_daily_outage_hours=0,
            max_consecutive_outage_hours=0,
            priority_tier=0,
            disruption_cost_per_hour=10000.0,
        ),
        FeederArea(
            area_id="F02_IND",
            name="Kot Lakhpat / SITE Industrial Zone",
            category="industrial",
            base_load_mw=450.0,
            is_critical_exempt=False,
            max_daily_outage_hours=4,
            max_consecutive_outage_hours=2,
            priority_tier=1,
            disruption_cost_per_hour=350.0,
        ),
        FeederArea(
            area_id="F03_COMM_A",
            name="Gulberg / Saddar Commercial District",
            category="commercial",
            base_load_mw=380.0,
            is_critical_exempt=False,
            max_daily_outage_hours=4,
            max_consecutive_outage_hours=2,
            priority_tier=2,
            disruption_cost_per_hour=250.0,
        ),
        FeederArea(
            area_id="F04_RES_A",
            name="DHA / Clifton Urban Residential Feeder",
            category="residential",
            base_load_mw=320.0,
            is_critical_exempt=False,
            max_daily_outage_hours=4,
            max_consecutive_outage_hours=2,
            priority_tier=3,
            disruption_cost_per_hour=150.0,
        ),
        FeederArea(
            area_id="F05_RES_B",
            name="Johar Town / Gulshan Residential Feeder",
            category="residential",
            base_load_mw=290.0,
            is_critical_exempt=False,
            max_daily_outage_hours=4,
            max_consecutive_outage_hours=2,
            priority_tier=3,
            disruption_cost_per_hour=140.0,
        ),
        FeederArea(
            area_id="F06_SUB_A",
            name="Model Town / Nazimabad Suburban Feeder",
            category="suburban",
            base_load_mw=240.0,
            is_critical_exempt=False,
            max_daily_outage_hours=4,
            max_consecutive_outage_hours=2,
            priority_tier=4,
            disruption_cost_per_hour=120.0,
        ),
        FeederArea(
            area_id="F07_SUB_B",
            name="Shahdara / Malir Peri-Urban Feeder",
            category="suburban",
            base_load_mw=210.0,
            is_critical_exempt=False,
            max_daily_outage_hours=4,
            max_consecutive_outage_hours=2,
            priority_tier=4,
            disruption_cost_per_hour=110.0,
        ),
        FeederArea(
            area_id="F08_RUR",
            name="Raiwind / Gadap Rural & Agri Feeder",
            category="rural",
            base_load_mw=180.0,
            is_critical_exempt=False,
            max_daily_outage_hours=5,
            max_consecutive_outage_hours=2,
            priority_tier=5,
            disruption_cost_per_hour=90.0,
        ),
        FeederArea(
            area_id="F09_COMM_B",
            name="Tariq Road / Blue Area Commercial Hub",
            category="commercial",
            base_load_mw=260.0,
            is_critical_exempt=False,
            max_daily_outage_hours=4,
            max_consecutive_outage_hours=2,
            priority_tier=2,
            disruption_cost_per_hour=230.0,
        ),
        FeederArea(
            area_id="F10_RES_C",
            name="Gulshan-e-Iqbal / F-8 Residential Feeder",
            category="residential",
            base_load_mw=220.0,
            is_critical_exempt=False,
            max_daily_outage_hours=4,
            max_consecutive_outage_hours=2,
            priority_tier=3,
            disruption_cost_per_hour=130.0,
        ),
        FeederArea(
            area_id="F11_RES_D",
            name="Malir / Korangi Residential Feeder",
            category="residential",
            base_load_mw=200.0,
            is_critical_exempt=False,
            max_daily_outage_hours=4,
            max_consecutive_outage_hours=2,
            priority_tier=3,
            disruption_cost_per_hour=125.0,
        ),
        FeederArea(
            area_id="F12_COMM_C",
            name="Korangi Industrial / Commercial Feeder",
            category="commercial",
            base_load_mw=275.0,
            is_critical_exempt=False,
            max_daily_outage_hours=4,
            max_consecutive_outage_hours=2,
            priority_tier=2,
            disruption_cost_per_hour=220.0,
        ),
        FeederArea(
            area_id="F13_IND_B",
            name="Port Qasim / Bin Qasim Industrial Feeder",
            category="industrial",
            base_load_mw=410.0,
            is_critical_exempt=False,
            max_daily_outage_hours=4,
            max_consecutive_outage_hours=2,
            priority_tier=1,
            disruption_cost_per_hour=330.0,
        ),
        FeederArea(
            area_id="F14_RES_E",
            name="Federal B Area / Liaquatabad Residential Feeder",
            category="residential",
            base_load_mw=235.0,
            is_critical_exempt=False,
            max_daily_outage_hours=4,
            max_consecutive_outage_hours=2,
            priority_tier=3,
            disruption_cost_per_hour=135.0,
        ),
        FeederArea(
            area_id="F15_SUB_C",
            name="Orangi Town / Manghopir Suburban Feeder",
            category="suburban",
            base_load_mw=225.0,
            is_critical_exempt=False,
            max_daily_outage_hours=4,
            max_consecutive_outage_hours=2,
            priority_tier=4,
            disruption_cost_per_hour=115.0,
        ),
        FeederArea(
            area_id="F16_COMM_D",
            name="Bahadurabad / Nursery Commercial Feeder",
            category="commercial",
            base_load_mw=250.0,
            is_critical_exempt=False,
            max_daily_outage_hours=4,
            max_consecutive_outage_hours=2,
            priority_tier=2,
            disruption_cost_per_hour=210.0,
        ),
        FeederArea(
            area_id="F17_RUR_B",
            name="Thatta / Gharo Rural Feeder",
            category="rural",
            base_load_mw=170.0,
            is_critical_exempt=False,
            max_daily_outage_hours=5,
            max_consecutive_outage_hours=2,
            priority_tier=5,
            disruption_cost_per_hour=85.0,
        ),
        FeederArea(
            area_id="F18_RES_F",
            name="Landhi / Quaidabad Residential Feeder",
            category="residential",
            base_load_mw=215.0,
            is_critical_exempt=False,
            max_daily_outage_hours=4,
            max_consecutive_outage_hours=2,
            priority_tier=3,
            disruption_cost_per_hour=125.0,
        ),
        FeederArea(
            area_id="F19_SUB_D",
            name="New Karachi / Surjani Suburban Feeder",
            category="suburban",
            base_load_mw=205.0,
            is_critical_exempt=False,
            max_daily_outage_hours=4,
            max_consecutive_outage_hours=2,
            priority_tier=4,
            disruption_cost_per_hour=105.0,
        ),
        FeederArea(
            area_id="F20_RES_G",
            name="Scheme 33 / Gulzar-e-Hijri Residential Feeder",
            category="residential",
            base_load_mw=190.0,
            is_critical_exempt=False,
            max_daily_outage_hours=4,
            max_consecutive_outage_hours=2,
            priority_tier=3,
            disruption_cost_per_hour=120.0,
        ),
    ]


class CityGridNetwork:

    def __init__(self, feeders: Optional[List[FeederArea]] = None, is_ramadan: bool = True):
        self.feeders = feeders if feeders is not None else get_default_city_feeders()
        self.is_ramadan = is_ramadan
        self.total_base_mw = sum(f.base_load_mw for f in self.feeders)
        self.feeder_weights = {f.area_id: f.base_load_mw / self.total_base_mw for f in self.feeders}

    def get_feeder_by_id(self, area_id: str) -> Optional[FeederArea]:
        for f in self.feeders:
            if f.area_id == area_id:
                return f
        return None

    def calculate_hourly_area_demands(
        self, city_total_demands: np.ndarray
    ) -> Dict[str, np.ndarray]:
        area_demands = {}
        for feeder in self.feeders:
            base_share = self.feeder_weights[feeder.area_id]
            demands = np.zeros(len(city_total_demands), dtype=float)

            for h_idx, total_mw in enumerate(city_total_demands):
                hour = h_idx % 24
                modifier = 1.0

                if feeder.category == "commercial":
                    modifier = 1.25 if (11 <= hour <= 20) else 0.70
                elif feeder.category == "industrial":
                    modifier = 1.15 if (8 <= hour <= 18) else 0.85
                elif feeder.category in ("residential", "suburban"):
                    modifier = 1.30 if (17 <= hour <= 23) else (0.80 if 1 <= hour <= 5 else 1.0)
                elif feeder.category == "rural":
                    modifier = 1.20 if (hour <= 6 or hour >= 21) else 0.85

                demands[h_idx] = total_mw * base_share * modifier

            area_demands[feeder.area_id] = demands

        normalized_demands = {f.area_id: np.zeros_like(city_total_demands) for f in self.feeders}
        for h_idx in range(len(city_total_demands)):
            raw_sum = sum(area_demands[f.area_id][h_idx] for f in self.feeders)
            if raw_sum > 0:
                scale = city_total_demands[h_idx] / raw_sum
                for f in self.feeders:
                    normalized_demands[f.area_id][h_idx] = area_demands[f.area_id][h_idx] * scale

        return normalized_demands

    def simulate_generation_capacity(
        self,
        city_total_demands: np.ndarray,
        average_shortfall_ratio: float = 0.18,
        seed: int = 42,
    ) -> np.ndarray:
        rng = np.random.default_rng(seed)
        n = len(city_total_demands)
        peak_demand = np.max(city_total_demands)

        nominal_capacity = peak_demand * (1.0 - average_shortfall_ratio)
        capacity = np.full(n, nominal_capacity, dtype=float)

        for i in range(n):
            hour = i % 24
            solar_boost = 600.0 * np.maximum(0.0, np.sin(np.pi * (hour - 6) / 12)) if 6 <= hour <= 18 else 0.0
            thermal_penalty = -400.0 if (17 <= hour <= 22) else 0.0
            random_swing = rng.normal(0, 150.0)

            capacity[i] = nominal_capacity + solar_boost + thermal_penalty + random_swing

        return np.maximum(capacity, 5000.0)

    def calculate_shortfall(
        self, demand: np.ndarray, capacity: np.ndarray
    ) -> np.ndarray:
        return np.maximum(0.0, demand - capacity)
