from abc import ABC, abstractmethod
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, RANSACRegressor, HuberRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import os

class Profil:
    """Reprezentuje 2D profil (souřadnice X, Z) naměřený jednou snímací hlavou."""
    def __init__(self, x: np.ndarray, z: np.ndarray, nazev: str = "Senzor"):
            self._x = np.asarray(x, dtype=float).ravel()
            self._z = np.asarray(z, dtype=float).ravel()
            self._nazev = nazev

    @property
    def x(self) -> np.ndarray:
        return self._x

    @property
    def z(self) -> np.ndarray:
        return self._z

    @property
    def nazev(self) -> str:
        return self._nazev

    def predzpracovani(self, x_min: float = 0.5) -> "Profil":
            maska = np.isfinite(self._x) & np.isfinite(self._z) & (self._x >= x_min)
            return Profil(self._x[maska], self._z[maska], self._nazev)
    
    def rotace(self, uhel_rad: float) -> "Profil":
        c, s = np.cos(uhel_rad), np.sin(uhel_rad)
        return Profil(self._x * c - self._z * s, self._x * s + self._z * c, self._nazev)
    
    def __add__(self, posuv: tuple[float, float]) -> "Profil":
        dx, dz = posuv
        return Profil(self._x + dx, self._z + dz, self._nazev)

    def __len__(self) -> int:
        return len(self._x)

    def __repr__(self) -> str:
        return f"Profil(nazev='{self._nazev}', bodu={len(self)})"

class RegresniStrategie(ABC):
    """Abstraktní rozhraní pro regresní modely (Strategy Pattern)."""
    nazev_modelu = "Strategie"

    @abstractmethod
    def train(self, x: np.ndarray, z: np.ndarray) -> dict:
        pass

    def _vyhodnoceni(self, smernice: float, usek: float, z_true: np.ndarray, z_pred: np.ndarray) -> dict:
        mse = float(mean_squared_error(z_true, z_pred))
        return {
            "smernice": float(smernice),
            "usek": float(usek),
            "rmse": float(np.sqrt(mse)),
            "mae": float(mean_absolute_error(z_true, z_pred)),
            "r2": float(r2_score(z_true, z_pred)),
        }

class LinearniRegrese(RegresniStrategie):
    """Klasická lineární regrese."""
    nazev_modelu = "LinearRegression (OLS)"

    def train(self, x: np.ndarray, z: np.ndarray) -> dict:
        X = x.reshape(-1, 1)
        m = LinearRegression().fit(X, z)
        return self._vyhodnoceni(m.coef_[0], m.intercept_, z, m.predict(X))


class RansacRegrese(RegresniStrategie):
    """Robustní regrese RANSAC odolná vůči extrémním outlierům."""
    nazev_modelu = "RANSACRegressor"

    def train(self, x: np.ndarray, z: np.ndarray) -> dict:
        X = x.reshape(-1, 1)
        m = RANSACRegressor(residual_threshold = 0.15, random_state = 42).fit(X, z)
        return self._vyhodnoceni(m.estimator_.coef_[0], m.estimator_.intercept_, z, m.predict(X))

class HuberRegrese(RegresniStrategie):
    """Robustní Huberova regrese snižující váhu odlehlých bodů."""
    nazev_modelu = "HuberRegressor"

    def train(self, x: np.ndarray, z: np.ndarray) -> dict:
        X = x.reshape(-1, 1)
        m = HuberRegressor(max_iter=500).fit(X, z)
        return self._vyhodnoceni(m.coef_[0], m.intercept_, z, m.predict(X)) 

class KalibratorProfilometru:
    """Řídící třída pro výpočet kalibračních parametrů, transformaci a vykreslení."""
    def __init__(self, strategie: RegresniStrategie):
        self._strategie = strategie
        self._posuv_x = self._posuv_z = 0.0
        self._uhel_a: float = 0.0
        self._uhel_b: float = 0.0
        self._posuv_x: float = 0.0
        self._offset_x_a = self._offset_x_b = 0.0
        self._offset_z_a = self._offset_z_b = 0.0

    @property
    def parametry(self) -> dict:
        return {
            "angle_a_rad": self._uhel_a,
            "angle_b_rad": self._uhel_b,
            "offset_x_a_mm": self._offset_x_a,
            "offset_x_b_mm": self._offset_x_b,
            "offset_z_a_mm": self._offset_z_a,
            "offset_z_b_mm": self._offset_z_b,
        }

    def nastaveni_strategie(self, strategie: RegresniStrategie) -> None:
        """Umožní za běhu vyměnit použitý regresní model."""
        self._strategie = strategie

    @staticmethod
    def _uroven_zakladny(z: np.ndarray) -> float:
        hrany = np.arange(np.min(z) - 0.5, np.max(z) + 0.5, 0.25)
        pocty, _ = np.histogram(z, bins=hrany)
        stred = hrany[np.argmax(pocty)] + 0.125
        maska = np.abs(z - stred) < 0.4
        return float(np.median(z[maska])) if np.any(maska) else float(np.median(z))
    
    def kalibrace_uhlu(self, profil_a: Profil, profil_b: Profil, preproc: bool = True) -> tuple[dict, dict]:
        a = profil_a.predzpracovani() if preproc else profil_a
        b = profil_b.predzpracovani() if preproc else profil_b
        va, vb = self._strategie.train(a.x, a.z), self._strategie.train(b.x, b.z)
        self._uhel_a, self._uhel_b = float(-np.arctan(va["smernice"])), float(-np.arctan(vb["smernice"]))
        self._offset_z_a = -float(np.median(a.rotace(self._uhel_a).z))
        self._offset_z_b = -float(np.median(b.rotace(self._uhel_b).z))
        return va, vb

    def kalibrace_posuvu(self, profil_a: Profil, profil_b: Profil) -> tuple[float, float]:
        a = profil_a.predzpracovani().rotace(self._uhel_a) + (0.0, self._offset_z_a)
        b = profil_b.predzpracovani().rotace(self._uhel_b) + (0.0, self._offset_z_b)
        z_top = max(self._uroven_zakladny(a.z), self._uroven_zakladny(b.z))
        z_bot = min(np.percentile(a.z, 5), np.percentile(b.z, 5))
        hloubka = z_top - z_bot
        dno_a, dno_b = a.z < (z_bot + 0.25 * hloubka), b.z < (z_bot + 0.25 * hloubka)

        if np.sum(dno_a) >= 10 and np.sum(dno_b) >= 10:
            ra = self._strategie.train(a.x[dno_a], a.z[dno_a])
            rb = self._strategie.train(b.x[dno_b], b.z[dno_b])
            self._posuv_z = float((ra["smernice"] * np.mean(a.x[dno_a]) + ra["usek"]) - (rb["smernice"] * np.mean(b.x[dno_b]) + rb["usek"]))
            self._offset_z_b += self._posuv_z
            stin_a, stin_b = hloubka * np.tan(abs(self._uhel_a)), hloubka * np.tan(abs(self._uhel_b))
            dx_l = (float(np.min(a.x[dno_a])) - stin_a) - float(np.min(b.x[dno_b]))
            dx_p = float(np.max(a.x[dno_a])) - (float(np.max(b.x[dno_b])) + stin_b)
            self._posuv_x = float(0.5 * (dx_l + dx_p))
        else:
            self._posuv_x, self._posuv_z = float(np.median(a.x) - np.median(b.x)), 0.0

        x_vse = np.concatenate([a.x, b.x + self._posuv_x])
        stred_x = float(0.5 * (np.min(x_vse) + np.max(x_vse)))
        self._offset_x_a, self._offset_x_b = -stred_x, self._posuv_x - stred_x
        return self._posuv_x, self._posuv_z

    def transformace(self, profil_a: Profil, profil_b: Profil, srovnat_zakladnu: bool = True) -> tuple[Profil, Profil]:
        a = profil_a.predzpracovani().rotace(self._uhel_a) + (self._offset_x_a, self._offset_z_a)
        b = profil_b.predzpracovani().rotace(self._uhel_b) + (self._offset_x_b, self._offset_z_b)
        if srovnat_zakladnu:
            z0 = self._uroven_zakladny(np.concatenate([a.z, b.z]))
            a, b = a + (0.0, -z0), b + (0.0, -z0)
        return a, b

    def vykresleni(self, sady: list[tuple[str, Profil, Profil]]) -> None:
        pass # zatim

    def nacteni_dat(cesta: str) -> tuple[Profil, Profil]:
        cesta = cesta if os.path.isabs(cesta) else os.path.join(os.path.dirname(os.path.abspath(__file__)), cesta)
        raw = np.load(cesta, allow_pickle=True)
        if raw.ndim == 1 and raw.size == 1600:
            x = np.arange(800) * 0.05
            za, zb = raw[:800].astype(float), raw[800:].astype(float)
            ma, mb = np.isfinite(za) & (za > -1e7), np.isfinite(zb) & (zb > -1e7)
            return Profil(x[ma], za[ma] * 1e-5, "Senzor A"), Profil(x[mb], zb[mb] * 1e-5, "Senzor B")
        raise ValueError(f"Nepodporovaný formát souboru '{cesta}': {raw.shape}")

# =============================================================================
# 4. SPUŠTĚNÍ PROGRAMU
# =============================================================================
if __name__ == "__main__":
    print("Kostra projektu připravena!")
    # TODO: Načíst data (rovná tyč, tyč s kroužkem, testovací data)
    # TODO: Porovnat Baseline (OLS bez filtru) vs. OLS s filtrem, RANSAC a Huber
    # TODO: Vypsat přehlednou tabulku metrik a vykreslit výsledné složené profily