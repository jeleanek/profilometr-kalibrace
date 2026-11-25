from abc import ABC, abstractmethod
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, RANSACRegressor, HuberRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


# =============================================================================
# 1. DATOVÁ TŘÍDA (Zapouzdření a přetěžování operátorů)
# =============================================================================
class Profil:
    """Reprezentuje 2D profil (souřadnice X, Z) naměřený jednou snímací hlavou."""

    def __init__(self, x: np.ndarray, z: np.ndarray, nazev: str = "Sensor"):
            self.x = np.asarray(x, dtype=float).ravel()
            self.z = np.asarray(z, dtype=float).ravel()
            self.nazev = nazev

    def filtr_outliery(self, x_min: float = 0.5) -> "Profil":
            # Odstranění NaN a okrajových odlesků u levého okraje (X < 0.5 mm)
            maska = np.isfinite(self.x) & np.isfinite(self.z) & (self.x >= x_min)
            return Profil(self.x[maska], self.z[maska], self.nazev)
    
    def otoc(self, uhel_rad: float) -> "Profil":
        # 2D rotační matice kolem počátku (0, 0)
        c, s = np.cos(uhel_rad), np.sin(uhel_rad)
        return Profil(self.x * c - self.z * s, self.x * s + self.z * c, self.nazev)
    
    def __add__(self, posuv: tuple[float, float]) -> "Profil":
        # Přetížení operátoru '+' pro posuv profilu zápisem: profil + (dx, dz)
        dx, dz = posuv
        return Profil(self.x + dx, self.z + dz, self.nazev)


# =============================================================================
# 2. REGRESNÍ STRATEGIE (Polymorfismus - Strategy Pattern)
# =============================================================================
class RegresniStrategie(ABC):
    nazev_modelu = "Strategie"

    @abstractmethod
    def natrenuj(self, x: np.ndarray, z: np.ndarray) -> dict:
        pass

    def _vyhodnot(self, smernice: float, usek: float, z_true: np.ndarray, z_pred: np.ndarray) -> dict:
        mse = float(mean_squared_error(z_true, z_pred))
        return {
            "smernice": float(smernice),
            "usek": float(usek),
            "mse": mse,
            "rmse": float(np.sqrt(mse)),
            "mae": float(mean_absolute_error(z_true, z_pred)),
            "r2": float(r2_score(z_true, z_pred)),
        }


class LinearniRegrese(RegresniStrategie):
    """Klasická lineární regrese (OLS - metoda nejmenších čtverců)."""

    def natrenuj(self, x: np.ndarray, z: np.ndarray) -> dict:
        # TODO: Připravit x do 2D tvaru (x.reshape(-1, 1)), natrénovat LinearRegression(),
        # vytáhnout směrnici (coef_[0]), úsek (intercept_) a spočítat metriky.
        pass


class RansacRegrese(RegresniStrategie):
    """Robustní regrese RANSAC odolná vůči extrémním outlierům."""

    def natrenuj(self, x: np.ndarray, z: np.ndarray) -> dict:
        # TODO: Natrénovat RANSACRegressor(random_state=42),
        # směrnici a úsek získat přes model.estimator_.coef_[0] a intercept_.
        pass


class HuberRegrese(RegresniStrategie):
    """Robustní Huberova regrese snižující váhu odlehlých bodů."""

    def natrenuj(self, x: np.ndarray, z: np.ndarray) -> dict:
        # TODO: Natrénovat HuberRegressor(), vytáhnout parametry a metriky.
        pass


# =============================================================================
# 3. ŘÍDICÍ TŘÍDA (Správa stavu a orchestrace kalibrace)
# =============================================================================
class KalibratorProfilometru:
    """Hlavní objekt řídící načítání, kalibraci úhlů/posuvu a skládání profilů."""

    def __init__(self, strategie: RegresniStrategie):
        self.strategie = strategie
        # Kalibrační parametry (stav objektu, který se naplní během kalibrace)
        self.uhel_a: float = 0.0
        self.uhel_b: float = 0.0
        self.posuv_x: float = 0.0
        self.posuv_z: float = 0.0

    def nastav_strategii(self, strategie: RegresniStrategie) -> None:
        """Umožní za běhu vyměnit použitý regresní model."""
        self.strategie = strategie

    def zkalibruj_uhly(self, profil_a: Profil, profil_b: Profil, filtrovat: bool = True) -> tuple[dict, dict]:
        """Z profilu rovné tyče zjistí směrnice, přepočítá je na úhly (arctan) a uloží je."""
        # TODO: Volitelně zavolat profil.vyfiltruj_outliery(), spustit self.strategie.natrenuj(),
        # uložit self.uhel_a a self.uhel_b (pozor na znaménko, ať profil srovnáš do vodorovna)
        # a vrátit výsledky/metriky pro oba senzory.
        pass

    def zkalibruj_posuv(self, profil_a: Profil, profil_b: Profil) -> tuple[float, float]:
        """Na profilu s kroužkem (po natočení) zjistí vzájemný posuv (dx, dz) obou hlav."""
        # TODO: Nejprve oba profily otočit o uložené úhly, pak určit posuv_x a posuv_z.
        pass

    def transformuj(self, profil_a: Profil, profil_b: Profil) -> tuple[Profil, Profil]:
        """Aplikuje naučenou rotaci a posuv na libovolnou dvojici profilů (např. testovací data)."""
        # TODO: Vrátit zarovnaný (profil_a_upraveny, profil_b_upraveny) pomocí .otoc() a operátoru +.
        pass

    def vykresli(self, profil_a: Profil, profil_b: Profil, titulek: str = "Profil") -> None:
        """Vykreslí oba profily do společného grafu."""
        # TODO: Vykreslit přes plt.scatter / plt.plot, přidat popisky os, mřížku a legendu.
        pass


# =============================================================================
# 4. SPUŠTĚNÍ PROGRAMU
# =============================================================================
if __name__ == "__main__":
    print("Kostra projektu připravena!")
    # TODO: Načíst data (rovná tyč, tyč s kroužkem, testovací data)
    # TODO: Porovnat Baseline (OLS bez filtru) vs. OLS s filtrem, RANSAC a Huber
    # TODO: Vypsat přehlednou tabulku metrik a vykreslit výsledné složené profily