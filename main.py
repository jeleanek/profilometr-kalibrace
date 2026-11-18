from abc import ABC, abstractmethod
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, RANSACRegressor, HuberRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


# =============================================================================
# 1. DATOVÁ TŘÍDA (Zapouzdření a přetěžování operátorů)
# =============================================================================
class Profil2D:
    """Reprezentuje 2D profil (souřadnice X, Z) naměřený jednou snímací hlavou."""

    def __init__(self, x: np.ndarray, z: np.ndarray, nazev_senzoru: str = "Senzor"):
        # TODO: Uložit si x a z jako 1D numpy pole (např. np.asarray(..., dtype=float))
        # a uložit nazev_senzoru jako atribut objektu.
        pass

    def vyfiltruj_outliery(self, x_min: float = 1.0) -> "Profil2D":
        """Vrátí NOVÝ Profil2D zbavený neplatných okrajových bodů a NaN hodnot."""
        # TODO: Vytvořit logickou masku (odstranit NaN a body s x < x_min)
        # a vrátit novou instanci Profil2D s vyčištěnými body.
        pass

    def otoc(self, uhel_rad: float) -> "Profil2D":
        """Otočí všechny body profilu o zadaný úhel (v radiánech) pomocí rotační matice."""
        # TODO: Spočítat nové souřadnice pomocí 2D matice rotace:
        # x_nove = x * cos(uhel) - z * sin(uhel)
        # z_nove = x * sin(uhel) + z * cos(uhel)
        # Vrátit novou instanci Profil2D.
        pass

    def __add__(self, posuv: tuple[float, float]) -> "Profil2D":
        """Přetížení operátoru '+' pro snadný posuv profilu: novy = profil + (dx, dz)."""
        # TODO: Rozbalit dx, dz = posuv, přičíst je k self.x a self.z
        # a vrátit novou instanci Profil2D.
        pass


# =============================================================================
# 2. REGRESNÍ STRATEGIE (Polymorfismus - Strategy Pattern)
# =============================================================================
class RegresniStrategie(ABC):
    """Abstraktní rozhraní pro všechny regresní modely."""

    @abstractmethod
    def natrenuj(self, x: np.ndarray, z: np.ndarray) -> dict:
        """
        Natrénuje model na datech (x, z) a vrátí slovník s výsledky:
        {'smernice': k, 'usek': q, 'mse': ..., 'rmse': ..., 'mae': ..., 'r2': ...}
        """
        pass

    def _spocitej_metriky(self, z_skutecne: np.ndarray, z_predikovane: np.ndarray) -> dict:
        """Pomocná společná metoda pro výpočet MSE, RMSE, MAE a R2."""
        # TODO: Spočítat metriky ze sklearn.metrics a vrátit je jako slovník.
        pass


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

    def zkalibruj_uhly(self, profil_a: Profil2D, profil_b: Profil2D, filtrovat: bool = True) -> tuple[dict, dict]:
        """Z profilu rovné tyče zjistí směrnice, přepočítá je na úhly (arctan) a uloží je."""
        # TODO: Volitelně zavolat profil.vyfiltruj_outliery(), spustit self.strategie.natrenuj(),
        # uložit self.uhel_a a self.uhel_b (pozor na znaménko, ať profil srovnáš do vodorovna)
        # a vrátit výsledky/metriky pro oba senzory.
        pass

    def zkalibruj_posuv(self, profil_a: Profil2D, profil_b: Profil2D) -> tuple[float, float]:
        """Na profilu s kroužkem (po natočení) zjistí vzájemný posuv (dx, dz) obou hlav."""
        # TODO: Nejprve oba profily otočit o uložené úhly, pak určit posuv_x a posuv_z.
        pass

    def transformuj(self, profil_a: Profil2D, profil_b: Profil2D) -> tuple[Profil2D, Profil2D]:
        """Aplikuje naučenou rotaci a posuv na libovolnou dvojici profilů (např. testovací data)."""
        # TODO: Vrátit zarovnaný (profil_a_upraveny, profil_b_upraveny) pomocí .otoc() a operátoru +.
        pass

    def vykresli(self, profil_a: Profil2D, profil_b: Profil2D, titulek: str = "Profil") -> None:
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