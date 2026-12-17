import os
from abc import ABC, abstractmethod

import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, RANSACRegressor, HuberRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import yaml


class ChybaDat(Exception):
    """Chyba volaná při chybějícím souboru nebo neplatném formátu dat."""


class Profil:
    """Reprezentuje 2D profil (souřadnice X, Z) naměřený jednou snímací hlavou."""
    
    def __init__(self, x: np.ndarray, z: np.ndarray, nazev: str = "Senzor", pocet_raw: int | None = None):
        self._x = np.asarray(x, dtype=float).ravel()
        self._z = np.asarray(z, dtype=float).ravel()
        self._nazev = nazev
        self._pocet_raw = len(self._x) if pocet_raw is None else int(pocet_raw)

    @property
    def pocet_raw(self) -> int:
        return self._pocet_raw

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
        """Filtruje neplatné hodnoty a ořízne profil od zadané souřadnice X (x_min)."""

        maska = np.isfinite(self._x) & np.isfinite(self._z) & (self._x >= x_min)
        return Profil(self._x[maska], self._z[maska], self._nazev, self._pocet_raw)
    
    def rotace(self, uhel_rad: float) -> "Profil":
        """Otočí profil o daný úhel."""

        c, s = np.cos(uhel_rad), np.sin(uhel_rad)
        return Profil(self._x * c - self._z * s, self._x * s + self._z * c, self._nazev, self._pocet_raw)
    
    def __add__(self, posuv: tuple[float, float]) -> "Profil":
        dx, dz = posuv
        return Profil(self._x + dx, self._z + dz, self._nazev, self._pocet_raw)

    def __len__(self) -> int:
        return len(self._x)

    def __repr__(self) -> str:
        return f"Profil(nazev='{self._nazev}', bodu={len(self)})"


class RegresniStrategie(ABC):
    """Abstraktní rozhraní pro regresní modely (Strategy Pattern)."""

    nazev_modelu = "Strategie"

    @abstractmethod
    def train(self, x: np.ndarray, z: np.ndarray) -> dict:
        """Natrénuje regresní model a vrátí metriky."""

    def _vyhodnoceni(self, smernice: float, usek: float, z_true: np.ndarray, z_pred: np.ndarray) -> dict:
        """Spočítá parametry přímky a vyhodnotí kvalitu proložení."""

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
        """Aplikuje lineární regresi."""

        X = x.reshape(-1, 1)
        m = LinearRegression().fit(X, z)
        return self._vyhodnoceni(m.coef_[0], m.intercept_, z, m.predict(X))


class RansacRegrese(RegresniStrategie):
    """Robustní regrese RANSAC odolná vůči extrémním outlierům."""

    nazev_modelu = "RANSACRegressor"

    def train(self, x: np.ndarray, z: np.ndarray) -> dict:
        """Aplikuje metodu RANSAC."""

        X = x.reshape(-1, 1)
        m = RANSACRegressor(residual_threshold=0.15, random_state=42).fit(X, z)
        return self._vyhodnoceni(m.estimator_.coef_[0], m.estimator_.intercept_, z, m.predict(X))


class HuberRegrese(RegresniStrategie):
    """Robustní Huberova regrese snižující váhu odlehlých bodů."""

    nazev_modelu = "HuberRegressor"

    def train(self, x: np.ndarray, z: np.ndarray) -> dict:
        """Aplikuje Huberovu regresi."""
        X = x.reshape(-1, 1)
        m = HuberRegressor(max_iter=500).fit(X, z)
        return self._vyhodnoceni(m.coef_[0], m.intercept_, z, m.predict(X)) 


class SadaMereni:
    """Vypisuje přehled datových sad."""

    def __init__(
        self,
        cesta_rovna: str,
        cesta_drazka: str,
        cesta_test: str,
        nazev_testu: str = "Obecný profil – odvalovací fréza",
    ):
        self._rovna = nacteni_dat(cesta_rovna)
        self._drazka = nacteni_dat(cesta_drazka)
        self._test = nacteni_dat(cesta_test)
        self._nazev_testu = nazev_testu

    @property
    def rovna(self) -> tuple[Profil, Profil]:
        return self._rovna

    @property
    def drazka(self) -> tuple[Profil, Profil]:
        return self._drazka

    @property
    def test(self) -> tuple[Profil, Profil]:
        return self._test

    def do_seznamu(self) -> list[tuple[str, Profil, Profil]]:
        """Vrátí sady profilů jako seznam pro vykreslení."""

        return [
            ("Rovná část", *self._rovna),
            ("Drážka", *self._drazka),
            (self._nazev_testu, *self._test),
        ]

    def print_body(self, x_min: float = 0.5) -> None:
        """Printne tabulku s počty bodů před a po předzpracování."""

        print("Počty bodů jednotlivých datových sad:")
        print("┌──────────────────────────┬──────────┬──────────────┬───────────────────┐")
        print("│ Sada dat                 │ Senzor   │   Počet bodů │ Po předzpracování │")
        print("├──────────────────────────┼──────────┼──────────────┼───────────────────┤")
        polozky = [
            ("Rovná část", *self._rovna),
            ("Drážka", *self._drazka),
            ("Odvalovací fréza", *self._test),
        ]
        for idx, (nazev, pa, pb) in enumerate(polozky):
            for i_senzor, p in enumerate((pa, pb)):
                p_pre = p.predzpracovani(x_min)
                sada_txt = nazev if i_senzor == 0 else ""
                print(f"│ {sada_txt:<24} │ {p.nazev:<8} │ {p.pocet_raw:>12} │ {len(p_pre):>17} │")
            if idx < len(polozky) - 1:
                print("├──────────────────────────┼──────────┼──────────────┼───────────────────┤")
        print("└──────────────────────────┴──────────┴──────────────┴───────────────────┘\n")


class KalibratorProfilometru:
    """Řídící třída pro výpočet kalibračních parametrů, transformaci a vykreslení."""

    def __init__(self, strategie: RegresniStrategie):
        self._strategie = strategie
        self._uhel_a: float = 0.0
        self._uhel_b: float = 0.0
        self._posuv_x: float = 0.0
        self._posuv_z: float = 0.0
        self._offset_x_a: float = 0.0
        self._offset_x_b: float = 0.0
        self._offset_z_a: float = 0.0
        self._offset_z_b: float = 0.0
        self._preproc: bool = True
        self._x_min: float = 0.5

    @property
    def uhel_a_deg(self) -> float:
        return float(np.degrees(self._uhel_a))

    @property
    def uhel_b_deg(self) -> float:
        return float(np.degrees(self._uhel_b))

    @property
    def posuv_x(self) -> float:
        return self._posuv_x

    @property
    def posuv_z(self) -> float:
        return self._posuv_z
    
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
        """Najde výškovou hladinu profilu."""

        hrany = np.arange(np.min(z) - 0.5, np.max(z) + 0.5, 0.25)
        pocty, _ = np.histogram(z, bins=hrany)
        stred = hrany[np.argmax(pocty)] + 0.125
        maska = np.abs(z - stred) < 0.4
        return float(np.median(z[maska])) if np.any(maska) else float(np.median(z))
    
    def kalibrace_uhlu(self, profil_a: Profil, profil_b: Profil, preproc: bool = True, x_min: float = 0.5) -> tuple[dict, dict]:
        """Určí úhly natočení a výškové offsety senzorů z kalibrační tyče."""

        self._preproc = preproc
        self._x_min = x_min
        a = profil_a.predzpracovani(x_min) if preproc else profil_a
        b = profil_b.predzpracovani(x_min) if preproc else profil_b

        va = self._strategie.train(a.x, a.z)
        vb = self._strategie.train(b.x, b.z)
        self._uhel_a = float(-np.arctan(va["smernice"]))
        self._uhel_b = float(-np.arctan(vb["smernice"]))
        self._offset_z_a = -float(np.median(a.rotace(self._uhel_a).z))
        self._offset_z_b = -float(np.median(b.rotace(self._uhel_b).z))
        return va, vb

    def kalibrace_posuvu(self, profil_a: Profil, profil_b: Profil, sirka_ref: float | None = None) -> tuple[float, float]:
        """Určí vzájemný posuv senzorů v osách X a Z podle profilu drážky."""

        x_prah = self._x_min if self._preproc else 0.0
        a = profil_a.predzpracovani(x_prah).rotace(self._uhel_a) + (0.0, self._offset_z_a)
        b = profil_b.predzpracovani(x_prah).rotace(self._uhel_b) + (0.0, self._offset_z_b)
        z_top = max(self._uroven_zakladny(a.z), self._uroven_zakladny(b.z))
        z_bot = min(np.percentile(a.z, 5), np.percentile(b.z, 5))
        hloubka = z_top - z_bot
        dno_a = a.z < (z_bot + 0.25 * hloubka)
        dno_b = b.z < (z_bot + 0.25 * hloubka)

        if np.sum(dno_a) >= 10 and np.sum(dno_b) >= 10:
            ra = self._strategie.train(a.x[dno_a], a.z[dno_a])
            rb = self._strategie.train(b.x[dno_b], b.z[dno_b])
            z_a = ra["smernice"] * np.mean(a.x[dno_a]) + ra["usek"]
            z_b = rb["smernice"] * np.mean(b.x[dno_b]) + rb["usek"]
            self._posuv_z = float(z_a - z_b)
            self._offset_z_b += self._posuv_z

            if sirka_ref is not None:
                stena_a = (a.z >= z_bot + 0.25 * hloubka) & (a.z <= z_top - 0.25 * hloubka)
                stena_b = (b.z >= z_bot + 0.25 * hloubka) & (b.z <= z_top - 0.25 * hloubka)
                x_prava_a = float(np.median(a.x[stena_a])) if np.sum(stena_a) >= 3 else float(np.max(a.x[dno_a]))
                x_leva_b = float(np.median(b.x[stena_b])) if np.sum(stena_b) >= 3 else float(np.min(b.x[dno_b]))
                self._posuv_x = x_prava_a - x_leva_b - sirka_ref
            else:
                stin_a = hloubka * np.tan(abs(self._uhel_a))
                stin_b = hloubka * np.tan(abs(self._uhel_b))
                dx_l = (float(np.min(a.x[dno_a])) - stin_a) - float(np.min(b.x[dno_b]))
                dx_p = float(np.max(a.x[dno_a])) - (float(np.max(b.x[dno_b])) + stin_b)
                self._posuv_x = float(0.5 * (dx_l + dx_p))
        else:
            self._posuv_x = float(np.median(a.x) - np.median(b.x))
            self._posuv_z = 0.0

        x_vse = np.concatenate([a.x, b.x + self._posuv_x])
        stred_x = float(0.5 * (np.min(x_vse) + np.max(x_vse)))
        self._offset_x_a = -stred_x
        self._offset_x_b = self._posuv_x - stred_x
        return self._posuv_x, self._posuv_z

    def transformace(self, profil_a: Profil, profil_b: Profil, srovnat_zakladnu: bool = True) -> tuple[Profil, Profil]:
        """Aplikuje kalibraci na dvojici profilů a srovná základnu na Z = 0."""
        
        x_prah = self._x_min if self._preproc else 0.0
        a = profil_a.predzpracovani(x_prah).rotace(self._uhel_a) + (self._offset_x_a, self._offset_z_a)
        b = profil_b.predzpracovani(x_prah).rotace(self._uhel_b) + (self._offset_x_b, self._offset_z_b)
        if srovnat_zakladnu and len(a) > 0 and len(b) > 0:
            z0 = self._uroven_zakladny(np.concatenate([a.z, b.z]))
            a = a + (0.0, -z0)
            b = b + (0.0, -z0)
        return a, b

    def ulozeni_kalibrace(self, cesta: str = "kalibrace.yaml") -> str:
        """Uloží aktuální kalibrační parametry do YAML souboru."""

        cesta = _abs_cesta(cesta)
        with open(cesta, "w", encoding="utf-8") as f:
            yaml.safe_dump(self.parametry, f, sort_keys=False)
        return cesta

    @classmethod
    def z_yamlu(cls, cesta: str = "kalibrace.yaml", strategie: RegresniStrategie | None = None) -> "KalibratorProfilometru":
        """Vytvoří instanci kalibrátoru z uloženého YAML souboru."""
        
        cesta = _abs_cesta(cesta)
        if not os.path.exists(cesta):
            raise ChybaDat(f"Kalibrační soubor '{cesta}' nebyl nalezen.")
        with open(cesta, "r", encoding="utf-8") as f:
            d = yaml.safe_load(f)
        klice = ("angle_a_rad", "angle_b_rad", "offset_x_a_mm", "offset_x_b_mm", "offset_z_a_mm", "offset_z_b_mm")
        if not isinstance(d, dict) or not all(k in d for k in klice):
            raise ChybaDat(f"Soubor '{cesta}' neobsahuje všechny požadované parametry.")
        kal = cls(strategie or LinearniRegrese())
        kal._uhel_a = float(d["angle_a_rad"])
        kal._uhel_b = float(d["angle_b_rad"])
        kal._offset_x_a = float(d["offset_x_a_mm"])
        kal._offset_x_b = float(d["offset_x_b_mm"])
        kal._offset_z_a = float(d["offset_z_a_mm"])
        kal._offset_z_b = float(d["offset_z_b_mm"])
        kal._posuv_x = kal._offset_x_b - kal._offset_x_a
        return kal

    def vykresleni(self, sady: list[tuple[str, Profil, Profil]], vitez: dict) -> None:
        """Vykreslí přehled profilů před a po kalibraci."""

        Vizualizer(self).vykresleni_figure(sady, vitez)


def _abs_cesta(cesta: str) -> str:
    """Převede relativní cestu na absolutní vzhledem k umístění skriptu."""

    if os.path.isabs(cesta):
        return cesta
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), cesta)


def nacteni_dat(cesta: str) -> tuple[Profil, Profil]:
    """Načte profily obou senzorů z .npy souboru a ověří jejich formát."""

    cesta = _abs_cesta(cesta)
    if not os.path.exists(cesta):
        raise ChybaDat(f"Datový soubor '{cesta}' nebyl nalezen.")
    try:
        raw = np.load(cesta, allow_pickle=True)
    except Exception as error:
        raise ChybaDat(f"Soubor '{cesta}' se nepodařilo načíst: {error}") from error

    if raw.ndim == 1 and raw.size == 1600:
        pulka = raw.size // 2
        x = np.arange(pulka) * 0.05
        za = raw[:pulka].astype(float)
        zb = raw[pulka:].astype(float)
        ma = np.isfinite(za) & (za > -1e7)
        mb = np.isfinite(zb) & (zb > -1e7)
        pa = Profil(x[ma], za[ma] * 1e-5, "Senzor A", len(za))
        pb = Profil(x[mb], zb[mb] * 1e-5, "Senzor B", len(zb))
    elif raw.ndim == 2 and raw.shape[1] == 4:
        pa = Profil(raw[:, 0], raw[:, 1], "Senzor A", raw.shape[0])
        pb = Profil(raw[:, 2], raw[:, 3], "Senzor B", raw.shape[0])
    else:
        raise ChybaDat(f"Nepodporovaný formát souboru '{cesta}': {raw.shape}")

    if len(pa) < 10 or len(pb) < 10:
        raise ChybaDat(f"Soubor '{cesta}' obsahuje příliš málo platných bodů (A={len(pa)}, B={len(pb)}).")
    return pa, pb


class VyhodnoceniKalibrace:
    """Porovnává regresní modely a vypisuje souhrn kalibrace."""

    @staticmethod
    def dostupne_modely() -> list[tuple[RegresniStrategie, bool]]:
        """Vrátí seznam dostupných regresních modelů včetně informaci o předzpracování."""

        return [
            (LinearniRegrese(), False),
            (LinearniRegrese(), True),
            (RansacRegrese(), False),
            (RansacRegrese(), True),
            (HuberRegrese(), False),
            (HuberRegrese(), True),
        ]

    @classmethod
    def porovnani_modelu(cls, kal: KalibratorProfilometru, rovna_a: Profil, rovna_b: Profil) -> list[dict]:
        """Otestuje dostupné modely na rovné části a vrátí jejich metriky."""

        vysledky = []
        for strat, preproc in cls.dostupne_modely():
            kal.nastaveni_strategie(strat)
            va, vb = kal.kalibrace_uhlu(rovna_a, rovna_b, preproc=preproc)
            vysledky.append({
                "strategie": strat,
                "nazev": strat.nazev_modelu,
                "preproc": preproc,
                "rmse": 0.5 * (va["rmse"] + vb["rmse"]),
                "mae": 0.5 * (va["mae"] + vb["mae"]),
                "r2": 0.5 * (va["r2"] + vb["r2"]),
            })
        return vysledky

    @staticmethod
    def nejlepsi_model(vysledky: list[dict]) -> dict:
        """Vybere model s nejnižším RMSE."""

        return min(vysledky, key=lambda v: v["rmse"])

    @staticmethod
    def linearita(kal: KalibratorProfilometru, rovna: tuple[Profil, Profil]) -> tuple[float, float]:
        """Spočítá směrodatnou odchylku výšky Z zkalibrované rovné tyče v µm."""

        ra, rb = kal.transformace(*rovna)
        return float(np.std(ra.z) * 1000.0), float(np.std(rb.z) * 1000.0)

    @staticmethod
    def print_modely(vysledky: list[dict], vitez: dict, kal: KalibratorProfilometru, linearita_um: tuple[float, float]) -> None:
        """Printne tabulku modelů, vítěze, linearitu a kalibrační parametry."""

        print("Porovnání regresních modelů (rovná kalibrační tyč):")
        print("┌────────────────────────┬───────────────┬────────────┬────────────┬───────────┐")
        print("│ Model                  │ Preprocessing │ RMSE [mm]  │ MAE [mm]   │ R²        │")
        print("├────────────────────────┼───────────────┼────────────┼────────────┼───────────┤")
        for v in vysledky:
            stav = "ANO" if v["preproc"] else "NE"
            print(f"│ {v['nazev']:<22} │ {stav:^13} │ {v['rmse']:10.7f} │ {v['mae']:10.7f} │ {v['r2']:9.7f} │")
        print("└────────────────────────┴───────────────┴────────────┴────────────┴───────────┘")

        stav = "s preprocessingem" if vitez["preproc"] else "bez preprocessingu"
        print(f"\nZvolený model: {vitez['nazev']} – {stav}")
        print(f"Linearita po kalibraci: σ_A = {linearita_um[0]:.1f} µm, σ_B = {linearita_um[1]:.1f} µm\n")
        print(
            f"Parametry kalibrace: α_A = {kal.uhel_a_deg:+.3f}°, α_B = {kal.uhel_b_deg:+.3f}°, "
            f"ΔX = {kal.posuv_x:+.3f} mm, ΔZ = {kal.posuv_z:+.3f} mm (kalibrace.yaml)"
        )


class Vizualizer:
    """Vykresluje 6 profilů (před/po kalibraci)."""

    BARVA_SENZOR_A = "#FFB700"
    BARVA_SENZOR_B = "#00BFFF"
    BARVA_Z_NULA = "k"
    VELIKOST_BODU = 1

    def __init__(self, kalibrator: KalibratorProfilometru):
        self._kalibrator = kalibrator

    def _plot_profil(self, ax, p: Profil, barva: str) -> None:
        """Plotne body a spojnici jednoho profilu."""

        if len(p) > 1:
            skoky = np.where(np.hypot(np.diff(p.x), np.diff(p.z)) > 0.35)[0] + 1
            ax.plot(np.insert(p.x, skoky, np.nan), np.insert(p.z, skoky, np.nan), "-", color=barva, lw=0.9, alpha=0.45)
        ax.scatter(p.x, p.z, s=self.VELIKOST_BODU, color=barva, label=p.nazev)

    @staticmethod
    def _max_okno(fig) -> None:
        """Maximalizuje okno."""
        manager = fig.canvas.manager
        if manager is None or not hasattr(manager, "window"):
            return
        try:
            manager.window.state("zoomed")
        except Exception:
            try:
                manager.window.showMaximized()
            except Exception:
                pass

    def vykresleni_figure(self, sady: list[tuple[str, Profil, Profil]], vitez: dict, maximalizovat: bool = True) -> None:
        """Zobrazí finální vizualizaci."""
        
        plt.rcParams.update({
            "toolbar": "none",
            "font.family": "serif",
            "mathtext.fontset": "cm",
            "axes.formatter.use_mathtext": True,
        })
        fig, axes = plt.subplots(2, 3, figsize=(15, 8))
        if fig.canvas.manager is not None:
            fig.canvas.manager.set_window_title("OOP Semestrální práce – Kalibrační program pro optický profilometr")

        fig.suptitle("Kalibrace optického profilometru", fontsize=13, y=0.96)
        souhrn_txt = f"Zvolený model: {vitez['nazev']}  |  RMSE = {vitez['rmse']:.6f} mm"
        fig.text(0.5, 0.92, souhrn_txt, ha="center", va="center", fontsize=9.2, color="#262B30")

        for col, (nazev, pa, pb) in enumerate(sady):
            dvojice_kal = self._kalibrator.transformace(pa, pb)
            for row, (dvojice, prefix) in enumerate([((pa, pb), "Před kalibrací"), (dvojice_kal, "Po kalibraci")]):
                ax = axes[row, col]
                self._plot_profil(ax, dvojice[0], self.BARVA_SENZOR_A)
                self._plot_profil(ax, dvojice[1], self.BARVA_SENZOR_B)
                if row == 1:
                    ax.axhline(0.0, color=self.BARVA_Z_NULA, linestyle=":", lw=1.0, label="Z = 0 mm")
                ax.set_title(f"{prefix}: {nazev}", fontsize=10)
                ax.set_xlabel("Osa X [mm]")
                ax.set_ylabel("Osa Z [mm]")
                ax.set_aspect("equal", adjustable="datalim")
                ax.grid(True, linestyle="--", alpha=0.4)
                ax.legend(loc="upper right", fontsize=8, markerscale=5)

        plt.tight_layout(rect=[0, 0, 1, 0.91])
        if maximalizovat:
            self._max_okno(fig)
        plt.show()


if __name__ == "__main__":
    try:
        sada = SadaMereni("data/rovna_cast.npy", "data/drazka.npy", "data/freza.npy")
        sada.print_body(x_min=0.5)

        kal = KalibratorProfilometru(LinearniRegrese())
        vysledky = VyhodnoceniKalibrace.porovnani_modelu(kal, *sada.rovna)
        vitez = VyhodnoceniKalibrace.nejlepsi_model(vysledky)

        kal.nastaveni_strategie(vitez["strategie"])
        kal.kalibrace_uhlu(*sada.rovna, preproc=vitez["preproc"])
        kal.kalibrace_posuvu(*sada.drazka, sirka_ref=10.0474)
        kal.ulozeni_kalibrace("kalibrace.yaml")

        linearita = VyhodnoceniKalibrace.linearita(kal, sada.rovna)
        VyhodnoceniKalibrace.print_modely(vysledky, vitez, kal, linearita)

        kal_z_yamlu = KalibratorProfilometru.z_yamlu("kalibrace.yaml")
        kal_z_yamlu.vykresleni(sada.do_seznamu(), vitez)
    except ChybaDat as err:
        print(f"Chyba při načítání dat: {err}")