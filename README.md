# Kalibrační program pro optický profilometr

Tématem semestrální práce je návrh programu pro kalibraci optického profilometru, který se skládá ze dvou senzorů, z nichž je každý obecně natočen k profilu.

## Architektura (viz docstringy)

* **`Profil`** – obsahuje souřadnice `X` a `Z` jednoho senzoru a zajišťuje předzpracování, otočení a posunutí bodů.
* **`RegresniStrategie` (`LinearRegression (OLS)`, `RANSACRegressor`, `HuberRegressor`)** – základní třída regrese a tři konkrétní regresní modely, které prokládají naměřené body přímkou (pro určení směrnic) a vrací stanovené metriky.
* **`SadaMereni`** – vypíše přehled datových sad před předzpracováním a po něm.
* **`KalibratorProfilometru`** – určuje úhly natočení snímacích hlav, posuvy v osách `X` a `Z`, transformuje profily a zajišťuje ukládání/načítání parametrů do/z `kalibrace.yaml`.
* **`VyhodnoceniKalibrace`** – porovná všechny použité modely, vybere vítěze, vypočítá metriky a vypíše souhrn modelů a některé parametry kalibrace.
* **`Vizualizer`** – zobrazí grafické porovnání profilů rovné části tyče (úhly), drážky (posuvy) a frézy (test).
- **`ChybaDat`** – vlastní exception pro případ chybějícího nebo neplatného souboru.

## Struktura projektu

```text
profilometr-kalibrace/
├── data/
│   ├── rovna_cast.npy
│   ├── drazka.npy
│   └── freza.npy
├── .gitignore
├── main.py
├── README.md
└── requirements.txt
```