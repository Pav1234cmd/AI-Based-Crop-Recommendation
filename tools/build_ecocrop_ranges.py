"""Build data/knowledge_base/ecocrop_ranges.json from the FAO EcoCrop parameters (as redistributed in the R package
'Recocrop', file inst/parameters/ecocrop.rds, 1710 taxa). Needs `pip install pyreadr` and the .rds file:

    curl -L -o ecocrop.rds https://raw.githubusercontent.com/cropmodels/Recocrop/master/inst/parameters/ecocrop.rds
    python tools/build_ecocrop_ranges.py ecocrop.rds

Only the numeric ranges for the project's 22 crops are kept. The Recocrop documentation itself warns that these
parameters are expert opinion and not necessarily optimal. Original source: FAO ECOCROP database (discontinued ~2015,
now hosted in FAO GAEZ: https://gaez.fao.org/pages/ecocrop); Recocrop package is GPL (>= 3) - check reuse terms for your submission.
"""
import json
import sys
from pathlib import Path

import pandas as pd
import pyreadr

# crop -> (scientific-name fragment, why this entry)
MAPPING = {
    "rice": ("Oryza sativa L. s. indica", "indica paddy rice (NAME 'Rice, paddy (Indica)')"),
    "maize": ("Zea mays L. s. mays", "maize"), "chickpea": ("Cicer arietinum", "chickpea"), "kidneybeans": ("Phaseolus vulgaris", "common bean"),
    "pigeonpeas": ("Cajanus cajan", "pigeon pea"), "mothbeans": ("Vigna aconitifolia", "moth bean"), "mungbean": ("Vigna radiata", "mung bean"),
    "blackgram": ("Vigna mungo", "urd bean = black gram"), "lentil": ("Lens culinaris", "lentil"), "pomegranate": ("Punica granatum", "pomegranate"),
    "banana": ("Musa acuminata Colla", "banana (M. acuminata)"), "mango": ("Mangifera indica", "mango"), "grapes": ("Vitis vinifera", "European grape"),
    "watermelon": ("Citrullus lanatus", "watermelon"), "muskmelon": ("Cucumis melo", "musk melon"), "apple": ("Malus domestica", "apple"),
    "orange": ("Citrus sinensis", "sweet orange"), "papaya": ("Carica papaya", "papaya"), "coconut": ("Cocos nucifera", "coconut"),
    "cotton": ("Gossypium hirsutum", "American upland cotton"), "jute": ("Corchorus capsularis", "white jute (C. olitorius not used)"),
    "coffee": ("Coffea arabica", "arabica (robusta, C. canephora, has different ranges)"),
}
FIELDS = {"temperature_c": ("TMIN", "TOPMN", "TOPMX", "TMAX"), "annual_rainfall_mm": ("RMIN", "ROPMN", "ROPMX", "RMAX"), "ph": ("PHMIN", "PHOPMN", "PHOPMX", "PHMAX")}


def load(path) -> pd.DataFrame:
    return list(pyreadr.read_r(str(path)).values())[0]


def build(df: pd.DataFrame) -> dict:
    crops = {}
    for crop, (frag, note) in MAPPING.items():
        m = df[df.SCIENTNAME.str.contains(frag, regex=False, na=False)]
        if crop == "rice":                                   # EcoCrop has paddy AND upland indica rice: use paddy (the usual Indian system)
            m = m[m.NAME.str.contains("paddy", case=False, na=False)]
        if len(m) != 1:
            raise SystemExit(f"{crop}: expected exactly 1 EcoCrop row for '{frag}', found {len(m)}: {list(m.NAME)}")
        r = m.iloc[0]
        entry = {"ecocrop_name": str(r["NAME"]).strip(), "scientific_name": str(r["SCIENTNAME"]).strip(), "mapping_note": note,
                 "growing_days": {"min": float(r["GMIN"]), "max": float(r["GMAX"])}}
        for key, cols in FIELDS.items():
            mn, opmn, opmx, mx = (float(r[c]) for c in cols)
            entry[key] = {"abs_min": mn, "opt_min": opmn, "opt_max": opmx, "abs_max": mx}
        crops[crop] = entry
    return crops


if __name__ == "__main__":
    src = Path(sys.argv[1] if len(sys.argv) > 1 else "ecocrop.rds")
    crops = build(load(src))
    out = {"_meta": {
        "label": "INDEPENDENT REFERENCE RANGES (FAO EcoCrop) - used only to cross-check, never to train",
        "source": "FAO ECOCROP database via the R package Recocrop (cropmodels/Recocrop, inst/parameters/ecocrop.rds, 1710 taxa)",
        "caveats": ["Recocrop's documentation states: 'These parameters are expert opinion and not necessarily optimal.'",
                    "Temperatures are average growing temperatures (deg C); rainfall is ANNUAL total (mm); pH is soil pH in water.",
                    "One EcoCrop entry per crop was chosen (see mapping_note); other varieties/species of the same crop have different ranges.",
                    "Ranges: abs_min..abs_max = survivable/possible; opt_min..opt_max = optimal.",
                    "growing_days = length of the growing cycle (GMIN..GMAX) from EcoCrop; perennial crops list very long cycles."],
        "licence_note": "EcoCrop is FAO data; the Recocrop package is GPL (>= 3). Confirm reuse terms before publishing."},
        "crops": crops}
    dest = Path(__file__).resolve().parent.parent / "data" / "knowledge_base" / "ecocrop_ranges.json"
    dest.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("wrote", dest, "with", len(crops), "crops")
