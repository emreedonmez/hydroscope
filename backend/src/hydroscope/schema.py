from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data"
ARTIFACTS = ROOT / "artifacts"
BENCHMARKS = ROOT / "benchmarks"
SEED = 447
ROWS = 2205
SECONDS = 60
GROUPS = {
    "pressure": ("PS1", "PS2", "PS3", "PS4", "PS5", "PS6"),
    "flow_power": ("FS1", "FS2", "EPS1"),
    "temperature": ("TS1", "TS2", "TS3", "TS4"),
    "vibration": ("VS1",),
}
BITS = {name: 1 << index for index, name in enumerate(GROUPS)}
COSTS = {"pressure": 3, "flow_power": 2, "temperature": 2, "vibration": 1}
CHANNELS = {
    **dict.fromkeys(GROUPS["pressure"], (100, "bar")),
    "FS1": (10, "L/min"),
    "FS2": (10, "L/min"),
    "EPS1": (100, "W"),
    **dict.fromkeys(GROUPS["temperature"], (1, "°C")),
    "VS1": (1, "mm/s"),
}
DERIVED = {"CE": (1, "%"), "CP": (1, "kW"), "SE": (1, "%")}
TARGETS = {
    "cooler": (3, 20, 100),
    "valve": (73, 80, 90, 100),
    "pump": (0, 1, 2),
    "accumulator": (90, 100, 115, 130),
}
CONDITIONS = {
    "cooler": {3: "Near failure", 20: "Reduced efficiency", 100: "Full efficiency"},
    "valve": {73: "Near failure", 80: "Severe lag", 90: "Small lag", 100: "Optimal switching"},
    "pump": {0: "No leakage", 1: "Weak leakage", 2: "Severe leakage"},
    "accumulator": {
        90: "Near failure",
        100: "Severely reduced",
        115: "Slightly reduced",
        130: "Optimal pressure",
    },
}
SEVERE = {"cooler": 3, "valve": 73, "pump": 2, "accumulator": 90}
NORMAL = {"cooler": 100, "valve": 100, "pump": 0, "accumulator": 130}
