import cv2
import os
import numpy as np
import time
import math
from datetime import datetime
from contextlib import contextmanager
from collections import defaultdict
from typing import Literal, TypedDict, List, Tuple

# ============================================================
# Output size (keep from your polygon script)
# ============================================================
WIDTH = 8000
HEIGHT = 4000
REF_LEN = (WIDTH + HEIGHT) / 2.0

OUTPUT_DIR = "outputs"

_TIMINGS = defaultdict(float)

cv2.setUseOptimized(True)
try:
    cv2.setNumThreads(os.cpu_count() or 0)
except Exception:
    pass

# print(cv2.getBuildInformation())
# print("OpenCV threads:", cv2.getNumThreads())
# print("OpenCV optimized:", cv2.useOptimized())

# ============================================================
# Polygon generator params (yours)
# ============================================================
SEA_LEVEL = 0.50          # final threshold; 0.50 matches SDF base nicely

LAND_TYPE: Literal["pangea", "continents"] = "continents"
NUM_SHAPES = 30
NUM_CONTINENTS = 4 # For continents
CONTINENT_NUM_SHAPES_MIN = 2
CONTINENT_NUM_SHAPES_MAX = 20
CONTINENT_SEPARATION_PX = 0 # Force continent separation

RANDOM_SEED = None  # set to an int for repeatable results

MAX_TRIES = 1000
MIN_INTERSECT_RATIO = 0.10 # How much placed polygons must overlap with existing polygons, Lower = more fractally
MAX_OVERLAP_RATIO = 0.25 # How much placed polygons must not overlap with existing polygons, Lower = more fractally
EDGE_BUFFER_FRAC = 0.005          # was 100px on 1000x1000 => 0.10 * REF_LEN
START_SHAPE_SIZE_FRAC_MIN = 0.05   # e.g. 0.04..0.10
START_SHAPE_SIZE_FRAC_MAX = 0.2   # e.g. 0.12..0.25
SHAPE_SIZE_FRAC_MIN = 0.01       # NEW: min shape size as fraction of REF_LEN
SHAPE_SIZE_FRAC_MAX = 0.2       # NEW: max shape size as fraction of REF_LEN

# -----------------------------
# Lakes mask generation
# -----------------------------
NUM_LAKES = 5 # These are really more like inland-seas
LAKE_SIZE_FRAC_MIN = 0.001     # lake shape min size relative to REF_LEN
LAKE_SIZE_FRAC_MAX = 0.060     # lake shape max size relative to REF_LEN
LAKES_MAX_INTERSECT_RATIO = 0.25 # How much placed lake polygons must not overlap with existing lakes/oceans
# 0..1 : max fraction of a lake polygon allowed to be "invalid":
# invalid = (outside base land) + (overlap existing lakes)
LAKE_MAX_TRIES = 1500          # retries per lake

# -----------------------------
# Large Islands (offshore) mask generation
# -----------------------------
NUM_LARGE_ISLANDS = 10

LARGE_ISLAND_SIZE_FRAC_MIN = 0.01
LARGE_ISLAND_SIZE_FRAC_MAX = 0.3

# "Near a base polygon" = distance from base land in pixels must be within [min, max]
# Set MIN to 0.0 if you allow touching the coast but no overlap.
LARGE_ISLAND_MIN_DIST_FRAC = 0.02   # e.g. 0.01 * REF_LEN
LARGE_ISLAND_MAX_DIST_FRAC = 0.12   # e.g. 0.08 * REF_LEN

LARGE_ISLAND_MAX_TRIES = 2000

# -----------------------------
# Mountains mask generation
# -----------------------------
NUM_MOUNTAINS = 100
MOUNTAIN_SIZE_WIDTH_FRAC_MIN = 0.02
MOUNTAIN_SIZE_WIDTH_FRAC_MAX = 0.20
MOUNTAIN_SIZE_HEIGHT_FRAC_MIN = 0.002
MOUNTAIN_SIZE_HEIGHT_FRAC_MAX = 0.02

MOUNTAIN_MIN_INTERSECT_RATIO = 0.5
# fraction of mountain polygon that must be valid land (inside land_minus_lakes)
MOUNTAIN_MAX_OVERLAP_RATIO = 0.25   # if overlap with existing mountains > 0.25 of cand area -> reject
MOUNTAIN_MAX_TRIES = 1500

# -----------------------------
# Mountains noise tuning
# -----------------------------
MOUNTAIN_STRENGTH = 1.0          # overall multiplier on mountain contribution
MOUNTAIN_HEIGHT_SCALE = 0.7     # how much mountains can lift land height (0..1ish)

MOUNTAIN_NOISE_SCALE = 2.0       # >1 => larger/coarser ridges, <1 => finer
MOUNTAIN_NOISE_BASE_SIGMA_FRAC = 0.05
MOUNTAIN_NOISE_OCTAVES = 5
MOUNTAIN_NOISE_PERSISTENCE = 0.55

MOUNTAIN_CARVE_STRENGTH = 0.5     # how hard the fine noise subtracts from ranges
MOUNTAIN_CARVE_THRESHOLD = 0.60    # 0..1; only carve where fine ridges are strong (passes)
MOUNTAIN_CARVE_SOFTNESS = 0.3     # 0..1; softness around threshold (0 = hard cutoff)

MOUNTAIN_FINE_NOISE_SCALE = 1.0   # <1 => finer features than main mask (try 0.2..0.6)
MOUNTAIN_FINE_NOISE_BASE_SIGMA_FRAC = 0.01
MOUNTAIN_FINE_NOISE_OCTAVES = 4
MOUNTAIN_FINE_NOISE_PERSISTENCE = 0.60

MOUNTAIN_MASK_FEATHER_FRAC = 0.02
# softens edges of mountain polygons (as fraction of REF_LEN)

# -----------------------------
# Rivers (simple downhill walk)
# -----------------------------
NUM_RIVERS = 400

RIVER_STOP_LEVEL = 0.49     # stop when next lowest <= this
RIVER_MAX_CHORD_FRAC_OF_REF = 0.05   # e.g. 0.45 * REF_LEN
RIVER_START_PAIR_MAX_TRIES = 4000
RIVER_START_MIN_HEIGHT = 0.60    # try to start above this (fallback to any land)
RIVER_THICKNESS_START = 1        # pixels
RIVER_THICKNESS_GROW = 0.01         # thickness += this every step
RIVER_MIN_DROP_EPS = 1e-4        # avoid stuck loops on perfectly flat areas

# --- Curved rivers (Bezier) ---
RIVER_BEZIER_HANDLE_FRAC = 0.35    # size of tangent handle relative to segment length (P0->P1)
RIVER_CTRL_T_MIN = 0.25            # control point projection along chord (0..1)
RIVER_CTRL_T_MAX = 0.75

# Lateral offset magnitude range (relative to segment length).
# 0.02 => almost straight, 1.50 => can bend into big horseshoe-like arcs.
RIVER_CURVE_OFFSET_MIN = 0.02
RIVER_CURVE_OFFSET_MAX = 1.50

RIVER_BEZIER_SAMPLES_PER_PX = 0.10  # sampling density; larger => smoother but slower
RIVER_BEZIER_SAMPLES_MIN = 12
RIVER_BEZIER_SAMPLES_MAX = 200

# --- River joining / merging ---
RIVER_JOIN_MIN_DIST_PX = 3   # ignore river pixels closer than this (avoid "joining" at current origin)
RIVER_JOIN_USE_STRAIGHT_LINE = True

# --- "Guided" curved rivers (simple) ---
RIVER_KNOT_SPACING_FRAC_OF_WIDTH = 0.02   # every 2% of map width
RIVER_GUIDE_WIDTH_FRAC = 0.0025           # perpendicular half-width as frac of REF_LEN (TUNE THIS)
RIVER_KNOT_ALONG_JITTER_FRAC = 0.35       # 0..1 of spacing; along-chord jitter
RIVER_KNOT_FADE_TO_ZERO_AT_ENDS = True    # keeps endpoints stable
RIVER_BEZIER_HANDLE_FRAC_SIMPLE = 0.35    # handle length as fraction of each segment
RIVER_CTRL_OFFSET_FROM_GUIDE_MIN = 0.35   # control offset range as fraction of guide width
RIVER_CTRL_OFFSET_FROM_GUIDE_MAX = 1.50   # >1 allows horseshoes if guide width is large

RIVER_ENDPOINT_EXTEND_PX = 4   # try 4..16
RIVER_ENDPOINT_FORCE_SOLID = True  # use LINE_8 for the tiny cap

# --- River feather / bank shaping ---
RIVER_FEATHER_ENABLE = True

# radius of the feather in pixels (as fraction of REF_LEN)
RIVER_FEATHER_SIGMA_FRAC = 0.005     # try 0.002..0.010
RIVER_FEATHER_SIGMA_PX = float(RIVER_FEATHER_SIGMA_FRAC * REF_LEN)

# how strongly banks are pulled down toward the river level
# 0 = no effect, 1 = full blend to river level wherever feather weight is 1
RIVER_FEATHER_STRENGTH = 0.95        # try 0.3..1.0

# shape of the falloff (higher = tighter to river; lower = broader/softer)
RIVER_FEATHER_GAMMA = 9            # try 1.0..3.0

# ============================================================
# Coast / archipelago tuning (ported + simplified from script 2)
# ============================================================
SDF_SCALE_FRAC = 0.40          # px -> how quickly land rises inland from the shore
                          # smaller => steeper inland, thinner continental shelf
                          # larger  => gentler slope, broader shelves

# Coastline detail controls
COAST_WIDTH_FRAC = 0.10 # Coasts can stretch more inland or into the sea
COAST_STRENGTH = 0.10 # Larger = Coasts are more holey and islandy, more seperation
COAST_NOISE_SCALE = 10.0 # Larger = Coasts are smoother, less violent 
COAST_NOISE_BASE_SIGMA_FRAC = 0.005
COAST_NOISE_OCTAVES = 5
COAST_NOISE_PERSISTENCE = 0.55

# Archipelagos (offshore islands)
ARCH_WIDTH_FRAC = 0.3         # px offshore band width for islands
ARCH_STRENGTH = 0.15      # island “lift” strength (try 0.02..0.12)

ISLAND_NOISE_SCALE = 2.0     # >1 => larger islands (coarser noise), <1 => finer islands
ISLAND_NOISE_OCTAVES = 5     # optional: decouple island octaves from global OCTAVES
ISLAND_NOISE_PERSISTENCE = 0.60
ISLAND_NOISE_BASE_SIGMA_FRAC = 0.007  # this is your prior 6.0; scale multiplies it

# Noise stack controls (fractal-ish blur noise)
OCTAVES = 6
PERSISTENCE = 0.55
LACUNARITY = 2.0

# Spatial roughness control (modulates where coasts/archipelagos get stronger)
ROUGHNESS_SIGMA_FRAC = 0.05
ROUGHNESS_GAMMA = 1.15
ROUGHNESS_MAX = 1   # 0..1 ; lower = less extreme coasts/islands in "rough" areas
ROUGHNESS_MIN = 0.30

RIVER_GUIDE_HALF_WIDTH_PX = float(RIVER_GUIDE_WIDTH_FRAC * REF_LEN)
RIVER_KNOT_SPACING_PX = float(RIVER_KNOT_SPACING_FRAC_OF_WIDTH * WIDTH)  # uses map width explicitly

# ============================================================
# Ocean relief (trenches + seamounts) — underwater only
# ============================================================
OCEAN_RELIEF_ENABLE = True

# Overall intensity in height units (typical: 0.01 .. 0.10)
OCEAN_RELIEF_STRENGTH = 0.2

# Split between negative and positive relief (multipliers)
OCEAN_TRENCH_STRENGTH = 2     # >1 = deeper trenches
OCEAN_SEAMOUNT_STRENGTH = 0.1   # >1 = taller seamounts (still clamped under SEA_LEVEL)

# Noise controls (same “style” knobs you use elsewhere)
OCEAN_NOISE_SCALE = 2
OCEAN_NOISE_BASE_SIGMA_FRAC = 0.3
OCEAN_NOISE_OCTAVES = 5
OCEAN_NOISE_PERSISTENCE = 0.55

# Secondary finer detail on the seafloor
OCEAN_FINE_SCALE = 1
OCEAN_FINE_BASE_SIGMA_FRAC = 0.2
OCEAN_FINE_OCTAVES = 4
OCEAN_FINE_PERSISTENCE = 0.55
OCEAN_FINE_STRENGTH = 0.25  # fraction of OCEAN_RELIEF_STRENGTH

# Depth fade: relief starts after some depth, reaches full at deeper water.
# These are expressed as "depth fraction" of [0..SEA_LEVEL], i.e.
# depth01 = (SEA_LEVEL - hm) / SEA_LEVEL
OCEAN_RELIEF_DEPTH_START = 0.001   # relief begins after ~5% of max ocean depth
OCEAN_RELIEF_DEPTH_FULL  = 0.05   # full relief after ~35% depth
OCEAN_RELIEF_DEPTH_GAMMA = 1.5    # >1 makes deep-only features rarer/punchier

# Feature shaping
OCEAN_RIDGE_POWER = 10           # ridged mask shaping
OCEAN_TRENCH_POWER = 5          # trench mask shaping

# Safety: keep ocean strictly under sea level
OCEAN_SURFACE_EPS = 1e-4

# ============================================================
# Final detail / micro-relief tuning (post-pass)
# ============================================================
DETAIL_ENABLE = True

DETAIL_STRENGTH = 0.035          # typical: 0.01..0.06 (height units)
DETAIL_NOISE_SCALE = 0.8         # <1 finer, >1 coarser (like your other scales)
DETAIL_NOISE_BASE_SIGMA_FRAC = 0.003   # base blur size as frac of REF_LEN (frequency control)
DETAIL_NOISE_OCTAVES = 4
DETAIL_NOISE_PERSISTENCE = 0.55

# Spatial variability (like roughness)
DETAIL_VAR_SIGMA_FRAC = 0.06     # how large regions of stronger/weaker detail are
DETAIL_VAR_GAMMA = 1.2           # >1 makes strong regions rarer / punchier
DETAIL_VAR_MIN = 0.25            # minimum detail multiplier anywhere
DETAIL_VAR_MAX = 1.00            # maximum detail multiplier anywhere

# Protect coastline: reduce detail near sea level to preserve shape
DETAIL_SHORE_GUARD = True
DETAIL_SHORE_CENTER = SEA_LEVEL  # around sea level
DETAIL_SHORE_WIDTH = 0.06        # bigger = wider protected band around sea level
DETAIL_SHORE_MIN_MULT = 0.15     # still allow some detail right at shoreline (0..1)

# ============================================================
# Visualization
# ============================================================
WINDOW_NAME = "Polygons + Tunable Coasts/Archipelagos (press any key)"
BACKGROUND_COLOR = (20, 20, 20)  # BGR
# (colorize() will override this anyway; kept for reference)

# ============================================================
# Terrain band thresholds for stepped coloring
# ============================================================
SHORE_LEVEL = 0.50075
GRASS_LEVEL = 0.70

TERRAIN_BANDS = [
    ("sea",      0.00,       SEA_LEVEL,   13, "336692", "8CB7DC"),
    ("shore",    SEA_LEVEL,  SHORE_LEVEL, 1, "E6DAA6", "E6DAA6"),
    ("grass",    SHORE_LEVEL, GRASS_LEVEL, 15, "B4DA5B", "5D791E"),
    ("mountain", GRASS_LEVEL, 1.00,        9, "5C5846", "F5F4EF"),
]

# Darker color scheme (from google maps)
# TERRAIN_BANDS = [
#     ("sea",      0.00,       SEA_LEVEL,   13, "374579", "7493DE"),
#     ("shore",    SEA_LEVEL,  SHORE_LEVEL, 1, "FFE8CA", "FFE8CA"),
#     ("grass",    SHORE_LEVEL, GRASS_LEVEL, 15, "8A9E76", "536C58"),
#     ("mountain", GRASS_LEVEL, 1.00,        9, "5C5846", "F5F4EF"),
# ]

TEMP_TUNDRA_MAX   = 0.05
TEMP_TAIGA_MAX = 0.15
TEMP_PLAINS_MIN = 0.33
TEMP_DESERT_MIN = 0.48

BIOME_BANDS = [
    # (name, t_lo_inclusive, t_hi_exclusive, low_hex, high_hex)
    ("tundra",    0.00,            TEMP_TUNDRA_MAX, "CCB1A5", "91827B"),
    ("taiga",     TEMP_TUNDRA_MAX, TEMP_TAIGA_MAX,  "9EC17C", "697F54"),
    ("grassland", TEMP_TAIGA_MAX,  TEMP_PLAINS_MIN, None,     None),  # uses grass band's colors
    ("plains",    TEMP_PLAINS_MIN, TEMP_DESERT_MIN, "D6D85D", "87874E"),
    ("desert",    TEMP_DESERT_MIN, 1.000001,        "E6DAA6", "A59F87"),
]

BIOME_MOUNTAIN_COLORS = {
    "desert":    ("9E9781", "7F7D76"),
    "plains":    ("7C7C48", "60604B"),
    "grassland": ("577219", "ADB796"),
    "taiga":     ("647751", "E3EADC"),
    "tundra":    ("897B75", "EFE5E1"),
}

# Darker color scheme (from google maps)
# BIOME_BANDS = [
#     # (name, t_lo_inclusive, t_hi_exclusive, low_hex, high_hex)
#     ("tundra",    0.00,            TEMP_TUNDRA_MAX, "6D756A", "5D615F"),
#     ("taiga",     TEMP_TUNDRA_MAX, TEMP_TAIGA_MAX,  "597559", "49664C"),
#     ("grassland", TEMP_TAIGA_MAX,  TEMP_PLAINS_MIN, None,     None),  # uses grass band's colors
#     ("plains",    TEMP_PLAINS_MIN, TEMP_DESERT_MIN, "998F8A", "91928D"),
#     ("desert",    TEMP_DESERT_MIN, 1.000001,        "FFE8CA", "A7A28B"),
# ]

# ============================================================
# Biome / Temperature mask tuning
# ============================================================

# Temperature noise (same “style” knobs as your other noise stacks)
TEMP_NOISE_SCALE = 1.2
TEMP_NOISE_BASE_SIGMA_FRAC = 0.2
TEMP_NOISE_OCTAVES = 5
TEMP_NOISE_PERSISTENCE = 0.55

# Equator gradient shaping (distance-from-equator influence)
# strength: 0 => no lat effect, 1 => full lat effect (poles go to ~0)
# steepness: >1 => sharper falloff away from equator, <1 => flatter
EQUATOR_GRADIENT_STRENGTH = 1
EQUATOR_GRADIENT_STEEPNESS = 2

TEMP_HEIGHT_LAND_ONLY = True

# Typical useful range: 0.02 .. 0.20 (keep small; this is strong quickly)
TEMP_HEIGHT_OFFSET = 0.15 # Typical useful range: 0.02 .. 0.20 (keep small; this is strong quickly)
TEMP_HEIGHT_EXPONENT = 1.0 # 1.0 = linear, >1 makes only high peaks much colder, <1 cools mid-elevations more

# Middle of your grassland band (tundra_max..plains_min)
GRASS_TEMP_TARGET = 0.20

# How far inland the coastal moderation reaches (in pixels)
COAST_TEMP_BAND_FRAC = 0.06   # try 0.03..0.12
COAST_TEMP_BAND_PX = float(COAST_TEMP_BAND_FRAC * REF_LEN)

# How strong the moderation is (0..1 is typical)
COAST_TEMP_STRENGTH = 0.5    # try 0.4..1.0

# Restrict effect to low elevations only (prevents affecting mountains)
COAST_TEMP_LOWLAND_BAND = 0.20  # in elev01 units; lowest 20% of land above sea
COAST_TEMP_LOWLAND_EXP  = 1.5   # >1 concentrates closer to shore/lowlands

# ------------------------------------------------------------
# Underwater temperature modulation (bathymetry -> temp)
# ------------------------------------------------------------
TEMP_DEPTH_ENABLE = True

# Strength of depth-driven temp shift (typical small numbers)
# Positive => deeper water gets colder
TEMP_DEPTH_STRENGTH = 0.04     # try 0.01 .. 0.08

# Curve shaping: >1 concentrates effect in deeper water; <1 spreads into shallow shelves
TEMP_DEPTH_EXPONENT = 1.6      # try 1.0 .. 3.0

# Optional: fade out near shoreline so shelves don't instantly freeze
TEMP_DEPTH_FADE_START = 0.05   # depth01 where effect starts (0=shore)
TEMP_DEPTH_FADE_FULL  = 0.30   # depth01 where effect reaches full strength
TEMP_DEPTH_FADE_GAMMA = 1.5

# ============================================================
# Wetlands
# ============================================================
WETLANDS_ENABLE = True

# Lake detection for wetlands: water components under sea level with area < this
WETLANDS_LAKE_MAX_AREA_PX = 5_000

# Wetlands constraints
WETLANDS_MAX_HEIGHT = 0.51          # wetlands not above this height (absolute 0..1)
WETLANDS_MIN_TEMP = TEMP_TUNDRA_MAX # wetlands must be hotter than tundra

# Freshwater proximity -> wetlands suitability
WETLANDS_FRESHWATER_BAND_FRAC = 0.005   # decay length as fraction of REF_LEN
WETLANDS_FRESHWATER_BAND_PX = float(WETLANDS_FRESHWATER_BAND_FRAC * REF_LEN)
WETLANDS_FRESHWATER_GAMMA = 1.4         # >1 concentrates wetlands closer to freshwater

# Noise placement (tunable)
WETLANDS_NOISE_SCALE = 1
WETLANDS_NOISE_BASE_SIGMA_FRAC = 0.005
WETLANDS_NOISE_OCTAVES = 4
WETLANDS_NOISE_PERSISTENCE = 0.55
WETLANDS_NOISE_THRESHOLD = 0.5         # higher => fewer wetlands
WETLANDS_NOISE_STRENGTH = 1.0           # 0=no randomness, 1=full noise gating

WETLANDS_REGION_BASE_SIGMA_FRAC = 0.15     # try 0.06 .. 0.25
WETLANDS_REGION_NOISE_SCALE = 1.0          # keep ~1 for macro
WETLANDS_REGION_OCTAVES = 3                # low octaves => smoother continents of “allowed”
WETLANDS_REGION_PERSISTENCE = 0.55

# Threshold: higher => fewer regions
WETLANDS_REGION_THRESHOLD = 0.30           # try 0.50 .. 0.70

# Strength: 0 = no regional effect, 1 = hard mask by region
WETLANDS_REGION_STRENGTH = 1.0

# Optional: soften region edges so it fades instead of hard cutoff
WETLANDS_REGION_SOFTNESS = 0.0            # 0 = hard; try 0.10..0.30

# Wetlands palette (within grass band)
WETLANDS_COLOR_LOW  = "78AF75"
WETLANDS_COLOR_HIGH = "78AF75"

WETLANDS_NOISE_BASE_SIGMA = float(WETLANDS_NOISE_BASE_SIGMA_FRAC * REF_LEN)
WETLANDS_REGION_BASE_SIGMA = float(WETLANDS_REGION_BASE_SIGMA_FRAC * REF_LEN)

# ============================================================
# Ice (new mask, wetlands-style)
# ============================================================
ICE_ENABLE = True

# Ice only in cold regions
ICE_TEMP_MAX = 0.01

# Ice noise controls (separate from wetlands/temp)
ICE_NOISE_SCALE = 1.0
ICE_NOISE_BASE_SIGMA_FRAC = 0.02
ICE_NOISE_OCTAVES = 5
ICE_NOISE_PERSISTENCE = 0.55

# Noise gating like wetlands
ICE_NOISE_THRESHOLD = 0.50      # higher => less ice
ICE_NOISE_STRENGTH  = 1.00      # 0=no randomness, 1=full noise gating

# Height/depth influence:
ICE_DEEP_BAND = 0.5
ICE_DEEP_EXP  = 1.0

ICE_NOISE_BASE_SIGMA = float(ICE_NOISE_BASE_SIGMA_FRAC * REF_LEN)

# ============================================================
# Forests
# ============================================================
FORESTS_ENABLE = True

# Hard constraints
FOREST_MIN_HEIGHT = SEA_LEVEL     # cannot be <= sea level
FOREST_MAX_HEIGHT = 0.90          # cannot be above this

# Biome exclusions (using your biome ids: tundra=1, desert=4)
FOREST_EXCLUDE_TUNDRA_ID = 1
FOREST_EXCLUDE_DESERT_ID = 4

# --- Distance-based thinning ---
# How far thinning reaches (fractions of REF_LEN)
FOREST_EDGE_THIN_FORBIDDEN_BAND_FRAC = 0.03   # near tundra/desert boundary
FOREST_EDGE_THIN_WATER_BAND_FRAC     = 0.02   # near sea/lakes
FOREST_EDGE_THIN_PEAK_BAND_FRAC      = 0.02   # near high peaks

FOREST_EDGE_THIN_FORBIDDEN_GAMMA = 1.5
FOREST_EDGE_THIN_WATER_GAMMA     = 1.3
FOREST_EDGE_THIN_PEAK_GAMMA      = 1.8

# Peaks definition: treat very high land as "peak region" for thinning
FOREST_PEAK_START = 0.80   # begin thinning above this
FOREST_PEAK_FULL  = 0.95   # full thin by this (also your max height cap)

# --- Macro clustering noise (big forests) ---
FOREST_MACRO_NOISE_SCALE = 1.0
FOREST_MACRO_BASE_SIGMA_FRAC = 0.10     # big blobs; try 0.06..0.20
FOREST_MACRO_OCTAVES = 3
FOREST_MACRO_PERSISTENCE = 0.55
FOREST_MACRO_THRESHOLD = 0.55           # higher => fewer big clusters
FOREST_MACRO_SOFTNESS  = 0.15           # soften edges of regions
FOREST_MACRO_STRENGTH  = 1.0            # 0=no macro gating, 1=full

# --- Micro noise (subclusters inside forests) ---
FOREST_MICRO_NOISE_SCALE = 1.0
FOREST_MICRO_BASE_SIGMA_FRAC = 0.008    # smaller => more detail; try 0.004..0.015
FOREST_MICRO_OCTAVES = 4
FOREST_MICRO_PERSISTENCE = 0.55
FOREST_MICRO_THRESHOLD = 0.50
FOREST_MICRO_SOFTNESS  = 0.08
FOREST_MICRO_STRENGTH  = 1.0

# Cleanup
FOREST_MACRO_BASE_SIGMA = float(FOREST_MACRO_BASE_SIGMA_FRAC * REF_LEN)
FOREST_MICRO_BASE_SIGMA = float(FOREST_MICRO_BASE_SIGMA_FRAC * REF_LEN)

FOREST_EDGE_THIN_FORBIDDEN_BAND_PX = float(FOREST_EDGE_THIN_FORBIDDEN_BAND_FRAC * REF_LEN)
FOREST_EDGE_THIN_WATER_BAND_PX     = float(FOREST_EDGE_THIN_WATER_BAND_FRAC * REF_LEN)
FOREST_EDGE_THIN_PEAK_BAND_PX      = float(FOREST_EDGE_THIN_PEAK_BAND_FRAC * REF_LEN)

# Forest color
FOREST_COLOR_HEX = "5A6B34"

# ============================================================
# Derived pixel values (use these everywhere in code)
# ============================================================
EDGE_BUFFER_PX = int(round(EDGE_BUFFER_FRAC * REF_LEN))

WRAP_PAD_X = WIDTH // 2

START_SHAPE_SIZE_MIN_PX = float(START_SHAPE_SIZE_FRAC_MIN * REF_LEN)
START_SHAPE_SIZE_MAX_PX = float(START_SHAPE_SIZE_FRAC_MAX * REF_LEN)
START_MAX_RADIUS_PX = 0.5 * math.hypot(START_SHAPE_SIZE_MAX_PX, START_SHAPE_SIZE_MAX_PX)

SHAPE_SIZE_MIN_PX = float(SHAPE_SIZE_FRAC_MIN * REF_LEN)
SHAPE_SIZE_MAX_PX = float(SHAPE_SIZE_FRAC_MAX * REF_LEN)

LAKE_SIZE_MIN_PX = float(LAKE_SIZE_FRAC_MIN * REF_LEN)
LAKE_SIZE_MAX_PX = float(LAKE_SIZE_FRAC_MAX * REF_LEN)

LARGE_ISLAND_SIZE_MIN_PX = float(LARGE_ISLAND_SIZE_FRAC_MIN * REF_LEN)
LARGE_ISLAND_SIZE_MAX_PX = float(LARGE_ISLAND_SIZE_FRAC_MAX * REF_LEN)
LARGE_ISLAND_MIN_DIST_PX = float(LARGE_ISLAND_MIN_DIST_FRAC * REF_LEN)
LARGE_ISLAND_MAX_DIST_PX = float(LARGE_ISLAND_MAX_DIST_FRAC * REF_LEN)

OCEAN_NOISE_BASE_SIGMA = float(OCEAN_NOISE_BASE_SIGMA_FRAC * REF_LEN)
OCEAN_FINE_BASE_SIGMA  = float(OCEAN_FINE_BASE_SIGMA_FRAC  * REF_LEN)

MOUNTAIN_SIZE_WIDTH_MIN_PX  = float(MOUNTAIN_SIZE_WIDTH_FRAC_MIN  * REF_LEN)
MOUNTAIN_SIZE_WIDTH_MAX_PX  = float(MOUNTAIN_SIZE_WIDTH_FRAC_MAX  * REF_LEN)
MOUNTAIN_SIZE_HEIGHT_MIN_PX = float(MOUNTAIN_SIZE_HEIGHT_FRAC_MIN * REF_LEN)
MOUNTAIN_SIZE_HEIGHT_MAX_PX = float(MOUNTAIN_SIZE_HEIGHT_FRAC_MAX * REF_LEN)

MOUNTAIN_NOISE_BASE_SIGMA = float(MOUNTAIN_NOISE_BASE_SIGMA_FRAC * REF_LEN)
MOUNTAIN_FINE_NOISE_BASE_SIGMA = float(MOUNTAIN_FINE_NOISE_BASE_SIGMA_FRAC * REF_LEN)
MOUNTAIN_MASK_FEATHER_PX = float(MOUNTAIN_MASK_FEATHER_FRAC * REF_LEN)

# TODO: Theres a bug where if this is too long, some rivers are extremely straight, so for now don't scale with map size
RIVER_MAX_CHORD_PX = 200
# RIVER_MAX_CHORD_PX = float(RIVER_MAX_CHORD_FRAC_OF_REF * REF_LEN)

RIVER_FEATHER_SIGMA_PX = float(RIVER_FEATHER_SIGMA_FRAC * REF_LEN)

SDF_SCALE = float(SDF_SCALE_FRAC * REF_LEN)
COAST_WIDTH = float(COAST_WIDTH_FRAC * REF_LEN)
ARCH_WIDTH = float(ARCH_WIDTH_FRAC * REF_LEN)
ROUGHNESS_SIGMA = float(ROUGHNESS_SIGMA_FRAC * REF_LEN)

COAST_NOISE_BASE_SIGMA = float(COAST_NOISE_BASE_SIGMA_FRAC * REF_LEN)
ISLAND_NOISE_BASE_SIGMA = float(ISLAND_NOISE_BASE_SIGMA_FRAC * REF_LEN)

DETAIL_NOISE_BASE_SIGMA = float(DETAIL_NOISE_BASE_SIGMA_FRAC * REF_LEN)
DETAIL_VAR_SIGMA = float(DETAIL_VAR_SIGMA_FRAC * REF_LEN)

TEMP_NOISE_BASE_SIGMA = float(TEMP_NOISE_BASE_SIGMA_FRAC * REF_LEN)


# ============================================================
# River debug overlay
# ============================================================
DEBUG_MAP = True
DEBUG_RIVERS_MAX = 999999   # still used for river debug record capture
DEBUG_P_RADIUS = 2
DEBUG_GUIDE_THICKNESS = 1

DBG_MOUNTAINS_COLOR = (160, 160, 160)   # grey
DBG_ISLANDS_COLOR   = (180, 105, 255)   # pink (hot-ish pink)
DBG_LAKES_COLOR     = (180,  80, 180)   # purple-ish
DBG_CONTINENT_COLOR = ( 42,  42, 165)   # brown (RGB 165,42,42 => BGR 42,42,165)

DBG_OUTLINE_THICKNESS = 2
DBG_OUTLINE_AA = True

def _draw_mask_outlines(
    img_bgr: np.ndarray,
    mask_u8: np.ndarray,
    color_bgr: tuple[int, int, int],
    thickness: int = 2,
) -> None:
    """
    Draw outlines for each connected component / polygon blob in mask_u8.
    """
    if mask_u8 is None or mask_u8.size == 0:
        return
    if cv2.countNonZero(mask_u8) == 0:
        return

    m = (mask_u8 > 0).astype(np.uint8) * 255

    # RETR_EXTERNAL gives one outer contour per disconnected blob (good for “every polygon” at mask level)
    contours, _hier = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return

    line_type = cv2.LINE_AA if DBG_OUTLINE_AA else cv2.LINE_8
    cv2.drawContours(
        img_bgr,
        contours,
        contourIdx=-1,
        color=color_bgr,
        thickness=int(max(1, thickness)),
        lineType=line_type,
    )

def draw_map_debug_overlays(
    img_bgr: np.ndarray,
    *,
    occ_land_u8: np.ndarray,
    lakes_mask_u8: np.ndarray,
    large_islands_u8: np.ndarray,
    mountains_u8: np.ndarray,
    rivers_debug_records: list[dict] | None = None,
) -> np.ndarray:
    """
    Produces a debug map: colorized base + river debug + polygon outlines.
    """
    out = img_bgr.copy()

    # 1) Rivers debug overlay (your existing function)
    if rivers_debug_records is not None:
        out = draw_rivers_debug_on_map(out, rivers_debug_records)

    # 2) Polygon outlines
    # Base continent polygons (your “continent base polygon” mask is occ_land)
    _draw_mask_outlines(out, occ_land_u8,      DBG_CONTINENT_COLOR, thickness=DBG_OUTLINE_THICKNESS)

    # Lakes
    _draw_mask_outlines(out, lakes_mask_u8,    DBG_LAKES_COLOR,     thickness=DBG_OUTLINE_THICKNESS)

    # Large islands
    _draw_mask_outlines(out, large_islands_u8, DBG_ISLANDS_COLOR,   thickness=DBG_OUTLINE_THICKNESS)

    # Mountains
    _draw_mask_outlines(out, mountains_u8,     DBG_MOUNTAINS_COLOR, thickness=DBG_OUTLINE_THICKNESS)

    return out

def _draw_points(img_bgr: np.ndarray, pts: list[tuple[float, float]], r: int) -> None:
    h, w = img_bgr.shape[:2]
    for x, y in pts:
        xi = int(round(x))
        yi = int(round(y))
        if 0 <= xi < w and 0 <= yi < h:
            cv2.circle(img_bgr, (xi, yi), int(r), (0, 0, 0), thickness=-1, lineType=cv2.LINE_8)

def _draw_polyline(img_bgr: np.ndarray, poly: np.ndarray, thickness: int) -> None:
    if poly is None or poly.shape[0] < 2:
        return
    pts = np.round(poly).astype(np.int32).reshape((-1, 1, 2))
    cv2.polylines(img_bgr, [pts], isClosed=False, color=(0, 0, 0),
                  thickness=int(max(1, thickness)), lineType=cv2.LINE_AA)

def draw_rivers_debug_on_map(img_bgr: np.ndarray, debug_rivers: list[dict]) -> np.ndarray:
    """
    img_bgr: final colored map
    debug_rivers: list of dicts collected during river gen
    """
    out = img_bgr.copy()

    for rec in debug_rivers:
        # Guide line on top of the map
        _draw_polyline(out, rec.get("guide_poly"), thickness=DEBUG_GUIDE_THICKNESS)

        # Dots for guide knots (anchors)
        _draw_points(out, rec.get("guide_knots", []), r=DEBUG_P_RADIUS)

        # Dots for final spline knots
        _draw_points(out, rec.get("fine_knots", []), r=DEBUG_P_RADIUS)

        # Dots for Bezier control points (P1/P2) of each segment
        _draw_points(out, rec.get("bezier_ctrl_pts", []), r=DEBUG_P_RADIUS)

    return out

# -----------------------------
# Shape specification (yours)
# -----------------------------
ShapeType = Literal["rect", "ellipse", "tri"]

class ShapeSpec(TypedDict):
    type: ShapeType
    x: float
    y: float
    width: float
    height: float
    rotation: float  # degrees

def center_to_pixel(xc: float, yc: float, w_img: int, h_img: int) -> tuple[float, float]:
    px = xc + (w_img / 2.0)
    py = yc + (h_img / 2.0)
    return px, py


def shape_fits_in_image(shape: ShapeSpec, w_img: int, h_img: int) -> bool:
    cx_c, cy_c = float(shape["x"]), float(shape["y"])
    w, h = float(shape["width"]), float(shape["height"])
    angle_deg = float(shape["rotation"])

    cx, cy = center_to_pixel(cx_c, cy_c, w_img, h_img)

    # buffered "safe" bounds
    x_min_allowed = float(EDGE_BUFFER_PX)
    y_min_allowed = float(EDGE_BUFFER_PX)
    x_max_allowed = float(w_img - 1 - EDGE_BUFFER_PX)
    y_max_allowed = float(h_img - 1 - EDGE_BUFFER_PX)

    # if buffer is too large for the image, nothing fits
    if x_max_allowed <= x_min_allowed or y_max_allowed <= y_min_allowed:
        return False

    if shape["type"] == "rect":
        rect = ((cx, cy), (w, h), angle_deg)
        box = cv2.boxPoints(rect)
        xs = box[:, 0]
        ys = box[:, 1]
        return (
            xs.min() >= x_min_allowed and xs.max() <= x_max_allowed and
            ys.min() >= y_min_allowed and ys.max() <= y_max_allowed
        )

    elif shape["type"] == "ellipse":
        # conservative AABB extent of rotated ellipse
        a = w / 2.0
        b = h / 2.0
        theta = np.deg2rad(angle_deg)
        c = float(np.cos(theta))
        s = float(np.sin(theta))

        ex = float(np.sqrt((a * c) ** 2 + (b * s) ** 2))
        ey = float(np.sqrt((a * s) ** 2 + (b * c) ** 2))

        return (
            (cx - ex) >= x_min_allowed and (cx + ex) <= x_max_allowed and
            (cy - ey) >= y_min_allowed and (cy + ey) <= y_max_allowed
        )
    
    elif shape["type"] == "tri":
        # Isosceles triangle centered at (cx, cy), base = width, height = height
        # Local (unrotated) vertices (float):
        #   apex at top, base left/right at bottom
        w2 = w * 0.5
        h2 = h * 0.5

        pts = np.array([
            [0.0, -h2],     # apex
            [-w2,  h2],     # base left
            [ w2,  h2],     # base right
        ], dtype=np.float32)

        theta = np.deg2rad(angle_deg)
        c = float(np.cos(theta))
        s = float(np.sin(theta))
        R = np.array([[c, -s],
                      [s,  c]], dtype=np.float32)

        rot = pts @ R.T
        rot[:, 0] += float(cx)
        rot[:, 1] += float(cy)

        xs = rot[:, 0]
        ys = rot[:, 1]

        return (
            xs.min() >= x_min_allowed and xs.max() <= x_max_allowed and
            ys.min() >= y_min_allowed and ys.max() <= y_max_allowed
        )

    else:
        raise ValueError(f"Unknown shape type: {shape['type']}")


def lake_invalid_ratio(
    cand_mask: np.ndarray,
    base_land_mask: np.ndarray,
    lakes_mask: np.ndarray,
) -> float:
    """
    invalid = (cand outside base land) + (cand overlapping existing lakes)
    ratio = invalid_area / cand_area
    """
    cand_area = int(cv2.countNonZero(cand_mask))
    if cand_area == 0:
        return 1.0

    base_land_u8 = (base_land_mask > 0).astype(np.uint8) * 255

    inside_land = cv2.bitwise_and(cand_mask, base_land_u8)
    outside_land = cv2.bitwise_and(cand_mask, cv2.bitwise_not(base_land_u8))

    overlap_lakes = cv2.bitwise_and(cand_mask, lakes_mask)

    invalid_area = int(cv2.countNonZero(outside_land)) + int(cv2.countNonZero(overlap_lakes))
    return invalid_area / float(cand_area)

def generate_lakes_mask(
    rng: np.random.Generator,
    base_land_mask: np.ndarray,
    num_lakes: int,
) -> np.ndarray:
    """
    Lakes do NOT need to intersect each other.
    They MUST intersect base land (at least 1 pixel).
    They may spill outside land / overlap other lakes, but limited by LAKES_MAX_INTERSECT_RATIO.
    """
    h, w = base_land_mask.shape[:2]
    lakes = np.zeros((h, w), dtype=np.uint8)

    placed = 0
    while placed < num_lakes:
        accepted = False

        for _ in range(LAKE_MAX_TRIES):
            cand = random_lake_shape_spec(rng)

            # keep the same edge buffer rules
            if not shape_fits_in_image(cand, WIDTH, HEIGHT):
                continue

            cand_mask = mask_from_shape(cand, WIDTH, HEIGHT)

            # Must touch base land at least a little
            inter_land = cv2.bitwise_and(cand_mask, base_land_mask)
            if cv2.countNonZero(inter_land) == 0:
                continue

            # Enforce max invalid overlap (outside land + overlap existing lakes)
            bad = lake_invalid_ratio(cand_mask, base_land_mask, lakes)
            if bad > LAKES_MAX_INTERSECT_RATIO:
                continue

            # Accept: add to lakes
            lakes = cv2.bitwise_or(lakes, cand_mask)
            placed += 1
            accepted = True
            break

        if not accepted:
            # Stop early if placement gets hard
            print(f"Stopped early: couldn't place lake #{placed+1} after {LAKE_MAX_TRIES} tries.")
            break

    return lakes

def generate_large_islands_mask(
    rng: np.random.Generator,
    base_land_mask: np.ndarray,   # use occ_land (solid mainland polygons)
    lakes_mask: np.ndarray,       # optional extra exclusion (usually redundant)
    num_islands: int,
) -> np.ndarray:
    """
    Create offshore 'large islands':
      - MUST NOT overlap base_land_mask
      - MUST NOT overlap lakes_mask (extra safety)
      - MUST be near base land: every island pixel distance to land in [MIN_DIST, MAX_DIST]
      - MUST NOT overlap other islands
    """
    h, w = base_land_mask.shape[:2]
    islands = np.zeros((h, w), dtype=np.uint8)

    base_land_u8 = (base_land_mask > 0).astype(np.uint8)  # 0/1
    lakes_u8 = (lakes_mask > 0).astype(np.uint8)

    # Distance to nearest land computed over water pixels.
    # dist[y,x] = 0 on land, >0 in water.
    water_u8 = (1 - base_land_u8).astype(np.uint8)
    dist = cv2.distanceTransform(water_u8, cv2.DIST_L2, 3).astype(np.float32)

    placed = 0
    while placed < num_islands:
        accepted = False

        for _ in range(LARGE_ISLAND_MAX_TRIES):
            cand = random_large_island_shape_spec(rng)

            if not shape_fits_in_image(cand, WIDTH, HEIGHT):
                continue

            cand_mask = mask_from_shape(cand, WIDTH, HEIGHT)

            cand_area = int(cv2.countNonZero(cand_mask))
            if cand_area == 0:
                continue

            # Must not overlap base land
            if cv2.countNonZero(cv2.bitwise_and(cand_mask, base_land_mask)) > 0:
                continue

            # Must not overlap lakes (usually redundant since lakes inside base land, but safe)
            if cv2.countNonZero(cv2.bitwise_and(cand_mask, lakes_mask)) > 0:
                continue

            # Must not overlap existing islands
            if cv2.countNonZero(cv2.bitwise_and(cand_mask, islands)) > 0:
                continue

            # Nearness constraint: entire island must be within [min, max] distance to land
            ys, xs = np.where(cand_mask > 0)
            dvals = dist[ys, xs]
            dmin = float(dvals.min())
            dmax = float(dvals.max())

            if dmin < LARGE_ISLAND_MIN_DIST_PX:
                continue
            if dmax > LARGE_ISLAND_MAX_DIST_PX:
                continue

            # Accept
            islands = cv2.bitwise_or(islands, cand_mask)
            placed += 1
            accepted = True
            break

        if not accepted:
            print(f"Stopped early: couldn't place large island #{placed+1} after {LARGE_ISLAND_MAX_TRIES} tries.")
            break

    return islands


def mountain_invalid_ratio(cand_mask: np.ndarray, valid_land_mask: np.ndarray) -> float:
    """
    invalid = cand outside valid_land
    ratio = invalid_area / cand_area
    """
    cand_area = int(cv2.countNonZero(cand_mask))
    if cand_area == 0:
        return 1.0

    valid_u8 = (valid_land_mask > 0).astype(np.uint8) * 255
    outside = cv2.bitwise_and(cand_mask, cv2.bitwise_not(valid_u8))
    invalid_area = int(cv2.countNonZero(outside))
    return invalid_area / float(cand_area)


def mask_from_shape(shape: ShapeSpec, w_img: int, h_img: int) -> np.ndarray:
    mask = np.zeros((h_img, w_img), dtype=np.uint8)

    cx_c, cy_c = float(shape["x"]), float(shape["y"])
    w, h = float(shape["width"]), float(shape["height"])
    angle = float(shape["rotation"])

    cx, cy = center_to_pixel(cx_c, cy_c, w_img, h_img)

    if shape["type"] == "rect":
        rect = ((cx, cy), (w, h), angle)
        box = cv2.boxPoints(rect)
        box = np.int32(box)
        cv2.fillConvexPoly(mask, box, 255)

    elif shape["type"] == "ellipse":
        center = (int(round(cx)), int(round(cy)))
        axes = (max(1, int(round(w / 2))), max(1, int(round(h / 2))))
        cv2.ellipse(
            mask,
            center=center,
            axes=axes,
            angle=angle,
            startAngle=0,
            endAngle=360,
            color=255,
            thickness=-1,
            lineType=cv2.LINE_AA,
        )
        _, mask = cv2.threshold(mask, 1, 255, cv2.THRESH_BINARY)

    elif shape["type"] == "tri":
        # Isosceles triangle centered at (cx, cy), base = width, height = height
        w2 = w * 0.5
        h2 = h * 0.5

        pts = np.array([
            [0.0, -h2],     # apex
            [-w2,  h2],     # base left
            [ w2,  h2],     # base right
        ], dtype=np.float32)

        theta = np.deg2rad(angle)
        c = float(np.cos(theta))
        s = float(np.sin(theta))
        R = np.array([[c, -s],
                      [s,  c]], dtype=np.float32)

        rot = pts @ R.T
        rot[:, 0] += float(cx)
        rot[:, 1] += float(cy)

        tri = np.int32(np.round(rot)).reshape((-1, 1, 2))
        cv2.fillConvexPoly(mask, tri, 255)


    else:
        raise ValueError(f"Unknown shape type: {shape['type']}")

    return mask


def render_shapes(
    shapes: List[ShapeSpec],
    width: int,
    height: int,
) -> Tuple[np.ndarray, np.ndarray]:
    img = np.full((height, width, 3), BACKGROUND_COLOR, dtype=np.uint8)
    occ = np.zeros((height, width), dtype=np.uint8)

    for shape in shapes:
        m = mask_from_shape(shape, width, height)
        img[m > 0] = (0, 255, 0)
        occ = cv2.bitwise_or(occ, m)

    return img, occ


def mask_contains_image_center(mask: np.ndarray) -> bool:
    h, w = mask.shape[:2]
    cx = w // 2
    cy = h // 2
    return mask[cy, cx] > 0


def overlap_ratio_with_occ(occ_mask: np.ndarray, cand_mask: np.ndarray) -> float:
    cand_area = int(cv2.countNonZero(cand_mask))
    if cand_area == 0:
        return 0.0
    inter = cv2.bitwise_and(occ_mask, cand_mask)
    inter_area = int(cv2.countNonZero(inter))
    return inter_area / float(cand_area)

def random_start_shape_spec(rng: np.random.Generator) -> ShapeSpec:
    # Start shapes get a separate (larger) size range
    return random_shape_spec_with_size(rng, START_SHAPE_SIZE_MIN_PX, START_SHAPE_SIZE_MAX_PX)


def random_shape_spec(rng: np.random.Generator) -> ShapeSpec:
    t = int(rng.integers(0, 3))
    shape_type: ShapeType = "rect" if t == 0 else ("ellipse" if t == 1 else "tri")

    x = float(rng.integers(-WIDTH // 2, WIDTH // 2))
    y = float(rng.integers(-HEIGHT // 2, HEIGHT // 2))

    w = float(rng.uniform(SHAPE_SIZE_MIN_PX, SHAPE_SIZE_MAX_PX))
    h = float(rng.uniform(SHAPE_SIZE_MIN_PX, SHAPE_SIZE_MAX_PX))

    return ShapeSpec(
        type=shape_type,
        x=x,
        y=y,
        width=w,
        height=h,
        rotation=float(rng.uniform(0.0, 180.0)),
    )

def random_shape_spec_with_wh(
    rng: np.random.Generator,
    w_min_px: float,
    w_max_px: float,
    h_min_px: float,
    h_max_px: float,
) -> ShapeSpec:
    t = int(rng.integers(0, 3))
    shape_type: ShapeType = "rect" if t == 0 else ("ellipse" if t == 1 else "tri")

    x = float(rng.integers(-WIDTH // 2, WIDTH // 2))
    y = float(rng.integers(-HEIGHT // 2, HEIGHT // 2))

    w = float(rng.uniform(w_min_px, w_max_px))
    h = float(rng.uniform(h_min_px, h_max_px))

    return ShapeSpec(
        type=shape_type,
        x=x,
        y=y,
        width=w,
        height=h,
        rotation=float(rng.uniform(0.0, 180.0)),
    )

def random_mountain_shape_spec(rng: np.random.Generator) -> ShapeSpec:
    return random_shape_spec_with_wh(
        rng,
        MOUNTAIN_SIZE_WIDTH_MIN_PX,
        MOUNTAIN_SIZE_WIDTH_MAX_PX,
        MOUNTAIN_SIZE_HEIGHT_MIN_PX,
        MOUNTAIN_SIZE_HEIGHT_MAX_PX,
    )

def random_shape_spec_with_size(
    rng: np.random.Generator,
    size_min_px: float,
    size_max_px: float,
) -> ShapeSpec:
    t = int(rng.integers(0, 3))
    shape_type: ShapeType = "rect" if t == 0 else ("ellipse" if t == 1 else "tri")

    x = float(rng.integers(-WIDTH // 2, WIDTH // 2))
    y = float(rng.integers(-HEIGHT // 2, HEIGHT // 2))

    w = float(rng.uniform(size_min_px, size_max_px))
    h = float(rng.uniform(size_min_px, size_max_px))

    return ShapeSpec(
        type=shape_type,
        x=x,
        y=y,
        width=w,
        height=h,
        rotation=float(rng.uniform(0.0, 180.0)),
    )

def random_lake_shape_spec(rng: np.random.Generator) -> ShapeSpec:
    return random_shape_spec_with_size(rng, LAKE_SIZE_MIN_PX, LAKE_SIZE_MAX_PX)

def random_large_island_shape_spec(rng: np.random.Generator) -> ShapeSpec:
    return random_shape_spec_with_size(rng, LARGE_ISLAND_SIZE_MIN_PX, LARGE_ISLAND_SIZE_MAX_PX)

def generate_pangea_shapes(rng: np.random.Generator, num_shapes: int) -> List[ShapeSpec]:
    shapes: List[ShapeSpec] = []

    # 1) First shape must cover image center AND not be clipped
    first: ShapeSpec | None = None
    for _ in range(MAX_TRIES):
        cand = random_start_shape_spec(rng)   # was random_shape_spec(rng)

        if not shape_fits_in_image(cand, WIDTH, HEIGHT):
            continue

        cand_mask = mask_from_shape(cand, WIDTH, HEIGHT)
        if mask_contains_image_center(cand_mask):
            first = cand
            shapes.append(first)
            occ = cand_mask.copy()
            break

    if first is None:
        print(
            "Stopped early: couldn't place a first shape covering the image center "
            f"(and not clipped) after {MAX_TRIES} tries."
        )
        return shapes

    # 2) Subsequent shapes must:
    #    - intersect existing occupancy by at least MIN_INTERSECT_RATIO
    #    - NOT overlap existing occupancy by >= MAX_OVERLAP_RATIO (relative to candidate area)
    placed = 1
    while placed < num_shapes:
        accepted = False
        for _ in range(MAX_TRIES):
            cand = random_shape_spec(rng)

            if not shape_fits_in_image(cand, WIDTH, HEIGHT):
                continue

            cand_mask = mask_from_shape(cand, WIDTH, HEIGHT)

            # How much candidate overlaps existing land (0..1)
            overlap = overlap_ratio_with_occ(occ, cand_mask)

            # Must intersect enough to “connect”
            if overlap < MIN_INTERSECT_RATIO:
                continue

            # But must NOT be mostly redundant (too overlapped)
            if overlap >= MAX_OVERLAP_RATIO:
                continue

            shapes.append(cand)
            occ = cv2.bitwise_or(occ, cand_mask)
            placed += 1
            accepted = True
            break

        if not accepted:
            print(
                f"Stopped early: couldn't place shape #{placed+1} with "
                f"{MIN_INTERSECT_RATIO:.2f} <= overlap < {MAX_OVERLAP_RATIO:.2f} "
                f"after {MAX_TRIES} tries."
            )
            break

    return shapes

def _masks_intersect(a_u8: np.ndarray, b_u8: np.ndarray) -> bool:
    return cv2.countNonZero(cv2.bitwise_and(a_u8, b_u8)) > 0

def _dilate_mask(mask_u8: np.ndarray, r_px: int) -> np.ndarray:
    r_px = int(r_px)
    if r_px <= 0:
        return mask_u8
    k = 2 * r_px + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return cv2.dilate(mask_u8, kernel, iterations=1)

def pick_far_start_center(
    rng: np.random.Generator,
    blocked_u8: np.ndarray,      # 0/255 mask: 255 = blocked (other continents + separation dilation)
    edge_buffer_px: int,
    *,
    min_clear_px: float,
    top_quantile: float = 0.995, # pick among the top 0.5% farthest points
) -> tuple[int, int] | None:
    """
    Returns (cx, cy) pixel coords for a start center, biased toward farthest points from blocked_u8.
    """
    h, w = blocked_u8.shape[:2]

    # free=1 where not blocked; distanceTransform computes distance to nearest 0 pixel,
    # so we want zeros at blocked, ones elsewhere.
    free01 = (blocked_u8 == 0).astype(np.uint8)  # 1 free, 0 blocked
    dist = cv2.distanceTransform(free01, cv2.DIST_L2, 3).astype(np.float32)

    # Apply edge buffer: disallow choosing centers near the border
    allowed = np.ones((h, w), dtype=np.uint8)
    allowed[:edge_buffer_px, :] = 0
    allowed[-edge_buffer_px:, :] = 0
    allowed[:, :edge_buffer_px] = 0
    allowed[:, -edge_buffer_px:] = 0

    # Also require minimum clearance
    ok = (allowed > 0) & (dist >= float(min_clear_px))
    if not np.any(ok):
        return None

    d = dist[ok]
    thr = np.quantile(d, float(top_quantile))
    pick = ok & (dist >= thr)
    ys, xs = np.where(pick)
    if xs.size == 0:
        # fallback: pick any ok point
        ys, xs = np.where(ok)
        if xs.size == 0:
            return None

    i = int(rng.integers(0, xs.size))
    return int(xs[i]), int(ys[i])

def _random_split_with_minimums(
    rng: np.random.Generator,
    total: int,
    k: int,
    min_each: int,
) -> list[int]:
    """
    Split 'total' into k nonnegative ints, then add 'min_each' to each.
    So output sums to total + k*min_each, and each >= min_each.
    """
    total = int(total)
    k = int(k)
    min_each = int(min_each)

    if k <= 0:
        return []
    if total < 0:
        raise ValueError("total must be >= 0")
    # Uniform-ish composition via random cut points
    if k == 1:
        return [min_each + total]

    cuts = np.sort(rng.integers(0, total + 1, size=k - 1))
    parts = np.diff(np.concatenate(([0], cuts, [total])))
    return (parts + min_each).astype(int).tolist()

def choose_continent_polygon_targets(
    rng: np.random.Generator,
    *,
    total_shapes: int,
    num_continents: int,
    first_min: int,
    first_max: int,
    min_each: int,
) -> list[int]:
    """
    Returns a length=num_continents list of target polygon counts
    that sums to total_shapes.

    Rules:
      - continent 0 chooses uniformly in [first_min, first_max], but clamped to feasibility
      - the remaining total is randomly split among remaining continents
      - every continent gets at least min_each (including the first; enforced)
    """
    total_shapes = int(total_shapes)
    n = int(num_continents)
    first_min = int(first_min)
    first_max = int(first_max)
    min_each = int(min_each)

    if n <= 0:
        return []
    if total_shapes <= 0:
        raise ValueError("total_shapes must be > 0")
    if min_each < 1:
        raise ValueError("min_each must be >= 1")

    # Feasibility check: need at least min_each per continent
    min_total = n * min_each
    if total_shapes < min_total:
        raise ValueError(
            f"NUM_SHAPES={total_shapes} is too small for NUM_CONTINENTS={n} "
            f"with min_each={min_each} (need >= {min_total})."
        )

    # First continent must also be >= min_each
    first_min = max(first_min, min_each)

    # First continent upper bound must leave enough for others' minimums
    max_first_feasible = total_shapes - (n - 1) * min_each
    first_max = min(first_max, max_first_feasible)

    if first_min > first_max:
        # If user parameters are contradictory, collapse to the only feasible value.
        first_min = first_max

    first = int(rng.integers(first_min, first_max + 1))

    remaining = total_shapes - first
    if n == 1:
        return [first]

    # Give each remaining continent its minimum, then split the leftover
    remaining_after_mins = remaining - (n - 1) * min_each
    # remaining_after_mins is guaranteed >=0 due to max_first_feasible clamp above
    rest = _random_split_with_minimums(
        rng,
        total=remaining_after_mins,
        k=n - 1,
        min_each=min_each,
    )

    return [first] + rest

def generate_continents_shapes(rng: np.random.Generator, total_shapes: int) -> List[ShapeSpec]:
    """
    Two-phase continents:
      A) Place ALL starting polygons first (mutually separated)
      B) Grow each continent one-by-one, while blocking ALL others
    Returns a flat list of ShapeSpec so downstream code stays identical.
    """
    all_shapes: List[ShapeSpec] = []

    # Per-continent state
    continents_shapes: list[list[ShapeSpec]] = []
    continents_occ: list[np.ndarray] = []

    # Union occupancy of everything placed so far (starts during phase A, then full growth)
    global_occ = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)

    # -------------------------
    # Phase A: place all starts
    # -------------------------
    for c_idx in range(int(NUM_CONTINENTS)):
        # Blocked = already-placed starts (and later, already-placed continents)
        blocked = global_occ
        blocked_test = _dilate_mask(blocked, CONTINENT_SEPARATION_PX) if CONTINENT_SEPARATION_PX > 0 else blocked

        # center must be far enough from edges that a max-size, rotated start polygon can fit
        edge_for_start = int(math.ceil(EDGE_BUFFER_PX + START_MAX_RADIUS_PX))

        # center must also be far enough from blocked land to fit a start polygon without overlap
        min_clear_px = float(START_MAX_RADIUS_PX + CONTINENT_SEPARATION_PX)

        CENTER_TRIES = 50  # small number; each center try still has MAX_TRIES shape tries

        start_shape = None
        start_mask = None

        for _center_try in range(CENTER_TRIES):
            start_center = pick_far_start_center(
                rng,
                blocked_test,
                edge_for_start,
                min_clear_px=min_clear_px,
                top_quantile=0.75,
            )
            if start_center is None:
                break

            cx_pix, cy_pix = start_center

            for _ in range(MAX_TRIES):
                cand = random_start_shape_spec(rng)
                cand["x"] = float(cx_pix - (WIDTH / 2.0))
                cand["y"] = float(cy_pix - (HEIGHT / 2.0))

                if not shape_fits_in_image(cand, WIDTH, HEIGHT):
                    continue

                cand_mask = mask_from_shape(cand, WIDTH, HEIGHT)
                if _masks_intersect(cand_mask, blocked_test):
                    continue

                start_shape = cand
                start_mask = cand_mask
                break

            if start_shape is not None:
                break

        if start_shape is None:
            print(f"Stopped early: couldn't place starting polygon for continent #{c_idx+1} after {CENTER_TRIES} centers.")
            break

        # Commit this start
        continents_shapes.append([start_shape])
        continents_occ.append(start_mask.copy())
        global_occ = cv2.bitwise_or(global_occ, start_mask)

    # If we couldn't place all starts, we only grow what we have
    n_conts = len(continents_shapes)
    if n_conts == 0:
        return []

    # Decide polygon budgets per continent from a global total.
    # NOTE: uses CONTINENT_NUM_SHAPES_MIN as the per-continent minimum.
    #       uses CONTINENT_NUM_SHAPES_MAX only for the FIRST continent selection range (per your spec).
    targets = choose_continent_polygon_targets(
        rng,
        total_shapes=int(total_shapes),
        num_continents=int(n_conts),
        first_min=int(CONTINENT_NUM_SHAPES_MIN),
        first_max=int(CONTINENT_NUM_SHAPES_MAX),
        min_each=int(CONTINENT_NUM_SHAPES_MIN),
    )

    # -------------------------
    # Phase B: grow continents
    # -------------------------
    for c_idx in range(n_conts):
        target_n = targets[c_idx]

        continent_shapes = continents_shapes[c_idx]
        continent_occ = continents_occ[c_idx]

        # Grow until target or failure
        while len(continent_shapes) < target_n:
            accepted = False

            # other = everything except this continent's current occ
            other_occ = cv2.bitwise_and(global_occ, cv2.bitwise_not(continent_occ))
            other_occ_test = _dilate_mask(other_occ, CONTINENT_SEPARATION_PX) if CONTINENT_SEPARATION_PX > 0 else other_occ

            for _ in range(MAX_TRIES):
                cand = random_shape_spec(rng)

                if not shape_fits_in_image(cand, WIDTH, HEIGHT):
                    continue

                cand_mask = mask_from_shape(cand, WIDTH, HEIGHT)

                # Must not intersect other continents (incl. separation)
                if _masks_intersect(cand_mask, other_occ_test):
                    continue

                # Must intersect THIS continent enough to connect
                overlap = overlap_ratio_with_occ(continent_occ, cand_mask)
                if overlap < MIN_INTERSECT_RATIO:
                    continue

                # Must not be mostly redundant
                if overlap >= MAX_OVERLAP_RATIO:
                    continue

                # Accept
                continent_shapes.append(cand)

                # Update this continent
                continent_occ = cv2.bitwise_or(continent_occ, cand_mask)
                continents_occ[c_idx] = continent_occ

                # Update global (remove+add is expensive; since no overlaps allowed, OR is safe)
                global_occ = cv2.bitwise_or(global_occ, cand_mask)

                accepted = True
                break

            if not accepted:
                print(
                    f"Continent #{c_idx+1}: stopped early at {len(continent_shapes)}/{target_n} shapes "
                    f"(couldn't place next after {MAX_TRIES} tries)."
                )
                break

    # Flatten result
    for shapes in continents_shapes:
        all_shapes.extend(shapes)

    return all_shapes

def generate_mountains_mask(
    rng: np.random.Generator,
    valid_land_mask: np.ndarray,
    num_mountains: int,
) -> np.ndarray:
    """
    valid_land_mask should already exclude lakes (land_minus_lakes).
    Mountain polygons must be mostly inside valid land:
      invalid_ratio <= (1 - MOUNTAIN_MIN_INTERSECT_RATIO)
    """
    h, w = valid_land_mask.shape[:2]
    mountains = np.zeros((h, w), dtype=np.uint8)

    placed = 0
    while placed < num_mountains:
        accepted = False

        for _ in range(MOUNTAIN_MAX_TRIES):
            cand = random_mountain_shape_spec(rng)

            if not shape_fits_in_image(cand, WIDTH, HEIGHT):
                continue

            cand_mask = mask_from_shape(cand, WIDTH, HEIGHT)

            # Must be mostly on valid land (your existing rule)
            bad = mountain_invalid_ratio(cand_mask, valid_land_mask)
            if bad > (1.0 - MOUNTAIN_MIN_INTERSECT_RATIO):
                continue

            # NEW: limit overlap with already placed mountains
            overlap = overlap_ratio_with_occ(mountains, cand_mask)
            if overlap > MOUNTAIN_MAX_OVERLAP_RATIO:
                continue

            # accept
            mountains = cv2.bitwise_or(mountains, cand_mask)
            placed += 1
            accepted = True
            break

        if not accepted:
            print(f"Stopped early: couldn't place mountain #{placed+1} after {MOUNTAIN_MAX_TRIES} tries.")
            break

    return mountains



# ============================================================
# Coast + archipelago implementation (applied to polygon shoreline)
# ============================================================
def _normalize01(x: np.ndarray) -> np.ndarray:
    # assume float32 inputs already (true in your pipeline)
    mn = float(x.min())
    mx = float(x.max())
    if mx <= mn:
        return np.zeros_like(x, dtype=np.float32)
    return (x - mn) / (mx - mn)

def wrap_pad_x(a: np.ndarray, pad_x: int) -> np.ndarray:
    """Periodic pad in X only: [... left | a | right ...]."""
    pad_x = int(pad_x)
    if pad_x <= 0:
        return a
    if pad_x >= a.shape[1]:
        # if someone sets pad bigger than width, just tile 3x and crop later
        return np.concatenate([a, a, a], axis=1)
    left = a[:, -pad_x:].copy()
    right = a[:, :pad_x].copy()
    return np.concatenate([left, a, right], axis=1)

def wrap_crop_x(a_pad: np.ndarray, pad_x: int, w: int) -> np.ndarray:
    """Crop the center back to width w."""
    pad_x = int(pad_x)
    if pad_x <= 0:
        return a_pad[:, :w]
    return a_pad[:, pad_x:pad_x + w]

def fractal_noise_fast_wrap_x(
    rng: np.random.Generator,
    h: int,
    w: int,
    base_sigma: float,
    octaves: int,
    persistence: float,
    downsample: int = 4,
    pad_x: int = 0,   # in full-res pixels
) -> np.ndarray:
    """
    Like fractal_noise_fast but periodic in X (east/west wrap).
    pad_x is specified in full-res pixels; converted to small-grid pixels internally.
    """
    downsample = int(max(1, downsample))

    hs = (h + downsample - 1) // downsample
    ws = (w + downsample - 1) // downsample

    # convert full-res pad to small-grid pad (at least 1 if pad_x>0)
    pad_small = int(max(0, round(float(pad_x) / float(downsample))))

    out = np.zeros((h, w), dtype=np.float32)
    amp = 1.0
    amp_sum = 0.0

    base_sigma_small = float(base_sigma) / float(downsample)

    for i in range(int(octaves)):
        n = rng.random((hs, ws), dtype=np.float32)

        # --- wrap pad in X on the SMALL grid ---
        if pad_small > 0:
            n_pad = wrap_pad_x(n, pad_small)
        else:
            n_pad = n

        sigma = max(0.8, base_sigma_small / (LACUNARITY ** i))
        n_pad = cv2.GaussianBlur(n_pad, (0, 0), sigmaX=sigma, sigmaY=sigma)

        # crop back to (hs, ws)
        if pad_small > 0:
            n_blur = wrap_crop_x(n_pad, pad_small, ws)
        else:
            n_blur = n_pad

        # upsample to full res
        n_up = cv2.resize(n_blur, (w, h), interpolation=cv2.INTER_CUBIC)

        out += n_up * amp
        amp_sum += amp
        amp *= float(persistence)

    out /= max(1e-6, amp_sum)
    return _normalize01(out).astype(np.float32)

def scaled_fractal_noise_wrap_x(
    rng: np.random.Generator,
    h: int,
    w: int,
    base_sigma: float,
    octaves: int,
    persistence: float,
    scale: float,
    pad_x: int,
) -> np.ndarray:
    scale = float(max(1e-3, scale))
    sigma = float(base_sigma) * scale
    ds = int(np.clip(round(sigma / 32.0), 1, 8))
    return fractal_noise_fast_wrap_x(
        rng, h, w,
        base_sigma=sigma,
        octaves=int(octaves),
        persistence=float(persistence),
        downsample=ds,
        pad_x=int(pad_x),
    )


def scaled_fractal_noise(
    rng: np.random.Generator,
    h: int,
    w: int,
    base_sigma: float,
    octaves: int,
    persistence: float,
    scale: float,
) -> np.ndarray:
    scale = float(max(1e-3, scale))
    sigma = base_sigma * scale

    # Adaptive downsample: bigger sigma => more safe downsampling
    # tweak 32.0 to taste
    ds = int(np.clip(round(sigma / 32.0), 1, 8))

    return fractal_noise_fast(
        rng, h, w,
        base_sigma=sigma,
        octaves=octaves,
        persistence=persistence,
        downsample=ds,
    )

def fractal_noise_fast(
    rng: np.random.Generator,
    h: int,
    w: int,
    base_sigma: float,
    octaves: int,
    persistence: float,
    downsample: int = 4,   # 2/4/8 are typical; larger = faster, blurrier
) -> np.ndarray:
    """
    Blur-fractal noise, but computed on a downsampled grid then upsampled.
    Similar look, much faster.
    """
    downsample = int(max(1, downsample))

    hs = (h + downsample - 1) // downsample
    ws = (w + downsample - 1) // downsample

    out = np.zeros((h, w), dtype=np.float32)
    amp = 1.0
    amp_sum = 0.0

    # scale sigma into the small grid
    base_sigma_small = base_sigma / downsample

    for i in range(octaves):
        n = rng.random((hs, ws), dtype=np.float32)

        sigma = max(0.8, base_sigma_small / (LACUNARITY ** i))
        n = cv2.GaussianBlur(n, (0, 0), sigmaX=sigma, sigmaY=sigma)

        # upsample to full res
        n_up = cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC)

        out += n_up * amp
        amp_sum += amp
        amp *= persistence

    out /= max(1e-6, amp_sum)
    return _normalize01(out)


def _to_float01_mask(mask_u8: np.ndarray) -> np.ndarray:
    return (mask_u8.astype(np.float32) / 255.0)

def _smoothstep01(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)

def _threshold_soft(x: np.ndarray, thr: float, softness: float) -> np.ndarray:
    """
    Returns ~0 below thr, ~1 above thr, with a soft transition.
    softness in [0,1]. If softness is small, transition is sharp.
    """
    thr = float(np.clip(thr, 0.0, 1.0))
    softness = float(np.clip(softness, 0.0, 1.0))
    if softness <= 1e-6:
        return (x >= thr).astype(np.float32)
    lo = thr - softness * 0.5
    hi = thr + softness * 0.5
    t = (x - lo) / max(1e-6, (hi - lo))
    return _smoothstep01(t).astype(np.float32)

def feather_mask_sdf(mask_u8: np.ndarray, feather_px: float) -> np.ndarray:
    """
    Returns float32 mask in [0,1] with a controlled feather (in pixels) around the boundary.
    Positive inside, negative outside.
    """
    feather_px = float(max(0.0, feather_px))
    m01 = (mask_u8 > 0).astype(np.uint8)

    if feather_px < 0.5:
        return m01.astype(np.float32)

    dist_in  = cv2.distanceTransform(m01, cv2.DIST_L2, 3).astype(np.float32)
    dist_out = cv2.distanceTransform(1 - m01, cv2.DIST_L2, 3).astype(np.float32)

    signed = dist_in - dist_out  # + inside, - outside

    # Map signed distance to [0,1] with smooth transition of width ~2*feather_px
    m = _smoothstep(-feather_px, +feather_px, signed)
    return np.clip(m, 0.0, 1.0).astype(np.float32)


def apply_mountains(
    rng: np.random.Generator,
    heightmap: np.ndarray,
    mountain_mask_u8: np.ndarray,
) -> np.ndarray:
    """
    Mountains = (coarse ridges) minus (fine ridges carver).
    Masked ONLY by mountain polygons (not land).
    """
    h, w = heightmap.shape[:2]

    # --- Coarse range noise ---
    n_coarse = scaled_fractal_noise(
        rng, h, w,
        base_sigma=MOUNTAIN_NOISE_BASE_SIGMA,
        octaves=MOUNTAIN_NOISE_OCTAVES,
        persistence=MOUNTAIN_NOISE_PERSISTENCE,
        scale=MOUNTAIN_NOISE_SCALE,
    )
    ridged_coarse = 1.0 - np.abs(n_coarse * 2.0 - 1.0)
    ridged_coarse = np.power(np.clip(ridged_coarse, 0.0, 1.0), 1.5)

    # --- Fine "carver" noise (higher-frequency) ---
    n_fine = scaled_fractal_noise(
        rng, h, w,
        base_sigma=MOUNTAIN_FINE_NOISE_BASE_SIGMA,
        octaves=MOUNTAIN_FINE_NOISE_OCTAVES,
        persistence=MOUNTAIN_FINE_NOISE_PERSISTENCE,
        scale=MOUNTAIN_FINE_NOISE_SCALE,
    )
    ridged_fine = 1.0 - np.abs(n_fine * 2.0 - 1.0)
    ridged_fine = np.power(np.clip(ridged_fine, 0.0, 1.0), 1.2)

    # Only carve where fine ridges are strong (creates clearer "passes")
    carve_mask = _threshold_soft(ridged_fine, MOUNTAIN_CARVE_THRESHOLD, MOUNTAIN_CARVE_SOFTNESS)

    # Difference of masks
    mountain_field = ridged_coarse - (ridged_fine * carve_mask * MOUNTAIN_CARVE_STRENGTH)
    mountain_field = np.clip(mountain_field, 0.0, 1.0)

    # Feather polygon mask
    m = feather_mask_sdf(mountain_mask_u8, MOUNTAIN_MASK_FEATHER_PX)

    contrib = mountain_field * m
    hm = heightmap + contrib * (MOUNTAIN_STRENGTH * MOUNTAIN_HEIGHT_SCALE)
    return np.clip(hm, 0.0, 1.0).astype(np.float32)

def signed_distance_to_coast_wrap_x(land_mask_u8: np.ndarray, pad_x: int) -> np.ndarray:
    land01 = (land_mask_u8 > 0).astype(np.uint8)  # 0/1

    land01_pad = wrap_pad_x(land01, pad_x)
    water01_pad = (1 - land01_pad).astype(np.uint8)

    # distanceTransform expects non-zero pixels as foreground
    dist_inland_pad = cv2.distanceTransform(land01_pad, cv2.DIST_L2, 3).astype(np.float32)
    dist_offshore_pad = cv2.distanceTransform(water01_pad, cv2.DIST_L2, 3).astype(np.float32)

    signed_pad = dist_inland_pad - dist_offshore_pad
    return wrap_crop_x(signed_pad, pad_x, land01.shape[1]).astype(np.float32)

def gaussian_blur_wrap_x(a: np.ndarray, sigma: float, pad_x: int) -> np.ndarray:
    a_pad = wrap_pad_x(a, pad_x)
    a_pad = cv2.GaussianBlur(a_pad, (0, 0), sigmaX=float(sigma), sigmaY=float(sigma))
    return wrap_crop_x(a_pad, pad_x, a.shape[1])

def make_roughness_field(rng: np.random.Generator, h: int, w: int) -> np.ndarray:
    r = rng.random((h, w), dtype=np.float32)
    r = gaussian_blur_wrap_x(r, sigma=float(ROUGHNESS_SIGMA), pad_x=WRAP_PAD_X)
    r = _normalize01(r)
    r = np.power(r, ROUGHNESS_GAMMA)
    r = ROUGHNESS_MIN + (1.0 - ROUGHNESS_MIN) * r
    return np.clip(r, 0.0, ROUGHNESS_MAX).astype(np.float32)

def apply_coasts_and_archipelagos(land_mask_u8: np.ndarray, seed=None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    h, w = land_mask_u8.shape[:2]

    signed = signed_distance_to_coast_wrap_x(land_mask_u8, pad_x=WRAP_PAD_X)

    # Base SDF height (same as before)
    base = float(SEA_LEVEL) + (signed / max(1e-6, float(SDF_SCALE)))
    hm = np.clip(base, 0.0, 1.0).astype(np.float32)

    rough = make_roughness_field(rng, h, w)

    # ------------------------------------------------------------------
    # IMPORTANT CHANGE:
    # Build coast + offshore bands from SIGNED DISTANCE (PX), not hm0.
    # This removes “lake size” artifacts and makes interior/exterior consistent.
    # ------------------------------------------------------------------
    coast_width_px = float(COAST_WIDTH)
    arch_width_px  = float(ARCH_WIDTH)

    # Coast band: symmetric around shoreline (both land & water)
    shore_dist_px = np.abs(signed)  # 0 at shoreline, grows both sides
    coast_weight = np.exp(-shore_dist_px / max(1e-6, coast_width_px)).astype(np.float32)

    # Soft core to avoid 1px ringing at the seam
    sea_soft_px = 2.0
    coast_weight *= _smoothstep(0.0, sea_soft_px, (coast_width_px - shore_dist_px))

    # Coast roughening
    coast_noise = scaled_fractal_noise_wrap_x(
        rng, h, w,
        base_sigma=COAST_NOISE_BASE_SIGMA,
        octaves=COAST_NOISE_OCTAVES,
        persistence=COAST_NOISE_PERSISTENCE,
        scale=COAST_NOISE_SCALE,
        pad_x=WRAP_PAD_X,
    )
    coast_noise = (coast_noise - 0.5) * 2.0  # [-1, 1]
    hm = hm + coast_noise * coast_weight * (COAST_STRENGTH * rough)

    # Archipelagos: depend on distance INTO WATER (px), not on depth in height units
    offshore_px = np.maximum(0.0, -signed).astype(np.float32)  # 0 on/above shore, grows into water

    water_gate = _smoothstep(0.0, sea_soft_px, offshore_px)  # smooth ramp starting at shoreline
    water_band = np.exp(-offshore_px / max(1e-6, arch_width_px)).astype(np.float32) * water_gate

    island_noise = scaled_fractal_noise_wrap_x(
        rng, h, w,
        base_sigma=ISLAND_NOISE_BASE_SIGMA,
        octaves=ISLAND_NOISE_OCTAVES,
        persistence=ISLAND_NOISE_PERSISTENCE,
        scale=ISLAND_NOISE_SCALE,
        pad_x=WRAP_PAD_X,
    )
    island_noise = np.clip((island_noise - 0.55) / 0.45, 0.0, 1.0)

    rough2 = rough * rough
    hm = hm + island_noise * water_band * (ARCH_STRENGTH * rough2)

    return np.clip(hm, 0.0, 1.0).astype(np.float32)

# TODO: This fixes the coastline inside the polygon vs outside the polygon mismatch but results in a much more boring, much tighter to the polygon coastline -> fix this
# def apply_coasts_and_archipelagos(land_mask_u8: np.ndarray, seed=None) -> np.ndarray:
#     rng = np.random.default_rng(seed)
#     h, w = land_mask_u8.shape[:2]

#     # Base shoreline (polygon)
#     signed0 = signed_distance_to_coast(land_mask_u8).astype(np.float32)  # +inland, -water (PX)

#     rough = make_roughness_field(rng, h, w)

#     coast_width_px = float(COAST_WIDTH)
#     arch_width_px  = float(ARCH_WIDTH)

#     sea_soft_px = 2.0

#     # ---------
#     # 1) COAST: compute a displacement in PX and apply it to the signed distance
#     # ---------
#     shore_dist_px = np.abs(signed0)
#     coast_w = np.exp(-shore_dist_px / max(1e-6, coast_width_px)).astype(np.float32)
#     coast_w *= _smoothstep(0.0, sea_soft_px, (coast_width_px - shore_dist_px))

#     coast_noise = scaled_fractal_noise(
#         rng, h, w,
#         base_sigma=COAST_NOISE_BASE_SIGMA,
#         octaves=COAST_NOISE_OCTAVES,
#         persistence=COAST_NOISE_PERSISTENCE,
#         scale=COAST_NOISE_SCALE,
#     ).astype(np.float32)
#     coast_noise = (coast_noise - 0.5) * 2.0  # [-1,1]

#     # IMPORTANT: displacement is in PX (not height units)
#     # This means you are literally moving the shoreline in/out.
#     coast_disp_px = coast_noise * (COAST_STRENGTH * coast_width_px) * (rough) * coast_w

#     signed1 = signed0 + coast_disp_px

#     # ---------
#     # 2) ARCHIPELAGOS: gate from the *moved* shoreline (signed1), not signed0
#     # ---------
#     offshore_px = np.maximum(0.0, -signed1).astype(np.float32)

#     water_gate = _smoothstep(0.0, sea_soft_px, offshore_px)
#     water_band = np.exp(-offshore_px / max(1e-6, arch_width_px)).astype(np.float32) * water_gate

#     island_noise = scaled_fractal_noise(
#         rng, h, w,
#         base_sigma=ISLAND_NOISE_BASE_SIGMA,
#         octaves=ISLAND_NOISE_OCTAVES,
#         persistence=ISLAND_NOISE_PERSISTENCE,
#         scale=ISLAND_NOISE_SCALE,
#     ).astype(np.float32)
#     island_noise = np.clip((island_noise - 0.55) / 0.45, 0.0, 1.0)

#     rough2 = rough * rough

#     # Archipelago "lift" should also be in PX so it behaves like creating landforms relative to shore.
#     # Positive lift means pushing signed distance toward land (less negative offshore).
#     arch_disp_px = island_noise * (ARCH_STRENGTH * arch_width_px) * rough2 * water_band

#     signed2 = signed1 + arch_disp_px

#     # ---------
#     # 3) Convert final signed distance field -> heightmap (single consistent mapping)
#     # ---------
#     hm = float(SEA_LEVEL) + (signed2 / max(1e-6, float(SDF_SCALE)))
#     return np.clip(hm, 0.0, 1.0).astype(np.float32)


def _smoothstep(a: float, b: float, x: np.ndarray) -> np.ndarray:
    a = float(a); b = float(b)
    t = (x - a) / max(1e-6, (b - a))
    t = np.clip(t, 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)

def apply_ocean_relief(
    rng: np.random.Generator,
    heightmap: np.ndarray,
    *,
    sea_level: float,
) -> np.ndarray:
    """
    Adds underwater-only relief (trenches + seamounts), fades in with depth,
    and clamps to remain strictly below sea level.
    """
    hm = heightmap.astype(np.float32).copy()
    h, w = hm.shape[:2]
    sea_level = float(sea_level)

    ocean = (hm < sea_level)
    if not np.any(ocean):
        return hm

    # Depth normalized: 0 at shore, 1 at deepest possible (hm ~ 0)
    depth01 = (sea_level - hm) / max(1e-6, sea_level)
    depth01 = np.clip(depth01, 0.0, 1.0).astype(np.float32)

    # Fade relief in with depth (protect shelf / nearshore)
    fade = _smoothstep(OCEAN_RELIEF_DEPTH_START, OCEAN_RELIEF_DEPTH_FULL, depth01)
    fade = np.power(fade, float(max(1e-6, OCEAN_RELIEF_DEPTH_GAMMA))).astype(np.float32)

    # --- Base ocean noise (large-scale) ---
    n0 = scaled_fractal_noise_wrap_x(
        rng, h, w,
        base_sigma=OCEAN_NOISE_BASE_SIGMA,
        octaves=OCEAN_NOISE_OCTAVES,
        persistence=OCEAN_NOISE_PERSISTENCE,
        scale=OCEAN_NOISE_SCALE,
        pad_x=WRAP_PAD_X,
    )

    # Ridged transform (0..1). High along "ridges/lines".
    ridged0 = 1.0 - np.abs(n0 * 2.0 - 1.0)
    ridged0 = np.power(np.clip(ridged0, 0.0, 1.0), float(max(1e-6, OCEAN_RIDGE_POWER))).astype(np.float32)

    # Trench mask: invert ridged so trenches occupy the complementary "channels"
    trench0 = 1.0 - ridged0
    trench0 = np.power(np.clip(trench0, 0.0, 1.0), float(max(1e-6, OCEAN_TRENCH_POWER))).astype(np.float32)

    # --- Fine detail noise (adds small seafloor complexity) ---
    nf = scaled_fractal_noise_wrap_x(
        rng, h, w,
        base_sigma=OCEAN_FINE_BASE_SIGMA,
        octaves=OCEAN_FINE_OCTAVES,
        persistence=OCEAN_FINE_PERSISTENCE,
        scale=OCEAN_FINE_SCALE,
        pad_x=WRAP_PAD_X,
    )
    fine = (nf - 0.5) * 2.0  # [-1,1]
    fine = fine.astype(np.float32)

    # Combine: seamounts raise, trenches lower
    # Note: both are modulated by 'fade' so shelf stays clean.
    relief = np.zeros((h, w), dtype=np.float32)

    # seamounts: use ridged0 (positive)
    relief += ridged0 * (float(OCEAN_SEAMOUNT_STRENGTH))

    # trenches: subtract trench0 (negative)
    relief -= trench0 * (float(OCEAN_TRENCH_STRENGTH))

    # add a smaller signed fine component
    relief += fine * float(OCEAN_FINE_STRENGTH)

    # normalize-ish: relief is roughly [-something, +something], keep it bounded
    # (This avoids rare extreme spikes when parameters are pushed.)
    relief = np.clip(relief, -2.0, 2.0)

    hm2 = hm.copy()
    hm2[ocean] = hm[ocean] + relief[ocean] * (float(OCEAN_RELIEF_STRENGTH) * fade[ocean])

    # Safety clamp: ocean must remain below sea level
    hm2[ocean] = np.minimum(hm2[ocean], sea_level - float(OCEAN_SURFACE_EPS))
    hm2 = np.clip(hm2, 0.0, 1.0).astype(np.float32)
    return hm2

def _normalize_vec2(vx: float, vy: float) -> tuple[float, float]:
    n = float(np.hypot(vx, vy))
    if n <= 1e-9:
        return 0.0, 0.0
    return vx / n, vy / n

def _clamp_xy(p: tuple[float, float], w: int, h: int) -> tuple[float, float]:
    return (float(np.clip(p[0], 0.0, w - 1.0)),
            float(np.clip(p[1], 0.0, h - 1.0)))

def _lerp2(a: tuple[float, float], b: tuple[float, float], t: float) -> tuple[float, float]:
    return (a[0] + (b[0] - a[0]) * float(t),
            a[1] + (b[1] - a[1]) * float(t))

def _unit_and_perp(p0: tuple[float, float], p1: tuple[float, float]) -> tuple[tuple[float,float], tuple[float,float], float]:
    vx = float(p1[0] - p0[0])
    vy = float(p1[1] - p0[1])
    L = float(np.hypot(vx, vy))
    if L < 1e-6:
        return (0.0, 0.0), (0.0, 0.0), 0.0
    ux, uy = vx / L, vy / L
    px, py = -uy, ux
    return (ux, uy), (px, py), L

def build_guided_knots(
    rng: np.random.Generator,
    start_xy: tuple[int, int],
    end_xy: tuple[int, int],
    w_img: int,
    h_img: int,
    spacing_px: float,
    guide_half_width_px: float,
    along_jitter_frac: float = 0.35,
    fade_to_zero_at_ends: bool = True,
) -> list[tuple[float, float]]:
    """
    Returns knots including endpoints.
    Knots are near the straight chord, with perpendicular scatter controlled by guide_half_width_px.
    """
    p0 = (float(start_xy[0]), float(start_xy[1]))
    pN = (float(end_xy[0]), float(end_xy[1]))
    (ux, uy), (px, py), L = _unit_and_perp(p0, pN)

    if L < 2.0:
        return [p0, pN]

    # how many segments based on chord length and desired spacing
    step = float(max(2.0, spacing_px))
    n_segs = int(max(1, np.floor(L / step)))
    n_knots = n_segs + 1  # inclusive endpoints

    # base t positions, then jitter interior ones
    ts = np.linspace(0.0, 1.0, n_knots, dtype=np.float32)

    if n_knots > 2:
        max_j = float(along_jitter_frac) / float(n_knots)  # jitter in t-space
        for i in range(1, n_knots - 1):
            ts[i] += float(rng.uniform(-max_j, max_j))
        ts = np.clip(ts, 0.0, 1.0)
        ts.sort()

    knots: list[tuple[float, float]] = []
    for i, t in enumerate(ts):
        base = _lerp2(p0, pN, float(t))

        # optional fade so start/end remain anchored
        fade = 1.0
        if fade_to_zero_at_ends:
            # sin(pi*t) is 0 at ends, 1 at middle
            fade = float(np.sin(np.pi * float(t)))

        off = float(rng.uniform(-guide_half_width_px, guide_half_width_px)) * fade
        pt = (base[0] + px * off, base[1] + py * off)
        knots.append(_clamp_xy(pt, w_img, h_img))

    # ensure exact endpoints
    knots[0] = _clamp_xy(p0, w_img, h_img)
    knots[-1] = _clamp_xy(pN, w_img, h_img)
    return knots

def extend_polyline_endpoint(
    mask_u8: np.ndarray,
    p_prev: tuple[int, int],
    p_end: tuple[int, int],
    thickness: int,
    extend_px: int,
    solid: bool = True,
) -> None:
    """
    Draw a short segment from p_end extending extend_px pixels in the direction (p_prev -> p_end).
    Only affects the endpoint.
    """
    x0, y0 = p_prev
    x1, y1 = p_end

    vx = float(x1 - x0)
    vy = float(y1 - y0)
    n = float(np.hypot(vx, vy))
    if n < 1e-6:
        return

    ux = vx / n
    uy = vy / n

    x2 = int(round(x1 + ux * float(extend_px)))
    y2 = int(round(y1 + uy * float(extend_px)))

    h, w = mask_u8.shape[:2]
    x2 = int(np.clip(x2, 0, w - 1))
    y2 = int(np.clip(y2, 0, h - 1))

    line_type = cv2.LINE_8 if solid else cv2.LINE_AA
    cv2.line(
        mask_u8,
        (int(x1), int(y1)),
        (int(x2), int(y2)),
        255,
        thickness=int(max(1, thickness)),
        lineType=line_type,
    )


def bezier_cubic_polyline(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    n_samples: int,
) -> np.ndarray:
    """
    Returns Nx1x2 int32 polyline samples for a cubic Bezier curve.
    """
    n_samples = int(max(2, n_samples))
    t = np.linspace(0.0, 1.0, n_samples, dtype=np.float32)
    omt = (1.0 - t)

    # Bernstein basis
    b0 = omt * omt * omt
    b1 = 3.0 * omt * omt * t
    b2 = 3.0 * omt * t * t
    b3 = t * t * t

    x = b0 * p0[0] + b1 * p1[0] + b2 * p2[0] + b3 * p3[0]
    y = b0 * p0[1] + b1 * p1[1] + b2 * p2[1] + b3 * p3[1]

    pts = np.stack([x, y], axis=1)
    pts = np.round(pts).astype(np.int32)

    # Remove consecutive duplicates (helps OpenCV polylines)
    if pts.shape[0] >= 2:
        keep = np.ones((pts.shape[0],), dtype=bool)
        keep[1:] = np.any(pts[1:] != pts[:-1], axis=1)
        pts = pts[keep]

    return pts.reshape((-1, 1, 2))


def draw_bezier_on_mask(mask: np.ndarray, pts: np.ndarray, thickness: int) -> None:
    if pts.shape[0] < 2:
        return
    cv2.polylines(
        mask,
        [pts],
        isClosed=False,
        color=255,
        thickness=int(max(1, thickness)),
        lineType=cv2.LINE_AA,
    )

def draw_catmull_rom_chain_on_mask(
    mask_u8: np.ndarray,
    knots: list[tuple[float, float]],
    thickness: int,
    tension: float = 0.0,
    debug_bezier_ctrl_pts: list[tuple[float, float]] | None = None,  # NEW
) -> None:
    """
    Draws a C1-continuous spline through knots using Catmull–Rom converted to cubic Beziers.
    """
    h, w = mask_u8.shape[:2]
    n = len(knots)
    if n < 2:
        return

    tension = float(np.clip(tension, 0.0, 1.0))
    s = (1.0 - tension) / 6.0  # Catmull-Rom -> Bezier scale

    def clamp(p: tuple[float, float]) -> tuple[float, float]:
        return (float(np.clip(p[0], 0.0, w - 1.0)),
                float(np.clip(p[1], 0.0, h - 1.0)))

    # helper to fetch with endpoint replication
    def K(i: int) -> np.ndarray:
        i = int(np.clip(i, 0, n - 1))
        return np.array([knots[i][0], knots[i][1]], dtype=np.float32)

    for i in range(n - 1):
        k0 = K(i - 1)
        k1 = K(i)
        k2 = K(i + 1)
        k3 = K(i + 2)

        # Convert segment k1->k2 into cubic Bezier control points
        b0 = k1
        b3 = k2
        b1 = k1 + (k2 - k0) * s
        b2 = k2 - (k3 - k1) * s

        p0 = clamp((float(b0[0]), float(b0[1])))
        p1 = clamp((float(b1[0]), float(b1[1])))
        p2 = clamp((float(b2[0]), float(b2[1])))
        p3 = clamp((float(b3[0]), float(b3[1])))

        if debug_bezier_ctrl_pts is not None:
            # Store Bezier control points (P1, P2) for this segment
            debug_bezier_ctrl_pts.append((p1[0], p1[1]))
            debug_bezier_ctrl_pts.append((p2[0], p2[1]))

        seg_len = float(np.hypot(p3[0] - p0[0], p3[1] - p0[1]))
        if seg_len < 2.0:
            continue

        n_samples = int(np.clip(
            max(RIVER_BEZIER_SAMPLES_MIN, int(seg_len * float(RIVER_BEZIER_SAMPLES_PER_PX))),
            RIVER_BEZIER_SAMPLES_MIN,
            RIVER_BEZIER_SAMPLES_MAX,
        ))

        pts = bezier_cubic_polyline(p0, p1, p2, p3, n_samples=n_samples)
        draw_bezier_on_mask(mask_u8, pts, thickness=int(max(1, thickness)))

def catmull_rom_to_polyline(
    knots: list[tuple[float, float]],
    w: int,
    h: int,
    tension: float = 0.1,
    sample_step_px: float = 2.0,  # smaller = denser
) -> np.ndarray:
    """
    Returns (N,2) float32 points sampled along a Catmull–Rom spline through knots.
    Uses your Catmull→Bezier conversion, but *returns points* instead of drawing.
    """
    n = len(knots)
    if n < 2:
        return np.zeros((0, 2), dtype=np.float32)

    tension = float(np.clip(tension, 0.0, 1.0))
    s = (1.0 - tension) / 6.0

    def clamp(p: tuple[float, float]) -> tuple[float, float]:
        return (float(np.clip(p[0], 0.0, w - 1.0)),
                float(np.clip(p[1], 0.0, h - 1.0)))

    def K(i: int) -> np.ndarray:
        i = int(np.clip(i, 0, n - 1))
        return np.array([knots[i][0], knots[i][1]], dtype=np.float32)

    out_pts: list[np.ndarray] = []

    for i in range(n - 1):
        k0 = K(i - 1)
        k1 = K(i)
        k2 = K(i + 1)
        k3 = K(i + 2)

        b0 = k1
        b3 = k2
        b1 = k1 + (k2 - k0) * s
        b2 = k2 - (k3 - k1) * s

        p0 = clamp((float(b0[0]), float(b0[1])))
        p1 = clamp((float(b1[0]), float(b1[1])))
        p2 = clamp((float(b2[0]), float(b2[1])))
        p3 = clamp((float(b3[0]), float(b3[1])))

        seg_len = float(np.hypot(p3[0] - p0[0], p3[1] - p0[1]))
        if seg_len < 1.0:
            continue

        n_samples = int(max(2, round(seg_len / max(1e-6, float(sample_step_px)))))
        pts_i = bezier_cubic_polyline(p0, p1, p2, p3, n_samples=n_samples).reshape(-1, 2).astype(np.float32)

        # avoid duplicating segment endpoints
        if out_pts and pts_i.shape[0] > 0:
            if np.allclose(out_pts[-1][-1], pts_i[0], atol=0.5):
                pts_i = pts_i[1:]

        if pts_i.shape[0] > 0:
            out_pts.append(pts_i)

    if not out_pts:
        return np.zeros((0, 2), dtype=np.float32)

    poly = np.vstack(out_pts)
    return poly

def _smooth_1d_noise(rng: np.random.Generator, n: int, sigma: float) -> np.ndarray:
    """
    Returns (n,) float32 in ~[-1,1], smooth along index axis.
    """
    if n <= 0:
        return np.zeros((0,), dtype=np.float32)

    a = rng.standard_normal(n).astype(np.float32)
    # cv2 GaussianBlur wants 2D; treat as 1xN
    a2 = a[None, :]
    a2 = cv2.GaussianBlur(a2, (0, 0), sigmaX=float(max(0.1, sigma)), sigmaY=0.0)
    a = a2[0]

    mn = float(a.min())
    mx = float(a.max())
    if mx <= mn:
        return np.zeros((n,), dtype=np.float32)
    a = (a - mn) / (mx - mn)  # [0,1]
    a = (a * 2.0 - 1.0)       # [-1,1]
    return a.astype(np.float32)

def _polyline_arc_lengths(poly: np.ndarray) -> tuple[np.ndarray, float]:
    """
    poly: (N,2) float32
    returns s: (N,) cumulative arc length, and total length
    """
    if poly.shape[0] < 2:
        return np.zeros((poly.shape[0],), dtype=np.float32), 0.0
    d = np.diff(poly, axis=0)
    seg = np.hypot(d[:, 0], d[:, 1]).astype(np.float32)
    s = np.zeros((poly.shape[0],), dtype=np.float32)
    s[1:] = np.cumsum(seg)
    return s, float(s[-1])

def _tangent_and_normal(poly: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns T, N for each poly point (N,2). Uses central differences.
    """
    n = poly.shape[0]
    if n == 0:
        return np.zeros((0,2), np.float32), np.zeros((0,2), np.float32)

    # tangent via finite differences
    d = np.zeros_like(poly, dtype=np.float32)
    if n >= 2:
        d[0]  = poly[1] - poly[0]
        d[-1] = poly[-1] - poly[-2]
    if n >= 3:
        d[1:-1] = poly[2:] - poly[:-2]

    # normalize
    lens = np.hypot(d[:, 0], d[:, 1]).astype(np.float32)
    lens = np.maximum(lens, 1e-6)
    T = (d.T / lens).T

    # normal = rotate tangent
    N = np.stack([-T[:, 1], T[:, 0]], axis=1).astype(np.float32)
    return T, N

def meander_polyline_from_guide(
    rng: np.random.Generator,
    guide_poly: np.ndarray,              # (N,2) float32
    guide_half_width_px: float,
    max_offset_mult: float = 2.5,        # >1 allows horseshoes if width is large enough
    end_fade_power: float = 1.0,         # higher => straighter near endpoints
    # noise controls in *index space* (because guide_poly is approximately uniform step)
    sigma_lo: float = 120.0,             # big sigma = long meanders
    sigma_mid: float = 35.0,
    amp_lo: float = 1.0,                 # relative weights
    amp_mid: float = 0.6,
    # optional sine meander in arc-length space
    sine_strength: float = 0.8,          # 0 disables
    sine_wavelength_px_range: tuple[float,float] = (250.0, 900.0),
) -> np.ndarray:
    """
    Returns (N,2) float32: laterally offset version of guide_poly.
    """
    n = guide_poly.shape[0]
    if n < 2:
        return guide_poly.copy()

    s, L = _polyline_arc_lengths(guide_poly)
    if L < 1.0:
        return guide_poly.copy()

    T, Nrm = _tangent_and_normal(guide_poly)

    # smooth random fields
    lo = _smooth_1d_noise(rng, n, sigma=sigma_lo)
    mid = _smooth_1d_noise(rng, n, sigma=sigma_mid)

    # endpoint fade (keeps start/stop stable)
    t = (s / max(1e-6, L)).astype(np.float32)  # 0..1
    fade = np.sin(np.pi * t)
    fade = np.power(np.clip(fade, 0.0, 1.0), float(max(0.01, end_fade_power))).astype(np.float32)

    # sine meander (helps produce recognizable big loops)
    sine = np.zeros((n,), dtype=np.float32)
    if sine_strength > 1e-6:
        wl0 = float(rng.uniform(*sine_wavelength_px_range))
        phase = float(rng.uniform(0.0, 2.0 * np.pi))
        sine = np.sin((2.0 * np.pi * (s / max(1e-6, wl0))) + phase).astype(np.float32)

        # slow wavelength/phase drift by modulating phase a bit
        drift = _smooth_1d_noise(rng, n, sigma=max(10.0, sigma_lo * 0.35))
        sine = np.sin((2.0 * np.pi * (s / max(1e-6, wl0))) + phase + drift * 1.5).astype(np.float32)

    # total offset in pixels
    # NOTE: scaling by guide_half_width means: increase guide width to permit larger horseshoes.
    offset = (amp_lo * lo + amp_mid * mid + float(sine_strength) * sine) * fade
    max_off = float(max_offset_mult) * float(guide_half_width_px)
    offset = np.clip(offset * float(guide_half_width_px), -max_off, +max_off).astype(np.float32)

    # apply offsets along normal
    out = guide_poly + (Nrm * offset[:, None]).astype(np.float32)

    return out.astype(np.float32)

def polyline_to_knots_by_spacing(poly: np.ndarray, knot_spacing_px: float) -> list[tuple[float, float]]:
    """
    Take a dense polyline and pick knots roughly every knot_spacing_px along arc length.
    """
    if poly.shape[0] == 0:
        return []
    if poly.shape[0] == 1:
        return [(float(poly[0,0]), float(poly[0,1]))]

    s, L = _polyline_arc_lengths(poly)
    if L < 1e-6:
        return [(float(poly[0,0]), float(poly[0,1])), (float(poly[-1,0]), float(poly[-1,1]))]

    step = float(max(1.0, knot_spacing_px))
    targets = np.arange(0.0, L + step, step, dtype=np.float32)

    knots: list[tuple[float, float]] = []
    j = 0
    for st in targets:
        while j + 1 < s.shape[0] and s[j + 1] < st:
            j += 1
        knots.append((float(poly[j, 0]), float(poly[j, 1])))

    # ensure exact endpoints
    knots[0] = (float(poly[0, 0]), float(poly[0, 1]))
    knots[-1] = (float(poly[-1, 0]), float(poly[-1, 1]))

    # remove near-duplicates
    out: list[tuple[float, float]] = [knots[0]]
    for p in knots[1:]:
        if (abs(p[0] - out[-1][0]) + abs(p[1] - out[-1][1])) >= 0.5:
            out.append(p)
    return out

def draw_guided_meandering_catmull_rom(
    mask_u8: np.ndarray,
    rng: np.random.Generator,
    guide_knots: list[tuple[float, float]],
    thickness: int,
    guide_tension: float = 0.25,
    guide_sample_step_px: float = 2.0,
    fine_knot_spacing_px: float = 18.0,
    fine_tension: float = 0.0,
    max_offset_mult: float = 2.8,
    end_fade_power: float = 1.1,
    sigma_lo: float = 140.0,
    sigma_mid: float = 40.0,
    sine_strength: float = 0.9,
    debug_rec: dict | None = None,   # NEW
) -> None:

    h, w = mask_u8.shape[:2]
    if len(guide_knots) < 2:
        return

    # 1) guide spline -> dense polyline
    guide_poly = catmull_rom_to_polyline(
        knots=guide_knots,
        w=w, h=h,
        tension=guide_tension,
        sample_step_px=guide_sample_step_px,
    )
    if guide_poly.shape[0] < 2:
        return

    # 2) meander field around guide
    meander_poly = meander_polyline_from_guide(
        rng=rng,
        guide_poly=guide_poly,
        guide_half_width_px=float(RIVER_GUIDE_HALF_WIDTH_PX),
        max_offset_mult=max_offset_mult,
        end_fade_power=end_fade_power,
        sigma_lo=sigma_lo,
        sigma_mid=sigma_mid,
        amp_lo=1.0,
        amp_mid=0.55,
        sine_strength=sine_strength,
        sine_wavelength_px_range=(250.0, 900.0),
    )

    # clamp to image bounds
    meander_poly[:, 0] = np.clip(meander_poly[:, 0], 0.0, float(w - 1))
    meander_poly[:, 1] = np.clip(meander_poly[:, 1], 0.0, float(h - 1))

    # 3) downsample to "fine knots" and draw final Catmull–Rom
    fine_knots = polyline_to_knots_by_spacing(meander_poly, knot_spacing_px=fine_knot_spacing_px)
    if len(fine_knots) < 2:
        return
    
    if debug_rec is not None:
        debug_rec["guide_knots"] = guide_knots[:]              # list of (x,y)
        debug_rec["guide_poly"]  = guide_poly.copy()           # (N,2) float32
        debug_rec["fine_knots"]  = fine_knots[:]               # list of (x,y)
        debug_rec["bezier_ctrl_pts"] = []                      # will be filled below


    ctrl_out = None
    if debug_rec is not None:
        ctrl_out = debug_rec["bezier_ctrl_pts"]

    draw_catmull_rom_chain_on_mask(
        mask_u8=mask_u8,
        knots=fine_knots,
        thickness=int(max(1, thickness)),
        tension=float(fine_tension),
        debug_bezier_ctrl_pts=ctrl_out,   # NEW
    )


    # Endpoint cap (pushes river into ocean / into other rivers)
    if RIVER_ENDPOINT_EXTEND_PX > 0 and len(fine_knots) >= 2:
        p_prev = (int(round(fine_knots[-2][0])), int(round(fine_knots[-2][1])))
        p_end  = (int(round(fine_knots[-1][0])), int(round(fine_knots[-1][1])))
        extend_polyline_endpoint(
            mask_u8=mask_u8,
            p_prev=p_prev,
            p_end=p_end,
            thickness=int(max(4, thickness)),
            extend_px=int(RIVER_ENDPOINT_EXTEND_PX),
            solid=bool(RIVER_ENDPOINT_FORCE_SOLID),
        )

def pick_random_start_xy(
    rng: np.random.Generator,
    hm_work: np.ndarray,
    river_mask_u8: np.ndarray,
    target_level: float,
    min_start_height: float,
    max_tries: int = 20000,
) -> tuple[int, int] | None:
    h, w = hm_work.shape[:2]
    target_level = float(target_level)
    min_start_height = float(min_start_height)

    for _ in range(int(max_tries)):
        x = int(rng.integers(0, w))
        y = int(rng.integers(0, h))
        hv = float(hm_work[y, x])

        # "invalid" = too low to be a river source
        if hv <= max(target_level + 1e-6, min_start_height):
            continue

        # optional: avoid starting inside an existing river
        if river_mask_u8[y, x] > 0:
            continue

        return x, y

    return None

def filter_small_components(binary_u8: np.ndarray, min_area_px: int) -> np.ndarray:
    """
    binary_u8: 0/255 mask
    Removes connected components with area < min_area_px.
    Returns 0/255 mask.
    """
    assert binary_u8.dtype == np.uint8
    mask01 = (binary_u8 > 0).astype(np.uint8)

    # 8-connectivity typically best for blobs
    num, lbl, stats, _ = cv2.connectedComponentsWithStats(mask01, connectivity=8)
    # stats: [label] -> [x, y, w, h, area]
    out = np.zeros_like(mask01)

    for k in range(1, num):  # skip background 0
        area = int(stats[k, cv2.CC_STAT_AREA])
        if area >= int(min_area_px):
            out[lbl == k] = 1

    return (out * 255).astype(np.uint8)

class RiverSpatialIndex:
    def __init__(self, w: int, h: int, cell: int = 32):
        self.w = w
        self.h = h
        self.cell = int(cell)
        self.grid = defaultdict(list)  # (gx,gy) -> list[(x,y)]
        self.count = 0

    def _key(self, x: int, y: int) -> tuple[int, int]:
        return (x // self.cell, y // self.cell)

    def add_points(self, pts_xy: np.ndarray, stride: int = 8) -> None:
        """
        pts_xy: (N,2) int32 array of (x,y) river pixels.
        stride: keep every Nth point (subsample) to reduce memory/time.
        """
        if pts_xy.size == 0:
            return
        pts_xy = pts_xy[::max(1, int(stride))]
        for x, y in pts_xy:
            k = self._key(int(x), int(y))
            self.grid[k].append((int(x), int(y)))
        self.count += pts_xy.shape[0]

    def query_nearest(self, x: int, y: int, max_dist: float) -> tuple[int, int] | None:
        """
        Returns nearest indexed point within max_dist, else None.
        """
        max_dist = float(max_dist)
        best_d2 = max_dist * max_dist
        best = None

        gx0, gy0 = self._key(x, y)
        r = int(math.ceil(max_dist / self.cell))

        # Optional prune: if grid is sparse and r is big, bail early.
        if not self.grid:
            return None

        for dy in range(-r, r + 1):
            gy = gy0 + dy
            for dx in range(-r, r + 1):
                gx = gx0 + dx
                pts = self.grid.get((gx, gy))
                if not pts:
                    continue

                # Cell-level lower bound pruning (AABB distance from query to cell)
                # Compute min possible d2 from point to this cell bounding box.
                x_min = gx * self.cell
                y_min = gy * self.cell
                x_max = x_min + (self.cell - 1)
                y_max = y_min + (self.cell - 1)

                cx = x if x_min <= x <= x_max else (x_min if x < x_min else x_max)
                cy = y if y_min <= y <= y_max else (y_min if y < y_min else y_max)
                lb_d2 = float((x - cx) * (x - cx) + (y - cy) * (y - cy))
                if lb_d2 >= best_d2:
                    continue

                # Point-level check
                for px, py in pts:
                    dxp = float(px - x)
                    dyp = float(py - y)
                    d2 = dxp * dxp + dyp * dyp
                    if d2 < best_d2:
                        best_d2 = d2
                        best = (px, py)

        return best

def generate_rivers_mask_hm_only(
    rng: np.random.Generator,
    heightmap: np.ndarray,
    num_rivers: int,
    target_level: float,
    debug_rivers: list[dict] | None = None,
) -> np.ndarray:
    h, w = heightmap.shape[:2]
    river_mask_u8 = np.zeros((h, w), dtype=np.uint8)

    target_level = float(target_level)
    hm = heightmap.astype(np.float32)

    # --- Helpers must be defined BEFORE first use ---
    def build_nearest_target_struct(target_u8: np.ndarray):
        target_bool = (target_u8 > 0)
        inv = (~target_bool).astype(np.uint8)  # 0 at targets, 1 elsewhere
        _, labels = cv2.distanceTransformWithLabels(
            inv, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL
        )
        labels = labels.astype(np.int32)
        ys0, xs0 = np.where(inv == 0)  # target pixels
        return labels, xs0.astype(np.int32), ys0.astype(np.int32)

    def get_nearest_from_labels(labels, xs0, ys0, x, y):
        lab = int(labels[y, x])
        if lab <= 0:
            return None
        idx = lab - 1
        if 0 <= idx < xs0.size:
            return int(xs0[idx]), int(ys0[idx])
        return None

    # base target: anything at/under target_level, cleaned
    base_target_u8 = ((hm <= target_level).astype(np.uint8) * 255)
    base_target_u8 = filter_small_components(base_target_u8, min_area_px=10_000)

    base_labels, base_xs0, base_ys0 = build_nearest_target_struct(base_target_u8)

    river_index = RiverSpatialIndex(w, h, cell=32)  # joining target structure
    # Note: you can later use a dilated “target” if you want rivers to join more aggressively

    for river_i in range(int(num_rivers)):

        # --- Find a start point and a nearby target (ocean OR existing river) ---
        x = y = tx = ty = None
        found_pair = False

        for _ in range(int(RIVER_START_PAIR_MAX_TRIES)):
            start = pick_random_start_xy(
                rng=rng,
                hm_work=hm,
                river_mask_u8=river_mask_u8,
                target_level=target_level,
                min_start_height=RIVER_START_MIN_HEIGHT,
            )
            if start is None:
                break

            sx, sy = start

            # nearest ocean/lowland (base target)
            t_base = get_nearest_from_labels(base_labels, base_xs0, base_ys0, sx, sy)
            if t_base is None:
                continue
            bx, by = t_base
            d_base = float(np.hypot(bx - sx, by - sy))

            # nearest existing river pixel (optional)
            t_riv = river_index.query_nearest(sx, sy, max_dist=RIVER_MAX_CHORD_PX)
            if t_riv is not None:
                rx, ry = t_riv
                d_riv = float(np.hypot(rx - sx, ry - sy))
            else:
                d_riv = 1e30

            # must be within max chord to *some* target
            if min(d_base, d_riv) > float(RIVER_MAX_CHORD_PX):
                continue

            # choose closer target
            if d_riv < d_base:
                tx, ty = rx, ry
            else:
                tx, ty = bx, by

            # IMPORTANT: commit start coords
            x, y = sx, sy
            found_pair = True
            break

        if not found_pair or x is None or y is None or tx is None or ty is None:
            print(f"[river {river_i}] no start/target pair within max chord; stopping.")
            break

        thickness = int(max(1, round(float(RIVER_THICKNESS_START))))

        knots = build_guided_knots(
            rng=rng,
            start_xy=(x, y),
            end_xy=(tx, ty),
            w_img=w,
            h_img=h,
            spacing_px=RIVER_KNOT_SPACING_PX,
            guide_half_width_px=RIVER_GUIDE_HALF_WIDTH_PX,
            along_jitter_frac=RIVER_KNOT_ALONG_JITTER_FRAC,
            fade_to_zero_at_ends=RIVER_KNOT_FADE_TO_ZERO_AT_ENDS,
        )

        dbg = None
        if debug_rivers is not None and len(debug_rivers) < DEBUG_RIVERS_MAX:
            dbg = {}

        # IMPORTANT: snapshot "before" so we can index new pixels
        prev = river_mask_u8.copy()

        draw_guided_meandering_catmull_rom(
            mask_u8=river_mask_u8,
            rng=rng,
            guide_knots=knots,
            thickness=thickness,
            guide_tension=0.30,
            guide_sample_step_px=3.0,
            fine_knot_spacing_px=3.0,
            fine_tension=0.0,
            max_offset_mult=2.0,
            sigma_lo=100.0,
            sigma_mid=25.0,
            sine_strength=0.4,
            debug_rec=dbg,
        )

        if dbg is not None:
            dbg["start"] = (x, y)
            dbg["target"] = (tx, ty)
            debug_rivers.append(dbg)

        # add newly drawn river pixels to spatial index
        new_pixels = cv2.bitwise_and(river_mask_u8, cv2.bitwise_not(prev))
        nz = cv2.findNonZero(new_pixels)
        if nz is not None:
            pts_xy = nz.reshape(-1, 2)  # (x,y)
            river_index.add_points(pts_xy, stride=8)

        cur_px = int(cv2.countNonZero(river_mask_u8))
        # print(
        #     f"[river {river_i}] start=({x},{y}) target=({tx},{ty}) "
        #     f"start_h={float(hm[y, x]):.4f} target_h={float(hm[ty, tx]):.4f} total_river_pixels={cur_px}"
        # )

    _, river_mask_u8 = cv2.threshold(river_mask_u8, 1, 255, cv2.THRESH_BINARY)
    return river_mask_u8



def apply_rivers_to_heightmap(heightmap: np.ndarray, rivers_mask_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns (new_heightmap, feather_weight_01) so you can visualize the effect.
    """
    hm = heightmap.copy().astype(np.float32)

    if cv2.countNonZero(rivers_mask_u8) == 0:
        return hm, np.zeros_like(hm, dtype=np.float32)

    river_level = float(RIVER_STOP_LEVEL)

    river01 = (rivers_mask_u8 > 0).astype(np.uint8)  # 0/1
    hm[river01 > 0] = river_level  # hard set river pixels

    if not RIVER_FEATHER_ENABLE:
        return np.clip(hm, 0.0, 1.0).astype(np.float32), river01.astype(np.float32)

    # --- TRENCH SHAPE VIA DISTANCE TRANSFORM ---
    # Distance to the nearest river pixel, in pixels
    inv = (1 - river01).astype(np.uint8)  # 0 at river, 1 elsewhere
    dist = cv2.distanceTransform(inv, cv2.DIST_L2, 3).astype(np.float32)

    # Choose your trench radius in pixels (this is the BIG knob)
    trench_radius_px = max(1.0, float(RIVER_FEATHER_SIGMA_PX) * 6.0)  # interpret sigma as "radius-ish"
    # If you want it literal, just do: trench_radius_px = 80.0  # for example

    # Weight: 1 at river, goes to 0 at trench_radius_px
    w = 1.0 - (dist / trench_radius_px)
    w = np.clip(w, 0.0, 1.0)

    # Shape the walls (higher gamma = steeper near the edge)
    gamma = float(max(1e-3, RIVER_FEATHER_GAMMA))
    w = np.power(w, gamma)

    # Strength: allow >1 to "saturate" more area to full carve
    s = float(max(0.0, RIVER_FEATHER_STRENGTH))
    w = np.clip(w * s, 0.0, 1.0).astype(np.float32)

    # Carve down toward river_level inside trench band
    blended = hm * (1.0 - w) + river_level * w
    hm = np.minimum(hm, blended)

    # Keep river pixels exact
    hm[river01 > 0] = river_level

    return np.clip(hm, 0.0, 1.0).astype(np.float32), w


def make_detail_variability_field(rng: np.random.Generator, h: int, w: int) -> np.ndarray:
    v = rng.random((h, w), dtype=np.float32)
    # WRAP blur in X so the variability field tiles
    v = gaussian_blur_wrap_x(v, sigma=float(DETAIL_VAR_SIGMA), pad_x=int(WRAP_PAD_X))
    v = _normalize01(v)

    v = np.power(v, float(DETAIL_VAR_GAMMA))
    v = float(DETAIL_VAR_MIN) + (float(DETAIL_VAR_MAX) - float(DETAIL_VAR_MIN)) * v
    return np.clip(v, float(DETAIL_VAR_MIN), float(DETAIL_VAR_MAX)).astype(np.float32)


def shore_guard_from_height(heightmap: np.ndarray) -> np.ndarray:
    """
    Returns multiplier in [DETAIL_SHORE_MIN_MULT, 1].
    1 away from shore; reduced around sea level so we don't speckle coastlines.
    """
    # Gaussian-shaped "dip" around SEA_LEVEL
    x = (heightmap - float(DETAIL_SHORE_CENTER)) / max(1e-6, float(DETAIL_SHORE_WIDTH))
    dip = np.exp(-(x * x)).astype(np.float32)  # 1 at shore center
    mult = 1.0 - dip * (1.0 - float(DETAIL_SHORE_MIN_MULT))
    return np.clip(mult, float(DETAIL_SHORE_MIN_MULT), 1.0).astype(np.float32)


def apply_detail_noise(rng: np.random.Generator, heightmap: np.ndarray) -> np.ndarray:
    h, w = heightmap.shape[:2]

    # WRAPPED detail noise so it tiles in X
    detail = scaled_fractal_noise_wrap_x(
        rng, h, w,
        base_sigma=float(DETAIL_NOISE_BASE_SIGMA),
        octaves=int(DETAIL_NOISE_OCTAVES),
        persistence=float(DETAIL_NOISE_PERSISTENCE),
        scale=float(DETAIL_NOISE_SCALE),
        pad_x=int(WRAP_PAD_X),
    )

    disp = (detail - 0.5).astype(np.float32) * 2.0  # [-1, 1]
    var = make_detail_variability_field(rng, h, w)  # wrapped

    mult = var
    if DETAIL_SHORE_GUARD:
        mult = mult * shore_guard_from_height(heightmap)

    hm2 = heightmap.astype(np.float32).copy()

    # Apply to ALL pixels (including underwater)
    hm2 = hm2 + disp * (float(DETAIL_STRENGTH) * mult)

    return np.clip(hm2, 0.0, 1.0).astype(np.float32)

def apply_depth_offset_to_temperature(
    temperature: np.ndarray,
    heightmap: np.ndarray,
    *,
    sea_level: float,
    strength: float,
    exponent: float = 1.0,
    fade_start: float = 0.0,
    fade_full: float = 1.0,
    fade_gamma: float = 1.0,
) -> np.ndarray:
    """
    Underwater-only temperature shift driven by depth.
    - deeper water => colder (subtract)
    - shallow water near shore can be faded out via fade params
    """
    t = np.clip(temperature.astype(np.float32), 0.0, 1.0)
    hm = np.clip(heightmap.astype(np.float32), 0.0, 1.0)
    sea_level = float(sea_level)

    ocean = (hm <= sea_level)
    if not np.any(ocean):
        return t

    # depth01: 0 at sea surface, 1 at deepest (hm ~ 0)
    depth01 = (sea_level - hm) / max(1e-6, sea_level)
    depth01 = np.clip(depth01, 0.0, 1.0).astype(np.float32)

    # shape: deeper-biased or shelf-biased
    depth_shaped = np.power(depth01, float(max(1e-6, exponent))).astype(np.float32)

    # optional fade near shore/shelf
    fade = _smoothstep(float(fade_start), float(fade_full), depth01)
    fade = np.power(fade, float(max(1e-6, fade_gamma))).astype(np.float32)

    # apply only to ocean
    out = t.copy()
    out[ocean] = out[ocean] - float(strength) * (depth_shaped[ocean] * fade[ocean])

    return np.clip(out, 0.0, 1.0).astype(np.float32)


def apply_coastal_temp_moderation_to_grassland(
    temperature: np.ndarray,
    heightmap: np.ndarray,
    *,
    sea_level: float,
    solid_land_mask_u8: np.ndarray,   # land+islands, NOT minus lakes
    target_temp: float,
    coast_band_px: float,
    strength: float,
    lowland_band: float,
    lowland_exponent: float = 1.0,
) -> np.ndarray:
    """
    Moderates coastal LOWLAND temperatures toward target_temp.
    - If hotter than target -> cools
    - If colder than target -> warms

    Uses distance-to-OCEAN coastline by computing distance transform on 'solid land'
    (so interior lakes do NOT create coastline distance).
    Also gates by low elevation so it doesn't affect mountains.
    """
    t = np.clip(temperature.astype(np.float32), 0.0, 1.0)
    hm = np.clip(heightmap.astype(np.float32), 0.0, 1.0)

    sea_level = float(sea_level)
    target_temp = float(target_temp)

    strength = float(np.clip(strength, 0.0, 2.0))  # allow >1 if you want it more aggressive
    coast_band_px = float(max(1e-6, coast_band_px))

    # --- distance to ocean coastline (ignores lake shores) ---
    solid_land01 = (solid_land_mask_u8 > 0).astype(np.uint8)  # 1 on land, 0 on ocean water
    # distanceTransform: for non-zero pixels, distance to nearest zero pixel
    dist_to_ocean = cv2.distanceTransform(solid_land01, cv2.DIST_L2, 3).astype(np.float32)

    # 1 at shore, decays inland
    coast_w = np.exp(-dist_to_ocean / coast_band_px).astype(np.float32)

    # --- lowland gate (prevents applying to high elevations) ---
    denom = max(1e-6, (1.0 - sea_level))
    elev01 = (hm - sea_level) / denom
    elev01 = np.clip(elev01, 0.0, 1.0)

    lowland_band = float(np.clip(lowland_band, 1e-6, 1.0))
    lowland_exponent = float(max(1e-6, lowland_exponent))

    # 1 at shore, fades to 0 by lowland_band
    x = np.clip(elev01 / lowland_band, 0.0, 1.0)
    low_w = np.power(1.0 - x, lowland_exponent).astype(np.float32)

    # Final weight (only meaningful on land above sea)
    land_now = (hm > sea_level).astype(np.float32)
    w = coast_w * low_w * land_now
    w = np.clip(w * strength, 0.0, 1.0)

    # Pull toward target_temp (warms or cools depending on sign)
    out = t + (target_temp - t) * w
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def apply_height_offset_to_temperature(
    temperature: np.ndarray,
    heightmap: np.ndarray,
    *,
    sea_level: float,
    strength: float,
    exponent: float = 1.0,
    land_only: bool = True,
) -> np.ndarray:
    """
    Makes higher elevations colder by subtracting a small amount from temperature.

    IMPORTANT CHANGE:
    - Height cooling is NEVER applied at/below sea_level, regardless of land_only.
      (So underwater temps stay purely from the base temperature field.)
    """
    t = np.clip(temperature.astype(np.float32), 0.0, 1.0)
    hm = np.clip(heightmap.astype(np.float32), 0.0, 1.0)

    sea_level = float(sea_level)
    strength = float(max(0.0, strength))
    exponent = float(max(1e-6, exponent))

    # Elevation above sea level normalized to [0,1]
    denom = max(1e-6, (1.0 - sea_level))
    elev01 = (hm - sea_level) / denom
    elev01 = np.clip(elev01, 0.0, 1.0)
    elev01 = np.power(elev01, exponent).astype(np.float32)

    cooled = t - (strength * elev01)

    # --- hard gate: never cool underwater ---
    above_sea = (hm > sea_level)

    if land_only:
        out = t.copy()
        out[above_sea] = cooled[above_sea]
    else:
        # even if caller wants "global", still respect underwater rule
        out = t.copy()
        out[above_sea] = cooled[above_sea]

    return np.clip(out, 0.0, 1.0).astype(np.float32)



def make_equator_gradient(h: int, w: int, strength: float, steepness: float) -> np.ndarray:
    """
    Returns (h,w) float32 in [0,1]:
      1 at equator (center y), 0 at poles (top/bottom),
      shaped by 'steepness' and mixed by 'strength'.
    """
    strength = float(np.clip(strength, 0.0, 1.0))
    steepness = float(max(1e-6, steepness))

    ys = np.arange(h, dtype=np.float32)
    y0 = (h - 1) * 0.5
    denom = max(1e-6, y0)

    dist = np.abs(ys - y0) / denom          # 0 at equator, 1 at poles
    base = 1.0 - dist                       # 1 at equator, 0 at poles
    base = np.clip(base, 0.0, 1.0)

    shaped = np.power(base, steepness).astype(np.float32)

    # strength=0 -> all ones (no lat scaling)
    # strength=1 -> shaped gradient
    g = (1.0 - strength) + strength * shaped
    g = np.clip(g, 0.0, 1.0).astype(np.float32)

    return np.repeat(g[:, None], w, axis=1)


# --- RENAME your existing "make_temperature_mask" to this helper ----------------
def make_temperature_base_mask(
    rng: np.random.Generator,
    h: int,
    w: int,
    *,
    noise_scale: float,
    base_sigma: float,
    octaves: int,
    persistence: float,
    equator_strength: float,
    equator_steepness: float,
) -> np.ndarray:
    """
    Temperature = noise * (equator-gradient scaler), normalized to [0,1].
    Poles trend toward 0 as equator_strength -> 1.
    """
    noise = scaled_fractal_noise_wrap_x(
        rng, h, w,
        base_sigma=float(base_sigma),
        octaves=int(octaves),
        persistence=float(persistence),
        scale=float(noise_scale),
        pad_x=int(WRAP_PAD_X),
    )

    grad = make_equator_gradient(
        h, w,
        strength=float(equator_strength),
        steepness=float(equator_steepness),
    )  # [0,1]

    temp = (noise * grad).astype(np.float32)

    # Normalize after modulation so thresholds behave consistently
    return _normalize01(temp).astype(np.float32)


# --- NEW: single "main" temperature step --------------------------------------
def make_temperature_mask(
    rng: np.random.Generator,
    h: int,
    w: int,
    *,
    heightmap: np.ndarray,
    solid_land_mask_u8: np.ndarray,  # land+islands (NOT minus lakes) for ocean coast distance
    sea_level: float,
    # base noise + latitude shaping
    noise_scale: float,
    base_sigma: float,
    octaves: int,
    persistence: float,
    equator_strength: float,
    equator_steepness: float,
    # altitude cooling (ONLY this; no old lowland cooling)
    height_strength: float,
    height_exponent: float,
    height_land_only: bool = True,
    # coastal moderation toward a target temperature (warms/cools)
    coast_target_temp: float,
    coast_band_px: float,
    coast_strength: float,
    coast_lowland_band: float,
    coast_lowland_exponent: float = 1.0,
) -> np.ndarray:
    """
    One-stop temperature generation:
      1) base noise * latitude gradient
      2) highland (altitude) cooling ONLY (no lowland cooling)
      3) coastal moderation toward target temp on coastal lowlands

    Returns float32 temperature in [0,1].
    """
    # 1) Base temperature field
    temp = make_temperature_base_mask(
        rng=rng,
        h=h, w=w,
        noise_scale=float(noise_scale),
        base_sigma=float(base_sigma),
        octaves=int(octaves),
        persistence=float(persistence),
        equator_strength=float(equator_strength),
        equator_steepness=float(equator_steepness),
    )

    # 2) Highland cooling only
    temp = apply_height_offset_to_temperature(
        temperature=temp,
        heightmap=heightmap,
        sea_level=float(sea_level),
        strength=float(height_strength),
        exponent=float(height_exponent),
        land_only=bool(height_land_only),
    )

    # 2b) Underwater depth cooling (bathymetry-driven)
    if TEMP_DEPTH_ENABLE:
        temp = apply_depth_offset_to_temperature(
            temperature=temp,
            heightmap=heightmap,
            sea_level=float(sea_level),
            strength=float(TEMP_DEPTH_STRENGTH),
            exponent=float(TEMP_DEPTH_EXPONENT),
            fade_start=float(TEMP_DEPTH_FADE_START),
            fade_full=float(TEMP_DEPTH_FADE_FULL),
            fade_gamma=float(TEMP_DEPTH_FADE_GAMMA),
        )

    # 3) Coastal moderation toward your grassland target
    temp = apply_coastal_temp_moderation_to_grassland(
        temperature=temp,
        heightmap=heightmap,
        sea_level=float(sea_level),
        solid_land_mask_u8=solid_land_mask_u8,
        target_temp=float(coast_target_temp),
        coast_band_px=float(coast_band_px),
        strength=float(coast_strength),
        lowland_band=float(coast_lowland_band),
        lowland_exponent=float(coast_lowland_exponent),
    )

    return np.clip(temp, 0.0, 1.0).astype(np.float32)

def detect_small_lakes_from_height(heightmap: np.ndarray, *, sea_level: float, max_area_px: int) -> np.ndarray:
    """
    Returns 0/255 mask of inland *small* lakes only.
    Ocean is defined as any water component that touches the image border.
    """
    hm = heightmap.astype(np.float32)
    water01 = (hm <= float(sea_level)).astype(np.uint8)  # 0/1

    num, lbl, stats, _ = cv2.connectedComponentsWithStats(water01, connectivity=8)

    # Find labels that touch the border => ocean
    border = np.zeros_like(water01, dtype=bool)
    border[0, :] = True
    border[-1, :] = True

    ocean_labels = set(np.unique(lbl[border & (water01 == 1)]).tolist())
    ocean_labels.discard(0)  # background

    out = np.zeros_like(water01, dtype=np.uint8)

    for k in range(1, num):
        if k in ocean_labels:
            continue  # exclude ocean-connected water

        area = int(stats[k, cv2.CC_STAT_AREA])
        if area <= int(max_area_px):
            out[lbl == k] = 1

    return (out * 255).astype(np.uint8)

def freshwater_proximity_weight(
    freshwater_u8: np.ndarray,
    *,
    band_px: float,
    gamma: float = 1.0,
) -> np.ndarray:
    """
    Returns float32 weight in [0,1]:
      1 at freshwater pixels, decays with distance to ~0 by 'band_px' scale.
    """
    fw01 = (freshwater_u8 > 0).astype(np.uint8)
    if cv2.countNonZero(fw01) == 0:
        return np.zeros(freshwater_u8.shape[:2], dtype=np.float32)

    inv = (1 - fw01).astype(np.uint8)  # 0 at freshwater, 1 elsewhere
    dist = cv2.distanceTransform(inv, cv2.DIST_L2, 3).astype(np.float32)

    band_px = float(max(1e-6, band_px))
    w = np.exp(-dist / band_px).astype(np.float32)  # 1..0
    w = np.power(np.clip(w, 0.0, 1.0), float(max(1e-6, gamma))).astype(np.float32)
    return w


def make_wetlands_mask(
    rng: np.random.Generator,
    *,
    heightmap: np.ndarray,
    temperature: np.ndarray,
    rivers_mask_u8: np.ndarray,
    sea_level: float,
) -> np.ndarray:
    """
    Wetlands generation (0/255):
      - detect small lakes under sea level (area < WETLANDS_LAKE_MAX_AREA_PX)
      - freshwater = lakes OR rivers
      - proximity weight from freshwater distance
      - gate by: land, temp > tundra, height <= 0.55
      - combine with noise to place patches
      - cleanup tiny components
    """
    hm = np.clip(heightmap.astype(np.float32), 0.0, 1.0)
    t  = np.clip(temperature.astype(np.float32), 0.0, 1.0)

    H, W = hm.shape[:2]
    sea_level = float(sea_level)

    # --- 1) lakes from height water components (small only) ---
    lakes_small_u8 = detect_small_lakes_from_height(
        hm,
        sea_level=sea_level,
        max_area_px=int(WETLANDS_LAKE_MAX_AREA_PX),
    )

    # --- 2) freshwater mask ---
    freshwater_u8 = cv2.bitwise_or((rivers_mask_u8 > 0).astype(np.uint8) * 255, lakes_small_u8)

    # --- 3) distance-to-freshwater proximity weight ---
    prox = freshwater_proximity_weight(
        freshwater_u8,
        band_px=float(WETLANDS_FRESHWATER_BAND_PX),
        gamma=float(WETLANDS_FRESHWATER_GAMMA),
    )  # float32 [0,1]
    # cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    # cv2.imshow(WINDOW_NAME, prox)
    # cv2.waitKey(0)
    # cv2.destroyAllWindows()

    # --- 4) gates (land-only, temp, height) ---
    land = (hm > sea_level)
    temp_ok = (t > float(WETLANDS_MIN_TEMP))
    height_ok = (hm <= float(WETLANDS_MAX_HEIGHT))

    suitability = (land & temp_ok & height_ok).astype(np.float32) * prox  # [0,1]

    # --- 5) noise placement ---
    n = scaled_fractal_noise(
        rng, H, W,
        base_sigma=float(WETLANDS_NOISE_BASE_SIGMA),
        octaves=int(WETLANDS_NOISE_OCTAVES),
        persistence=float(WETLANDS_NOISE_PERSISTENCE),
        scale=float(WETLANDS_NOISE_SCALE),
    )  # [0,1]

    # Blend between "pure suitability" (NOISE_STRENGTH=0) and "noise-gated suitability" (1)
    thr = float(np.clip(WETLANDS_NOISE_THRESHOLD, 0.0, 1.0))
    gate = (n >= thr).astype(np.float32)
    gate = (1.0 - float(np.clip(WETLANDS_NOISE_STRENGTH, 0.0, 1.0))) + float(np.clip(WETLANDS_NOISE_STRENGTH, 0.0, 1.0)) * gate

    wetlands01 = suitability * gate

    # Use a separate RNG stream so changing micro-noise doesn't reshuffle regions
    rng_region = np.random.default_rng(int(rng.integers(0, 2**32 - 1, dtype=np.uint32)) ^ 0xBADC0FFE)

    region = scaled_fractal_noise(
        rng_region, H, W,
        base_sigma=float(WETLANDS_REGION_BASE_SIGMA),
        octaves=int(WETLANDS_REGION_OCTAVES),
        persistence=float(WETLANDS_REGION_PERSISTENCE),
        scale=float(WETLANDS_REGION_NOISE_SCALE),
    )  # [0,1]

    thr = float(np.clip(WETLANDS_REGION_THRESHOLD, 0.0, 1.0))

    # Soft threshold -> [0,1] weight (smooth edges)
    if WETLANDS_REGION_SOFTNESS > 1e-6:
        region_w = _threshold_soft(region, thr, float(WETLANDS_REGION_SOFTNESS))
    else:
        region_w = (region >= thr).astype(np.float32)

    # Blend between no effect and full regional mask
    s = float(np.clip(WETLANDS_REGION_STRENGTH, 0.0, 1.0))
    region_w = (1.0 - s) + s * region_w

    wetlands01 = wetlands01 * region_w

    wetlands_u8 = (wetlands01 > 0.0).astype(np.uint8) * 255

    return wetlands_u8

def make_ice_mask(
    rng: np.random.Generator,
    *,
    heightmap: np.ndarray,
    temperature: np.ndarray,
    sea_level: float,
) -> np.ndarray:
    """
    Ice mask (0/255), wetlands-style:
      - base gate: at/below sea level
      - temp gate: temperature < ICE_TEMP_MAX
      - depth/shallow gate: favors shallow water (near sea surface)
      - wrapped noise map to break up the edge / add floes
    """
    hm = np.clip(heightmap.astype(np.float32), 0.0, 1.0)
    t  = np.clip(temperature.astype(np.float32), 0.0, 1.0)
    sea_level = float(sea_level)

    H, W = hm.shape[:2]

    # --- 1) core gates ---
    ocean = (hm <= sea_level)
    cold  = (t  < float(ICE_TEMP_MAX))

    if not np.any(ocean & cold):
        return np.zeros((H, W), dtype=np.uint8)

    # --- 2) shallow-water preference (height/depth influence) ---
    # depth01: 0 at sea surface, 1 at deepest possible
    depth01 = (sea_level - hm) / max(1e-6, sea_level)
    depth01 = np.clip(depth01, 0.0, 1.0).astype(np.float32)

    band = float(max(1e-6, ICE_DEEP_BAND))
    x = np.clip(depth01 / band, 0.0, 1.0)
    deep_w = np.power(x, float(max(1e-6, ICE_DEEP_EXP))).astype(np.float32)

    suitability = (ocean & cold).astype(np.float32) * deep_w  # [0..1]

    # --- 3) wrapped ice noise ---
    n = scaled_fractal_noise_wrap_x(
        rng, H, W,
        base_sigma=float(ICE_NOISE_BASE_SIGMA),
        octaves=int(ICE_NOISE_OCTAVES),
        persistence=float(ICE_NOISE_PERSISTENCE),
        scale=float(ICE_NOISE_SCALE),
        pad_x=int(WRAP_PAD_X),
    )  # [0,1], wraps

    thr = float(np.clip(ICE_NOISE_THRESHOLD, 0.0, 1.0))
    gate = (n >= thr).astype(np.float32)

    # Blend between "pure suitability" and "noise-gated suitability"
    s = float(np.clip(ICE_NOISE_STRENGTH, 0.0, 1.0))
    gate = (1.0 - s) + s * gate

    ice01 = suitability * gate

    return (ice01 > 0.0).astype(np.uint8) * 255

def proximity_decay_weight(from_mask_u8: np.ndarray, *, band_px: float, gamma: float) -> np.ndarray:
    """
    from_mask_u8: 0/255 where 255 = "things to avoid" (water, forbidden biomes, peaks, etc.)
    Returns float32 weight in [0,1]:
      0 near from_mask, rising to 1 away from it, with exp falloff controlled by band_px.
    """
    src01 = (from_mask_u8 > 0).astype(np.uint8)
    if cv2.countNonZero(src01) == 0:
        return np.ones(from_mask_u8.shape[:2], dtype=np.float32)

    inv = (1 - src01).astype(np.uint8)  # 0 at avoid pixels
    dist = cv2.distanceTransform(inv, cv2.DIST_L2, 3).astype(np.float32)

    band_px = float(max(1e-6, band_px))
    w = 1.0 - np.exp(-dist / band_px)          # 0 near, ->1 far
    w = np.power(np.clip(w, 0.0, 1.0), float(max(1e-6, gamma)))
    return w.astype(np.float32)

def make_forest_mask(
    rng: np.random.Generator,
    *,
    heightmap: np.ndarray,
    biome_u8: np.ndarray,
    sea_level: float,
    lakes_mask_u8: np.ndarray,   # your polygon lakes
) -> np.ndarray:
    """
    Returns 0/255 forest mask.
    Pipeline:
      - hard allowed mask (height + biome exclusions)
      - thinning weights near forbidden biomes, water, and peaks
      - macro noise -> big clusters
      - micro noise -> subclusters
      - combine and cleanup
    """
    hm = np.clip(heightmap.astype(np.float32), 0.0, 1.0)
    H, W = hm.shape[:2]
    sea_level = float(sea_level)

    if biome_u8.shape[:2] != (H, W):
        raise ValueError("biome_u8 shape mismatch")

    # -------------------------
    # 1) HARD allowed mask
    # -------------------------
    above_sea = (hm > max(sea_level, float(FOREST_MIN_HEIGHT)))
    below_cap = (hm <= float(FOREST_MAX_HEIGHT))

    not_tundra = (biome_u8 != int(FOREST_EXCLUDE_TUNDRA_ID))
    not_desert = (biome_u8 != int(FOREST_EXCLUDE_DESERT_ID))

    allowed = (above_sea & below_cap & not_tundra & not_desert).astype(np.float32)  # 0/1

    if not np.any(allowed > 0.5):
        return np.zeros((H, W), dtype=np.uint8)

    # -------------------------
    # 2) Build "avoid" masks for thinning
    # -------------------------

    # 2a) Forbidden biome mask: tundra or desert (on land)
    forbidden = ((biome_u8 == int(FOREST_EXCLUDE_TUNDRA_ID)) | (biome_u8 == int(FOREST_EXCLUDE_DESERT_ID)))
    forbidden_u8 = forbidden.astype(np.uint8) * 255

    # 2b) Water mask: ocean + lakes
    ocean_u8 = (hm <= sea_level).astype(np.uint8) * 255
    water_u8 = cv2.bitwise_or(ocean_u8, (lakes_mask_u8 > 0).astype(np.uint8) * 255)

    # 2c) Peak mask: very high land (thin out near peaks)
    peak01 = _smoothstep(float(FOREST_PEAK_START), float(FOREST_PEAK_FULL), hm)
    peaks_u8 = (peak01 > 0.25).astype(np.uint8) * 255  # thresholded region; tune 0.1..0.4

    # -------------------------
    # 3) Distance-based thinning weights
    # -------------------------
    w_forbidden = proximity_decay_weight(
        forbidden_u8,
        band_px=float(FOREST_EDGE_THIN_FORBIDDEN_BAND_PX),
        gamma=float(FOREST_EDGE_THIN_FORBIDDEN_GAMMA),
    )
    w_water = proximity_decay_weight(
        water_u8,
        band_px=float(FOREST_EDGE_THIN_WATER_BAND_PX),
        gamma=float(FOREST_EDGE_THIN_WATER_GAMMA),
    )
    w_peaks = proximity_decay_weight(
        peaks_u8,
        band_px=float(FOREST_EDGE_THIN_PEAK_BAND_PX),
        gamma=float(FOREST_EDGE_THIN_PEAK_GAMMA),
    )

    # Additional continuous thinning as you approach max height (even if not in peaks mask)
    # 1 at low, 0 at cap
    height_fade = 1.0 - _smoothstep(float(FOREST_PEAK_START), float(FOREST_MAX_HEIGHT), hm)
    height_fade = np.clip(height_fade, 0.0, 1.0).astype(np.float32)

    thin = (w_forbidden * w_water * w_peaks * height_fade).astype(np.float32)

    # -------------------------
    # 4) Macro clustering (big forests)
    # -------------------------
    rng_macro = np.random.default_rng(int(rng.integers(0, 2**32 - 1, dtype=np.uint32)) ^ 0xF0123ABC)
    macro = scaled_fractal_noise_wrap_x(
        rng_macro, H, W,
        base_sigma=float(FOREST_MACRO_BASE_SIGMA),
        octaves=int(FOREST_MACRO_OCTAVES),
        persistence=float(FOREST_MACRO_PERSISTENCE),
        scale=float(FOREST_MACRO_NOISE_SCALE),
        pad_x=int(WRAP_PAD_X),
    )

    macro_w = _threshold_soft(macro, float(FOREST_MACRO_THRESHOLD), float(FOREST_MACRO_SOFTNESS))
    s_macro = float(np.clip(FOREST_MACRO_STRENGTH, 0.0, 1.0))
    macro_w = (1.0 - s_macro) + s_macro * macro_w

    # -------------------------
    # 5) Micro clustering (subclusters)
    # -------------------------
    rng_micro = np.random.default_rng(int(rng.integers(0, 2**32 - 1, dtype=np.uint32)) ^ 0xBEEFCAFE)
    micro = scaled_fractal_noise_wrap_x(
        rng_micro, H, W,
        base_sigma=float(FOREST_MICRO_BASE_SIGMA),
        octaves=int(FOREST_MICRO_OCTAVES),
        persistence=float(FOREST_MICRO_PERSISTENCE),
        scale=float(FOREST_MICRO_NOISE_SCALE),
        pad_x=int(WRAP_PAD_X),
    )
    micro_w = _threshold_soft(micro, float(FOREST_MICRO_THRESHOLD), float(FOREST_MICRO_SOFTNESS))
    s_micro = float(np.clip(FOREST_MICRO_STRENGTH, 0.0, 1.0))
    micro_w = (1.0 - s_micro) + s_micro * micro_w

    # -------------------------
    # 6) Combine everything into a probability field
    # -------------------------
    forest01 = allowed * thin * macro_w * micro_w

    forest_u8 = (forest01 > 0.0).astype(np.uint8) * 255

    return forest_u8

def _hex_to_rgb01(hex_str: str) -> np.ndarray:
    s = hex_str.strip().lstrip("#")
    if len(s) != 6:
        raise ValueError(f"Expected 6-digit hex color, got: {hex_str}")
    r = int(s[0:2], 16)
    g = int(s[2:4], 16)
    b = int(s[4:6], 16)
    return np.array([r, g, b], dtype=np.float32) / 255.0


def _lerp(a: np.ndarray, b: np.ndarray, t: np.ndarray) -> np.ndarray:
    return a + (b - a) * t


def _make_palette_bgr(levels: int, low_hex: str, high_hex: str) -> np.ndarray:
    """
    Returns (levels, 3) uint8 palette in BGR order.
    levels=2 => [low_color, high_color]
    levels>2 => evenly interpolated colors across the range.
    """
    lo = _hex_to_rgb01(low_hex)
    hi = _hex_to_rgb01(high_hex)

    if levels <= 1:
        rgb = lo[None, :]
    else:
        t = np.linspace(0.0, 1.0, levels, dtype=np.float32)[:, None]  # (levels,1)
        rgb = _lerp(lo[None, :], hi[None, :], t)  # (levels,3)

    rgb_u8 = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
    bgr_u8 = rgb_u8[:, ::-1].copy()  # RGB -> BGR
    return bgr_u8


def colorize(
    heightmap: np.ndarray,
    temperature: np.ndarray | None = None,
    wetlands_mask_u8: np.ndarray | None = None,
    ice_mask_u8: np.ndarray | None = None,
    forest_mask_u8: np.ndarray | None = None,   # NEW
) -> np.ndarray:
    h = np.clip(heightmap, 0.0, 1.0).astype(np.float32)
    H, W = h.shape[:2]
    img = np.zeros((H, W, 3), dtype=np.uint8)

    # If provided, validate shape
    if temperature is not None:
        if temperature.shape[:2] != (H, W):
            raise ValueError(f"temperature mask shape {temperature.shape} != heightmap shape {(H, W)}")
        tmask = np.clip(temperature.astype(np.float32), 0.0, 1.0)
    else:
        tmask = None

    # Build palettes for base terrain bands
    palettes: dict[str, np.ndarray] = {}
    for name, lo, hi, levels, c0, c1 in TERRAIN_BANDS:
        palettes[name] = _make_palette_bgr(int(levels), c0, c1)

    # Identify grass + mountain band definitions
    grass_def = None
    mountain_def = None
    for band in TERRAIN_BANDS:
        if band[0] == "grass":
            grass_def = band
        elif band[0] == "mountain":
            mountain_def = band

    if grass_def is None:
        raise ValueError("TERRAIN_BANDS must include a ('grass', ...) band for biome switching.")
    if mountain_def is None:
        raise ValueError("TERRAIN_BANDS must include a ('mountain', ...) band for mountain biome switching.")

    _, grass_lo, grass_hi, grass_levels, grass_c0, grass_c1 = grass_def
    _, mtn_lo,   mtn_hi,   mtn_levels,   _mtn_c0, _mtn_c1 = mountain_def

    grass_levels = int(grass_levels)
    mtn_levels = int(mtn_levels)

    # --- Biome palettes for GRASS band (existing behavior) ---
    biome_grass_palettes: dict[str, np.ndarray] = {}
    for name, t_lo, t_hi, low_hex, high_hex in BIOME_BANDS:
        if name == "grassland":
            biome_grass_palettes[name] = _make_palette_bgr(grass_levels, grass_c0, grass_c1)
        else:
            assert low_hex is not None and high_hex is not None
            biome_grass_palettes[name] = _make_palette_bgr(grass_levels, low_hex, high_hex)

    # --- NEW: Biome palettes for MOUNTAIN band (9 levels, selected by temperature) ---
    biome_mountain_palettes: dict[str, np.ndarray] = {}
    for biome_name, (low_hex, high_hex) in BIOME_MOUNTAIN_COLORS.items():
        biome_mountain_palettes[biome_name] = _make_palette_bgr(mtn_levels, low_hex, high_hex)

    # Wetlands palette (still single color in practice; we keep it as levels to index safely)
    wetlands_palette = _make_palette_bgr(grass_levels, WETLANDS_COLOR_LOW, WETLANDS_COLOR_HIGH)

    wetlands01 = None
    if wetlands_mask_u8 is not None:
        if wetlands_mask_u8.shape[:2] != (H, W):
            raise ValueError(f"wetlands mask shape {wetlands_mask_u8.shape} != heightmap shape {(H, W)}")
        wetlands01 = (wetlands_mask_u8 > 0)

    # -------------------------------------------------------------------------
    # 1) Paint non-grass + non-mountain bands normally (sea, shore, etc.)
    # -------------------------------------------------------------------------
    for band_idx, (name, lo, hi, levels, _, _) in enumerate(TERRAIN_BANDS):
        if name in ("grass", "mountain"):
            continue

        lo = float(lo); hi = float(hi)
        span = max(1e-9, hi - lo)

        is_last = (band_idx == len(TERRAIN_BANDS) - 1)
        if is_last:
            m = (h >= lo) & (h <= hi)
        else:
            m = (h >= lo) & (h < hi)

        if not np.any(m):
            continue

        tt = (h[m] - lo) / span
        tt = np.clip(tt, 0.0, 0.999999)
        idx = np.floor(tt * int(levels)).astype(np.int32)
        idx = np.clip(idx, 0, int(levels) - 1)

        img[m] = palettes[name][idx]

    # -------------------------------------------------------------------------
    # 2) Paint GRASS band using biome palettes (your existing approach)
    # -------------------------------------------------------------------------
    lo = float(grass_lo); hi = float(grass_hi)
    span = max(1e-9, hi - lo)

    m = (h >= lo) & (h < hi)  # hi-exclusive to avoid overlap with mountain
    if np.any(m):
        ys, xs = np.where(m)
        hh = h[ys, xs]

        tt = (hh - lo) / span
        tt = np.clip(tt, 0.0, 0.999999)
        idx = np.floor(tt * grass_levels).astype(np.int32)
        idx = np.clip(idx, 0, grass_levels - 1)

        if tmask is None:
            img[ys, xs] = biome_grass_palettes["grassland"][idx]
        else:
            tv = tmask[ys, xs]
            painted = np.zeros(tv.shape, dtype=bool)

            for biome_name, t_lo, t_hi, _, _ in BIOME_BANDS:
                sel = (~painted) & (tv >= float(t_lo)) & (tv < float(t_hi))
                if not np.any(sel):
                    continue
                ii = idx[sel]
                img[ys[sel], xs[sel]] = biome_grass_palettes[biome_name][ii]
                painted |= sel

            if np.any(~painted):
                ii = idx[~painted]
                img[ys[~painted], xs[~painted]] = biome_grass_palettes["grassland"][ii]

    # -------------------------------------------------------------------------
    # 3) NEW: Paint MOUNTAIN band using biome-specific MOUNTAIN palettes (9 levels)
    # -------------------------------------------------------------------------
    lo = float(mtn_lo); hi = float(mtn_hi)
    span = max(1e-9, hi - lo)

    # mountain is last band => include hi
    m = (h >= lo) & (h <= hi)
    if np.any(m):
        ys, xs = np.where(m)
        hh = h[ys, xs]

        tt = (hh - lo) / span
        tt = np.clip(tt, 0.0, 0.999999)
        idx = np.floor(tt * mtn_levels).astype(np.int32)
        idx = np.clip(idx, 0, mtn_levels - 1)

        if tmask is None:
            # fallback: use grassland mountain palette if no temperature
            img[ys, xs] = biome_mountain_palettes["grassland"][idx]
        else:
            tv = tmask[ys, xs]
            painted = np.zeros(tv.shape, dtype=bool)

            # Reuse BIOME_BANDS thresholds to pick the biome, but apply MOUNTAIN palettes
            for biome_name, t_lo, t_hi, _, _ in BIOME_BANDS:
                sel = (~painted) & (tv >= float(t_lo)) & (tv < float(t_hi))
                if not np.any(sel):
                    continue
                ii = idx[sel]
                img[ys[sel], xs[sel]] = biome_mountain_palettes[biome_name][ii]
                painted |= sel

            if np.any(~painted):
                ii = idx[~painted]
                img[ys[~painted], xs[~painted]] = biome_mountain_palettes["grassland"][ii]

    # -------------------------------------------------------------------------
    # 4) Wetlands override (unchanged): lowlands only, single color is fine
    # -------------------------------------------------------------------------
    if wetlands01 is not None and np.any(wetlands01):
        lowland = wetlands01 & (h < float(GRASS_LEVEL)) & (h >= float(SEA_LEVEL))
        if np.any(lowland):
            span = max(1e-9, float(WETLANDS_MAX_HEIGHT) - float(SEA_LEVEL))
            tt = (h[lowland] - float(SEA_LEVEL)) / span
            tt = np.clip(tt, 0.0, 0.999999)
            idx = np.floor(tt * grass_levels).astype(np.int32)
            idx = np.clip(idx, 0, grass_levels - 1)
            img[lowland] = wetlands_palette[idx]

    # -------------------------------------------------------------------------
    # ICE override: use provided ice mask (0/255). Color: C0D7EA
    # -------------------------------------------------------------------------
    if ice_mask_u8 is not None:
        if ice_mask_u8.shape[:2] != (H, W):
            raise ValueError(f"ice mask shape {ice_mask_u8.shape} != heightmap shape {(H, W)}")
        ice01 = (ice_mask_u8 > 0)
        if np.any(ice01):
            ice_bgr = np.array([0xEA, 0xD7, 0xC0], dtype=np.uint8)
            img[ice01] = ice_bgr

    # -------------------------------------------------------------------------
    # FOREST override: color 394420 (BGR)
    # -------------------------------------------------------------------------
    if forest_mask_u8 is not None:
        if forest_mask_u8.shape[:2] != (H, W):
            raise ValueError(f"forest mask shape {forest_mask_u8.shape} != heightmap shape {(H, W)}")
        f01 = (forest_mask_u8 > 0)
        if np.any(f01):
            # hex 39 44 20 in RGB -> BGR = 20 44 39
            forest_bgr = np.array([0x20, 0x44, 0x39], dtype=np.uint8)
            img[f01] = forest_bgr

    return img


@contextmanager
def timed(label: str):
    t0 = time.perf_counter()
    yield
    _TIMINGS[label] += (time.perf_counter() - t0)

def print_timings():
    items = sorted(_TIMINGS.items(), key=lambda kv: kv[1], reverse=True)
    total = sum(t for _, t in items) or 1e-9
    print("\n=== Timing breakdown ===")
    for k, t in items:
        print(f"{k:30s} {t:9.3f}s  {100.0*t/total:6.2f}%")
    print(f"{'TOTAL':30s} {total:9.3f}s  100.00%\n")

def resolve_seed(user_seed: int | None) -> int:
    """
    If user_seed is None, choose a random 32-bit seed.
    Returns an int seed suitable for np.random.default_rng(seed).
    """
    if user_seed is None:
        # Use NumPy's nondeterministic generator to pick a deterministic run seed
        return int(np.random.default_rng().integers(0, 2**32 - 1, dtype=np.uint32))
    return int(user_seed)

def make_run_timestamp() -> str:
    # Example: 20260220_143012
    return datetime.now().strftime("%Y%m%d_%H%M%S")

def save_gray_u8_png(
    gray_u8: np.ndarray,
    *,
    seed: int,
    timestamp: str,
    output_dir: str,
    name: str,
) -> str:
    """
    Save a single-channel uint8 image as PNG.
    """
    if gray_u8.dtype != np.uint8:
        raise ValueError(f"{name}: expected uint8, got {gray_u8.dtype}")
    if gray_u8.ndim != 2:
        raise ValueError(f"{name}: expected 2D single-channel, got shape {gray_u8.shape}")

    os.makedirs(output_dir, exist_ok=True)
    filename = f"{name}_{timestamp}_{seed}.png"
    path = os.path.join(output_dir, filename)
    if not cv2.imwrite(path, gray_u8):
        raise RuntimeError(f"cv2.imwrite failed for path: {path}")
    return path


def build_biome_id_mask_u8(
    *,
    heightmap: np.ndarray,
    temperature: np.ndarray,
    wetlands_mask_u8: np.ndarray | None,
    ice_mask_u8: np.ndarray | None,
    sea_level: float,
) -> np.ndarray:
    """
    Returns uint8 biome-id mask (single-channel), using your priority + IDs:
      default (grasslands/oceans/beaches) => 0
      tundra  => 1
      taiga   => 2
      plains  => 3
      desert  => 4
      wetlands=> 5
      ice     => 6

    Priority / overwrite order (highest last):
      base from temperature bands (tundra/taiga/plains/desert), default 0 otherwise,
      then wetlands override => 5,
      then ice override => 6.
    """
    hm = np.clip(heightmap.astype(np.float32), 0.0, 1.0)
    t  = np.clip(temperature.astype(np.float32), 0.0, 1.0)

    H, W = hm.shape[:2]
    if t.shape[:2] != (H, W):
        raise ValueError(f"temperature shape {t.shape} != heightmap shape {(H, W)}")

    sea_level = float(sea_level)

    # Start with all zeros (default biome everywhere: oceans + shores + grassland)
    biome = np.zeros((H, W), dtype=np.uint8)

    # Only assign "temperature biomes" on land above sea level.
    land = (hm > sea_level)

    # Temperature-based biomes (IDs per your spec)
    tundra = land & (t < float(TEMP_TUNDRA_MAX))
    taiga  = land & (t >= float(TEMP_TUNDRA_MAX)) & (t < float(TEMP_TAIGA_MAX))
    plains = land & (t >= float(TEMP_PLAINS_MIN)) & (t < float(TEMP_DESERT_MIN))
    desert = land & (t >= float(TEMP_DESERT_MIN))

    biome[tundra] = 1
    biome[taiga]  = 2
    biome[plains] = 3
    biome[desert] = 4

    # Wetlands override (ID 5) — only where you actually generated wetlands.
    if wetlands_mask_u8 is not None:
        if wetlands_mask_u8.shape[:2] != (H, W):
            raise ValueError(f"wetlands mask shape {wetlands_mask_u8.shape} != heightmap shape {(H, W)}")
        wet = (wetlands_mask_u8 > 0)
        biome[wet] = 5

    # Ice override (ID 6) — highest priority.
    if ice_mask_u8 is not None:
        if ice_mask_u8.shape[:2] != (H, W):
            raise ValueError(f"ice mask shape {ice_mask_u8.shape} != heightmap shape {(H, W)}")
        ice = (ice_mask_u8 > 0)
        biome[ice] = 6

    return biome

def save_map_png(
    image_bgr: np.ndarray,
    *,
    seed: int,
    timestamp: str,
    output_dir: str,
    debug: bool = False,
) -> str:
    os.makedirs(output_dir, exist_ok=True)
    suffix = "_debug" if debug else ""
    filename = f"map_{timestamp}_{seed}{suffix}.png"
    path = os.path.join(output_dir, filename)
    if not cv2.imwrite(path, image_bgr):
        raise RuntimeError(f"cv2.imwrite failed for path: {path}")
    return path

def main() -> None:
    seed = resolve_seed(RANDOM_SEED)
    run_ts = make_run_timestamp()
    print(f"SEED: {seed}")
    print(f"TIMESTAMP: {run_ts}")

    rng = np.random.default_rng(seed)

    with timed("generate_land_shapes"):
        print("Finding footing...")

        if LAND_TYPE == "pangea":
            shapes = generate_pangea_shapes(rng, NUM_SHAPES)

        elif LAND_TYPE == "continents":
            shapes = generate_continents_shapes(rng, total_shapes=int(NUM_SHAPES))

        else:
            raise ValueError(f"Unknown LAND_TYPE: {LAND_TYPE!r}")

    with timed("render_land_shapes"):
        print("Scouting the land...")
        _, occ_land = render_shapes(shapes, WIDTH, HEIGHT)

    with timed("generate_lakes_mask"):
        print("Searching for water...")
        lakes_mask = generate_lakes_mask(rng, occ_land, NUM_LAKES)

    with timed("generate_large_islands_mask"):
        print("Exploring the ocean...")
        large_islands_mask = generate_large_islands_mask(rng, occ_land, lakes_mask, NUM_LARGE_ISLANDS)

    with timed("land_plus_islands"):
        print("Seeing islands in the distance...")
        land_plus_islands = cv2.bitwise_or(occ_land, large_islands_mask)

    with timed("land_minus_lakes"):
        land_minus_lakes = cv2.bitwise_and(land_plus_islands, cv2.bitwise_not(lakes_mask))

    with timed("generate_mountains_mask"):
        print("Scaling a mountain...")
        mountains_mask = generate_mountains_mask(rng, land_minus_lakes, NUM_MOUNTAINS)

    with timed("apply_coasts_and_archipelagos"):
        print("Walking the shores...")
        heightmap = apply_coasts_and_archipelagos(land_minus_lakes, seed=seed)

    if OCEAN_RELIEF_ENABLE:
        with timed("apply_ocean_relief"):
            print("Diving into the sea...")
            heightmap = apply_ocean_relief(rng, heightmap, sea_level=float(SEA_LEVEL))

    with timed("apply_mountains"):
        print("Looking into the distance...")
        heightmap = apply_mountains(rng, heightmap, mountains_mask)

    debug_rivers: list[dict] = []
    with timed("generate_rivers_mask"):
        print("Marching along a river...")
        rivers_mask = generate_rivers_mask_hm_only(
            rng, heightmap, NUM_RIVERS, target_level=float(SEA_LEVEL),
            debug_rivers=debug_rivers if DEBUG_MAP else None
        )

    with timed("apply_rivers_to_heightmap"):
        print("Finding freshwater...")
        heightmap, river_feather_w = apply_rivers_to_heightmap(heightmap, rivers_mask)
        # quick debug view (grayscale)
        # w_u8 = np.clip(river_feather_w * 255.0, 0, 255).astype(np.uint8)
        # cv2.imwrite(os.path.join(OUTPUT_DIR, f"{seed}_river_feather.png"), w_u8)

    if DETAIL_ENABLE:
        with timed("apply_detail_noise"):
            print("Walking the hills...")
            heightmap = apply_detail_noise(rng, heightmap)

    with timed("save_heightmap_png"):
        # Final height (after coasts + ocean relief + mountains + rivers + detail)
        height_u8 = np.clip(heightmap * 255.0, 0, 255).astype(np.uint8)
        out_height_path = save_gray_u8_png(
            height_u8,
            seed=seed,
            timestamp=run_ts,
            output_dir=OUTPUT_DIR,
            name="heightmap",
        )
    print(f"Saved heightmap: {out_height_path}")

    with timed("temperature_mask"):
        print("Warming up by the fire...")
        rng_temp = np.random.default_rng(seed ^ 0xA5A5A5A5)

        temperature = make_temperature_mask(
            rng=rng_temp,
            h=HEIGHT, w=WIDTH,

            heightmap=heightmap,
            solid_land_mask_u8=land_plus_islands,
            sea_level=float(SEA_LEVEL),

            noise_scale=TEMP_NOISE_SCALE,
            base_sigma=TEMP_NOISE_BASE_SIGMA,
            octaves=TEMP_NOISE_OCTAVES,
            persistence=TEMP_NOISE_PERSISTENCE,
            equator_strength=EQUATOR_GRADIENT_STRENGTH,
            equator_steepness=EQUATOR_GRADIENT_STEEPNESS,

            # ONLY altitude cooling (no lowland cooling)
            height_strength=float(TEMP_HEIGHT_OFFSET),
            height_exponent=float(TEMP_HEIGHT_EXPONENT),
            height_land_only=bool(TEMP_HEIGHT_LAND_ONLY),

            # coastal moderation
            coast_target_temp=float(GRASS_TEMP_TARGET),
            coast_band_px=float(COAST_TEMP_BAND_PX),
            coast_strength=float(COAST_TEMP_STRENGTH),
            coast_lowland_band=float(COAST_TEMP_LOWLAND_BAND),
            coast_lowland_exponent=float(COAST_TEMP_LOWLAND_EXP),
        )

    wetlands_mask = None
    if WETLANDS_ENABLE:
        with timed("wetlands_mask"):
            print("Marking territory...")
            rng_wet = np.random.default_rng(seed ^ 0x5EEDBEEF)
            wetlands_mask = make_wetlands_mask(
                rng=rng_wet,
                heightmap=heightmap,
                temperature=temperature,
                rivers_mask_u8=rivers_mask,
                sea_level=float(SEA_LEVEL),
            )

    ice_mask = None
    if ICE_ENABLE:
        with timed("ice_mask"):
            rng_ice = np.random.default_rng(seed ^ 0x1CEB00B5)
            ice_mask = make_ice_mask(
                rng=rng_ice,
                heightmap=heightmap,
                temperature=temperature,
                sea_level=float(SEA_LEVEL),
            )

    with timed("biome_id_mask"):
        biome_u8 = build_biome_id_mask_u8(
            heightmap=heightmap,
            temperature=temperature,
            wetlands_mask_u8=wetlands_mask,
            ice_mask_u8=ice_mask,
            sea_level=float(SEA_LEVEL),
        )

    with timed("save_biome_mask_png"):
        out_biome_path = save_gray_u8_png(
            biome_u8,
            seed=seed,
            timestamp=run_ts,
            output_dir=OUTPUT_DIR,
            name="biome_mask",
        )
    print(f"Saved biome mask: {out_biome_path}")

    forest_mask = None
    if FORESTS_ENABLE:
        with timed("forest_mask"):
            rng_forest = np.random.default_rng(seed ^ 0xF0F057ED)
            forest_mask = make_forest_mask(
                rng=rng_forest,
                heightmap=heightmap,
                biome_u8=biome_u8,
                sea_level=float(SEA_LEVEL),
                lakes_mask_u8=lakes_mask,
            )

        with timed("save_forest_mask_png"):
            out_forest_path = save_gray_u8_png(
                forest_mask,
                seed=seed,
                timestamp=run_ts,
                output_dir=OUTPUT_DIR,
                name="resource_mask",
            )
        print(f"Saved forest mask: {out_forest_path}")

    with timed("colorize"):
        print("Drawing a map...")
        colored = colorize(
            heightmap,
            temperature=temperature,
            wetlands_mask_u8=wetlands_mask,
            ice_mask_u8=ice_mask,
            forest_mask_u8=forest_mask,
        )

    if DEBUG_MAP:
        with timed("map_debug_overlay"):
            colored_dbg = draw_map_debug_overlays(
                colored,
                occ_land_u8=occ_land,
                lakes_mask_u8=lakes_mask,
                large_islands_u8=large_islands_mask,
                mountains_u8=mountains_mask,
                rivers_debug_records=debug_rivers,   # includes guide/knots/ctrl points
            )

        with timed("save_png_debug"):
            out_path_dbg = save_map_png(
                colored_dbg,
                seed=seed,
                timestamp=run_ts,
                output_dir=OUTPUT_DIR,
                debug=True,
            )
        print(f"Saved debug map: {out_path_dbg}")

    with timed("save_png"):
        out_path = save_map_png(
            colored,
            seed=seed,
            timestamp=run_ts,
            output_dir=OUTPUT_DIR,
            debug=False,
        )
    print(f"Saved: {out_path}")

    print("Finished.")

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.imshow(WINDOW_NAME, colored)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    print_timings()

if __name__ == "__main__":
    main()
