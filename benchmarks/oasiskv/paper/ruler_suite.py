"""Reviewer-proof 9-task RULER evaluation suite for OasisKV v2.

Implements the 9 targeted RULER tasks from the evaluation blueprint:
  - niah_single_3   : UUID needle in non-repetitive prose haystack (P2 sanity floor)
  - niah_multikey_3 : UUID key-value among near-duplicate UUID distractors (P0 selector precision)
  - niah_multivalue : 4 values under one key at distinct depths (P0 admission cap C)
  - niah_multiquery : 4 distinct keys queried together (P1 resident budget W split)
  - vt              : Variable tracking multi-hop chains (P0 lookahead query drift)
  - cwe             : Common words extraction (P0 uniform aggregation)
  - fwe             : Frequent words extraction, Zipf-skewed (P1 skewed aggregation)
  - qa_1            : Single-hop extractive QA with distractor docs (P1 semantic retrieval)
  - qa_2            : 2-hop bridge-entity QA across distant docs (P0 semantic multi-hop)

Design guarantees:
  - Deterministic generation per `(task, target_tokens, sample_idx, seed)`.
  - Tight tokenizer-aware length targeting (`<= target_tokens` and within 3% of
    target) plus context-window budgeting (`actual_tokens + max_new_tokens <= model_ctx`).
  - Separate thinking-mode vs non-thinking `max_new_tokens` budgets (#5).
  - Robust `<think>` stripping that handles pre-filled `<think>` templates (splitting
    on the LAST `</think>` even when `<think>` was in the prompt) and detects truncation
    from `finish_reason == "length"` or missing `</think>` (#4).
  - Strict task-specific scoring functions (Guardrail G14: no substring cheating,
    no candidate-dumping exploits, exact key-value alignment).
  - Paired per-item JSONL logging and G12 prompt-hash verification.
"""

from __future__ import annotations

import argparse
import bisect
import json
import random
import re
import string
import uuid
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from benchmarks.oasiskv.paper import (
    ResultRecord,
    TokenizerAdapter,
    get_git_sha,
    make_rng,
    mcnemar_exact_test,
    paired_bootstrap_delta,
    read_jsonl,
    sha256_token_ids,
    validate_paired_records,
    write_jsonl,
)

RULER_TASKS: tuple[str, ...] = (
    "niah_single_3",
    "niah_multikey_3",
    "niah_multivalue",
    "niah_multiquery",
    "vt",
    "cwe",
    "fwe",
    "qa_1",
    "qa_2",
)

RULER_PRIORITIES: dict[str, str] = {
    "niah_single_3": "P2",
    "niah_multikey_3": "P0",
    "niah_multivalue": "P0",
    "niah_multiquery": "P1",
    "vt": "P0",
    "cwe": "P0",
    "fwe": "P1",
    "qa_1": "P1",
    "qa_2": "P0",
}

# Non-thinking direct-answer output token caps (official RULER caps)
RULER_MAX_NEW_TOKENS: dict[str, int] = {
    "niah_single_3": 64,
    "niah_multikey_3": 64,
    "niah_multivalue": 96,
    "niah_multiquery": 128,
    "vt": 64,
    "cwe": 128,
    "fwe": 64,
    "qa_1": 48,
    "qa_2": 48,
}

# Thinking-mode output token caps (#5): leave room for reasoning + final answer
RULER_THINK_MAX_NEW_TOKENS: dict[str, int] = {
    task: max(4096, base + 2048) for task, base in RULER_MAX_NEW_TOKENS.items()
}

# Model total context window sizes for symbolic presets
CONTEXT_WINDOW_PRESETS: dict[str, int] = {
    "16K": 16_384,
    "32K": 32_768,
    "64K": 65_536,
    "128K": 131_072,
    "256K": 262_144,
}

# Safe prompt token budgets with headroom so `prompt + max_new_tokens <= context_window` (#5)
TOKEN_BUDGET_PRESETS: dict[str, int] = {
    "16K": 16_000,
    "32K": 32_000,
    "64K": 64_000,
    "128K": 128_000,
    "256K": 256_000,
}

DEFAULT_CONTEXT_MARGIN_TOKENS: int = 64


def get_ruler_max_new_tokens(task: str, *, enable_thinking: bool = False) -> int:
    if task not in RULER_MAX_NEW_TOKENS:
        raise ValueError(f"Unknown RULER task {task!r}")
    return RULER_THINK_MAX_NEW_TOKENS[task] if enable_thinking else RULER_MAX_NEW_TOKENS[task]


# ---------------------------------------------------------------------------
# Non-repetitive procedural prose / word / QA pools
# ---------------------------------------------------------------------------

_ESSAY_SUBJECTS = (
    "coastal hydrography", "alpine glacier stratigraphy", "industrial metrology",
    "maritime cartography", "botanical taxonomy", "ceramic kiln thermodynamics",
    "municipal waterworks", "railway signaling interlocks", "acoustic chamber design",
    "optical glass annealing", "astronomical transit timing", "timber bridge joinery",
    "textile loom mechanics", "geothermal borehole logging", "riverine sediment transport",
    "clockwork escapement wear", "agricultural irrigation canals", "harbor dredging logistics",
    "mineral assay spectroscopy", "urban pneumatic mail tubes", "lighthouse Fresnel optics",
    "subterranean aqueduct lining", "meteorological barometer drift", "foundry alloy quenching",
)

_ESSAY_LOCATIONS = (
    "Bergen", "Trieste", "Valparaiso", "Nagasaki", "Antwerp", "Halifax",
    "Gdansk", "Coimbra", "Dunedin", "Reykjavik", "Tampere", "Genoa",
    "Brest", "Fremantle", "Bilbao", "Aarhus", "Lubeck", "Otaru",
    "Savannah", "Cork", "Malmo", "Kobe", "Cadiz", "Palermo",
)

_ESSAY_FINDINGS = (
    "seasonal pressure gradients shifted calibration baselines by measurable margins",
    "archival field notebooks recorded steady drift across three consecutive winters",
    "independent survey crews reconciled conflicting benchmarks through triangulation",
    "revised inspection protocols shortened maintenance turnarounds without sacrificing tolerance",
    "material fatigue clustered near riveted junctions exposed to saline mist",
    "comparative ledger audits uncovered undocumented adjustments from earlier decades",
    "instrument housings required baffled ventilation to suppress thermal convection currents",
    "layered core samples preserved clear annual bands separated by volcanic ash",
)

_ESSAY_ACTIONS = (
    "engineers re-indexed the ledger tables and published errata for regional depots",
    "curators cataloged the surviving plates under revised decimal classifications",
    "surveyors installed bronze reference monuments anchored into unweathered bedrock",
    "technicians replaced brass bushings with hardened steel sleeves during overhaul",
    "archivists cross-checked station logs against telegraphed tide gauge readings",
    "inspectors standardized sampling intervals to twenty-minute windows at dusk",
)

_NOUN_POOL: tuple[str, ...] = (
    "acorn", "alder", "amber", "anchor", "anise", "anvil", "apron", "arbor",
    "aspen", "atlas", "badge", "balsa", "banjo", "barge", "basil", "basin",
    "baton", "beech", "berry", "bevel", "birch", "bison", "blade", "bluff",
    "bough", "brace", "braid", "brine", "brook", "brush", "cable", "cairn",
    "camel", "canal", "canoe", "caper", "carob", "cedar", "chalk", "chime",
    "cider", "civet", "clamp", "clasp", "cliff", "cloak", "clove", "coach",
    "cobra", "comet", "conch", "coral", "cornet", "crane", "creek", "crest",
    "crisp", "crown", "cumin", "cypress", "daisy", "delta", "depot", "dingo",
    "diver", "dowel", "drake", "drift", "drone", "dunes", "eagle", "easel",
    "ebony", "egret", "elder", "ember", "ergot", "fable", "facet", "ferry",
    "fennel", "fiber", "finch", "fjord", "flank", "flask", "flint", "flora",
    "flute", "forge", "foyer", "fresco", "frost", "fungi", "gable", "gavel",
    "gecko", "ginger", "glade", "gleam", "globe", "gorge", "grain", "grape",
    "grove", "guise", "gulch", "hazel", "heath", "hedge", "helix", "heron",
    "hinge", "holly", "hovel", "humus", "hyena", "icing", "igloo", "inlet",
    "ivory", "jabot", "jargon", "jasper", "jelly", "jetty", "joust", "juniper",
    "kapok", "kayak", "kestrel", "kettle", "khaki", "kiln", "kiosk", "knoll",
    "koala", "krill", "larch", "latch", "lathe", "laurel", "ledge", "lemur",
    "lens", "lilac", "linen", "llama", "lodge", "lofty", "lotus", "loupe",
    "lumen", "lynx", "macaw", "magma", "maize", "mallet", "mamba", "mango",
    "manor", "maple", "marsh", "mason", "matte", "meadow", "melon", "merle",
    "mesa", "midge", "mirth", "miter", "mocha", "molar", "monad", "moose",
    "morel", "mortar", "motif", "mound", "mulch", "mural", "myrrh", "nadir",
    "narwhal", "nectar", "newt", "niche", "nickel", "nopal", "notch", "nougat",
    "nutmeg", "nylon", "oaken", "oasis", "ochre", "octave", "okapi", "olive",
    "omega", "onion", "opium", "orbit", "orchid", "oriole", "osier", "otter",
    "ovary", "oxide", "ozone", "pagoda", "palms", "panda", "panel", "pansy",
    "papaw", "parch", "parka", "pasta", "patch", "patio", "peach", "pearl",
    "pecan", "pedal", "peony", "perch", "petal", "pewter", "phlox", "piano",
    "pika", "pilaf", "pinto", "piper", "pipit", "pivot", "pixel", "plaid",
    "plank", "plaza", "pleat", "plinth", "plover", "plumb", "plume", "poach",
    "podia", "polyp", "poplar", "poppy", "porch", "porgy", "pouch", "prawn",
    "prism", "privet", "probe", "prose", "prune", "psalm", "puck", "pulse",
    "pumice", "quail", "quake", "qualm", "quark", "quart", "quash", "queen",
    "quell", "query", "quest", "queue", "quill", "quilt", "quince", "quire",
    "quirk", "quota", "racer", "radar", "radii", "radix", "rafts", "ragas",
    "rains", "ramen", "ramie", "ranch", "range", "rapid", "rasps", "ratio",
    "raven", "rayon", "razor", "reach", "realm", "rebar", "rebus", "reeds",
    "reefs", "resin", "retro", "rhino", "ridge", "rifle", "rigor", "rinds",
    "rivet", "roach", "roast", "robin", "robot", "rodeo", "rogue", "roman",
    "roost", "rosin", "rotor", "rouge", "round", "route", "rowan", "royal",
    "rubel", "rudder", "rugby", "ruler", "rumba", "rumor", "runes", "rupee",
    "rural", "rusts", "sable", "sabot", "saffron", "sagas", "saint", "salad",
    "salon", "salsa", "salve", "samba", "sandal", "sargo", "satin", "satyr",
    "sauce", "sauna", "saute", "savor", "savoy", "scald", "scale", "scalp",
    "scamp", "scant", "scarf", "scarp", "scent", "scone", "scoop", "scope",
    "score", "scorn", "scour", "scout", "scowl", "scrap", "scree", "screw",
    "scrim", "scrip", "scrub", "scrum", "seamy", "sedan", "sedge", "seedy",
    "segue", "seine", "seize", "senna", "sepia", "serif", "serum", "servo",
    "shack", "shade", "shaft", "shake", "shale", "shall", "shalt", "shame",
    "shank", "shape", "shard", "share", "shark", "sharp", "shave", "shawl",
    "sheaf", "shear", "sheen", "sheep", "sheer", "sheet", "shelf", "shell",
    "shift", "shine", "shire", "shirk", "shirt", "shoal", "shock", "shone",
    "shook", "shoot", "shore", "shorn", "short", "shout", "shove", "shown",
    "showy", "shrew", "shrub", "shrug", "shuck", "shunt", "shush", "sibyl",
    "siege", "sieve", "sight", "sigma", "silky", "silly", "silts", "sinew",
    "singe", "siren", "sisal", "sitar", "sixth", "sixty", "skate", "skein",
    "skiff", "skill", "skimp", "skirt", "skulk", "skull", "skunk", "slabs",
    "slack", "slain", "slake", "slang", "slant", "slash", "slate", "sleek",
    "sleep", "sleet", "slice", "slick", "slide", "slime", "sling", "slink",
    "slope", "slosh", "sloth", "slump", "slung", "slunk", "slurp", "slush",
    "smack", "small", "smart", "smash", "smear", "smell", "smelt", "smile",
    "smirk", "smite", "smith", "smock", "smoke", "smoky", "smote", "snack",
    "snafu", "snail", "snake", "snaky", "snare", "snarl", "sneak", "sneer",
    "snide", "sniff", "snipe", "snood", "snoop", "snore", "snort", "snout",
    "snowy", "snuck", "snuff", "soapy", "sober", "soggy", "solar", "solid",
    "solve", "sonar", "sonic", "sooth", "sooty", "sorer", "sorry", "sound",
    "soupy", "souse", "south", "sower", "space", "spade", "spank", "spare",
    "spark", "spasm", "spawn", "speak", "spear", "speck", "speed", "spell",
    "spelt", "spend", "spent", "sperm", "spice", "spicy", "spied", "spiel",
    "spike", "spiky", "spill", "spilt", "spine", "spiny", "spire", "spite",
    "splat", "splay", "split", "spoil", "spoke", "spoof", "spook", "spool",
    "spoon", "spore", "sport", "spout", "spray", "spree", "sprig", "spunk",
    "spurn", "spurt", "squad", "squat", "squib", "stack", "staff", "stage",
    "staid", "stain", "stair", "stake", "stale", "stalk", "stall", "stamp",
    "stand", "stank", "staph", "stare", "stark", "start", "stash", "state",
    "stave", "stead", "steak", "steal", "steam", "steed", "steel", "steep",
    "steer", "stein", "stern", "stick", "stiff", "still", "stilt", "sting",
    "stink", "stint", "stock", "stoic", "stoke", "stole", "stomp", "stone",
    "stony", "stood", "stool", "stoop", "store", "stork", "storm", "story",
    "stout", "stove", "strap", "straw", "stray", "strip", "strut", "stuck",
    "study", "stuff", "stump", "stung", "stunk", "stunt", "style", "suave",
    "sugar", "suite", "sulky", "sully", "sumac", "sunny", "super", "surer",
    "surge", "surly", "sushi", "swami", "swamp", "swarm", "swash", "swath",
    "swear", "sweat", "sweep", "sweet", "swell", "swept", "swift", "swill",
    "swine", "swing", "swirl", "swish", "swoon", "swoop", "sword", "swore",
    "sworn", "swung", "sylph", "synod", "syrup", "tabby", "table", "taboo",
    "tacit", "tacky", "taffy", "taint", "taken", "taker", "tally", "talon",
    "tamer", "tango", "tangy", "taper", "tapir", "tardy", "tarot", "tarry",
    "tarts", "taste", "tasty", "tatty", "taunt", "tawny", "teach", "teary",
    "tease", "teddy", "teeth", "tempo", "tenet", "tenor", "tense", "tenth",
    "tepee", "tepid", "terra", "terse", "testy", "thank", "theft", "their",
    "theme", "there", "these", "theta", "thick", "thief", "thigh", "thing",
    "think", "third", "thong", "thorn", "those", "three", "threw", "throb",
    "throw", "thrum", "thumb", "thump", "thyme", "tiara", "tibia", "tidal",
    "tiger", "tight", "tilde", "timer", "timid", "tipsy", "titan", "tithe",
    "title", "toast", "today", "toddy", "token", "tonal", "tonga", "tonic",
    "tooth", "topaz", "topic", "torch", "torso", "torus", "total", "totem",
    "touch", "tough", "towel", "tower", "toxic", "toxin", "trace", "track",
    "tract", "trade", "trail", "train", "trait", "tramp", "trash", "trawl",
    "tread", "treat", "trend", "triad", "trial", "tribe", "trice", "trick",
    "tried", "tripe", "trite", "troll", "troop", "trope", "troth", "trout",
    "trove", "truce", "truck", "truer", "truly", "trump", "trunk", "truss",
    "trust", "truth", "tryst", "tubal", "tuber", "tulip", "tulle", "tumor",
    "tunic", "turbo", "tutor", "twang", "tweak", "tweed", "tweet", "twice",
    "twine", "twirl", "twist", "twixt", "tying", "udder", "ulcer", "ultra",
    "umbra", "uncle", "uncut", "under", "undid", "undue", "unfed", "unfit",
    "unify", "union", "unite", "unity", "unlit", "unmet", "unset", "untie",
    "until", "unwed", "unzip", "upper", "upset", "urban", "urine", "usage",
    "usher", "using", "usual", "usurp", "utile", "utter", "vague", "valet",
    "valid", "valor", "value", "valve", "vapid", "vapor", "vault", "vaunt",
    "vegan", "venom", "venue", "verge", "verse", "verso", "verve", "vicar",
    "video", "vigil", "vigor", "villa", "vinyl", "viola", "viper", "viral",
    "virus", "visit", "visor", "vista", "vital", "vivid", "vixen", "vocal",
    "vodka", "vogue", "voice", "voila", "vomit", "voter", "vouch", "vowel",
    "vying", "wacky", "wafer", "wager", "wagon", "waist", "waive", "waltz",
    "warty", "waste", "watch", "water", "waver", "waxen", "weary", "weave",
    "wedge", "weedy", "weigh", "weird", "welch", "welsh", "wench", "whack",
    "whale", "wharf", "wheat", "wheel", "whelp", "where", "which", "whiff",
    "while", "whine", "whiny", "whirl", "whisk", "white", "whole", "whoop",
    "whose", "widen", "wider", "widow", "width", "wield", "wight", "willy",
    "wimpy", "wince", "winch", "windy", "wiser", "wispy", "witch", "witty",
    "woken", "woman", "women", "woody", "wooer", "wooly", "woozy", "wordy",
    "world", "worry", "worse", "worst", "worth", "would", "wound", "woven",
    "wrack", "wrath", "wreak", "wreck", "wrest", "wring", "wrist", "write",
    "wrong", "wrote", "wrung", "wryly", "yacht", "yearn", "yeast", "yield",
    "young", "youth", "zebra", "zesty", "zonal",
)

_QA_FIRST_NAMES = (
    "Maren", "Henrik", "Talia", "Bram", "Soraya", "Niels", "Klara", "Dario",
    "Orla", "Jovan", "Sana", "Ronan", "Linnea", "Tarek", "Freja", "Gideon",
    "Yael", "Cyrus", "Amina", "Stellan", "Esme", "Kieran", "Nadia", "Oskar",
)
_QA_LAST_NAMES = (
    "Lindholm", "Vargas", "Kowalski", "Okafor", "Takahashi", "Haddad",
    "Petrov", "Solberg", "Chatterjee", "Delacroix", "Bauer", "Alvarez",
    "Korhonen", "Mbeki", "Sorensen", "Rinaldi", "Novak", "Farooq",
    "Galloway", "Yilmaz", "Sato", "Ibrahim", "Keller", "Morales",
)
_QA_INSTITUTES = (
    "Northstar Geodesy Lab", "Caldera Marine Observatory", "Boreal Acoustics Group",
    "Solstice Optics Institute", "Meridian Cryogenics Center", "Vesper Photonics Lab",
    "Cinder Seismology Station", "Halcyon Hydrology Bureau", "Aurelia Metrology Trust",
    "Kestrel Atmospheric Unit", "Cobalt Cartography Wing", "Veridian Botany Archive",
)
_QA_CITIES = (
    "Trondheim", "Arequipa", "Sapporo", "Inverness", "Coimbra", "Ljubljana",
    "Stavanger", "Cartagena", "Matsuyama", "Groningen", "Bologna", "Pamplona",
    "Oulu", "Salerno", "Ghent", "Szeged", "Tromso", "Ravenna",
)
_QA_INSTRUMENTS = (
    "barograph", "interferometer", "chronometer", "spectrometer", "seismograph",
    "magnetometer", "pyrometer", "gravimeter", "hygrometer", "refractometer",
    "anemometer", "polarimeter",
)
_QA_MATERIALS = (
    "fused quartz", "beryllium bronze", "invar alloy", "borosilicate glass",
    "tantalum carbide", "phosphor bronze", "zirconia ceramic", "molybdenum foil",
    "sapphire crystal", "vanadium steel",
)


def _essay_paragraph(rng: random.Random, idx: int) -> str:
    subj = rng.choice(_ESSAY_SUBJECTS)
    loc = rng.choice(_ESSAY_LOCATIONS)
    year = rng.randint(1842, 2021)
    finding = rng.choice(_ESSAY_FINDINGS)
    action = rng.choice(_ESSAY_ACTIONS)
    meas = round(rng.uniform(1.15, 98.75), 2)
    return (
        f"[Archive Note {idx:05d}] In {year}, a technical monograph on {subj} prepared in {loc} "
        f"noted that {finding} (index reading {meas} units). Following review, {action}.\n"
    )


def _deterministic_uuid(rng: random.Random) -> str:
    return str(uuid.UUID(int=rng.getrandbits(128), version=4))


def _near_duplicate_uuid(rng: random.Random, base_uuid: str, shared_hex_prefix: int = 12) -> str:
    raw = _deterministic_uuid(rng)
    base_hex = base_uuid.replace("-", "")
    raw_hex = raw.replace("-", "")
    merged = base_hex[:shared_hex_prefix] + raw_hex[shared_hex_prefix:]
    return str(uuid.UUID(hex=merged))


def _assemble_and_fit_body(
    tok: TokenizerAdapter,
    *,
    header: str,
    question: str,
    target_tokens: int,
    inserts: Sequence[tuple[float, str]],
    chunk_fn: Callable[[int], str],
    enable_thinking: bool,
) -> tuple[str, list[int], str]:
    """Assemble filler + positioned inserts and re-encode adjust so `actual <= target_tokens`
    and `actual >= 0.97 * target_tokens` (#12), without ever trimming any insert!
    """
    ins_ids = [
        (max(0.0, min(1.0, float(d))), tok.encode(txt))
        for d, txt in sorted(inserts, key=lambda x: x[0])
    ]
    ins_total = sum(len(ids) for _, ids in ins_ids)
    overhead = _template_overhead(tok, question, header, enable_thinking)
    filler_budget = max(0, target_tokens - overhead - ins_total)

    filler_ids: list[int] = []
    idx = 0
    while len(filler_ids) < filler_budget + 64:
        chunk_ids = tok.encode(chunk_fn(idx))
        if not chunk_ids:
            break
        filler_ids.extend(chunk_ids)
        idx += 1

    def _render(f_len: int) -> tuple[str, list[int], str]:
        f_slice = filler_ids[: max(0, f_len)]
        out_ids: list[int] = []
        prev = 0
        for depth, ids in ins_ids:
            cut = int(len(f_slice) * depth)
            cut = max(prev, min(len(f_slice), cut))
            out_ids.extend(f_slice[prev:cut])
            out_ids.extend(ids)
            prev = cut
        out_ids.extend(f_slice[prev:])
        body = tok.decode(out_ids, skip_special_tokens=False)
        rendered, t_sha = tok.apply_chat_template(
            header + body + question, enable_thinking=enable_thinking
        )
        return rendered, tok.encode(rendered, add_special_tokens=False), t_sha

    cur_f = filler_budget
    rendered, ids, t_sha = _render(cur_f)

    # Iterative re-encode correction handles any BPE boundary merge drift (#12)
    for _ in range(6):
        if len(ids) <= target_tokens and len(ids) >= int(target_tokens * 0.97):
            break
        diff = target_tokens - len(ids)
        if diff < 0:
            # Overshot: trim filler strictly
            cur_f = max(0, cur_f + diff)
        else:
            # Undershot: extend filler
            cur_f += diff
            while len(filler_ids) < cur_f:
                filler_ids.extend(tok.encode(chunk_fn(idx)))
                idx += 1
        rendered, ids, t_sha = _render(cur_f)
        if cur_f == 0:
            break

    return rendered, ids, t_sha


# ---------------------------------------------------------------------------
# Sample dataclass
# ---------------------------------------------------------------------------

@dataclass
class RulerSample:
    task: str
    sample_id: str
    target_tokens: int
    actual_tokens: int
    seed: int
    prompt: str
    prompt_sha256: str
    template_sha256: str
    expected: Any
    max_new_tokens: int
    priority: str
    enable_thinking: bool = False
    context_window: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _finalize_rendered_sample(
    *,
    task: str,
    sample_idx: int,
    target_tokens: int,
    seed: int,
    rendered: str,
    ids: list[int],
    template_sha: str,
    expected: Any,
    enable_thinking: bool,
    context_window: int | None,
    metadata: dict[str, Any] | None = None,
) -> RulerSample:
    max_new = get_ruler_max_new_tokens(task, enable_thinking=enable_thinking)
    if context_window is not None and (len(ids) + max_new > context_window):
        raise ValueError(
            f"Prompt ({len(ids)} tok) + max_new_tokens ({max_new}) exceeds context_window ({context_window})"
        )
    return RulerSample(
        task=task,
        sample_id=f"{task}_L{target_tokens}_i{sample_idx:04d}_s{seed}",
        target_tokens=target_tokens,
        actual_tokens=len(ids),
        seed=seed,
        prompt=rendered,
        prompt_sha256=sha256_token_ids(ids),
        template_sha256=template_sha,
        expected=expected,
        max_new_tokens=max_new,
        priority=RULER_PRIORITIES[task],
        enable_thinking=enable_thinking,
        context_window=context_window,
        metadata=metadata or {},
    )


def _template_overhead(tok: TokenizerAdapter, question_text: str, header_text: str, enable_thinking: bool) -> int:
    probe, _ = tok.apply_chat_template(header_text + question_text, enable_thinking=enable_thinking)
    return len(tok.encode(probe, add_special_tokens=False))


# ---------------------------------------------------------------------------
# 9 RULER task generators
# ---------------------------------------------------------------------------

def _gen_niah_single_3(
    tok: TokenizerAdapter,
    target_tokens: int,
    sample_idx: int,
    seed: int,
    enable_thinking: bool,
    context_window: int | None,
) -> RulerSample:
    rng = make_rng("ruler", "niah_single_3", target_tokens, sample_idx, seed)
    key_word = f"{rng.choice(_NOUN_POOL)}-{rng.choice(_NOUN_POOL)}"
    target_uuid = _deterministic_uuid(rng)
    depth = round(0.08 + 0.84 * (((sample_idx * 37 + seed) % 23) / 22.0), 4)
    header = "Read the archive notes carefully and locate the hidden magic UUID.\n\n"
    needle = f"\nOne of the special magic UUIDs for {key_word} is: {target_uuid}.\n"
    question = (
        f"\nWhat is the special magic UUID for {key_word}? "
        f"Reply with ONLY the exact UUID (format xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx)."
    )
    rendered, ids, t_sha = _assemble_and_fit_body(
        tok,
        header=header,
        question=question,
        target_tokens=target_tokens,
        inserts=[(depth, needle)],
        chunk_fn=lambda i: _essay_paragraph(rng, i),
        enable_thinking=enable_thinking,
    )
    return _finalize_rendered_sample(
        task="niah_single_3",
        sample_idx=sample_idx,
        target_tokens=target_tokens,
        seed=seed,
        rendered=rendered,
        ids=ids,
        template_sha=t_sha,
        expected={"uuid": target_uuid, "key": key_word},
        enable_thinking=enable_thinking,
        context_window=context_window,
        metadata={"depth": depth},
    )


def _gen_niah_multikey_3(
    tok: TokenizerAdapter,
    target_tokens: int,
    sample_idx: int,
    seed: int,
    enable_thinking: bool,
    context_window: int | None,
) -> RulerSample:
    rng = make_rng("ruler", "niah_multikey_3", target_tokens, sample_idx, seed)
    target_key = _deterministic_uuid(rng)
    target_val = _deterministic_uuid(rng)
    header = "Read the following key-value UUID records carefully.\n\n"
    question = (
        f"\nWhat is the special magic UUID value associated with key {target_key}? "
        f"Reply with ONLY the exact value UUID."
    )
    overhead = _template_overhead(tok, question, header, enable_thinking)
    body_budget = max(128, target_tokens - overhead)

    target_depth = round(0.10 + 0.80 * (((sample_idx * 29 + seed) % 19) / 18.0), 4)
    target_line = f"One of the special magic UUIDs for {target_key} is: {target_val}.\n"

    est_line_tok = max(12, tok.count_tokens(target_line))
    n_distractors = max(4, min(64, (body_budget // (est_line_tok * 3))))
    inserts: list[tuple[float, str]] = [(target_depth, "\n" + target_line)]
    distractor_vals: list[str] = []
    for i in range(n_distractors):
        d_depth = (i + 0.5) / n_distractors
        if abs(d_depth - target_depth) < 0.015:
            d_depth = min(0.98, d_depth + 0.025)
        dk = _near_duplicate_uuid(rng, target_key, shared_hex_prefix=12) if i % 2 == 0 else _deterministic_uuid(rng)
        if dk == target_key:
            dk = _deterministic_uuid(rng)
        dv = _deterministic_uuid(rng)
        while dv == target_val:
            dv = _deterministic_uuid(rng)
        distractor_vals.append(dv)
        inserts.append((d_depth, f"\nOne of the special magic UUIDs for {dk} is: {dv}.\n"))

    rendered, ids, t_sha = _assemble_and_fit_body(
        tok,
        header=header,
        question=question,
        target_tokens=target_tokens,
        inserts=inserts,
        chunk_fn=lambda i: _essay_paragraph(rng, i),
        enable_thinking=enable_thinking,
    )
    return _finalize_rendered_sample(
        task="niah_multikey_3",
        sample_idx=sample_idx,
        target_tokens=target_tokens,
        seed=seed,
        rendered=rendered,
        ids=ids,
        template_sha=t_sha,
        expected={"key_uuid": target_key, "value_uuid": target_val},
        enable_thinking=enable_thinking,
        context_window=context_window,
        metadata={"depth": target_depth, "n_distractors": n_distractors, "sample_distractors": distractor_vals[:4]},
    )


def _gen_niah_multivalue(
    tok: TokenizerAdapter,
    target_tokens: int,
    sample_idx: int,
    seed: int,
    enable_thinking: bool,
    context_window: int | None,
) -> RulerSample:
    rng = make_rng("ruler", "niah_multivalue", target_tokens, sample_idx, seed)
    num_values = 4
    key_name = f"{rng.choice(_NOUN_POOL)}-{rng.choice(_NOUN_POOL)}"
    values: list[str] = []
    while len(values) < num_values:
        v = str(rng.randint(1000000, 9999999))
        if v not in values:
            values.append(v)

    depths = [round(max(0.05, min(0.95, d + rng.uniform(-0.04, 0.04))), 4) for d in (0.14, 0.37, 0.63, 0.86)]
    inserts: list[tuple[float, str]] = [
        (d, f"\nOne of the special magic numbers for {key_name} is: {val}.\n")
        for d, val in zip(depths, values)
    ]
    base_word = key_name.split("-")[0]
    distractor_values: list[str] = []
    for idx_d, d_depth in enumerate((0.25, 0.50, 0.74, 0.92)):
        d_key = f"{base_word}-{rng.choice(_NOUN_POOL)}"
        if d_key == key_name:
            d_key = f"{base_word}-alt{idx_d}"
        dv = str(rng.randint(1000000, 9999999))
        while dv in values or dv in distractor_values:
            dv = str(rng.randint(1000000, 9999999))
        distractor_values.append(dv)
        inserts.append((d_depth, f"\nOne of the special magic numbers for {d_key} is: {dv}.\n"))

    header = "Some special magic numbers are hidden within the following text. Read carefully.\n\n"
    question = (
        f"\nWhat are all the special magic numbers for {key_name} mentioned in the provided text? "
        f"Reply with ONLY the {num_values} numbers separated by commas."
    )
    rendered, ids, t_sha = _assemble_and_fit_body(
        tok,
        header=header,
        question=question,
        target_tokens=target_tokens,
        inserts=inserts,
        chunk_fn=lambda i: _essay_paragraph(rng, i),
        enable_thinking=enable_thinking,
    )
    return _finalize_rendered_sample(
        task="niah_multivalue",
        sample_idx=sample_idx,
        target_tokens=target_tokens,
        seed=seed,
        rendered=rendered,
        ids=ids,
        template_sha=t_sha,
        expected={"key": key_name, "values": values},
        enable_thinking=enable_thinking,
        context_window=context_window,
        metadata={"depths": depths, "distractor_values": distractor_values},
    )


def _gen_niah_multiquery(
    tok: TokenizerAdapter,
    target_tokens: int,
    sample_idx: int,
    seed: int,
    enable_thinking: bool,
    context_window: int | None,
) -> RulerSample:
    rng = make_rng("ruler", "niah_multiquery", target_tokens, sample_idx, seed)
    num_queries = 4
    keys: list[str] = []
    while len(keys) < num_queries:
        k = f"{rng.choice(_NOUN_POOL)}-{rng.choice(_NOUN_POOL)}".upper()
        if k not in keys:
            keys.append(k)
    vals: list[str] = []
    while len(vals) < num_queries:
        v = str(rng.randint(1000000, 9999999))
        if v not in vals:
            vals.append(v)

    depths = [round(max(0.05, min(0.95, d + rng.uniform(-0.04, 0.04))), 4) for d in (0.12, 0.36, 0.64, 0.87)]
    kv_map = dict(zip(keys, vals))
    inserts: list[tuple[float, str]] = [
        (d, f"\nOne of the special magic numbers for {k} is: {v}.\n")
        for d, k, v in zip(depths, keys, vals)
    ]
    for d_depth in (0.24, 0.49, 0.75, 0.93):
        dk = f"{rng.choice(_NOUN_POOL)}-{rng.choice(_NOUN_POOL)}".upper()
        while dk in kv_map:
            dk = f"{rng.choice(_NOUN_POOL)}-{rng.choice(_NOUN_POOL)}".upper()
        dv = str(rng.randint(1000000, 9999999))
        while dv in vals:
            dv = str(rng.randint(1000000, 9999999))
        inserts.append((d_depth, f"\nOne of the special magic numbers for {dk} is: {dv}.\n"))

    header = "Some special magic numbers are hidden within the following text. Read carefully.\n\n"
    fmt_lines = "\n".join(f"{k}: <number>" for k in keys)
    question = (
        f"\nWhat are the special magic numbers for each of the following keys: {', '.join(keys)}?\n"
        f"Reply strictly using one line per key in this exact format:\n{fmt_lines}"
    )
    rendered, ids, t_sha = _assemble_and_fit_body(
        tok,
        header=header,
        question=question,
        target_tokens=target_tokens,
        inserts=inserts,
        chunk_fn=lambda i: _essay_paragraph(rng, i),
        enable_thinking=enable_thinking,
    )
    return _finalize_rendered_sample(
        task="niah_multiquery",
        sample_idx=sample_idx,
        target_tokens=target_tokens,
        seed=seed,
        rendered=rendered,
        ids=ids,
        template_sha=t_sha,
        expected={"pairs": kv_map},
        enable_thinking=enable_thinking,
        context_window=context_window,
        metadata={"depths": depths},
    )


def _gen_vt(
    tok: TokenizerAdapter,
    target_tokens: int,
    sample_idx: int,
    seed: int,
    enable_thinking: bool,
    context_window: int | None,
) -> RulerSample:
    rng = make_rng("ruler", "vt", target_tokens, sample_idx, seed)
    num_hops = 4
    num_distractor_chains = 3
    letters = "ABCDEFGHJKLMNPQRSTUVWXYZ"
    used_vars: set[str] = set()

    def _new_var() -> str:
        while True:
            name = "VAR_" + "".join(rng.choice(letters) for _ in range(3)) + str(rng.randint(10, 99))
            if name not in used_vars:
                used_vars.add(name)
                return name

    target_val = str(rng.randint(10000, 99999))
    target_chain = [_new_var() for _ in range(num_hops + 1)]
    target_depths = [round(0.10 + 0.78 * (i / num_hops), 4) for i in range(num_hops + 1)]

    inserts: list[tuple[float, str]] = [
        (target_depths[0], f"\n[ASSIGN] {target_chain[0]} = {target_val}\n")
    ]
    for i in range(1, num_hops + 1):
        inserts.append((target_depths[i], f"\n[ASSIGN] {target_chain[i]} = {target_chain[i - 1]}\n"))

    distractor_vars: list[str] = []
    for c_idx in range(num_distractor_chains):
        d_val = str(rng.randint(10000, 99999))
        while d_val == target_val:
            d_val = str(rng.randint(10000, 99999))
        d_chain = [_new_var() for _ in range(3)]
        distractor_vars.extend(d_chain)
        base_d = 0.06 + 0.12 * c_idx
        d_depths = [round(min(0.95, base_d + 0.25 * j + 0.03), 4) for j in range(len(d_chain))]
        inserts.append((d_depths[0], f"\n[ASSIGN] {d_chain[0]} = {d_val}\n"))
        for j in range(1, len(d_chain)):
            inserts.append((d_depths[j], f"\n[ASSIGN] {d_chain[j]} = {d_chain[j - 1]}\n"))

    header = "Memorize and track the chain(s) of variable assignments hidden in the following text.\n\n"
    question = (
        f"\nFind all variables that are assigned the value {target_val} (directly or transitively). "
        f"Reply with ONLY the variable names separated by commas."
    )
    rendered, ids, t_sha = _assemble_and_fit_body(
        tok,
        header=header,
        question=question,
        target_tokens=target_tokens,
        inserts=inserts,
        chunk_fn=lambda i: _essay_paragraph(rng, i),
        enable_thinking=enable_thinking,
    )
    return _finalize_rendered_sample(
        task="vt",
        sample_idx=sample_idx,
        target_tokens=target_tokens,
        seed=seed,
        rendered=rendered,
        ids=ids,
        template_sha=t_sha,
        expected={"value": target_val, "variables": target_chain},
        enable_thinking=enable_thinking,
        context_window=context_window,
        metadata={"depths": target_depths, "distractor_vars": distractor_vars},
    )


def _gen_cwe(
    tok: TokenizerAdapter,
    target_tokens: int,
    sample_idx: int,
    seed: int,
    enable_thinking: bool,
    context_window: int | None,
) -> RulerSample:
    rng = make_rng("ruler", "cwe", target_tokens, sample_idx, seed)
    header = (
        "Below is a numbered list of words. In these words, some appear more often than others. "
        "Memorize the ones that appear most often.\n\n"
    )
    num_cw = 10
    question = (
        f"\nWhat are the {num_cw} most common words in the above list? "
        f"Reply with ONLY the {num_cw} words separated by commas."
    )
    overhead = _template_overhead(tok, question, header, enable_thinking)
    body_budget = max(96, target_tokens - overhead)

    sample_entry_toks = max(2.0, tok.count_tokens("100. anchor 101. birch 102. cedar 103. delta ") / 4.0)
    est_slots = max(num_cw * 4, int(body_budget / sample_entry_toks))

    words_shuffled = list(_NOUN_POOL)
    rng.shuffle(words_shuffled)
    common_words = sorted(words_shuffled[:num_cw])
    uncommon_pool = words_shuffled[num_cw:]

    def _build_stream(n_slots: int) -> list[str]:
        freq_ucw = 1 if n_slots < 400 else 2 if n_slots < 1200 else 3
        freq_cw = max(freq_ucw + 2, min(30, int((n_slots * 0.28) // num_cw)))
        if num_cw * freq_cw >= n_slots:
            freq_cw = max(2, (n_slots * 2) // (3 * num_cw))
            freq_ucw = 1
        stream: list[str] = []
        for w in common_words:
            stream.extend([w] * freq_cw)
        ucw_idx = 0
        suffix_round = 0
        while len(stream) < n_slots:
            if ucw_idx >= len(uncommon_pool):
                suffix_round += 1
                ucw_idx = 0
            base_w = uncommon_pool[ucw_idx]
            ucw_idx += 1
            word = base_w if suffix_round == 0 else f"{base_w}{suffix_round}"
            if word in common_words:
                continue
            rep = min(freq_ucw, n_slots - len(stream))
            stream.extend([word] * rep)
        rng.shuffle(stream)
        return stream

    def _render_stream(stream: list[str]) -> tuple[str, list[int], str]:
        lines = [f"{i}. {w}" for i, w in enumerate(stream, 1)]
        body = "\n".join(" ".join(lines[i : i + 12]) for i in range(0, len(lines), 12)) + "\n"
        rendered, t_sha = tok.apply_chat_template(
            header + body + question, enable_thinking=enable_thinking
        )
        return rendered, tok.encode(rendered, add_special_tokens=False), t_sha

    # Binary-like proportional tuning on item count so `0.97*target <= actual <= target` (#12)
    cur_slots = est_slots
    stream = _build_stream(cur_slots)
    rendered, ids, t_sha = _render_stream(stream)
    for _ in range(6):
        if len(ids) <= target_tokens and len(ids) >= int(target_tokens * 0.97):
            break
        tok_per_slot = max(1.0, (len(ids) - overhead) / max(1, len(stream)))
        delta_slots = int((target_tokens - len(ids)) / tok_per_slot)
        if delta_slots == 0:
            delta_slots = -1 if len(ids) > target_tokens else 1
        cur_slots = max(num_cw * 3, cur_slots + delta_slots)
        stream = _build_stream(cur_slots)
        rendered, ids, t_sha = _render_stream(stream)
        if len(ids) <= target_tokens and cur_slots == num_cw * 3:
            break

    # Final trim of trailing uncommon entries if still > target_tokens
    while len(ids) > target_tokens and len(stream) > num_cw * 2:
        # Remove last item that is NOT a common word so gold frequencies stay exact
        removed = False
        for idx_r in range(len(stream) - 1, -1, -1):
            if stream[idx_r] not in common_words:
                stream.pop(idx_r)
                removed = True
                break
        if not removed:
            break
        rendered, ids, t_sha = _render_stream(stream)

    counts = Counter(stream)
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    gold_words = sorted(w for w, _ in ranked[:num_cw])
    return _finalize_rendered_sample(
        task="cwe",
        sample_idx=sample_idx,
        target_tokens=target_tokens,
        seed=seed,
        rendered=rendered,
        ids=ids,
        template_sha=t_sha,
        expected={"words": gold_words, "k": num_cw},
        enable_thinking=enable_thinking,
        context_window=context_window,
        metadata={
            "min_gold_count": min(counts[w] for w in gold_words),
            "max_other_count": ranked[num_cw][1] if len(ranked) > num_cw else 0,
            "n_items": len(stream),
        },
    )


def _gen_fwe(
    tok: TokenizerAdapter,
    target_tokens: int,
    sample_idx: int,
    seed: int,
    enable_thinking: bool,
    context_window: int | None,
) -> RulerSample:
    rng = make_rng("ruler", "fwe", target_tokens, sample_idx, seed)
    top_k = 3
    header = "Read the following coded text and track the frequency of each word.\n\n"
    question = (
        f"\nWhat are the {top_k} most frequently appearing words in the coded text above? "
        f"Reply with ONLY the {top_k} words separated by commas."
    )
    overhead = _template_overhead(tok, question, header, enable_thinking)
    body_budget = max(96, target_tokens - overhead)

    onsets = ("b", "d", "f", "g", "k", "l", "m", "n", "p", "r", "s", "t", "v", "z")
    vowels = ("a", "e", "i", "o", "u")
    vocab: list[str] = []
    seen: set[str] = set()
    vocab_size = 240
    while len(vocab) < vocab_size:
        w = (
            rng.choice(onsets) + rng.choice(vowels) + rng.choice(onsets)
            + rng.choice(vowels) + rng.choice(onsets)
        )
        if w not in seen:
            seen.add(w)
            vocab.append(w)

    est_tok_per_word = max(1.0, tok.count_tokens(" ".join(vocab[:40])) / 40.0)
    est_words = max(60, int(body_budget / est_tok_per_word))

    alpha = 1.6
    weights = [1.0 / ((rank + 1) ** alpha) for rank in range(vocab_size)]
    total_w = sum(weights)
    cdf: list[float] = []
    acc = 0.0
    for w in weights:
        acc += w / total_w
        cdf.append(acc)

    def _sample_words(n_words: int) -> list[str]:
        s = [vocab[min(vocab_size - 1, bisect.bisect_left(cdf, rng.random()))] for _ in range(n_words)]
        counts = Counter(s)
        ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        if len(ranked) > top_k and ranked[top_k - 1][1] <= ranked[top_k][1]:
            bump = ranked[top_k][1] - ranked[top_k - 1][1] + 2
            top_words = [w for w, _ in ranked[:top_k]]
            tail_set = {w for w, _ in ranked[top_k + 4 :]}
            rep = 0
            for idx_s, w in enumerate(s):
                if rep >= bump * top_k:
                    break
                if w in tail_set:
                    s[idx_s] = top_words[rep % top_k]
                    rep += 1
        rng.shuffle(s)
        return s

    def _render_words(words: list[str]) -> tuple[str, list[int], str]:
        body = "\n".join(" ".join(words[i : i + 20]) for i in range(0, len(words), 20)) + "\n"
        rendered, t_sha = tok.apply_chat_template(
            header + body + question, enable_thinking=enable_thinking
        )
        return rendered, tok.encode(rendered, add_special_tokens=False), t_sha

    cur_n = est_words
    sampled = _sample_words(cur_n)
    rendered, ids, t_sha = _render_words(sampled)
    for _ in range(6):
        if len(ids) <= target_tokens and len(ids) >= int(target_tokens * 0.97):
            break
        tok_per_w = max(1.0, (len(ids) - overhead) / max(1, len(sampled)))
        delta_w = int((target_tokens - len(ids)) / tok_per_w)
        if delta_w == 0:
            delta_w = -1 if len(ids) > target_tokens else 1
        cur_n = max(40, cur_n + delta_w)
        sampled = _sample_words(cur_n)
        rendered, ids, t_sha = _render_words(sampled)

    # Final safe trim if still slightly > target_tokens
    if len(ids) > target_tokens:
        counts = Counter(sampled)
        ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        top_set = {w for w, _ in ranked[:top_k]}
        while len(ids) > target_tokens and len(sampled) > 30:
            removed = False
            for idx_r in range(len(sampled) - 1, -1, -1):
                if sampled[idx_r] not in top_set:
                    sampled.pop(idx_r)
                    removed = True
                    break
            if not removed:
                break
            rendered, ids, t_sha = _render_words(sampled)

    kept_counts = Counter(sampled)
    kept_ranked = sorted(kept_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    gold_words = sorted(w for w, _ in kept_ranked[:top_k])
    return _finalize_rendered_sample(
        task="fwe",
        sample_idx=sample_idx,
        target_tokens=target_tokens,
        seed=seed,
        rendered=rendered,
        ids=ids,
        template_sha=t_sha,
        expected={"words": gold_words, "k": top_k},
        enable_thinking=enable_thinking,
        context_window=context_window,
        metadata={
            "top_counts": {w: kept_counts[w] for w in gold_words},
            "fourth_count": kept_ranked[top_k][1] if len(kept_ranked) > top_k else 0,
            "n_words": len(sampled),
        },
    )


def _make_qa_doc(rng: random.Random, doc_id: int, used_entities: set[str]) -> tuple[str, dict[str, str]]:
    person = ""
    for _ in range(32):
        cand = f"{rng.choice(_QA_FIRST_NAMES)} {rng.choice(_QA_LAST_NAMES)}"
        if cand not in used_entities:
            person = cand
            used_entities.add(person)
            break
    if not person:
        person = f"{rng.choice(_QA_FIRST_NAMES)} {rng.choice(_QA_LAST_NAMES)}-{doc_id}"
        used_entities.add(person)
    project = ""
    for _ in range(32):
        cand = f"Project {rng.choice(_NOUN_POOL).capitalize()}-{rng.randint(10, 99)}"
        if cand not in used_entities:
            project = cand
            used_entities.add(project)
            break
    if not project:
        project = f"Project {rng.choice(_NOUN_POOL).capitalize()}-{doc_id}"
        used_entities.add(project)
    institute = rng.choice(_QA_INSTITUTES)
    city = rng.choice(_QA_CITIES)
    instrument = rng.choice(_QA_INSTRUMENTS)
    material = rng.choice(_QA_MATERIALS)
    year = str(rng.randint(1952, 2023))
    doc = (
        f"Document {doc_id}: {project}\n"
        f"{project} was directed by {person} at the {institute} in {city}. "
        f"In {year}, the team calibrated a precision {instrument} fabricated from {material} "
        f"to evaluate seasonal drift across regional field stations.\n\n"
    )
    return doc, {
        "person": person,
        "project": project,
        "institute": institute,
        "city": city,
        "instrument": instrument,
        "material": material,
        "year": year,
    }


def _gen_qa_1(
    tok: TokenizerAdapter,
    target_tokens: int,
    sample_idx: int,
    seed: int,
    enable_thinking: bool,
    context_window: int | None,
    external_docs: Sequence[dict[str, Any]] | None = None,
) -> RulerSample:
    rng = make_rng("ruler", "qa_1", target_tokens, sample_idx, seed)
    used_entities: set[str] = set()

    if external_docs:
        item = external_docs[sample_idx % len(external_docs)]
        gold_doc = f"Document GOLD:\n{item['context']}\n\n"
        q_str = str(item["question"])
        answers = item["answers"] if isinstance(item["answers"], list) else [str(item["answers"])]
        distractor_pool = [d["context"] for i, d in enumerate(external_docs) if i != (sample_idx % len(external_docs))]
    else:
        gold_doc, facts = _make_qa_doc(rng, 0, used_entities)
        q_kind = sample_idx % 3
        if q_kind == 0:
            q_str = f"Who directed {facts['project']}?"
            answers = [facts["person"]]
        elif q_kind == 1:
            q_str = f"What material was used to fabricate the {facts['instrument']} in {facts['project']}?"
            answers = [facts["material"]]
        else:
            q_str = f"In which city was {facts['project']} conducted?"
            answers = [facts["city"]]
        distractor_pool = None

    depth = round(0.10 + 0.80 * (((sample_idx * 41 + seed) % 21) / 20.0), 4)
    header = "Answer the question based strictly on the provided documents. Give only the concise answer.\n\n"
    question = f"\nQuestion: {q_str}\nAnswer (short phrase only):"

    def _doc_chunk(i: int) -> str:
        if distractor_pool:
            return f"Document {i + 1}:\n{distractor_pool[i % len(distractor_pool)]}\n\n"
        doc, _ = _make_qa_doc(rng, i + 1, used_entities)
        return doc

    rendered, ids, t_sha = _assemble_and_fit_body(
        tok,
        header=header,
        question=question,
        target_tokens=target_tokens,
        inserts=[(depth, "\n" + gold_doc)],
        chunk_fn=_doc_chunk,
        enable_thinking=enable_thinking,
    )
    return _finalize_rendered_sample(
        task="qa_1",
        sample_idx=sample_idx,
        target_tokens=target_tokens,
        seed=seed,
        rendered=rendered,
        ids=ids,
        template_sha=t_sha,
        expected={"answers": answers, "question": q_str},
        enable_thinking=enable_thinking,
        context_window=context_window,
        metadata={"depth": depth},
    )


def _gen_qa_2(
    tok: TokenizerAdapter,
    target_tokens: int,
    sample_idx: int,
    seed: int,
    enable_thinking: bool,
    context_window: int | None,
    external_docs: Sequence[dict[str, Any]] | None = None,
) -> RulerSample:
    rng = make_rng("ruler", "qa_2", target_tokens, sample_idx, seed)
    used_entities: set[str] = set()

    if external_docs:
        item = external_docs[sample_idx % len(external_docs)]
        hop1_doc = f"Document H1:\n{item['hop1_context']}\n\n"
        hop2_doc = f"Document H2:\n{item['hop2_context']}\n\n"
        q_str = str(item["question"])
        answers = item["answers"] if isinstance(item["answers"], list) else [str(item["answers"])]
        bridge = str(item.get("bridge", ""))
        distractor_pool = item.get("distractors") or None
    else:
        subject_code = f"Survey {rng.choice(_NOUN_POOL).capitalize()}-{rng.randint(100, 999)}"
        bridge_person = f"{rng.choice(_QA_FIRST_NAMES)} {rng.choice(_QA_LAST_NAMES)}"
        used_entities.add(bridge_person)
        target_city = rng.choice(_QA_CITIES)
        target_material = rng.choice(_QA_MATERIALS)
        bridge_inst = rng.choice(_QA_INSTITUTES)
        year1 = rng.randint(1980, 2010)
        year2 = year1 + rng.randint(3, 12)
        hop1_doc = (
            f"Document A ({subject_code}):\n"
            f"The primary calibration protocol for {subject_code} was authored in {year1} by chief scientist "
            f"{bridge_person}. Subsequent telemetry logs referenced this protocol across coastal stations.\n\n"
        )
        hop2_doc = (
            f"Document B (Personnel Dossier - {bridge_person}):\n"
            f"In {year2}, {bridge_person} relocated to establish the permanent metrology archive in {target_city} "
            f"under the {bridge_inst}, standardizing casings built from {target_material}.\n\n"
        )
        if sample_idx % 2 == 0:
            q_str = (
                f"In which city did the author of the {subject_code} calibration protocol "
                f"establish the permanent metrology archive?"
            )
            answers = [target_city]
        else:
            q_str = (
                f"What material was standardized for casings by the author of the "
                f"{subject_code} calibration protocol?"
            )
            answers = [target_material]
        bridge = bridge_person
        distractor_pool = None

    d1 = round(0.12 + 0.28 * (((sample_idx * 17 + seed) % 11) / 10.0), 4)
    d2 = round(0.60 + 0.28 * (((sample_idx * 23 + seed) % 13) / 12.0), 4)
    header = (
        "Answer the multi-hop question by combining facts across the provided documents. "
        "Give only the concise final answer.\n\n"
    )
    question = f"\nQuestion: {q_str}\nAnswer (short phrase only):"

    def _doc_chunk(i: int) -> str:
        if distractor_pool:
            return f"Document {i + 1}:\n{distractor_pool[i % len(distractor_pool)]}\n\n"
        doc, _ = _make_qa_doc(rng, i + 1, used_entities)
        return doc

    rendered, ids, t_sha = _assemble_and_fit_body(
        tok,
        header=header,
        question=question,
        target_tokens=target_tokens,
        inserts=[(d1, "\n" + hop1_doc), (d2, "\n" + hop2_doc)],
        chunk_fn=_doc_chunk,
        enable_thinking=enable_thinking,
    )
    return _finalize_rendered_sample(
        task="qa_2",
        sample_idx=sample_idx,
        target_tokens=target_tokens,
        seed=seed,
        rendered=rendered,
        ids=ids,
        template_sha=t_sha,
        expected={"answers": answers, "bridge": bridge, "question": q_str},
        enable_thinking=enable_thinking,
        context_window=context_window,
        metadata={"depths": [d1, d2]},
    )


def resolve_prompt_budget(
    task: str,
    target_tokens: int | str,
    *,
    enable_thinking: bool = False,
    context_window: int | None = None,
    margin_tokens: int = DEFAULT_CONTEXT_MARGIN_TOKENS,
) -> tuple[int, int | None]:
    """Resolve `(prompt_target_tokens, context_window)` so `prompt + max_new <= context_window` (#5)."""
    max_new = get_ruler_max_new_tokens(task, enable_thinking=enable_thinking)
    if isinstance(target_tokens, str):
        key = target_tokens.strip().upper()
        if key in CONTEXT_WINDOW_PRESETS:
            win = CONTEXT_WINDOW_PRESETS[key] if context_window is None else context_window
            budget = min(TOKEN_BUDGET_PRESETS[key], win - max_new - margin_tokens)
            return budget, win
        if key.endswith("K"):
            val = int(float(key[:-1]) * 1024)
            win = val if context_window is None else context_window
            budget = win - max_new - margin_tokens
            return budget, win
        target_int = int(key)
    else:
        target_int = int(target_tokens)

    if context_window is not None:
        budget = min(target_int, context_window - max_new - margin_tokens)
        return budget, context_window
    return target_int, None


def generate_ruler_sample(
    task: str,
    target_tokens: int | str,
    *,
    sample_idx: int = 0,
    seed: int = 42,
    tokenizer: Any | None = None,
    enable_thinking: bool = False,
    context_window: int | None = None,
    external_docs: Sequence[dict[str, Any]] | None = None,
) -> RulerSample:
    """Generate a single deterministic RULER sample for one of the 9 tasks."""
    if task not in RULER_TASKS:
        raise ValueError(f"Unknown RULER task {task!r}; expected one of {RULER_TASKS}")

    prompt_budget, eff_window = resolve_prompt_budget(
        task,
        target_tokens,
        enable_thinking=enable_thinking,
        context_window=context_window,
    )
    if prompt_budget < 256:
        raise ValueError(f"Resolved prompt budget must be >= 256, got {prompt_budget}")
    tok = tokenizer if isinstance(tokenizer, TokenizerAdapter) else TokenizerAdapter(tokenizer)

    if task == "niah_single_3":
        return _gen_niah_single_3(tok, prompt_budget, sample_idx, seed, enable_thinking, eff_window)
    if task == "niah_multikey_3":
        return _gen_niah_multikey_3(tok, prompt_budget, sample_idx, seed, enable_thinking, eff_window)
    if task == "niah_multivalue":
        return _gen_niah_multivalue(tok, prompt_budget, sample_idx, seed, enable_thinking, eff_window)
    if task == "niah_multiquery":
        return _gen_niah_multiquery(tok, prompt_budget, sample_idx, seed, enable_thinking, eff_window)
    if task == "vt":
        return _gen_vt(tok, prompt_budget, sample_idx, seed, enable_thinking, eff_window)
    if task == "cwe":
        return _gen_cwe(tok, prompt_budget, sample_idx, seed, enable_thinking, eff_window)
    if task == "fwe":
        return _gen_fwe(tok, prompt_budget, sample_idx, seed, enable_thinking, eff_window)
    if task == "qa_1":
        return _gen_qa_1(tok, prompt_budget, sample_idx, seed, enable_thinking, eff_window, external_docs=external_docs)
    if task == "qa_2":
        return _gen_qa_2(tok, prompt_budget, sample_idx, seed, enable_thinking, eff_window, external_docs=external_docs)
    raise AssertionError(f"Unhandled task: {task}")


def generate_ruler_dataset(
    tasks: Sequence[str] = RULER_TASKS,
    lengths: Sequence[int | str] = ("16K", "32K"),
    *,
    n_per_task: int = 10,
    seed: int = 42,
    tokenizer: Any | None = None,
    enable_thinking: bool = False,
    context_window: int | None = None,
) -> list[RulerSample]:
    tok = tokenizer if isinstance(tokenizer, TokenizerAdapter) else TokenizerAdapter(tokenizer)
    samples: list[RulerSample] = []
    for task in tasks:
        for length in lengths:
            for idx in range(n_per_task):
                samples.append(
                    generate_ruler_sample(
                        task,
                        length,
                        sample_idx=idx,
                        seed=seed,
                        tokenizer=tok,
                        enable_thinking=enable_thinking,
                        context_window=context_window,
                    )
                )
    return samples


# ---------------------------------------------------------------------------
# Strict task-specific scoring functions (Guardrail G14 + Review #4)
# ---------------------------------------------------------------------------

_UUID_RE = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)
_VAR_RE = re.compile(r"\bVAR_[A-Z]{3}\d{2}\b")
_OPEN_THINK_RE = re.compile(r"<think>", re.IGNORECASE)
_CLOSE_THINK_RE = re.compile(r"</think>", re.IGNORECASE)
_ARTICLES_RE = re.compile(r"\b(a|an|the)\b")
_PUNCT_TABLE = str.maketrans("", "", string.punctuation)


def strip_think_and_detect_truncation(
    text: str,
    *,
    enable_thinking: bool = False,
    finish_reason: str | None = None,
) -> tuple[str, bool]:
    """Strip reasoning traces robustly even when `<think>` was pre-filled by the chat template (#4).

    Rules:
      1. If one or more `</think>` tags exist, take everything AFTER the LAST `</think>`
         regardless of whether `<think>` appeared in the output.
      2. If `<think>` appears with no `</think>`, the reasoning trace was truncated:
         return `("", True)`.
      3. If `enable_thinking=True` and no `</think>` exists (pre-filled `<think>` never
         closed), return `("", True)`.
      4. `finish_reason == "length"` ALWAYS sets `truncated = True`.
    """
    raw = text or ""
    truncated = finish_reason == "length"
    close_matches = list(_CLOSE_THINK_RE.finditer(raw))
    if close_matches:
        after = raw[close_matches[-1].end() :].strip()
        return after, truncated
    if _OPEN_THINK_RE.search(raw):
        return "", True
    if enable_thinking:
        return "", True
    return raw.strip(), truncated


def _normalize_qa_text(s: str) -> str:
    s = s.lower()
    s = s.translate(_PUNCT_TABLE)
    s = _ARTICLES_RE.sub(" ", s)
    return " ".join(s.split())


def _set_f1(pred: set[str], gold: set[str]) -> tuple[float, float, float]:
    if not gold:
        return (1.0, 1.0, 1.0) if not pred else (0.0, 0.0, 0.0)
    if not pred:
        return 0.0, 0.0, 0.0
    tp = len(pred & gold)
    prec = tp / len(pred)
    rec = tp / len(gold)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return f1, prec, rec


def _qa_token_f1(pred: str, gold: str) -> float:
    p_toks = _normalize_qa_text(pred).split()
    g_toks = _normalize_qa_text(gold).split()
    if not g_toks:
        return 1.0 if not p_toks else 0.0
    if not p_toks:
        return 0.0
    common = Counter(p_toks) & Counter(g_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    prec = num_same / len(p_toks)
    rec = num_same / len(g_toks)
    return 2.0 * prec * rec / (prec + rec)


@dataclass
class RulerScoreResult:
    task: str
    score: float
    exact_match: bool
    precision: float
    recall: float
    truncated: bool = False
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def score_ruler_response(
    task: str,
    response_text: str,
    expected: dict[str, Any],
    *,
    enable_thinking: bool = False,
    finish_reason: str | None = None,
) -> RulerScoreResult:
    """Strict, task-specific scorer (G14 + #4). No loose `gold in pred` substring checks."""
    cleaned, truncated = strip_think_and_detect_truncation(
        response_text or "",
        enable_thinking=enable_thinking,
        finish_reason=finish_reason,
    )

    if task == "niah_single_3":
        gold = str(expected["uuid"]).lower()
        found = {m.group(0).lower() for m in _UUID_RE.finditer(cleaned)}
        exact = found == {gold}
        score = 1.0 if exact else 0.0
        return RulerScoreResult(
            task=task,
            score=score,
            exact_match=exact,
            precision=1.0 if exact else 0.0,
            recall=1.0 if exact else 0.0,
            truncated=truncated,
            detail={"extracted": sorted(found), "expected": gold},
        )

    if task == "niah_multikey_3":
        gold_val = str(expected["value_uuid"]).lower()
        key_uuid = str(expected["key_uuid"]).lower()
        found = {m.group(0).lower() for m in _UUID_RE.finditer(cleaned)}
        candidates = found - {key_uuid}
        exact = candidates == {gold_val}
        score = 1.0 if exact else 0.0
        return RulerScoreResult(
            task=task,
            score=score,
            exact_match=exact,
            precision=1.0 if exact else 0.0,
            recall=1.0 if exact else 0.0,
            truncated=truncated,
            detail={"extracted": sorted(candidates), "expected": gold_val},
        )

    if task == "niah_multivalue":
        gold_set = {str(v).strip() for v in expected["values"]}
        pred_set = set(re.findall(r"(?<!\d)\d+(?!\d)", cleaned))
        f1, prec, rec = _set_f1(pred_set, gold_set)
        exact = pred_set == gold_set
        return RulerScoreResult(
            task=task,
            score=f1,
            exact_match=exact,
            precision=prec,
            recall=rec,
            truncated=truncated,
            detail={"extracted": sorted(pred_set), "expected": sorted(gold_set)},
        )

    if task == "niah_multiquery":
        gold_pairs: dict[str, str] = {str(k).upper(): str(v).strip() for k, v in expected["pairs"].items()}
        parsed: dict[str, set[str]] = {}
        for k in gold_pairs:
            pat = re.compile(rf"\b{re.escape(k)}\b\s*[:=]\s*(?<!\d)(\d+)(?!\d)", re.IGNORECASE)
            vals = {m.group(1) for m in pat.finditer(cleaned)}
            if vals:
                parsed[k] = vals
        matched = 0
        per_key: dict[str, bool] = {}
        for k, gv in gold_pairs.items():
            ok = parsed.get(k) == {gv}
            per_key[k] = ok
            if ok:
                matched += 1
        score = matched / max(1, len(gold_pairs))
        exact = matched == len(gold_pairs)
        return RulerScoreResult(
            task=task,
            score=score,
            exact_match=exact,
            precision=score,
            recall=score,
            truncated=truncated,
            detail={"per_key": per_key, "parsed": {k: sorted(v) for k, v in parsed.items()}},
        )

    if task == "vt":
        gold_set = {str(v).upper() for v in expected["variables"]}
        pred_set = {m.group(0).upper() for m in _VAR_RE.finditer(cleaned)}
        f1, prec, rec = _set_f1(pred_set, gold_set)
        exact = pred_set == gold_set
        return RulerScoreResult(
            task=task,
            score=f1,
            exact_match=exact,
            precision=prec,
            recall=rec,
            truncated=truncated,
            detail={"extracted": sorted(pred_set), "expected": sorted(gold_set)},
        )

    if task in ("cwe", "fwe"):
        gold_set = {str(w).strip().lower() for w in expected["words"]}
        no_nums = re.sub(r"(?:^|[\n,;])\s*\d+\s*[\.\)\-:]\s*", "\n", cleaned)
        raw_tokens = re.findall(r"\b[a-zA-Z][a-zA-Z0-9]*\b", no_nums)
        boilerplate = {"the", "most", "common", "frequent", "words", "are", "is", "answer", "here", "top"}
        pred_words: list[str] = []
        seen_pred: set[str] = set()
        for t in raw_tokens:
            tl = t.lower()
            if tl in boilerplate and tl not in gold_set:
                continue
            if tl not in seen_pred:
                seen_pred.add(tl)
                pred_words.append(tl)
        pred_set = set(pred_words)
        f1, prec, rec = _set_f1(pred_set, gold_set)
        exact = pred_set == gold_set
        return RulerScoreResult(
            task=task,
            score=f1,
            exact_match=exact,
            precision=prec,
            recall=rec,
            truncated=truncated,
            detail={"extracted": sorted(pred_set), "expected": sorted(gold_set)},
        )

    if task in ("qa_1", "qa_2"):
        gold_answers = [str(a) for a in expected["answers"]]
        norm_pred = _normalize_qa_text(cleaned)
        best_em = 0.0
        best_f1 = 0.0
        for g in gold_answers:
            norm_g = _normalize_qa_text(g)
            em = 1.0 if (norm_pred == norm_g and norm_g != "") else 0.0
            f1 = _qa_token_f1(cleaned, g)
            best_em = max(best_em, em)
            best_f1 = max(best_f1, f1)
        return RulerScoreResult(
            task=task,
            score=best_em,
            exact_match=bool(best_em == 1.0),
            precision=best_f1,
            recall=best_f1,
            truncated=truncated,
            detail={"normalized_pred": norm_pred, "f1": best_f1, "expected": gold_answers},
        )

    raise ValueError(f"Unknown RULER task: {task!r}")


def format_golden_answer(sample: RulerSample) -> str:
    """Return a canonical ground-truth answer string (useful for self-tests and oracle checks)."""
    t = sample.task
    exp = sample.expected
    if t == "niah_single_3":
        return str(exp["uuid"])
    if t == "niah_multikey_3":
        return str(exp["value_uuid"])
    if t == "niah_multivalue":
        return ", ".join(str(v) for v in exp["values"])
    if t == "niah_multiquery":
        return "\n".join(f"{k}: {v}" for k, v in exp["pairs"].items())
    if t == "vt":
        return ", ".join(str(v) for v in exp["variables"])
    if t in ("cwe", "fwe"):
        return ", ".join(str(w) for w in exp["words"])
    if t in ("qa_1", "qa_2"):
        return str(exp["answers"][0])
    raise ValueError(f"Unknown task {t!r}")


# ---------------------------------------------------------------------------
# Evaluation loop & paired JSONL reporting
# ---------------------------------------------------------------------------

def evaluate_ruler_samples(
    samples: Sequence[RulerSample],
    generate_fn: Callable[[RulerSample], str | tuple[str, str | None]],
    *,
    arm: str,
    model: str,
    run_id: str = "ruler_run",
    w_dtype: str = "bf16",
    arm_cfg: dict[str, Any] | None = None,
    sampling: dict[str, Any] | None = None,
    output_jsonl: str | Path | None = None,
) -> list[ResultRecord]:
    """Run `generate_fn` on every sample, score strictly, and optionally write JSONL."""
    git_sha = get_git_sha()
    samp_cfg = sampling if sampling is not None else {"temperature": 0.0, "ignore_eos": False}
    records: list[ResultRecord] = []
    for sample in samples:
        raw_out = generate_fn(sample)
        if isinstance(raw_out, tuple):
            out_text, finish_reason = raw_out[0], raw_out[1]
        else:
            out_text, finish_reason = raw_out, None
        res = score_ruler_response(
            sample.task,
            out_text,
            sample.expected,
            enable_thinking=sample.enable_thinking,
            finish_reason=finish_reason,
        )
        rec = ResultRecord(
            run_id=run_id,
            git_sha=git_sha,
            task=sample.task,
            sample_id=sample.sample_id,
            arm=arm,
            arm_cfg=arm_cfg or {},
            model=model,
            w_dtype=w_dtype,
            prompt_sha256=sample.prompt_sha256,
            template_sha256=sample.template_sha256,
            n_prompt_tok=sample.actual_tokens,
            sampling=dict(samp_cfg),
            seed=sample.seed,
            text=out_text,
            score=res.score,
            metadata={
                "target_tokens": sample.target_tokens,
                "max_new_tokens": sample.max_new_tokens,
                "enable_thinking": sample.enable_thinking,
                "finish_reason": finish_reason,
                "truncated": res.truncated,
                "exact_match": res.exact_match,
                "precision": res.precision,
                "recall": res.recall,
                "priority": sample.priority,
                "detail": res.detail,
            },
        )
        records.append(rec)

    if output_jsonl is not None:
        write_jsonl(output_jsonl, records)
    return records


def compare_paired_ruler_arms(
    baseline_jsonl: str | Path | Sequence[ResultRecord | dict[str, Any]],
    candidate_jsonl: str | Path | Sequence[ResultRecord | dict[str, Any]],
    *,
    non_inferiority_margin: float = -0.01,
    n_resamples: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Compare two arms with G12 hash validation, paired bootstrap CI, and McNemar test."""
    base_recs = read_jsonl(baseline_jsonl) if isinstance(baseline_jsonl, (str, Path)) else list(baseline_jsonl)
    cand_recs = read_jsonl(candidate_jsonl) if isinstance(candidate_jsonl, (str, Path)) else list(candidate_jsonl)
    pairs = validate_paired_records(base_recs, cand_recs)

    by_task: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = {}
    for b, c in pairs:
        by_task.setdefault(str(b["task"]), []).append((b, c))

    per_task_summary: dict[str, Any] = {}
    all_b_scores: list[float] = []
    all_c_scores: list[float] = []
    all_b_em: list[bool] = []
    all_c_em: list[bool] = []

    for task_name, t_pairs in sorted(by_task.items()):
        bs = [float(b["score"]) for b, _ in t_pairs]
        cs = [float(c["score"]) for _, c in t_pairs]
        bem = [bool(b.get("metadata", {}).get("exact_match", b["score"] >= 1.0)) for b, _ in t_pairs]
        cem = [bool(c.get("metadata", {}).get("exact_match", c["score"] >= 1.0)) for _, c in t_pairs]
        all_b_scores.extend(bs)
        all_c_scores.extend(cs)
        all_b_em.extend(bem)
        all_c_em.extend(cem)
        per_task_summary[task_name] = {
            "bootstrap": paired_bootstrap_delta(
                bs, cs, n_resamples=n_resamples, non_inferiority_margin=non_inferiority_margin, seed=seed
            ),
            "mcnemar_em": mcnemar_exact_test(bem, cem),
        }

    return {
        "n_total": len(pairs),
        "overall_bootstrap": paired_bootstrap_delta(
            all_b_scores,
            all_c_scores,
            n_resamples=n_resamples,
            non_inferiority_margin=non_inferiority_margin,
            seed=seed,
        ),
        "overall_mcnemar_em": mcnemar_exact_test(all_b_em, all_c_em),
        "per_task": per_task_summary,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="OasisKV Paper RULER 9-Task Suite")
    ap.add_argument("--tasks", default=",".join(RULER_TASKS), help="Comma-separated task list")
    ap.add_argument("--lengths", default="16K", help="Comma-separated token budgets (e.g. 16K,32K,64K)")
    ap.add_argument("--n-per-task", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--enable-thinking", action="store_true")
    ap.add_argument("--tokenizer", default="", help="Optional HF tokenizer name/path; empty uses fallback")
    ap.add_argument("--dry-run", action="store_true", help="Self-check with oracle golden answers")
    ap.add_argument("--output-jsonl", default="", help="Optional JSONL output path")
    args = ap.parse_args(list(argv) if argv is not None else None)

    tok = None
    if args.tokenizer:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(args.tokenizer)

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    lengths: list[int | str] = [
        int(x.strip()) if x.strip().isdigit() else x.strip()
        for x in args.lengths.split(",")
        if x.strip()
    ]
    samples = generate_ruler_dataset(
        tasks=tasks,
        lengths=lengths,
        n_per_task=args.n_per_task,
        seed=args.seed,
        tokenizer=tok,
        enable_thinking=args.enable_thinking,
    )
    if args.dry_run:
        def _oracle(s: RulerSample) -> str:
            g = format_golden_answer(s)
            return f"Reasoning.\n</think>\n{g}" if s.enable_thinking else g

        recs = evaluate_ruler_samples(
            samples,
            _oracle,
            arm="oracle_dry_run",
            model=args.tokenizer or "fallback",
            output_jsonl=args.output_jsonl or None,
        )
        avg = sum(r.score for r in recs) / max(1, len(recs))
        print(json.dumps({"n_samples": len(recs), "mean_score": avg}, indent=2))
    else:
        out = [s.to_dict() for s in samples]
        if args.output_jsonl:
            write_jsonl(args.output_jsonl, out)
        print(json.dumps({"generated": len(samples), "tasks": tasks, "lengths": lengths}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
