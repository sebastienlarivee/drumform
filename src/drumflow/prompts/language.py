"""Short phrase parser. Unmatched words also reach the sentence encoder."""

from dataclasses import dataclass
from functools import lru_cache
import re
import unicodedata
from .. import CLASSES

PAIRS = (
    ("clicky", "pillowy"),  # brief tick vs gradual noise onset
    ("snappy", "swelling"),  # front vs late high energy
    ("crunchy", "smooth"),  # low crest and dense, broad upper spectrum
    ("sizzly", "muffled"),  # top octave lift
    ("glassy", "sandy"),  # peaked vs diffuse treble
    ("hissy", "grainy"),  # diffuse vs concentrated, uneven noise
    ("tonal", "noisy"),  # clear mid-range pitch
    ("woody", "papery"),  # pronounced lower shell relative to presence
    ("hollow", "boxy"),  # scooped around the upper body
    ("nasal", "rounded"),  # concentrated 0.8-1.6k energy
    ("boomy", "knocking"),  # lowest octave vs upper bass
    ("diving", "steady"),  # within-hit pitch fall
    ("rattling", "even"),  # fluctuation in high energy
    ("roomy", "dry"),  # trailing energy
    ("soft", "hard"),  # small vs strong local peaks
    ("fizzy", "smoky"),  # fine treble shape
    ("thin", "thick"),  # low mid color
    ("clipped", "dynamic"),  # peak vs local energy
)


SOURCES = ("acoustic", "drum machine", "808", "909", "analog", "synth", "foley")

TEXTURES = ("dusty", "clean", "harsh", "weird")

SCENES = (
    (
        "hip hop",
        "boom bap",
        "lofi",
        "rnb",
        "cloud rap",
        "trap",
        "atlanta trap",
        "melodic trap",
        "supertrap",
        "rage",
        "jerk",
        "plugg",
        "drill",
        "phonk",
        "hyperpop",
        "digicore",
        "pop",
        "jazz",
        "rock",
        "metal",
        "afro",
        "amapiano",
        "latin",
        "reggaeton",
        "dancehall",
        "house",
        "deep house",
        "techno",
        "hard techno",
        "industrial",
        "trance",
        "hardstyle",
        "synthwave",
        "garage",
        "jersey club",
        "drum and bass",
        "jungle",
        "breakcore",
        "dubstep",
        "future bass",
        "experimental",
        "glitch",
        "ambient",
    )
    + SOURCES
    + TEXTURES
)

ARTISTS = {
    "playboi carti": ("rage", "trap"),
    "carti": ("rage", "trap"),
    "yeat": ("rage", "trap"),
    "ken carson": ("rage", "trap"),
    "osamason": ("rage", "trap"),
    "slayr": ("rage", "digicore"),
    "esdeekid": ("jerk", "trap"),
    "tdf": ("plugg", "trap"),
    "travis scott": ("melodic trap", "trap"),
    "don toliver": ("melodic trap", "trap"),
    "wheezy": ("atlanta trap", "trap"),
    "southside": ("atlanta trap", "trap"),
    "metro boomin": ("atlanta trap", "trap"),
    "clams casino": ("cloud rap", "hip hop"),
    "timbaland": ("hip hop", "rnb"),
    "pharrell": ("hip hop", "rnb"),
    "neptunes": ("hip hop", "rnb"),
    "j dilla": ("boom bap", "lofi"),
    "madlib": ("boom bap", "hip hop"),
    "mf doom": ("boom bap", "hip hop"),
}

ALIASES = {
    **ARTISTS,
    "hiphop": ("hip hop",),
    "rap": ("hip hop",),
    "boombap": ("boom bap",),
    "lo fi": ("lofi",),
    "r and b": ("rnb",),
    "r&b": ("rnb",),
    "atl trap": ("atlanta trap",),
    "southern trap": ("atlanta trap",),
    "super trap": ("supertrap",),
    "pluggnb": ("plugg",),
    "hoodtrap": ("jerk", "trap"),
    "uk garage": ("garage",),
    "ukg": ("garage",),
    "dnb": ("drum and bass",),
    "d&b": ("drum and bass",),
    "drum n bass": ("drum and bass",),
    "drum & bass": ("drum and bass",),
    "breakbeat": ("jungle", "drum and bass"),
    "breaks": ("jungle", "drum and bass"),
    "afrobeats": ("afro",),
    "afrobeat": ("afro",),
    "live": ("acoustic",),
    "live drums": ("acoustic",),
    "machine": ("drum machine",),
    "tr808": ("808",),
    "tr909": ("909",),
    "tr 808": ("808",),
    "tr 909": ("909",),
    "found sound": ("foley",),
    "synthetic": ("synth",),
    "analogue": ("analog",),
}

MACHINES = (
    "tr 606",
    "tr 808",
    "tr 909",
    "cr 78",
    "dr 110",
    "kr 55",
    "tr 8",
    "drumbrute",
    "drumbrute impact",
    "er 1",
    "volca drum",
    "modbase 09 mk2",
    "ms 20",
    "microbrute",
    "bass station ii",
    "sub 37",
    "serum",
    "microtonic",
    "dr 660 kit",
    "tonverk kit",
    "eurorack",
    "nord drums",
    "alesis drums",
    "jomox drums",
    "vermona drums",
    "selmer drums",
)
MACHINE_ALIASES = {
    **{key: key for key in MACHINES},
    **{key.replace(" ", ""): key for key in MACHINES},
    "606": "tr 606",
    "roland 606": "tr 606",
    "roland 808": "tr 808",
    "roland 909": "tr 909",
    "roland tr 606": "tr 606",
    "roland tr 808": "tr 808",
    "roland tr 909": "tr 909",
    "roland tr 8": "tr 8",
    "roland cr 78": "cr 78",
    "boss dr 110": "dr 110",
    "korg kr 55": "kr 55",
    "dr 660": "dr 660 kit",
    "dr660": "dr 660 kit",
    "boss dr 660": "dr 660 kit",
    "arturia drumbrute": "drumbrute",
    "arturia drumbrute impact": "drumbrute impact",
    "drum brute": "drumbrute",
    "drum brute impact": "drumbrute impact",
    "korg er 1": "er 1",
    "korg volca drum": "volca drum",
    "korg ms 20": "ms 20",
    "arturia microbrute": "microbrute",
    "bass station 2": "bass station ii",
    "novation bass station ii": "bass station ii",
    "moog sub 37": "sub 37",
    "modbase09 mk2": "modbase 09 mk2",
    "tonverk": "tonverk kit",
    "elektron tonverk": "tonverk kit",
}


@dataclass(frozen=True)
class Cue:
    term: str
    name: str
    kind: str
    magnitude: float
    links: tuple[tuple[str, float], ...]


@dataclass(frozen=True)
class Parsed:
    cues: tuple[Cue, ...]
    rest: tuple[str, ...]


def tokens(s):
    if not isinstance(s, str) or len(s) > 240:
        raise ValueError("Use a text description of up to 240 characters")
    # Fold accents but keep unfamiliar scripts as visible unmatched tokens.
    plain = "".join(
        c
        for c in unicodedata.normalize("NFKD", s.casefold())
        if not unicodedata.combining(c)
    ).replace("\u2019", "'")
    plain = re.sub(r"\b(?:don't|dont)\s+(?:want|make|use)\b", "without", plain)
    plain = re.sub(r"(?<=\w)'s\b", "", plain)
    plain = re.sub(r"\b(?:a )?(?:little )?bit (?:of )?a\b", "slightly", plain)
    return re.findall(r"[^\W_]+|[,;+/&.!?]", plain)


SYNONYMS = {
    "synth": "synthetic|synthesized|synthetic sounding|synthy|synthesizer|electronic|electronica",
    "glitch": "glitchy|glitched|broken digital",
    "experimental": "left field|leftfield|avant garde",
    "ambient": "atmospheric|atmosphere|ethereal|dreamy",
    "dub techno": "dubby techno",
    "deep house": "deep house music",
    "jungle": "junglist",
    "rave": "warehouse rave|ravey",
    "garage": "ukg|2 step|two step|2step",
    "industrial": "industrial techno|ebm|factory",
    "techno": "detroit techno|minimal techno",
    "hard techno": "warehouse techno|berlin techno|schranz",
    "rage": "opium rage",
    "acoustic": "live acoustic|live drum|live drums",
    "clicky": "tick|ticky|ticking|click|clicking|pointy|pointed|tiny tick",
    "pillowy": "pillow|padded|puffy|cushioned|fluffy|pillowy attack",
    "snappy": "snap|snapping|cracking|whip|crack|sharp|whiplash|snaps|snappier",
    "swelling": "bloom|blooming|swells|swollen|swell|slow attack|smear|smeared",
    "crunchy": "crunch|crusty|crunchier|grit|gritty|raspy|gravelly",
    "smooth": "silky|silken|velvet|velvety|mellow|satiny|buttery|smoother",
    "sizzly": "sizzle|sizzling|sparkly|sparkling|shimmer|shimmering|sparkle",
    "muffled": "damped|dull|muted|filtered|low pass|lowpass|blanketed",
    "glassy": "crystalline|crystal|glasses|glass|brittle|wine glass",
    "sandy": "sand|sandpaper|fine grains|powdery",
    "hissy": "hiss|hissing|breathy|white noise|spray",
    "grainy": "coarse|grains|granular|grained",
    "tonal": "pitched|sine|sine wave|pure tone|tuned|musical|melodic|ringy|ringing|ringing tone",
    "noisy": "noise|static|washed out|washy|shhh",
    "woody": "wooden|wood|stick|sticks|bamboo",
    "papery": "paper|wrinkly|cardboard|crumpled paper|paper bag",
    "hollow": "hollowed|scooped|empty|cavernous",
    "boxy": "box|boxiness|cardboard box|boxed",
    "nasal": "nasally|honky|honk|telephone|honking",
    "rounded": "round|rounder|round attack",
    "boomy": "boom|booming|subby|sub|sub bass|sub bassy|rumbly|rumbling",
    "knocking": "knock|knocks|bonk|bonking|bop",
    "diving": "dive|descending|swoop|swoopy|pitch drop|pitch bend|pitch sweep|zap",
    "steady": "stable|flat pitch|steady pitch",
    "rattling": "rattle|rattly|buzz|buzzy|buzzing|jingle|rolling|flam",
    "even": "consistent|flat|even texture",
    "roomy": "reverb|reverby|reverberant|spacious|hall|echoey|echo|room|wet|distant|large room",
    "dry": "dead|close|close mic|close miked|up front|intimate|dry room",
    "soft": "gentle|delicate|quiet|softer|light touch",
    "hard": "harder|in your face|hitting hard|hard hitting|solid",
    "fizzy": "fizz|fizzing|airy|air|airy top|sparkling highs",
    "smoky": "smokey|veiled|murky",
    "thin": "light|skinny|slim",
    "thick": "fat|chunky|beefy|thicker|full|full bodied",
    "clipped": "clipping|squashed|compressed|flattened|limited",
    "dynamic": "uncompressed|expressive|dynamic range",
    "natural": "organic|acoustic kit|live kit|live drum kit|human|real|realistic|recorded|unprocessed",
    "mechanical": "robotic|programmed|drumbox|drum box|rhythm machine",
    "retro": "old school|oldschool|old|vintage|old timey|classic|80s|1980s|eighties",
    "modern": "current|contemporary|new school|modern sounding|today",
    "driven": "drive|distorted|distortion|overdriven|saturated|saturation|overdrive|fuzz|fuzzy|grungy",
    "polished": "polish|hifi|hi fi|studio|pristine|crystal clear|clear",
    "tape": "cassette|cassette tape|tape deck|worn tape|vhs|tape hiss",
    "vinyl": "dusty record|record player|crackle|crackly|scratchy|wax|sampled record",
    "pixel": "chip|chiptune|8 bit|8bit|16 bit|bit crushed|bitcrushed|bitcrush|crushed|arcade|video game|gameboy",
    "aggressive": "angry|aggression|nasty|mean|brutal|violent|savage|gnarly|abrasive",
    "punchy": "punch|impact|punching|punchier|punch in the face|slap|slappy|slaps|punchy attack",
    "weighty": "heavy|heavier|heavyweight|massive|huge|big|thump|thumpy|thumping|powerful|banging|booming bass",
    "deep": "deep bass|bass heavy|low|low end|low pitched|bassy|deepest",
    "high": "high pitched|high pitch|higher pitch|shrill",
    "bright": "brighter|brilliant|bright top|crisp|crispy|sharp top|trebly|top end|high end|bright highs",
    "dark": "darkness|darker|shadowy|deep dark",
    "warm": "warmth|warmer|cozy|cosy|lush|butter",
    "cold": "icy|ice|frozen|chilly|cool",
    "short": "shorter|choked|staccato|short tail|cut off|tight|compact|choppy",
    "long": "longer|long tail|lingering|sustained|sustain|trailing|loose",
    "rubbery": "rubber|rubber band|bouncy|bouncing|spring|springy|elastic|squelchy",
    "plastic": "plasticky|plastic toy|toy|cheap",
    "metallic": "clang|clank|clanging|clanky|steel|iron|chrome|metallic ping|tinny",
    "futuristic": "sci fi|scifi|space|spacey|alien|outer space|laser|pew|cyber|cyberpunk",
    "club": "dance|edm|festival|nightclub|big room|four on the floor|clubby",
    "underground": "underground rap|soundcloud|opium",
    "clean": "uncolored|transparent|cleaner",
    "dusty": "dust|dustier|worn|weathered|dirt|dirty|aged|dusty sampler",
    "weird": "strange|odd|quirky|bizarre|funky|interesting|unexpected|unusual|wonky",
    "digital": "computer|computerized|digital synth",
    "lofi": "low fi|low fidelity|lo fidelity|lo fi hip hop|mpc|old sampler|sampled",
    "broad": "generic|standard|normal",
}

RECIPES = {
    "rave": "scene/techno .65 scene/hard_techno .4 scene/house .4 trait/crunchy .4",
    "dub techno": "scene/techno .95 trait/fizzy -.45 audio/room .5 audio/tape .35",
    "natural": "audio/natural .75 scene/acoustic .7 audio/real .45",
    "mechanical": "scene/drum_machine .85 audio/machine .75",
    "retro": "audio/vintage .9 audio/tape .4",
    "modern": "audio/vintage -1 audio/digital .35",
    "driven": "audio/distorted .9 trait/crunchy .65 trait/clipped .3",
    "polished": "audio/tape -.65 scene/clean .7 audio/lofi -.55",
    "tape": "audio/tape 1 scene/dusty .45 trait/fizzy -.4",
    "vinyl": "audio/dust 1 scene/dusty .55 trait/rattling .4",
    "pixel": "audio/bitcrushed 1 trait/crunchy .65 trait/glassy .35",
    "aggressive": "audio/harsh .8 trait/soft -.6 scene/harsh .5",
    "punchy": "audio/punchy .7 trait/snappy .85 trait/soft -.55",
    "weighty": "audio/strong .8 trait/thin -.75 trait/boomy .5",
    "deep": "audio/sub .85 audio/low .4 trait/boomy .85",
    "high": "audio/low -.8 audio/tinny .55",
    "bright": "trait/sizzly .75 audio/bright .8 trait/fizzy .6",
    "dark": "trait/sizzly -.75 audio/bright -.8 trait/fizzy -.6",
    "warm": "audio/tinny -.75 trait/fizzy -.6 audio/tape .45",
    "cold": "audio/digital .7 trait/glassy .65 audio/tinny .45",
    "short": "audio/long -.9 trait/snappy .55 audio/room -.35",
    "long": "audio/long .9 trait/snappy -.55 audio/room .35",
    "rubbery": "audio/rubber 1 trait/diving .45",
    "plastic": "audio/plastic 1 trait/nasal .4",
    "metallic": "audio/metallic .85 trait/glassy .65 trait/tonal .35",
    "futuristic": "audio/sci_fi 1 scene/synth .55",
    "club": "audio/club .65 scene/house .5 scene/techno .5",
    "underground": "scene/jerk .55 scene/rage .65 scene/trap .65",
    "digital": "audio/digital 1 scene/synth .55",
    "broad": "audio/natural .4 audio/lofi -.85",
    "roomy": "audio/room 1 trait/roomy .6",
    "dry": "audio/room -1 trait/roomy -.6",
    "tonal": "trait/tonal 1 audio/noisy -.4",
    "noisy": "trait/tonal -1 audio/noisy .4",
    "acoustic": "scene/acoustic 1 audio/natural .95",
    "drum machine": "scene/drum_machine 1 audio/machine .9",
    "dusty": "scene/dusty .8 audio/tape .5 audio/dust .65",
    "lofi": "scene/lofi 1 audio/lofi .4 audio/tape .45",
    "clean": "scene/clean .8 audio/tape -.5 audio/distorted -.45",
    "analog": "scene/analog .9 audio/digital -.6",
    "foley": "scene/foley .85 audio/found .8",
    "harsh": "scene/harsh .7 audio/harsh .75 trait/soft -.45",
    "synth": "scene/synth .8 audio/machine .5 audio/natural -.55",
}

SPECIAL = {
    "clap": {
        "hands": (
            "hand|hand clap|handclap|hand claps|crowd|human hands",
            "heard/hands 1 audio/hands .55",
        ),
        "machine clap": (
            "electronic clap|synth clap|synthetic clap",
            "heard/electronic_clap 1 scene/drum_machine .45",
        ),
        "finger snap": ("snap|snaps|fingers|snapping fingers", "heard/finger_snap 1"),
        "snare clap": ("snare like|snare layer", "heard/snare_clap 1"),
    },
    "perc": {
        "tom": ("toms|bongo|conga|resonant drum", "heard/tom 1 audio/shaker -.3"),
        "wood block": (
            "wood|block|woodblock|sticks|stick|rim|clave|knock",
            "heard/block 1 audio/wood .45",
        ),
        "bell": (
            "cowbell|cow bell|chime|bell like|ping|ding",
            "heard/bell 1 audio/bell .45",
        ),
        "shaker": (
            "maraca|maracas|tambourine|rattle|shakers",
            "heard/shaker 1 audio/shaker .45",
        ),
        "hand clap": ("hands|finger snap|snap", "heard/clap_like 1"),
        "rimshot": ("rim shot|stick hit", "heard/block .8 trait/snappy .6"),
    },
    "snare": {
        "rimshot": (
            "rim shot|rim|side stick|cross stick",
            "trait/woody .8 trait/clicky .5 trait/tonal .45",
        )
    },
    "hat": {
        "open": ("open hat|ohh", "audio/long .85 trait/rattling .6"),
        "closed": ("closed hat|chh", "trait/snappy .7 audio/long -.9"),
    },
    "cymbal": {
        "ride": ("ride cymbal|bell", "trait/tonal .7 audio/bell .9"),
        "crash": ("crash cymbal|splash", "trait/hissy .8 audio/noisy .6"),
    },
}

IGNORE = frozenset(
    "a an and the like sounding sound sounds make me some with on style of ish type drum drums hit hits sample one shot that has is this it which please give for as to in from by my i want feel feels vibe should be made kind pretty quite nice music source character &".split()
)

GAIN = {
    "very": 1.3,
    "really": 1.2,
    "much": 1.15,
    "extremely": 1.5,
    "super": 1.3,
    "more": 1.2,
    "extra": 1.2,
    "slightly": 0.5,
    "subtle": 0.5,
    "little": 0.55,
    "bit": 0.6,
    "less": -0.65,
    "not": -1.0,
    "no": -1.0,
    "without": -1.0,
    "minus": -1.0,
    "too": 0.85,
}

NOUN = {
    "kick": "kick drum|kick|bass drum|bd|kicks",
    "snare": "snare drum|snare|snr|snares",
    "clap": "clap|claps",
    "hat": "hi hat|hi hats|hihat|hihats|hat|hats",
    "cymbal": "cymbal|cymbals",
    "perc": "percussion|perc|percussion hit",
}


def links(text):
    t = text.split()
    if not t or len(t) % 2:
        raise ValueError("Invalid semantic mix")
    return tuple(
        (s.replace("_", " "), float(v)) for s, v in zip(t[::2], t[1::2], strict=True)
    )


@lru_cache(maxsize=6)
def vocabulary(key):
    if key not in CLASSES:
        raise ValueError("Choose one drum family")
    profiles = {}

    def add(term, name, kind, mix):
        profiles[tuple(tokens(term))] = (name, kind, mix)

    for plus, minus in PAIRS:
        add(plus, plus, "sound", (("trait/" + plus, 1.0),))
        add(minus, minus, "sound", (("trait/" + plus, -1.0),))
    for name in SCENES:
        add(name, name, "scene", (("scene/" + name, 1.0),))
    for name, mix in RECIPES.items():
        add(name, name, "sound", links(mix))
    for word, names in ALIASES.items():
        kind = "association" if word in ARTISTS else "scene"
        mix = tuple(link for name in names for link in profiles[tuple(tokens(name))][2])
        add(word, ", ".join(names), kind, mix)
    for name, words in SYNONYMS.items():
        for word in words.split("|"):
            add(word, *profiles[tuple(tokens(name))])
    for term, name in MACHINE_ALIASES.items():
        add(term, name, "machine", (("machine/" + name, 1.0),))
    for name, (aliases, mix) in SPECIAL.get(key, {}).items():
        for term in [name, *aliases.split("|")]:
            add(term, name, "family", links(mix))
    for term in NOUN[key].split("|"):
        add(term, key, "instrument", ())
    return profiles


@lru_cache(maxsize=6)
def in_context(key):
    """Disambiguate common phrases before looking for individual terms.

    Keep the unmodified phrase available to the continuous encoder.
    """
    vocab = dict(vocabulary(key))
    for alias, actual in (
        ("jazz club", "jazz"),
        ("blues club", "live acoustic"),
        ("garage band", "live acoustic"),
        ("practice space", "room"),
        ("rehearsal space", "room"),
        ("recording space", "room"),
        ("pitched down", "low pitched"),
        ("pitched up", "high pitched"),
        ("pitched lower", "low pitched"),
        ("pitched higher", "high pitched"),
        ("off a record", "vinyl"),
        ("old record", "vinyl"),
        ("felt beater", "soft"),
        ("garage rock", "rock"),
        ("heavy metal", "metal"),
        ("metal band", "metal"),
        ("space age", "futuristic"),
    ):
        vocab[tuple(alias.split())] = vocab[tuple(actual.split())]
    if key == "perc":
        # An articulation on an instrument is not a second instrument.
        # Keep explicit finger snaps, sticks and shakers outside these phrases.
        for alias, actual in (
            ("skin snap", "snappy"),
            ("head snap", "snappy"),
            ("snapping attack", "snappy"),
            ("stick attack", "woody"),
            ("stick noise", "woody"),
            ("stick tip", "woody"),
            ("stick transient", "woody"),
            ("rattle in the tail", "rattling"),
        ):
            vocab[tuple(alias.split())] = vocab[(actual,)]
        for s in ("floor tom", "rack tom", "tom drum"):
            vocab[tuple(s.split())] = vocab[("tom",)]
    return vocab


def parse(key, text, *, contextual=False):
    vocab = in_context(key) if contextual else vocabulary(key)
    return parse_with(vocab, text)


def parse_with(vocab, text):
    words = tokens(text)
    cues = []
    other = []
    gain = 1.0
    i = 0
    while i < len(words):
        word = words[i]
        for n in range(min(6, len(words) - i), 0, -1):
            phrase = tuple(words[i : i + n])
            if phrase in vocab:
                name, kind, mix = vocab[phrase]
                if kind != "instrument":
                    cues.append(Cue(" ".join(phrase), name, kind, gain, mix))
                    gain = 1.0
                i += n
                break
        else:
            if word in GAIN:
                gain = max(-1.75, min(1.75, gain * GAIN[word]))
            elif word in ",;/+.!?" or word == "but":
                gain = 1.0
            elif word not in IGNORE:
                other.append(word)
                gain = 1.0
            i += 1
    if not cues and other:
        return Parsed((), tuple(other))
    # Retain contradictory requests explicitly. They cancel in latent space.
    unique = {}
    for c in cues:
        token = (c.links, c.magnitude < 0)
        if token not in unique or abs(c.magnitude) > abs(unique[token].magnitude):
            unique[token] = c
    return Parsed(tuple(unique.values()), tuple(other))
