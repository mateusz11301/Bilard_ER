from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

# Direct Cyrillic -> Latin transliteration (RU / UA / BY)
CYRILLIC_MAP: dict[str, str] = {
    "а": "a", "б": "b", "в": "v", "г": "h", "ґ": "g", "д": "d",
    "е": "e", "ё": "e", "є": "ye", "ж": "zh", "з": "z", "и": "i",
    "і": "i", "ї": "yi", "й": "y", "к": "k", "л": "l", "м": "m",
    "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t",
    "у": "u", "ў": "u", "ф": "f", "х": "kh", "ц": "ts", "ч": "ch",
    "ш": "sh", "щ": "shch", "ъ": "", "ы": "y", "ь": "", "э": "e",
    "ю": "yu", "я": "ya",
}

POLISH_FOLD: dict[str, str] = {
    "ą": "a", "ć": "c", "ę": "e", "ł": "l", "ń": "n",
    "ó": "o", "ś": "s", "ź": "z", "ż": "z",
    "ß": "ss", "ä": "a", "ö": "o", "ü": "u", "æ": "ae", "ø": "o", "å": "a",
}

# Canonical equivalence groups for Polish / East-Slavic / English first names & nicknames
_FIRST_NAME_EQUIV_LIST: list[tuple[str, list[str]]] = [
    ("aleksander", ["aleksander", "oleksandr", "alexander", "aleksandr", "alexandr", "oleksander", "alex", "aleks", "olek", "sasza", "sasha", "aliaksandr"]),
    ("dmitry", ["dmitry", "dzymitry", "dzmitry", "dzmitryj", "dmitrij", "dmitrii", "dmitriy", "dmytro", "dimitri", "dmitri", "dima", "dymitr", "dzmitri"]),
    ("sergey", ["sergey", "siergiej", "serhii", "serhiy", "sergei", "sergej", "sergiusz", "sergii", "sergiej", "siarhei", "siarhiej"]),
    ("andrey", ["andrzej", "andrey", "andrii", "andriy", "andrei", "andrej", "andrew", "andrij", "andryi", "andrei"]),
    ("vladyslav", ["wladyslaw", "vladyslav", "vladislav", "wladislaw", "uladzislau", "vlad"]),
    ("volodymyr", ["wlodzimierz", "volodymyr", "vladimir", "wladimir", "wolodymyr", "uladzimir", "vova"]),
    ("mykola", ["mikolaj", "mykola", "nikolai", "nikolay", "nikolaj", "mykolaj", "mikalai"]),
    ("mykhailo", ["michal", "mykhailo", "mikhail", "michail", "mykhaylo", "michael", "mikhailo", "mikhaylo"]),
    ("yevhen", ["jewgienij", "yevhen", "yevhenii", "yevheniy", "evgeny", "evgenii", "evgeniy", "eugeniusz", "eugene", "yauhen", "yauheni", "jewhen"]),
    ("oleksii", ["aleksiej", "oleksii", "oleksiy", "oleksij", "alexey", "aleksei", "aleksey", "alexej", "aliaksei"]),
    ("ihor", ["igor", "ihor", "ihar"]),
    ("yehor", ["jegor", "yehor", "egor", "yahor"]),
    ("yurii", ["jurij", "yurii", "yuri", "yuriy", "yury", "yuryi", "jury"]),
    ("maksym", ["maksym", "maksim", "maxim", "max", "maks", "maksymilian", "maximilian"]),
    ("artem", ["artem", "artiom", "artyom", "artsem", "artsiom"]),
    ("vitalii", ["witalij", "vitalii", "vitaly", "vitaliy", "vitali", "witali", "vitalij", "vital"]),
    ("vasyl", ["wasyl", "vasyl", "vasily", "vasiliy", "vasilij", "vasil"]),
    ("bohdan", ["bogdan", "bohdan"]),
    ("hryhorii", ["hryhorii", "hryhoriy", "grigorij", "grigory", "grigorii", "ryhor"]),
    ("pavlo", ["pawel", "pavlo", "pavel", "paul", "paval"]),
    ("petro", ["piotr", "petro", "peter", "pyotr", "piotrek"]),
    ("ivan", ["iwan", "ivan"]),
    ("kostiantyn", ["kostiantyn", "konstantin", "konstanty", "kostyantyn", "kanstantsin"]),
    ("kyrylo", ["kyrylo", "kirill", "kiryl", "cyryl", "kiril"]),
    ("denys", ["denis", "denys", "dzianis"]),
    ("anton", ["anton", "antoni", "antek"]),
    ("stanislaw", ["stanislaw", "stanislav", "stanislau", "staszek"]),
    ("jaroslaw", ["jaroslaw", "yaroslav", "iaroslav", "jarek"]),
    ("rostyslav", ["rostyslav", "rostislav", "roscislaw"]),
    ("vyacheslav", ["vyacheslav", "viacheslav", "wiaczeslaw", "wieslaw"]),
    ("vadym", ["vadym", "vadim", "wadim", "wadym", "vadzim"]),
    ("oleh", ["oleg", "oleh", "aleh"]),
    ("wiktor", ["wiktor", "viktor", "victor"]),
    ("walery", ["walery", "valery", "valerii", "valeriy", "walerij"]),
    ("anatolii", ["anatol", "anatolii", "anatoliy", "anatoly", "anatolij"]),
    ("edward", ["edward", "eduard"]),
    ("kateryna", ["katarzyna", "kateryna", "ekaterina", "katsiaryna", "kasia", "kate"]),
    ("olena", ["olena", "elena", "alena", "helena"]),
    ("tetiana", ["tetiana", "tatiana", "tatyana", "tatsiana", "tania"]),
    ("natalia", ["natalia", "nataliia", "nataliya", "natallia", "natasha"]),
    ("iryna", ["iryna", "irina", "irena"]),
    ("maria", ["maria", "mariia", "mariya", "maryia"]),
    ("anastazja", ["anastazja", "anastasia", "anastasiia", "anastasiya"]),
    ("wiktoria", ["wiktoria", "viktoria", "viktoriia", "viktoriya", "victoria"]),
    ("julia", ["julia", "yulia", "yuliia", "yuliya", "yulija"]),
    ("daria", ["daria", "darya", "dariia", "darja"]),
    ("olga", ["olga", "olha", "volha"]),
    ("anna", ["anna", "hanna", "ania"]),
    ("krystyna", ["krystyna", "khrystyna", "kristina", "krystsina"]),
    ("tomasz", ["tomasz", "tomek", "thomas", "tomas"]),
    ("krzysztof", ["krzysztof", "krzysiek", "christopher"]),
    ("lukasz", ["lukasz", "lukas", "lucas"]),
    ("marcin", ["marcin", "martin"]),
    ("mateusz", ["mateusz", "matthew", "mati"]),
    ("wojciech", ["wojciech", "wojtek"]),
    ("przemyslaw", ["przemyslaw", "przemek"]),
    ("radoslaw", ["radoslaw", "radek"]),
    ("zbigniew", ["zbigniew", "zbyszek"]),
    ("bartosz", ["bartosz", "bartek"]),
    ("jakub", ["jakub", "kuba", "jacob"]),
    ("szymon", ["szymon", "simon"]),
    ("filip", ["filip", "philip", "phillip"]),
    ("dawid", ["dawid", "david"]),
    ("rafal", ["rafal", "rafael"]),
    ("maciej", ["maciej", "maciek"]),
    ("dariusz", ["dariusz", "darek"]),
    ("miroslaw", ["miroslaw", "mirek"]),
    ("slawomir", ["slawomir", "slawek"]),
    ("waldemar", ["waldemar", "waldek"]),
    ("grzegorz", ["grzegorz", "grzesiek"]),
    ("arkadiusz", ["arkadiusz", "arek"]),
    ("patryk", ["patryk", "patrick"]),
    ("kacper", ["kacper", "kasper"]),
    ("dominik", ["dominik", "dominic"]),
    ("konrad", ["konrad", "conrad"]),
    ("danilo", ["danylo", "daniil", "danila", "daniel"]),
    ("artur", ["artur", "arthur"]),
    ("roman", ["roman", "romek"]),
    ("maksym", ["maksym", "maksim", "maxim", "maks", "max"]),
]

FIRST_NAME_GROUP_MAP: dict[str, str] = {}
for canonical, variants in _FIRST_NAME_EQUIV_LIST:
    for v in variants:
        FIRST_NAME_GROUP_MAP[v] = canonical


def transliterate_cyrillic(text: str) -> str:
    """Transliterate any Cyrillic characters to Latin."""
    if not text:
        return ""
    out: list[str] = []
    for ch in text:
        low = ch.lower()
        if low in CYRILLIC_MAP:
            out.append(CYRILLIC_MAP[low])
        else:
            out.append(ch)
    return "".join(out)


def normalize_text(text: str) -> str:
    """Lowercase, transliterate Cyrillic, fold Polish & Latin diacritics, strip punctuation."""
    if not text:
        return ""
    s = transliterate_cyrillic(text.strip().lower())
    s = "".join(POLISH_FOLD.get(c, c) for c in s)
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    # Keep letters, digits, spaces, hyphens converted to spaces
    s = re.sub(r"[-'`’\".,()]+", " ", s)
    s = re.sub(r"[^a-z0-9\s]", "", s)
    return re.sub(r"\s+", " ", s).strip()


def slavic_canonical(token: str) -> str:
    """
    Phonetic & transliteration canonicalizer for Polish / Ukrainian / Belarusian / Russian names.
    Converges spelling variations such as:
      - Dzymitry / Dzmitry / Dmitry / Dmitrij -> dmitri
      - Szewczyk / Shevchyk -> sevcik
      - Hryb / Gryb -> grib
      - Kharchenko / Charczenko -> harcenko
      - Wladyslaw / Vladyslav -> vladislav
      - Nowakowski / Novakovsky -> novakovski
    """
    s = normalize_text(token).replace(" ", "")
    if not s:
        return ""

    # Multi-character Slavic transliteration equivalences (order matters!)
    replacements = [
        ("shch", "sc"),
        ("szcz", "sc"),
        ("sch", "s"),
        ("dzm", "dm"),
        ("dzym", "dm"),
        ("sz", "s"),
        ("sh", "s"),
        ("cz", "c"),
        ("ch", "h"),   # Polish 'ch' and English 'ch' - handle 'ch' carefully below
        ("kh", "h"),
        ("zh", "z"),
        ("rz", "z"),
        ("ts", "c"),
        ("tz", "c"),
        ("dz", "z"),
        ("ks", "x"),
        ("ph", "f"),
        ("qu", "kv"),
        ("ck", "k"),
        ("ie", "e"),
        ("ye", "e"),
        ("je", "e"),
        ("iu", "u"),
        ("yu", "u"),
        ("ju", "u"),
        ("ia", "a"),
        ("ya", "a"),
        ("ja", "a"),
        ("ij", "i"),
        ("yj", "i"),
        ("yi", "i"),
        ("iy", "i"),
        ("ey", "e"),
        ("ei", "e"),
        ("eu", "ev"),
        ("ou", "u"),
    ]
    # Note: distinguish English 'ch' (like Shevchyk -> cz) vs Polish 'ch' (Chmiel -> h)
    # Better: map both 'cz' and 'ch' depending on position or map 'ch'->'h' and 'cz'->'c'?
    # Wait: Kharchenko (Kh -> h, ch -> c) vs Charczenko (Ch -> h, cz -> c)!
    # Notice: if we map 'kh' -> 'h', 'cz' -> 'c', and initial 'ch' -> 'h' while medial 'ch' -> 'c',
    # then 'kharchenko' -> 'harcenko' AND 'charczenko' -> 'harcenko'!
    s = re.sub(r"^ch", "h", s)
    s = s.replace("kh", "h")
    s = s.replace("shch", "sc").replace("szcz", "sc")
    s = s.replace("sz", "s").replace("sh", "s")
    s = s.replace("cz", "c").replace("ch", "c")
    s = s.replace("zh", "z").replace("rz", "z")
    s = s.replace("dzym", "dm").replace("dzm", "dm")
    s = s.replace("ts", "c").replace("tz", "c")
    s = s.replace("ph", "f").replace("qu", "kv").replace("ck", "k")
    s = s.replace("ks", "x")
    s = s.replace("ij", "i").replace("yj", "i").replace("yi", "i").replace("iy", "i")
    s = s.replace("ie", "e").replace("ye", "e").replace("je", "e")
    s = s.replace("iu", "u").replace("yu", "u").replace("ju", "u")
    s = s.replace("ia", "a").replace("ya", "a").replace("ja", "a")
    s = s.replace("ey", "e").replace("ei", "e")

    # Single-char equivalences: w<->v, y/j->i, h<->g (UA/BY Cyrillic Г -> H or G!)
    s = s.replace("w", "v")
    s = s.replace("y", "i").replace("j", "i")
    s = s.replace("h", "g")
    s = s.replace("q", "k")

    # Collapse repeated consecutive letters (e.g. 'tt'->'t', 'ss'->'s', 'ii'->'i')
    s = re.sub(r"(.)\1+", r"\1", s)
    return s


def first_name_group(norm_first: str) -> str:
    """Map normalized first name to its Polish/East-Slavic canonical group."""
    if not norm_first:
        return ""
    tok = norm_first.split()[0]
    if tok in FIRST_NAME_GROUP_MAP:
        return FIRST_NAME_GROUP_MAP[tok]
    return slavic_canonical(tok)


@dataclass(frozen=True)
class ParsedName:
    full_name: str
    first_name: str
    last_name: str
    norm_first: str
    norm_last: str
    norm_full: str
    canon_first: str
    canon_last: str
    canon_full: str
    first_group: str


def parse_and_normalize_name(
    full_name: str,
    first_name: str = "",
    last_name: str = "",
) -> ParsedName:
    """Clean, split, normalize, and Slavic-canonicalize a player's name."""
    raw_full = re.sub(r"\s+", " ", (full_name or "").strip())
    raw_first = re.sub(r"\s+", " ", (first_name or "").strip())
    raw_last = re.sub(r"\s+", " ", (last_name or "").strip())

    # Strip common noise annotations & quoted nicknames e.g. "(Mario)", "[PL]", '"Wendka"', "'Bazar'"
    clean_full = re.sub(r'\([^)]*\)|\[[^\]]*\]|"[^"]*"|\'[^\']*\'', " ", raw_full)
    clean_full = re.sub(r"\s+", " ", clean_full).strip()

    if not raw_first and not raw_last and clean_full:
        parts = clean_full.split()
        if len(parts) == 1:
            raw_first = parts[0]
            raw_last = ""
        elif len(parts) == 2:
            raw_first, raw_last = parts[0], parts[1]
        else:
            # Handle multi-part surnames or middle names: first token = first_name, last token(s) = last_name
            raw_first = parts[0]
            raw_last = " ".join(parts[1:])
    elif not clean_full:
        clean_full = f"{raw_first} {raw_last}".strip()

    norm_first = normalize_text(raw_first)
    norm_last = normalize_text(raw_last)
    norm_full = normalize_text(clean_full)

    # For multi-word surnames like "Kowalski Nowak" keep primary last token + full
    canon_first = slavic_canonical(norm_first)
    canon_last = slavic_canonical(norm_last)
    canon_full = f"{canon_first} {canon_last}".strip()
    f_group = first_name_group(norm_first)

    return ParsedName(
        full_name=raw_full or clean_full,
        first_name=raw_first,
        last_name=raw_last,
        norm_first=norm_first,
        norm_last=norm_last,
        norm_full=norm_full,
        canon_first=canon_first,
        canon_last=canon_last,
        canon_full=canon_full,
        first_group=f_group,
    )


def generate_blocking_keys(parsed: ParsedName) -> list[tuple[str, str]]:
    """
    Generate multi-pass blocking keys so that typos, Cyrillic transliterations,
    and reversed first/last names still land in the same candidate bucket with O(1) SQLite lookup.
    """
    keys: set[tuple[str, str]] = set()
    nf, nl = parsed.norm_first, parsed.norm_last
    cf, cl = parsed.canon_first, parsed.canon_last
    fg = parsed.first_group

    if parsed.norm_full:
        keys.add(("exact_norm", parsed.norm_full))

    # 1. Exact canonical surname + first-name group (catches Dzymitry Hryb <-> Dzmitry Hryb!)
    if cl and fg:
        keys.add(("canon_last_fgroup", f"{cl}|{fg}"))

    # 2. Canonical surname + first initial (catches Oleksandr <-> Aleksander, nicknames)
    if cl and cf:
        keys.add(("phon_last_fi", f"{cl}|{cf[0]}"))

    # 3. Prefix-3 of canonical surname + prefix-2 of canonical firstname
    if len(cl) >= 3 and len(cf) >= 2:
        keys.add(("pref3", f"{cl[:3]}|{cf[:2]}"))

    # 4. Suffix-3 of canonical surname + first-name group (catches typos in first letter of surname!)
    if len(cl) >= 4 and fg:
        keys.add(("suf3_fgroup", f"{cl[-3:]}|{fg}"))

    # 5. Reversed name block (catches "Kowalski Jan" <-> "Jan Kowalski")
    if cf and cl:
        keys.add(("rev_phon", f"{cf}|{cl[0]}"))
        # Sorted pair of canonical tokens (order-invariant!)
        a, b = sorted([cf, cl])
        keys.add(("sorted_canon", f"{a}|{b}"))

    # 6. First-name group + surname 3-grams (for rare/misspelled surnames, limited to distinct trigrams)
    if len(cl) >= 4 and len(fg) >= 2:
        # Use first, middle, and last trigram to keep index compact while catching single-char typos anywhere
        tris = {cl[:3], cl[-3:]}
        if len(cl) >= 5:
            mid = len(cl) // 2 - 1
            tris.add(cl[mid : mid + 3])
        for t in tris:
            keys.add(("tri_last_fg", f"{t}|{fg[:3]}"))

    # 7. Handle single-token / compound surnames (hyphenated e.g. "Nowak-Kowalska")
    if " " in nl:
        for part in nl.split():
            cp = slavic_canonical(part)
            if len(cp) >= 3 and cf:
                keys.add(("phon_last_fi", f"{cp}|{cf[0]}"))

    return sorted(keys)


def infer_gender_from_name(norm_first: str) -> str:
    """
    Lightweight Polish/Slavic gender hint from first name (used ONLY as a soft feature, never a hard rule).
    """
    if not norm_first:
        return ""
    tok = norm_first.split()[0]
    male_a_exceptions = {"kuba", "barnaba", "bonawentura", "kosma", "dima", "sasha", "sasza", "misha", "vova", "kolya", "jura", "mykola", "nikita", "ilya", "ilia", "foma", "sava"}
    if tok in male_a_exceptions:
        return "M"
    if len(tok) >= 3 and tok.endswith("a"):
        return "F"
    return "M"


_PLACEHOLDER_NAME_RE = re.compile(
    r"^(?:"
    r"wolny\s*los(?:\s*\d+)?|"
    r"bye(?:\s*\d+)?|"
    r"walkover(?:\s*\d+)?|"
    r"w\.?\s*o\.?(?:\s*\d+)?|"
    r"tbd(?:\s*\d+)?|"
    r"vacant(?:\s*\d+)?|"
    r"slot(?:\s*\d+)?|"
    r"brak(?:\s+gracza)?(?:\s*\d+)?|"
    r"gracz(?:\s*\d+)?|"
    r"player(?:\s*\d+)?|"
    r"para(?:\s*\d+)?|"
    r"druzyna(?:\s*\d+)?|"
    r"zespol(?:\s*\d+)?|"
    r"team(?:\s*\d+)?|"
    r"[\W\d_]+"
    r")$",
    re.IGNORECASE,
)

_EXPLICIT_TEAM_PREFIX_RE = re.compile(
    r"^(?:team|druzyna|zespol|duet|para)\s+\S+",
    re.IGNORECASE,
)

_PAIR_CONJUNCTION_RE = re.compile(
    r"^\S+\s+\S+\s+(?:i|and)\s+\S+\s+\S+$",
    re.IGNORECASE,
)


def non_individual_reason(raw_name: str) -> str | None:
    """
    Detect non-individual accounts that should NOT enter the individual players database:
      - Tournament placeholders: 'Wolny Los', 'BYE', 'W.O.', 'TBD', 'Gracz 1'
      - Doubles / team pairs: 'Paweł Ostrowski/ Piotr Wójcik', 'A & B', 'A + B', 'A B i C D'
      - PZBil / CueScore club-team wrappers: '- UKS 13 Joker -', '- Green Club -', '- UKS Promyk'
      - Explicit team labels: 'Team ...', 'Drużyna ...', 'Zespół ...', 'Para ...'

    Preserves real individual players with hyphenated surnames ('Buczyńska - Wojtas'),
    quoted nicknames ('Tomek "Wendka" Wendicki'), and club tags ('GKS Adam Polak').
    """
    s = (raw_name or "").strip()
    if not s:
        return "empty"
    if any(sep in s for sep in ("/", "&", "+", "|")):
        return "pair_or_team_separator"
    if s.startswith("-"):
        return "dash_team_entry"
    norm = normalize_text(s)
    if not norm or _PLACEHOLDER_NAME_RE.match(norm):
        return "placeholder"
    if _EXPLICIT_TEAM_PREFIX_RE.match(norm):
        return "team_prefix"
    if _PAIR_CONJUNCTION_RE.match(norm):
        return "pair_conjunction"
    return None


def is_non_individual_name(raw_name: str) -> bool:
    return non_individual_reason(raw_name) is not None

