from __future__ import annotations

import math
import re
from dataclasses import dataclass

from bilard_er.normalization.names import normalize_text

# Major Polish cities & billiards hubs with (lat, lng) coordinates
# Covers all voivodeship capitals + top ~120 Polish cities & known PZBil club towns
POLISH_CITIES: dict[str, tuple[float, float]] = {
    "warszawa": (52.2297, 21.0122),
    "warsaw": (52.2297, 21.0122),
    "krakow": (50.0647, 19.9450),
    "cracow": (50.0647, 19.9450),
    "lodz": (51.7592, 19.4560),
    "wroclaw": (51.1079, 17.0385),
    "poznan": (52.4064, 16.9252),
    "gdansk": (54.3520, 18.6466),
    "szczecin": (53.4285, 14.5528),
    "bydgoszcz": (53.1235, 18.0084),
    "lublin": (51.2465, 22.5684),
    "bialystok": (53.1325, 23.1688),
    "katowice": (50.2649, 19.0238),
    "gdynia": (54.5189, 18.5305),
    "czestochowa": (50.8118, 19.1203),
    "radom": (51.4027, 21.1471),
    "torun": (53.0138, 18.5984),
    "sosnowiec": (50.2863, 19.1041),
    "rzeszow": (50.0412, 21.9991),
    "kielce": (50.8661, 20.6286),
    "gliwice": (50.2945, 18.6714),
    "olsztyn": (53.7784, 20.4801),
    "zabrze": (50.3249, 18.7857),
    "bielsko biala": (49.8224, 19.0448),
    "bytom": (50.3484, 18.9157),
    "zielona gora": (51.9356, 15.5062),
    "rybnik": (50.1022, 18.5463),
    "ruda slaska": (50.2584, 18.8563),
    "opole": (50.6751, 17.9213),
    "tychy": (50.1372, 18.9664),
    "gorzow wielkopolski": (52.7325, 15.2369),
    "elblag": (54.1522, 19.4088),
    "plock": (52.5463, 19.7065),
    "dabrowa gornicza": (50.3217, 19.1949),
    "walbrzych": (50.7714, 16.2843),
    "wloclawek": (52.6483, 19.0677),
    "tarnow": (50.0121, 20.9858),
    "chorzow": (50.2975, 18.9546),
    "koszalin": (54.1944, 16.1715),
    "kalisz": (51.7611, 18.0910),
    "legnica": (51.2070, 16.1553),
    "grudziadz": (53.4837, 18.7536),
    "jaworzno": (50.2053, 19.2750),
    "slupsk": (54.4641, 17.0285),
    "jastrzebie zdroj": (49.9489, 18.5743),
    "nowy sacz": (49.6250, 20.6970),
    "jelenia gora": (50.9044, 15.7194),
    "siedlce": (52.1676, 22.2902),
    "myslowice": (50.2080, 19.1661),
    "konin": (52.2230, 18.2511),
    "piotrkow trybunalski": (51.4055, 19.7030),
    "pila": (53.1514, 16.7378),
    "inowroclaw": (52.7931, 18.2611),
    "lubin": (51.3986, 16.2015),
    "ostrow wielkopolski": (51.6550, 17.8069),
    "suwalki": (54.1115, 22.9308),
    "stargard": (53.3365, 15.0504),
    "gniezno": (52.5349, 17.5826),
    "ostrowiec swietokrzyski": (50.9294, 21.3853),
    "siemianowice slaskie": (50.3058, 19.0361),
    "glogow": (51.6636, 16.0845),
    "pabianice": (51.6645, 19.3547),
    "leszno": (51.8403, 16.5749),
    "zory": (50.0454, 18.7000),
    "pruszkow": (52.1700, 20.8120),
    "lomza": (53.1781, 22.0590),
    "elk": (53.8281, 22.3647),
    "tomaszow mazowiecki": (51.5313, 20.0086),
    "chelm": (51.1431, 23.4712),
    "mielec": (50.2871, 21.4239),
    "kedzierzyn kozle": (50.3497, 18.2261),
    "przemysl": (49.7839, 22.7678),
    "stalowa wola": (50.5826, 22.0536),
    "tczew": (54.0924, 18.7779),
    "biala podlaska": (52.0324, 23.1165),
    "belchatow": (51.3688, 19.3567),
    "swidnica": (50.8438, 16.4886),
    "bedzin": (50.3249, 19.1292),
    "zgierz": (51.8551, 19.4063),
    "piekary slaskie": (50.3822, 18.9469),
    "raciborz": (50.0919, 18.2199),
    "legionowo": (52.4022, 20.9277),
    "ostroleka": (53.0842, 21.5754),
    "swietochlowice": (50.2921, 18.9182),
    "wejherowo": (54.6053, 18.2356),
    "zawiercie": (50.4877, 19.4167),
    "skierniewice": (51.9548, 20.1584),
    "starachowice": (51.0372, 21.0714),
    "wodzislaw slaski": (50.0020, 18.4631),
    "starogard gdanski": (53.9631, 18.5260),
    "pulawy": (51.4166, 21.9694),
    "tarnobrzeg": (50.5730, 21.6794),
    "kolobrzeg": (54.1759, 15.5833),
    "krosno": (49.6887, 21.7706),
    "radomsko": (51.0670, 19.4446),
    "otwock": (52.1058, 21.2613),
    "skarzysko kamienna": (51.1131, 20.8712),
    "ciechanow": (52.8819, 20.6106),
    "kutno": (52.2306, 19.3642),
    "sieradz": (51.5956, 18.7303),
    "zdunska wola": (51.6012, 18.9389),
    "swinoujscie": (53.9105, 14.2471),
    "zyrardow": (52.0488, 20.4460),
    "boleslawiec": (51.2636, 15.5653),
    "nowa sol": (51.8027, 15.7168),
    "knurow": (50.2223, 18.6687),
    "oswiecim": (50.0344, 19.2104),
    "sopot": (54.4416, 18.5601),
    "mikolow": (50.1714, 18.9039),
    "rokietnica": (52.5133, 16.7438),
    "ketrzyn": (54.0768, 21.3753),
    "brodnica": (53.2597, 19.3963),
    "sokolka": (53.4071, 23.5023),
    "brzeszcze": (49.9806, 19.1520),
    "siewierz": (50.4712, 19.2286),
    "zakopane": (49.2992, 19.9496),
    "tarnowskie gory": (50.4444, 18.8555),
    "pszczyna": (49.9778, 18.9417),
    "cieszyn": (49.7484, 18.6332),
    "zywiec": (49.6853, 19.1924),
    "chrzanow": (50.1355, 19.4020),
    "olkusz": (50.2792, 19.5653),
    "bochnia": (49.9691, 20.4303),
    "wieliczka": (49.9871, 20.0648),
    "malbork": (54.0359, 19.0266),
    "rumia": (54.5706, 18.3879),
    "reda": (54.6056, 18.3472),
    "pruszcze gdanski": (54.2621, 18.6363),
    "pruszcz gdanski": (54.2621, 18.6363),
    "kwidzyn": (53.7249, 18.9311),
    "chojnice": (53.6967, 17.5570),
    "lebork": (54.5392, 17.7501),
    "szczecinek": (53.7079, 16.6994),
    "police": (53.5521, 14.5718),
    "piaseczno": (52.0733, 21.0269),
    "wolomin": (52.3450, 21.2427),
    "marki": (52.3264, 21.1066),
    "minsk mazowiecki": (52.1794, 21.5725),
    "grodzisk mazowiecki": (52.1072, 20.6337),
    "sochaczew": (52.2291, 20.2382),
    "mlawa": (53.1128, 20.3847),
    "zamosc": (50.7231, 23.2520),
    "swidnik": (51.2194, 22.6967),
    "lukow": (51.9293, 22.3827),
    "sanok": (49.5557, 22.2056),
    "jaroslaw": (50.0163, 22.6778),
    "debica": (50.0517, 21.4116),
    "jaslo": (49.7450, 21.4725),
    "nysa": (50.4738, 17.3344),
    "brzeg": (50.8608, 17.4674),
    "kluczbork": (50.9728, 18.2185),
    "olawa": (50.9460, 17.2925),
    "dzierzoniow": (50.7281, 16.6512),
    "klodzko": (50.4349, 16.6615),
    "zgorzelec": (51.1494, 15.0084),
    "swiebodzice": (50.8599, 16.3277),
    "jawor": (51.0517, 16.1912),
    "srem": (52.0887, 17.0151),
    "wrzesnia": (52.3251, 17.5652),
    "krotoszyn": (51.6987, 17.4369),
    "jarocin": (51.9727, 17.5026),
    "wagrowiec": (52.8087, 17.1996),
    "koscian": (52.0883, 16.6487),
    "swarzedz": (52.4110, 17.0789),
    "lubon": (52.3452, 16.8850),
    "turek": (52.0156, 18.5006),
    "kolo": (52.2001, 18.6386),
    "ilawa": (53.5964, 19.5665),
    "ostroda": (53.6967, 19.9649),
    "gizycko": (54.0381, 21.7644),
    "mragowo": (53.8644, 21.3051),
    "augustow": (53.8434, 22.9798),
    "bielsk podlaski": (52.7681, 23.1919),
    "zambrów": (52.9855, 22.2432),
    "zambrow": (52.9855, 22.2432),
    "swiecie": (53.4095, 18.4475),
    "chelmno": (53.3486, 18.4251),
    "naklo nad notecia": (53.1421, 17.6018),
    "rypin": (53.0669, 19.4072),
    "lisewo": (53.2966, 18.6939),
    "rekoraj": (51.4912, 19.6873),
    "czerniewice": (51.6442, 20.3401),
    "nowy targ": (49.4778, 20.0323),
    "gorlice": (49.6547, 21.1597),
    "limanowa": (49.7019, 20.4251),
    "myslenice": (49.8333, 19.9408),
    "wadowice": (49.8833, 19.4926),
    "andrychow": (49.8551, 19.3422),
    "zory": (50.0454, 18.7000),
    "czechowice dziedzice": (49.9135, 19.0044),
    "czerwionka leszczyny": (50.1494, 18.6774),
    "orzesze": (50.1439, 18.7756),
    "laziska gorne": (50.1536, 18.8442),
    "pila": (53.1514, 16.7378),
    "gostyn": (51.8794, 17.0125),
    "rawicz": (51.6092, 16.8576),
    "szamotuly": (52.6122, 16.5784),
    "oborniki": (52.6481, 16.8130),
    "nowy tomysl": (52.3183, 16.1353),
    "wolsztyn": (52.1157, 16.1180),
    "zary": (51.6421, 15.1373),
    "zagan": (51.6174, 15.3149),
    "swiebodzin": (52.2471, 15.5335),
    "miedzyrzecz": (52.4446, 15.5781),
    "kostrzyn nad odra": (52.5877, 14.6626),
    "slubice": (52.3526, 14.5608),
}

# Canonicalize English city names -> Polish norm names
CITY_ALIASES: dict[str, str] = {
    "warsaw": "warszawa",
    "cracow": "krakow",
    "danzig": "gdansk",
    "breslau": "wroclaw",
    "stettin": "szczecin",
    "posen": "poznan",
    "thorn": "torun",
    "bromberg": "bydgoszcz",
}

# Pre-sorted city names longest-first so multi-word cities match before single words
_SORTED_CITIES = sorted(POLISH_CITIES.keys(), key=len, reverse=True)


@dataclass(frozen=True)
class GeoMatch:
    norm_city: str
    lat: float | None
    lng: float | None


def normalize_city(raw_city: str) -> str:
    norm = normalize_text(raw_city)
    if not norm:
        return ""
    return CITY_ALIASES.get(norm, norm)


def extract_city_from_text(text: str) -> GeoMatch:
    """
    Extract a Polish city & coordinates from a club name, venue address, or placename.
    Examples:
      - "Mario Bilard Club 43-190 Mikołów ul. Podleska 8" -> ("mikolow", 50.17, 18.90)
      - "GKS Katowice" -> ("katowice", 50.26, 19.02)
      - "147 Break Fort Wola, Warszawa" -> ("warszawa", 52.23, 21.01)
    """
    if not text:
        return GeoMatch("", None, None)

    norm = normalize_text(text)
    if not norm:
        return GeoMatch("", None, None)

    # 1. Exact match on full normalized string
    canon = CITY_ALIASES.get(norm, norm)
    if canon in POLISH_CITIES:
        lat, lng = POLISH_CITIES[canon]
        return GeoMatch(canon, lat, lng)

    # 2. Polish postcode pattern "XX-XXX CityName" in original text
    m = re.search(r"\b\d{2}-\d{3}\s+([A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż\-]+(?:\s+[A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż\-]+)?)", text)
    if m:
        cand = normalize_city(m.group(1))
        for city in _SORTED_CITIES:
            if cand == city or cand.startswith(city + " "):
                canon_c = CITY_ALIASES.get(city, city)
                lat, lng = POLISH_CITIES[canon_c]
                return GeoMatch(canon_c, lat, lng)
        # Even if unknown small village, return normalized city token after postcode
        first_tok = cand.split()[0]
        if len(first_tok) >= 3 and first_tok not in {"ul", "al", "pl", "os"}:
            return GeoMatch(first_tok, None, None)

    # 3. Substring word-boundary scan against known Polish cities
    padded = f" {norm} "
    for city in _SORTED_CITIES:
        if f" {city} " in padded:
            canon_c = CITY_ALIASES.get(city, city)
            lat, lng = POLISH_CITIES[canon_c]
            return GeoMatch(canon_c, lat, lng)

    return GeoMatch("", None, None)


def haversine_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """Great-circle distance in kilometers between two WGS84 coordinates."""
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lng2 - lng1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(min(1.0, math.sqrt(a)))
