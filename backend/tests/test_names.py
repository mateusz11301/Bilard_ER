from bilard_er.normalization.names import (
    generate_blocking_keys,
    is_non_individual_name,
    parse_and_normalize_name,
    slavic_canonical,
)


def test_cyrillic_transliteration_hryb():
    p1 = parse_and_normalize_name("Dzymitry Hryb")
    p2 = parse_and_normalize_name("Dzmitry Hryb")
    p3 = parse_and_normalize_name("Дмитрий Гриб")

    assert p1.canon_last == p2.canon_last == p3.canon_last
    assert p1.first_group == p2.first_group == p3.first_group == "dmitry"

    k1 = set(generate_blocking_keys(p1))
    k2 = set(generate_blocking_keys(p2))
    k3 = set(generate_blocking_keys(p3))
    assert k1 & k2, "Dzymitry Hryb and Dzmitry Hryb must share blocking keys"
    assert k1 & k3, "Latin and Cyrillic spellings must share blocking keys"


def test_cyrillic_kharchenko_and_oleksandr():
    p1 = parse_and_normalize_name("Aleksander Charczenko")
    p2 = parse_and_normalize_name("Oleksandr Kharchenko")
    p3 = parse_and_normalize_name("Олександр Харченко")

    assert p1.first_group == p2.first_group == p3.first_group == "aleksander"
    assert p1.canon_last == p2.canon_last == p3.canon_last
    assert set(generate_blocking_keys(p1)) & set(generate_blocking_keys(p2))


def test_polish_diacritics_and_reversed_order():
    p1 = parse_and_normalize_name("Wojciech Szewczyk")
    p2 = parse_and_normalize_name("Szewczyk Wojciech")
    p3 = parse_and_normalize_name("Michał Śniegocki")
    p4 = parse_and_normalize_name("Michal Sniegocki")

    assert set(generate_blocking_keys(p1)) & set(generate_blocking_keys(p2))
    assert p3.norm_full == p4.norm_full
    assert slavic_canonical("Szewczyk") == slavic_canonical("Shevchyk")


def test_non_individual_teams_doubles_and_placeholders():
    # Teams, doubles pairs, and placeholders MUST be rejected
    for bad in (
        "Paweł Ostrowski/ Piotr Wójcik",
        "Jan Kowalski / Anna Nowak",
        "Jan Kowalski & Piotr Nowak",
        "Kowalski + Nowak",
        "Paweł Ostrowski i Piotr Wójcik",
        "- UKS 13 Joker -",
        "- UKS Promyk",
        "- Green Club -",
        "Team Poland",
        "Drużyna 1",
        "Wolny Los1",
        "W.O.",
    ):
        assert is_non_individual_name(bad), f"Expected non-individual: {bad!r}"

    # Real individual players (including hyphenated surnames, club tags, nicknames) MUST NOT be rejected
    for good in (
        "Piotr Ostrowski",
        "Oliwia Buczyńska - Wojtas",
        "Anna Kowalska-Nowak",
        "GKS Adam Polak",
        'Tomek "Wendka" Wendicki',
        "Adam van der Coghen",
        "Jan Kmita z Voli",
    ):
        assert not is_non_individual_name(good), f"False positive on real player: {good!r}"

