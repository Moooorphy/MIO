"""Polski zapis liczb w raportach: przecinek dziesiętny, spacja (niełamliwa) jako separator tysięcy."""


def pl(x, spec: str = "") -> str:
    """format(x, spec) w polskim zapisie, np. pl(0.954, '.1%') -> '95,4%', pl(7748, ',') -> '7 748'."""
    return format(x, spec).replace(",", " ").replace(".", ",")
