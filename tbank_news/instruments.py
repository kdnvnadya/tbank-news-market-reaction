"""MOEX instrument identifiers and history endpoints."""
SPECS = {"TCSG": ("shares", "TQBR"), "IMOEX": ("index", "SNDX")}


def history_url(security):
    market, board = SPECS[security]
    return (f"https://iss.moex.com/iss/history/engines/stock/markets/{market}"
            f"/boards/{board}/securities/{security}.json")
