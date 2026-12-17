"""The RAL Classic colours by number and name, with approximate screen colours (no Qt).

The values are the commonly published sRGB approximations: good for a picture, not for ordering paint. A screen can't
show a paint exactly, and the metallic and luminous ones least of all: use a real colour fan for that."""
from __future__ import annotations

NOTE = ("These are approximate screen colours. Check a real RAL colour fan before ordering paint; metallic and "
        "luminous colours look different in real life.")

_TABLE = """
1000 Green beige BEBD7F|1001 Beige C2B078|1002 Sand yellow C6A664|1003 Signal yellow E5BE01|1004 Golden yellow CDA434
1005 Honey yellow A98307|1006 Maize yellow E4A010|1007 Daffodil yellow DC9D00|1011 Brown beige 8A6642
1012 Lemon yellow C7B446|1013 Oyster white EAE6CA|1014 Ivory E1CC4F|1015 Light ivory E6D690|1016 Sulfur yellow EDFF21
1017 Saffron yellow F5D033|1018 Zinc yellow F8F32B|1019 Grey beige 9E9764|1020 Olive yellow 999950
1021 Rape yellow F3DA0B|1023 Traffic yellow FAD201|1024 Ochre yellow AEA04B|1026 Luminous yellow FFFF00
1027 Curry 9D9101|1028 Melon yellow F4A900|1032 Broom yellow D6AE01|1033 Dahlia yellow F3A505
1034 Pastel yellow EFA94A|1035 Pearl beige 6A5D4D|1036 Pearl gold 705335|1037 Sun yellow F39F18
2000 Yellow orange ED760E|2001 Red orange C93C20|2002 Vermilion CB2821|2003 Pastel orange FF7514
2004 Pure orange F44611|2005 Luminous orange FF2301|2007 Luminous bright orange FFA420|2008 Bright red orange F75E25
2009 Traffic orange F54021|2010 Signal orange D84B20|2011 Deep orange EC7C26|2012 Salmon orange E55137
2013 Pearl orange C35831|2017 RAL orange FA4402
3000 Flame red AF2B1E|3001 Signal red A52019|3002 Carmine red A2231D|3003 Ruby red 9B111E|3004 Purple red 75151E
3005 Wine red 5E2129|3007 Black red 412227|3009 Oxide red 642424|3011 Brown red 781F19|3012 Beige red C1876B
3013 Tomato red A12312|3014 Antique pink D36E70|3015 Light pink EA899A|3016 Coral red B32821|3017 Rose E63244
3018 Strawberry red D53032|3020 Traffic red CC0605|3022 Salmon pink D95030|3024 Luminous red F80000
3026 Luminous bright red FE0000|3027 Raspberry red C51D34|3028 Pure red CB3234|3031 Orient red B32428
3032 Pearl ruby red 721422|3033 Pearl pink B44C43
4001 Red lilac 6D3F5B|4002 Red violet 922B3E|4003 Heather violet DE4C8A|4004 Claret violet 641C34
4005 Blue lilac 6C4675|4006 Traffic purple A03472|4007 Purple violet 4A192C|4008 Signal violet 924E7D
4009 Pastel violet A18594|4010 Telemagenta CF3476|4011 Pearl violet 8673A1|4012 Pearl blackberry 6C6874
5000 Violet blue 354D73|5001 Green blue 1F3438|5002 Ultramarine blue 20214F|5003 Sapphire blue 1D1E33
5004 Black blue 18171C|5005 Signal blue 1E2460|5007 Brilliant blue 3E5F8A|5008 Grey blue 26252D|5009 Azure blue 025669
5010 Gentian blue 0E294B|5011 Steel blue 231A24|5012 Light blue 3B83BD|5013 Cobalt blue 1E213D|5014 Pigeon blue 606E8C
5015 Sky blue 2271B3|5017 Traffic blue 063971|5018 Turquoise blue 3F888F|5019 Capri blue 1B5583|5020 Ocean blue 1D334A
5021 Water blue 256D7B|5022 Night blue 252850|5023 Distant blue 49678D|5024 Pastel blue 5D9B9B
5025 Pearl gentian blue 2A6478|5026 Pearl night blue 102C54
6000 Patina green 316650|6001 Emerald green 287233|6002 Leaf green 2D572C|6003 Olive green 424632|6004 Blue green 1F3A3D
6005 Moss green 2F4538|6006 Grey olive 3E3B32|6007 Bottle green 343B29|6008 Brown green 39352A|6009 Fir green 31372B
6010 Grass green 35682D|6011 Reseda green 587246|6012 Black green 343E40|6013 Reed green 6C7156|6014 Yellow olive 47402E
6015 Black olive 3B3C36|6016 Turquoise green 1E5945|6017 May green 4C9141|6018 Yellow green 57A639
6019 Pastel green BDECB6|6020 Chrome green 2E3A23|6021 Pale green 89AC76|6022 Brown olive 25221B
6024 Traffic green 308446|6025 Fern green 3D642D|6026 Opal green 015D52|6027 Light green 84C3BE|6028 Pine green 2C5545
6029 Mint green 20603D|6032 Signal green 317F43|6033 Mint turquoise 497E76|6034 Pastel turquoise 7FB5B5
6035 Pearl green 1C542D|6036 Pearl opal green 193737|6037 Pure green 008F39|6038 Luminous green 00BB2D
6039 Fibrous green B3C43E
7000 Squirrel grey 78858B|7001 Silver grey 8A9597|7002 Olive grey 7E7B52|7003 Moss grey 6C7059|7004 Signal grey 969992
7005 Mouse grey 646B63|7006 Beige grey 6D6552|7008 Khaki grey 6A5F31|7009 Green grey 4D5645|7010 Tarpaulin grey 4C514A
7011 Iron grey 434B4D|7012 Basalt grey 4E5754|7013 Brown grey 464531|7015 Slate grey 434750|7016 Anthracite grey 293133
7021 Black grey 23282B|7022 Umbra grey 332F2C|7023 Concrete grey 686C5E|7024 Graphite grey 474A51
7026 Granite grey 2F353B|7030 Stone grey 8B8C7A|7031 Blue grey 474B4E|7032 Pebble grey B8B799|7033 Cement grey 7D8471
7034 Yellow grey 8F8B66|7035 Light grey CBD0CC|7036 Platinum grey 7F7679|7037 Dusty grey 7D7F7D|7038 Agate grey B5B8B1
7039 Quartz grey 6C6960|7040 Window grey 9DA1AA|7042 Traffic grey A 8D948D|7043 Traffic grey B 4E5452
7044 Silk grey CAC4B0|7045 Telegrey 1 909090|7046 Telegrey 2 82898F|7047 Telegrey 4 D0D0D0|7048 Pearl mouse grey 898176
8000 Green brown 826C34|8001 Ochre brown 955F20|8002 Signal brown 6C3B2A|8003 Clay brown 734222|8004 Copper brown 8E402A
8007 Fawn brown 59351F|8008 Olive brown 6F4F28|8011 Nut brown 5B3A29|8012 Red brown 592321|8014 Sepia brown 382C1E
8015 Chestnut brown 633A34|8016 Mahogany brown 4C2F27|8017 Chocolate brown 45322E|8019 Grey brown 403A3A
8022 Black brown 212121|8023 Orange brown A65E2E|8024 Beige brown 79553D|8025 Pale brown 755C48|8028 Terra brown 4E3B31
8029 Pearl copper 763C28
9001 Cream FDF4E3|9002 Grey white E7EBDA|9003 Signal white F4F4F4|9004 Signal black 282828|9005 Jet black 0A0A0A
9006 White aluminium A5A5A5|9007 Grey aluminium 8F8F8F|9010 Pure white FFFFFF|9011 Graphite black 1C1C1C
9012 Clean room white FFFDE6|9016 Traffic white F6F6F6|9017 Traffic black 1E1E1E|9018 Papyrus white D7D7D7
9022 Pearl light grey 9C9C9C|9023 Pearl dark grey 828282
"""


def _read() -> dict:
    out = {}
    for row in _TABLE.replace("\n", "|").split("|"):
        if row.strip():
            number, *name, code = row.split()
            out[int(number)] = (" ".join(name), tuple(int(code[i:i + 2], 16) for i in (0, 2, 4)))
    return out


COLOURS = _read()  # number -> (name, (r, g, b))


def label(number: int) -> str:
    return f"RAL {number} {COLOURS[number][0]}"


def search(text: str = "") -> list:
    """The numbers whose number or name has every word of *text* in it ("ral 70", "light grey"; gray works too)."""
    words = [w.replace("gray", "grey") for w in str(text or "").lower().split() if w != "ral"]
    words = [w[3:] if w.startswith("ral") and w[3:].isdigit() else w for w in words]
    return [n for n, (name, _rgb) in COLOURS.items()
            if all(str(n).startswith(w) if w.isdigit() else w in name.lower() for w in words)]


def colour(text) -> tuple | None:
    """(number, (r, g, b)) of "RAL 7016", "7016" or a whole name ("Jet black"), else None."""
    s = " ".join(str(text or "").lower().replace("gray", "grey").split())
    s = s[3:].strip() if s.startswith("ral") and s[3:].strip()[:1].isdigit() else s
    if s[:4].isdigit() and int(s[:4]) in COLOURS and not s[4:5].isdigit():
        return int(s[:4]), COLOURS[int(s[:4])][1]
    return next(((n, rgb) for n, (name, rgb) in COLOURS.items() if name.lower() == s), None)
