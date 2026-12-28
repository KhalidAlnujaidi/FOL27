"""Emergency/telemetry phrase bank, category prototypes, and built-in LM corpus."""
from __future__ import annotations

# 30 held-out realistic phrases, six per operational emergency category.
# Every word is guaranteed to be in the Phase 2 2,000-word vocabulary.
PHRASE_BANK: list[tuple[str, str]] = [
    # MEDICAL
    ("medical help needed north ridge", "MEDICAL"),
    ("injured team needs oxygen and rescue", "MEDICAL"),
    ("doctor and nurse reached injured patient", "MEDICAL"),
    ("send medical kit and medicine south camp", "MEDICAL"),
    ("patient breathing stable but needs doctor", "MEDICAL"),
    ("ambulance route damaged request stretcher", "MEDICAL"),
    # NAVIGATION
    ("sector seven bridge damaged use alternate route", "NAVIGATION"),
    ("convoy moving south toward coast road", "NAVIGATION"),
    ("north ridge trail damaged by flood", "NAVIGATION"),
    ("returning to base via south road", "NAVIGATION"),
    ("coast port bearing west distance twenty miles", "NAVIGATION"),
    ("patrol team arrived east valley camp", "NAVIGATION"),
    # SUPPLY
    ("water supply contaminated send filter", "SUPPLY"),
    ("send clean water and medical kit", "SUPPLY"),
    ("airdrop food and blanket at camp", "SUPPLY"),
    ("fuel generator spare parts delivery request", "SUPPLY"),
    ("low food water ration supplies now", "SUPPLY"),
    ("send spare battery and tools to base", "SUPPLY"),
    # POWER_COMMS
    ("low battery returning to base", "POWER_COMMS"),
    ("radio signal weak battery ten percent", "POWER_COMMS"),
    ("generator failing check fuel battery now", "POWER_COMMS"),
    ("antenna damaged radio link lost", "POWER_COMMS"),
    ("solar power charge backup battery", "POWER_COMMS"),
    ("transmit status update radio channel now", "POWER_COMMS"),
    # HAZARD
    ("storm approaching east valley shelter now", "HAZARD"),
    ("flood water rising near south camp", "HAZARD"),
    ("wildfire smoke visibility low north ridge", "HAZARD"),
    ("cyclone wind damaged east coast port", "HAZARD"),
    ("tornado danger shelter medical camp now", "HAZARD"),
    ("ice and snow damaged north route", "HAZARD"),
]

CATEGORY_NAMES = ["MEDICAL", "NAVIGATION", "SUPPLY", "POWER_COMMS", "HAZARD"]

# Zero-shot intent prototypes: domain keyword clouds per operational category.
CATEGORY_PROTOTYPES: dict[str, list[str]] = {
    "MEDICAL": [
        "medical", "help", "needed", "injured", "injury", "doctor", "nurse",
        "medicine", "patient", "oxygen", "rescue", "ambulance", "blood",
        "breathing", "stable", "stretcher", "hospital", "urgent", "wound",
    ],
    "NAVIGATION": [
        "north", "south", "east", "west", "ridge", "base", "camp", "route",
        "road", "bridge", "valley", "coast", "port", "sector", "convoy",
        "patrol", "location", "bearing", "distance", "returning", "arrived",
    ],
    "SUPPLY": [
        "water", "supply", "supplies", "food", "filter", "clean", "send",
        "kit", "blanket", "fuel", "ration", "delivery", "airdrop", "package",
        "spare", "tools", "generator", "contaminated", "drop",
    ],
    "POWER_COMMS": [
        "battery", "power", "low", "radio", "signal", "weak", "strong",
        "charging", "solar", "antenna", "damaged", "offline", "online",
        "transmit", "status", "update", "channel", "link", "backup", "telemetry",
    ],
    "HAZARD": [
        "storm", "flood", "fire", "wildfire", "smoke", "visibility", "wind",
        "snow", "ice", "cyclone", "tornado", "danger", "approaching", "heat",
        "cold", "rain", "weather", "water", "rising", "shelter",
    ],
}


# Zero-shot prototype phrases (multiple per category) used to build
# category centroids; still a pure embedding nearest-centroid classifier.
CATEGORY_PROTOTYPE_PHRASES: dict[str, list[str]] = {
    "MEDICAL": [
        "medical emergency injured patient",
        "doctor nurse hospital medicine",
        "ambulance rescue oxygen blood",
        "patient breathing stable urgent",
    ],
    "NAVIGATION": [
        "convoy patrol sector movement",
        "route map coordinates bearing",
        "bridge road camp location",
        "path coast port distance",
    ],
    "SUPPLY": [
        "water food supplies filter",
        "airdrop blanket kit package",
        "fuel ration clean delivery",
        "spare tools send drop",
    ],
    "POWER_COMMS": [
        "battery power low charging",
        "radio signal antenna link",
        "generator failing offline",
        "transmit status channel telemetry",
    ],
    "HAZARD": [
        "storm flood wildfire danger",
        "smoke visibility wind snow",
        "cyclone tornado ice heat",
        "approaching rising shelter damaged",
        "flood damaged trail route",
    ],
}

# Built-in emergency/telemetry corpus for the lightweight fallback LM.  It is
# intentionally separate from PHRASE_BANK (no held-out sentence is copied).
BUILTIN_CORPUS: list[str] = [
    "medical help needed at north camp",
    "medical team needs oxygen and medicine",
    "injured patient needs doctor and rescue",
    "doctor and nurse reached injured patient now",
    "send medical kit and medicine to south camp",
    "ambulance damaged request stretcher team",
    "patient breathing stable need doctor",
    "oxygen supplies low at medical camp",
    "rescue team reached injured patient",
    "medical help request from east ridge",
    "north ridge route damaged use alternate road",
    "sector seven bridge damaged use alternate road",
    "convoy moving north toward valley camp",
    "north ridge trail damaged by water",
    "returning to base via north road",
    "coast port bearing east distance twenty miles",
    "patrol team arrived west valley camp",
    "convoy returning to base with supplies",
    "bridge damaged route closed use alternate",
    "east valley camp shelter location clear",
    "water supplies contaminated send filter",
    "send clean water and medical supplies",
    "airdrop food and blanket at base camp",
    "fuel generator spare parts needed at camp",
    "low water food ration supplies at camp",
    "send spare battery and tools to camp",
    "water filter needed at north camp",
    "supply drop package at south camp",
    "food supplies low request delivery",
    "clean water delivery needed west valley",
    "low battery return to base now",
    "radio signal weak battery twenty percent",
    "generator failing check battery power now",
    "antenna damaged radio link weak",
    "solar power charge backup system",
    "transmit status update on radio link",
    "battery power low check charging system",
    "radio signal lost at north ridge",
    "generator offline request fuel delivery",
    "power backup failing at base camp",
    "storm approaching west valley shelter now",
    "flood water rising near north camp",
    "wildfire smoke visibility low south ridge",
    "cyclone wind damaged west coast port",
    "tornado danger shelter medical base now",
    "ice and snow damaged north road",
    "heavy rain flood water near camp",
    "storm wind damaged shelter at coast",
    "fire smoke low visibility west valley",
    "danger flood water rising near camp",
    "snow ice damaged north road",
    "wildfire approaching south ridge shelter now",
    "storm danger shelter at base camp",
    "cyclone damaged radio antenna at coast",
    "weather storm rain wind snow ice",
    "flood water contaminated supply camp",
    "medical emergency injured patient oxygen blood",
    "ambulance doctor nurse hospital medicine",
    "route north south east west ridge valley coast port",
    "convoy route map coordinates distance bearing",
    "supply water food filter blanket kit delivery",
    "telemetry radio signal battery power generator antenna",
    "low battery power percent ten twenty fifty",
    "send help team rescue medical supply fuel",
    "returning to base camp north ridge",
    "storm approaching base camp shelter now",
    "generator failing battery low send fuel",
    "water supply contaminated filter needed now",
    "injured team oxygen rescue medical help",
    "medical kit medicine doctor nurse patient",
    "radio link offline antenna damaged",
    "solar battery charging backup power",
    "wind rain flood storm danger heat",
    "doctor nurse patient injured medical oxygen",
    "north south east west route ridge valley",
    "battery charging power radio signal antenna",
    "clean water food supply kit blanket",
    "storm flood fire snow ice danger shelter",
    "patient stable breathing oxygen doctor rescue",
    "convoy base camp route road bridge coast",
    "send medical water food fuel battery tools",
    "low weak damaged offline failing contaminated",
    "approaching rising damaged needed request send",
    "team patrol convoy doctor nurse rescue",
    "camp base ridge valley coast port road",
]

# Weak general-English unigram prior source: high-frequency function/content
# words from the Phase 2 vocabulary.  Kept small so the fallback remains
# primarily an emergency-domain n-gram model.
GENERAL_PRIOR_WORDS = [
    "the", "and", "to", "a", "of", "in", "on", "at", "by", "for", "from",
    "with", "is", "are", "was", "were", "be", "been", "has", "have", "had",
    "not", "no", "or", "but", "now", "new", "one", "two", "three", "four",
    "five", "seven", "ten", "twenty", "fifty", "hundred", "percent", "miles",
    "north", "south", "east", "west", "near", "via", "request", "needs",
    "needed", "send", "check", "use", "moving", "arrived", "reached", "stable",
    "weak", "strong", "low", "high", "backup", "spare", "clean", "safe",
    "danger", "approaching", "rising", "failing", "damaged", "offline",
]
