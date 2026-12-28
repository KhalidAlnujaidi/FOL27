"""Sprint 2: generated OOD / unrestricted-vocabulary stress set (180 phrases).

Deterministically generated from templates with OOV synonyms, unseen phrasings,
and explicit multi-word negations.  Every raw token is either in the baseline
2,000-word vocabulary or in ``OOV_INFO``; canonical base/augmented token
sequences and polarity specs are attached for apples-to-apples evaluation.
"""
from __future__ import annotations

from typing import Sequence

from .common import tokenize_words
from .phase2_vocab_aug import (
    AUG_POLARITY_CLASSES,
    COMPOUNDS,
    COMPOUND_INFO,
    OOV_INFO,
    PAIR_TO_COMPOUND,
)
from .ood_corpus import POLARITY_CLASSES
from .vocab_embeddings import load_phase2_vocab

NEGATION_TOKENS = {"not", "no", "never", "without"}
AUG_NEG_COMPOUNDS = {
    c for c in COMPOUND_INFO
    if c.startswith("not_") or c.startswith("no_") or c.endswith("_down")
    or c.endswith("_out")
}

# Category template lists with OOV placeholders; instantiated deterministically.
_MEDICAL_TEMPLATES = [
    "{oov_doc} needed at {loc} with medical supplies",
    "{oov_wound} patient needs oxygen and doctor at {loc}",
    "{oov_bleed} injury needs ambulance and stretcher at {loc}",
    "{oov_wound} team reached injured patient at {loc}",
    "medical team safe no_injury at {loc}",
    "patient breathing stable not critical at {loc}",
    "physician and nurse reached {oov_wound} patient at {loc}",
    "paramedic team brought oxygen for {oov_bleed} patient at {loc}",
    "medical help needed at {loc} not critical",
    "no_bleeding patient breathing stable at {loc}",
    "doctor request medical kit at {loc} no_danger",
    "casualty {oov_wound} rescue team reached {loc}",
    "nurse and {oov_doc} treat injured patient at {loc}",
    "patient not_injured after rescue at {loc} safe",
    "ambulance route damaged request medical team at {loc}",
    "medical kit and oxygen needed at {loc} now",
    "fractured injury needs doctor at {loc}",
    "wounded survivor breathing stable needs rescue at {loc}",
    "medical team not_injured everyone safe at {loc}",
    "oxygen low doctor needed at {loc} critical",
    "medical supplies safe no_danger at {loc}",
    "medic reached injured patient near {loc}",
    "no_injury everyone safe after rescue at {loc}",
    "casualty bleeding stable needs ambulance at {loc}",
    "physician request stretcher and oxygen at {loc}",
    "patient stable not_critical breathing normal at {loc}",
    "rescue team not_injured reached {loc}",
    "medical camp safe clean no_danger at {loc}",
    "wounded patient doctor needed urgent at {loc}",
    "fractured arm injury needs medical kit at {loc}",
    "nurse safe medical team not_injured at {loc}",
    "oxygen and medicine delivery to doctor at {loc}",
]
_NAV_TEMPLATES = [
    "{oov_n} convoy moving toward {loc}",
    "{oov_s} patrol returning to {loc}",
    "{oov_e} route toward coast port at {loc}",
    "{oov_w} road toward valley camp at {loc}",
    "{oov_j} road damaged use alternate route at {loc}",
    "{oov_p} trail closed near {loc}",
    "{oov_t} crossing damaged near {loc}",
    "{oov_c} camp shelter located at {loc}",
    "bridge {oov_cr} not_closed route open at {loc}",
    "convoy not_lost bearing north toward {loc}",
    "south route open not_damaged near {loc}",
    "north road crossing bridge safe at {loc}",
    "patrol team arrived {oov_e} ridge at {loc}",
    "convoy moving {oov_n} along river road to {loc}",
    "returning to base via south road from {loc}",
    "sector seven bridge damaged alternate {oov_p} to {loc}",
    "east valley camp shelter open at {loc}",
    "west coast port approach route clear at {loc}",
    "trail near {loc} safe not_closed",
    "convoy route not_lost road open to {loc}",
    "bearing west distance twenty miles to {loc}",
    "patrol returned to base camp safe at {loc}",
    "north ridge path ice but crossing open at {loc}",
    "south valley road open not_damaged at {loc}",
    "convoy stopped at {oov_c} near {loc}",
    "bridge route clear not_closed at {loc}",
    "east route to coast port open at {loc}",
    "west road to valley shelter safe at {loc}",
    "convoy arrived safe at {loc} no_danger",
    "patrol reported trail clear near {loc}",
    "northbound route to ridge shelter open at {loc}",
    "road junction near {loc} closed request alternate",
]
_SUPPLY_TEMPLATES = [
    "{oov_pot} water needed at {loc}",
    "{oov_pur} water and food supplies at {loc}",
    "provisions and {oov_blank} delivery to {loc}",
    "edibles and clean water airdrop at {loc}",
    "parcels package delivery not_damaged at {loc}",
    "water supply contaminated not_clean send filter at {loc}",
    "rationed supplies low at {loc} request delivery",
    "undersupplied camp needs food and water at {loc}",
    "containers of water and food safe at {loc}",
    "blankets and food package needed at {loc}",
    "water supply clean no_danger at {loc}",
    "send clean water and medical kit to {loc}",
    "airdrop food and blanket at {loc}",
    "fuel and spare battery delivery request at {loc}",
    "no_water camp dry request water at {loc}",
    "food supplies low no_danger at {loc}",
    "potable water not_contaminated at {loc}",
    "supply drop package not_damaged at {loc}",
    "provisions safe clean delivery at {loc}",
    "water filter needed at {loc} not_contaminated",
    "blankets clean and dry at {loc}",
    "containers dry food package at {loc}",
    "rationed water low request airdrop at {loc}",
    "fuel generator spare parts supply at {loc}",
    "water supply safe not_contaminated at {loc}",
    "edibles food supplies safe at {loc}",
    "parcels clean and dry at {loc}",
    "camp provisions low need delivery at {loc}",
    "water and food supply drop at {loc} now",
    "no_danger water clean safe at {loc}",
    "medical and food supplies safe at {loc}",
    "ration water and blanket delivery at {loc}",
]
_POWER_TEMPLATES = [
    "{oov_tx} antenna damaged at {loc}",
    "{oov_rx} signal weak battery low at {loc}",
    "blackout power outage generator offline at {loc}",
    "{oov_malf} generator check fuel at {loc}",
    "{oov_inop} radio link lost at {loc}",
    "aerial antenna damaged signal weak at {loc}",
    "power_down generator offline backup battery low at {loc}",
    "radio signal strong not_lost not_offline at {loc}",
    "solar power charge backup battery at {loc}",
    "antenna damaged radio link weak offline at {loc}",
    "generator power stable not_failing at {loc}",
    "radio signal weak battery ten percent at {loc}",
    "transmit status update radio channel at {loc}",
    "battery low check charging system at {loc}",
    "generator not_damaged online power stable at {loc}",
    "radio not_offline signal strong at {loc}",
    "no_power generator offline request fuel at {loc}",
    "rechargeable battery charging solar power at {loc}",
    "grid power outage generator backup at {loc}",
    "receiver signal weak antenna check at {loc}",
    "telemetry link lost not_offline at {loc}",
    "power_down backup battery online at {loc}",
    "transmitter aerial damaged signal weak at {loc}",
    "generator failing check fuel battery at {loc}",
    "radio link damaged antenna offline at {loc}",
    "solar battery not_damaged power stable at {loc}",
    "power_out generator damaged request repair at {loc}",
    "signal strong radio online at {loc}",
    "battery charging backup power safe at {loc}",
    "generator not_failing battery online at {loc}",
    "power_down radio offline at {loc}",
    "radio signal lost antenna damaged at {loc}",
]
_HAZARD_TEMPLATES = [
    "{oov_haz} smoke near {loc} shelter now",
    "toxic floodwaters rising near {loc}",
    "unsafe fire blaze approaching {loc}",
    "perilous storm tempest approaching {loc}",
    "hurricane cyclone wind damaged {loc}",
    "mudslide landslide damaged road near {loc}",
    "frigid snow and ice cold at {loc}",
    "scorching heat fire near {loc} not_safe",
    "smoke visibility low fire near {loc}",
    "storm approaching east valley shelter now at {loc}",
    "flood water rising near {loc} danger",
    "wildfire smoke visibility low near {loc}",
    "cyclone wind damaged camp near {loc}",
    "tornado danger shelter medical camp at {loc}",
    "ice and snow damaged north route near {loc}",
    "fire danger not_safe near {loc}",
    "no_fire camp safe at {loc}",
    "no_smoke visibility clear safe at {loc}",
    "flood dry no_flood shelter safe at {loc}",
    "hazardous smoke not_safe near {loc}",
    "toxic water contaminated not_clean near {loc}",
    "blaze wildfire approaching {loc} smoke low",
    "inferno wildfire smoke near {loc} unsafe",
    "hurricane storm wind damaged coast at {loc}",
    "floodwaters rising near camp at {loc}",
    "landslide mudslide damaged road at {loc}",
    "frigid cold snow ice at {loc}",
    "scorching heat hot dry at {loc}",
    "foggy fog low visibility at {loc}",
    "smoky smoke low visibility near {loc}",
    "submerged road flood water near {loc}",
    "safe camp no fire no smoke at {loc}",
]
_GENERAL_TEMPLATES = [
    "the {oov_doc} reached the camp at {loc}",
    "children play near the {oov_p} in the park",
    "we need {oov_blank} and {oov_prov} at {loc}",
    "the {oov_tx} and {oov_rx} signal near {loc}",
    "our battery is {oov_rech} and the power grid is online",
    "the old road {oov_j} is open not closed near {loc}",
    "heavy rain made the road {oov_fog} and cold at {loc}",
    "the team found {oov_pot} water near the {oov_p}",
    "the camp has {oov_prov} and clean blankets at {loc}",
    "the village power outage caused a blackout at {loc}",
    "the storm {oov_temp} passed over the coast near {loc}",
    "the fire service says the area is not safe near {loc}",
    "the team used the {oov_p} to the {oov_c} at {loc}",
    "the road {oov_cr} is open not closed near {loc}",
    "the radio {oov_tx} antenna is damaged at {loc}",
    "the camp is safe and dry no danger at {loc}",
    "the physician said the patient is stable at {loc}",
    "the provisions arrived at the camp at {loc}",
    "the trailhead is {oov_fog} with low visibility at {loc}",
    "the storm brought {oov_frigid} cold weather to {loc}",
]
_SLOT_CYCLE = {
    "MEDICAL": ["north ridge", "south camp", "east valley", "west coast", "base camp", "river road", "north camp", "south ridge"],
    "NAVIGATION": ["north ridge", "south camp", "east coast", "west valley", "base camp", "river road", "north pass", "south port"],
    "SUPPLY": ["north camp", "south base", "east valley", "west ridge", "base camp", "coast road", "north ridge", "south camp"],
    "POWER_COMMS": ["north ridge", "south base", "east valley", "west coast", "base camp", "north relay", "south station", "east camp"],
    "HAZARD": ["north ridge", "south camp", "east valley", "west coast", "base camp", "river road", "north coast", "south valley"],
    "GENERAL": ["north ridge", "south camp", "east valley", "west coast", "base camp", "river road", "city market", "garden road"],
}
_OOV_SLOT_FILL = {
    "oov_doc": ["physician", "paramedic", "medic"],
    "oov_wound": ["wounded", "fractured", "casualties"],
    "oov_bleed": ["hemorrhaging", "bleeding"],
    "oov_n": ["northbound", "northbound"],
    "oov_s": ["southbound", "southbound"],
    "oov_e": ["eastward", "eastward"],
    "oov_w": ["westward", "westward"],
    "oov_j": ["junction", "junction"],
    "oov_p": ["pathway", "pathway"],
    "oov_t": ["trailhead", "trailhead"],
    "oov_c": ["campsite", "campsite"],
    "oov_cr": ["crossing", "crossing"],
    "oov_pot": ["potable", "potable"],
    "oov_pur": ["purified", "purified"],
    "oov_blank": ["blankets", "blankets"],
    "oov_tx": ["transmitter", "transmitter"],
    "oov_rx": ["receiver", "receiver"],
    "oov_malf": ["malfunctioning", "malfunctioning"],
    "oov_inop": ["inoperable", "nonfunctional"],
    "oov_rech": ["rechargeable", "rechargeable"],
    "oov_haz": ["hazardous", "perilous"],
    "oov_prov": ["provisions", "provisions"],
    "oov_temp": ["tempest", "tempest"],
    "oov_fog": ["foggy", "foggy"],
    "oov_frigid": ["frigid", "frigid"],
}


def _canonical_sequences(raw_tokens: Sequence[str], base_set: set[str]):
    """Return (base_tokens, aug_tokens) with compounds fused in aug."""
    base_tokens: list[str] = []
    aug_tokens: list[str] = []
    i = 0
    while i < len(raw_tokens):
        w = raw_tokens[i]
        if w in OOV_INFO:
            _sign, target, aug_target = OOV_INFO[w]
            base_tokens.append(target)
            aug_tokens.append(aug_target or target)
            i += 1
            continue
        if w not in base_set:
            raise KeyError(f"raw stress token {w!r} neither base-vocab nor OOV_INFO")
        # Fuse explicit negated / state bigrams in augmented sequence.
        if i + 1 < len(raw_tokens):
            nxt = raw_tokens[i + 1]
            comp = PAIR_TO_COMPOUND.get((w, nxt))
            if comp:
                base_tokens.append(w)
                if nxt in base_set:
                    base_tokens.append(nxt)
                elif nxt in OOV_INFO:
                    base_tokens.append(OOV_INFO[nxt][1])
                else:
                    raise KeyError(nxt)
                aug_tokens.append(comp)
                i += 2
                continue
        base_tokens.append(w)
        aug_tokens.append(w)
        i += 1
    return base_tokens, aug_tokens


def _polarity_spec(tokens: Sequence[str], classes: dict[str, set[str]]) -> dict:
    critical = []
    for pos, w in enumerate(tokens):
        for cls in ("POSITIVE", "NEGATIVE", "NEGATION"):
            if w in classes.get(cls, set()):
                critical.append((pos, w, cls))
                break
    return {"phrase": " ".join(tokens), "critical": critical}


def build_stress_set() -> list[dict]:
    base_vocab = load_phase2_vocab()
    base_set = set(base_vocab.words)
    groups = [
        ("MEDICAL", _MEDICAL_TEMPLATES),
        ("NAVIGATION", _NAV_TEMPLATES),
        ("SUPPLY", _SUPPLY_TEMPLATES),
        ("POWER_COMMS", _POWER_TEMPLATES),
        ("HAZARD", _HAZARD_TEMPLATES),
        ("GENERAL", _GENERAL_TEMPLATES),
    ]
    entries: list[dict] = []
    idx = 0
    for category, templates in groups:
        locs = _SLOT_CYCLE[category]
        for ti, template in enumerate(templates):
            # Fill OOV slots deterministically.
            slots = {}
            import re
            for m in re.finditer(r"\{(\w+)\}", template):
                key = m.group(1)
                if key == "loc":
                    continue
                vals = _OOV_SLOT_FILL.get(key)
                if vals is None:
                    raise KeyError(f"missing OOV slot fill for {key}")
                slots[key] = vals[ti % len(vals)]
            loc = locs[ti % len(locs)] if "{loc}" in template else ""
            text = template
            for k, v in slots.items():
                text = text.replace("{" + k + "}", v)
            if loc:
                text = text.replace("{loc}", loc)
            # Convert any literal compound token in a template to natural
            # spaced multi-word input (what a human would actually type).
            import re as _re
            pat = _re.compile(r"\b(" + "|".join(sorted(COMPOUNDS, key=len, reverse=True)) + r")\b")
            text = pat.sub(lambda m: COMPOUND_INFO[m.group(1)]["expansion"], text)
            raw = tokenize_words(text)
            # Avoid duplicate texts (keep first).
            if any(e["text"] == text for e in entries):
                # perturb with a second location if duplicate
                if loc:
                    alt = locs[(ti + 1) % len(locs)]
                    text2 = template
                    for k, v in slots.items():
                        text2 = text2.replace("{" + k + "}", v)
                    text2 = text2.replace("{loc}", alt)
                    if not any(e["text"] == text2 for e in entries):
                        text = text2
                        raw = tokenize_words(text)
            base_tokens, aug_tokens = _canonical_sequences(raw, base_set)
            has_multiword_neg = any(t in NEGATION_TOKENS for t in base_tokens)
            entries.append({
                "id": idx,
                "text": text,
                "category": category,
                "raw_tokens": raw,
                "base_tokens": base_tokens,
                "aug_tokens": aug_tokens,
                "base_spec": _polarity_spec(base_tokens, POLARITY_CLASSES),
                "aug_spec": _polarity_spec(aug_tokens, AUG_POLARITY_CLASSES),
                "has_multiword_negation": has_multiword_neg,
                "oov_tokens": [t for t in raw if t not in base_set],
            })
            idx += 1
    return entries


STRESS_PHRASES: list[dict] = build_stress_set()


def stress_summary() -> dict:
    from collections import Counter
    return {
        "n_phrases": len(STRESS_PHRASES),
        "categories": dict(Counter(e["category"] for e in STRESS_PHRASES)),
        "n_with_multiword_negation": sum(e["has_multiword_negation"] for e in STRESS_PHRASES),
        "n_with_oov": sum(bool(e["oov_tokens"]) for e in STRESS_PHRASES),
    }


__all__ = [
    "AUG_NEG_COMPOUNDS",
    "NEGATION_TOKENS",
    "STRESS_PHRASES",
    "build_stress_set",
    "stress_summary",
]
