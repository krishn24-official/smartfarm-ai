"""Cause / treatment / prevention notes for the PlantVillage disease classes.

Keys are normalised disease names (lowercase letters and digits only), so the lookup
works whatever separator style the dataset uses ("Apple___Apple_scab", "Apple Apple scab"...).
Advice is general; farmers should follow local extension guidance and product labels.
"""
import re

_FUNGICIDE_ROTATE = "Rotate fungicide groups to avoid resistance."

DISEASES = {
    "applescab": ("Fungus Venturia inaequalis; spreads in cool, wet spring weather.",
                  "Spray captan or mancozeb at green-tip to petal-fall; remove badly infected leaves.",
                  "Rake and destroy fallen leaves; prune for airflow; plant scab-resistant varieties."),
    "blackrot": ("Fungus (Botryosphaeria obtusa on apple, Guignardia bidwellii on grape); survives in mummified fruit and cankers.",
                 "Remove mummified fruit and cankered wood; apply captan/mancozeb (apple) or myclobutanil (grape). " + _FUNGICIDE_ROTATE,
                 "Sanitation of fallen fruit, pruning for airflow, protective sprays before rain."),
    "cedarapplerust": ("Fungus Gymnosporangium juniperi-virginianae; needs nearby juniper/cedar hosts.",
                       "Apply myclobutanil or mancozeb from pink bud stage through early summer.",
                       "Remove nearby junipers where practical; grow rust-resistant apple varieties."),
    "powderymildew": ("Fungus forming white powdery growth; favoured by warm days, cool nights and high humidity.",
                      "Spray wettable sulphur, potassium bicarbonate or neem oil; hexaconazole for severe cases.",
                      "Avoid excess nitrogen, space plants for airflow, water at the base not on leaves."),
    "cercosporaleafspotgrayleafspot": ("Fungus Cercospora zeae-maydis; survives in maize residue, favoured by humid, warm weather.",
                                       "Apply strobilurin or triazole fungicide (e.g. azoxystrobin + propiconazole) at early symptoms.",
                                       "Crop rotation, tillage of residue, resistant hybrids."),
    "commonrust": ("Fungus Puccinia sorghi; windborne spores, cool humid weather.",
                   "Usually tolerable; for heavy infection before tasseling, spray mancozeb or propiconazole.",
                   "Plant resistant hybrids; early sowing."),
    "northernleafblight": ("Fungus Exserohilum turcicum; long grey-green cigar-shaped lesions, moderate temps with heavy dew.",
                           "Spray propiconazole or azoxystrobin when lesions appear on the leaves below the ear.",
                           "Resistant hybrids, rotation with non-cereal crops, residue management."),
    "escablackmeasles": ("Complex of wood-rotting fungi entering through pruning wounds.",
                         "No cure; remove and burn infected wood, cut back to healthy tissue.",
                         "Prune in dry weather, seal large pruning cuts, avoid vine stress."),
    "leafblightisariopsisleafspot": ("Fungus Pseudocercospora vitis; humid conditions late in the season.",
                                     "Spray mancozeb or copper oxychloride; remove infected leaves.",
                                     "Canopy management for airflow, clean up fallen leaves."),
    "haunglongbingcitrusgreening": ("Bacterium Candidatus Liberibacter spread by the Asian citrus psyllid.",
                                    "No cure: remove and destroy infected trees to protect the orchard; control psyllids with imidacloprid or neem.",
                                    "Use certified disease-free saplings, monitor and control psyllids regularly."),
    "bacterialspot": ("Bacterium Xanthomonas spp.; spreads by rain splash, tools and infected seed.",
                      "Spray copper oxychloride (+ mancozeb) at early stage; remove infected leaves.",
                      "Use certified/treated seed, avoid overhead irrigation, rotate crops for 2-3 years."),
    "earlyblight": ("Fungus Alternaria solani; target-like concentric rings on older leaves, warm humid weather.",
                    "Spray mancozeb, chlorothalonil or azoxystrobin every 7-10 days; remove lower infected leaves.",
                    "Crop rotation, mulching to stop soil splash, balanced fertiliser, stake plants."),
    "lateblight": ("Oomycete Phytophthora infestans; cool wet weather, can destroy a field within days.",
                   "Act fast: spray metalaxyl + mancozeb or cymoxanil + mancozeb; destroy badly infected plants.",
                   "Certified disease-free seed tubers, resistant varieties, avoid evening irrigation."),
    "leafscorch": ("Fungus Diplocarpon earlianum; purple spots that merge, leaf edges look burnt.",
                   "Remove infected leaves; spray captan or myclobutanil.",
                   "Renovate beds yearly, ensure good drainage and spacing, drip irrigation."),
    "leafmold": ("Fungus Passalora fulva; yellow patches above, olive mould below; common in humid greenhouses.",
                 "Improve ventilation; spray chlorothalonil or copper fungicide.",
                 "Keep humidity below 85%, space plants, resistant varieties."),
    "septorialeafspot": ("Fungus Septoria lycopersici; many small spots with dark borders on lower leaves.",
                         "Remove infected leaves; spray chlorothalonil or mancozeb.",
                         "Rotation, mulch, avoid wetting foliage, remove crop debris."),
    "spidermitestwospottedspidermite": ("Pest Tetranychus urticae (not a disease); thrives in hot dry weather, causes stippling and webbing.",
                                        "Spray water on leaf undersides, neem oil or a miticide (abamectin/spiromesifen).",
                                        "Avoid water stress and dust, conserve predatory mites, avoid broad-spectrum insecticides."),
    "targetspot": ("Fungus Corynespora cassiicola; brown target-like spots, warm humid weather.",
                   "Spray chlorothalonil, mancozeb or azoxystrobin.",
                   "Airflow, remove old leaves and crop residue, rotation."),
    "tomatoyellowleafcurlvirus": ("Virus spread by whitefly; leaves curl upward and yellow, plants stunted.",
                                  "No cure: uproot infected plants early; control whiteflies with yellow sticky traps, neem, imidacloprid.",
                                  "Resistant varieties, insect-proof nursery nets, remove weed hosts."),
    "tomatomosaicvirus": ("Virus spread by contact, tools, hands and infected seed; mottled light/dark green leaves.",
                          "No cure: remove infected plants; disinfect tools and wash hands (avoid tobacco near plants).",
                          "Use certified seed, resistant varieties, sanitise tools."),
}

_UNKNOWN = ("Not in the knowledge base.", "Consult your local agriculture officer / KVK.", "-")


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def describe(label: str) -> dict:
    """'Corn_(maize)___Common_rust_' -> plant 'Corn (Maize)', condition 'Common rust', advice."""
    plant_raw, _, cond_raw = label.partition("___")
    plant = re.sub(r"[_,]+", " ", plant_raw).replace("(including sour)", "").strip()
    condition = re.sub(r"_+", " ", cond_raw).strip() or "Unknown"
    key = _norm(condition)
    healthy = key == "healthy"
    info = None if healthy else DISEASES.get(key, _UNKNOWN)
    return {
        "plant": plant.title(),
        "condition": "Healthy" if healthy else condition.capitalize(),
        "healthy": healthy,
        "cause": info[0] if info else "",
        "treatment": info[1] if info else "",
        "prevention": info[2] if info else "",
    }
