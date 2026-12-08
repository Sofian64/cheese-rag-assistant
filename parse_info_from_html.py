"""
parse_info_from_html.py
-----------------------
Parse les fichiers HTML du dossier fromages_html/ et produit fromages.json.

Usage :
    python parse_info_from_html.py
    python parse_info_from_html.py --input fromages_html --output fromages.json

Commandes utiles :
    pip install -r requirements.txt
    python parse_info_from_html.py
"""

import re
import json
import argparse
from pathlib import Path

from bs4 import BeautifulSoup


BASE_URL = "https://www.leguidedufromage.com"

# ──────────────────────────────────────────────────────────────────────────────
# Helpers de nettoyage
# ──────────────────────────────────────────────────────────────────────────────

def _clean(text: str | None) -> str | None:
    """Supprime les espaces superflus et les sauts de ligne parasites."""
    if text is None:
        return None
    text = text.replace("\xa0", " ")          # &nbsp;
    text = re.sub(r"\s+", " ", text).strip()
    return text or None


def _clean_block(tag) -> str | None:
    """
    Extrait le texte brut d'un bloc HTML (div.content) en préservant
    les sauts de paragraphe mais en supprimant le balisage.
    """
    if tag is None:
        return None
    # Remplace les <br> et <p> par des sauts de ligne avant get_text
    for br in tag.find_all(["br", "p"]):
        br.replace_with("\n" + br.get_text())
    text = tag.get_text(separator="\n")
    # Nettoie les lignes vides multiples
    lines = [line.strip() for line in text.splitlines()]
    lines = [l for l in lines if l]
    return "\n".join(lines) or None


# ──────────────────────────────────────────────────────────────────────────────
# Extracteurs par section
# ──────────────────────────────────────────────────────────────────────────────

def _extract_nom(soup: BeautifulSoup) -> str:
    """Nom depuis le <title> (plus fiable que le div.title)."""
    title = soup.find("title")
    return _clean(title.get_text()) if title else "Inconnu"


def _extract_url(filename: str) -> str:
    """Reconstruit l'URL depuis le nom de fichier."""
    # ex: "abbaye-de-belloc-io106.html" → URL complète
    return f"{BASE_URL}/{filename}"


def _extract_caracteristiques(soup: BeautifulSoup) -> dict:
    """
    Extrait la box verte (has-background-success-light) :
    lait, traitement, famille, fermier, forme.
    """
    caract = {}
    box = soup.find("div", class_="has-background-success-light")
    if not box:
        return caract

    for div in box.find_all("div"):
        icon = div.find("i")
        if not icon:
            continue
        classes = " ".join(icon.get("class", []))
        link = div.find("a")
        text = _clean(link.get_text()) if link else None

        if "fa-paw" in classes:
            caract["lait"] = text
        elif "fa-cauldron" in classes:
            caract["traitement"] = text
        elif "fa-egg" in classes:
            caract["famille"] = text
        elif "fa-tractor" in classes:
            caract["fermier"] = True
        elif "fa-shapes" in classes:
            caract["forme"] = text

    # Fermier absent = False
    caract.setdefault("fermier", False)
    return caract


def _extract_zone(soup: BeautifulSoup) -> dict:
    """
    Extrait la box rouge (has-background-danger-light) :
    ville, departement, region.

    Deux structures HTML possibles :
    - Cas normal  : chaque ligne a son icon-text + <b>valeur</b> sibling
    - Cas dégradé : un seul div "Région : Département" sans <b> sibling
    """
    zone = {}
    box = soup.find("div", class_="has-background-danger-light")
    if not box:
        return zone

    for icon_text in box.find_all("span", class_="icon-text"):
        icon = icon_text.find("i")
        if not icon:
            continue
        classes = " ".join(icon.get("class", []))

        # Cas normal : la valeur est dans un <b> sibling de l'icon-text
        b_sibling = icon_text.find_next_sibling("b")

        if "fa-city" in classes:
            if b_sibling:
                zone["ville"] = _clean(b_sibling.get_text())

        elif "fa-route" in classes:
            if b_sibling:
                link = b_sibling.find("a")
                value = _clean(link.get_text()) if link else _clean(b_sibling.get_text())
                if "departement" not in zone:
                    zone["departement"] = value
                else:
                    zone["region"] = value
            else:
                # Cas dégradé : "Région : Département" en texte brut dans le div parent
                parent_div = icon_text.find_parent("div")
                if parent_div:
                    raw = _clean(parent_div.get_text())
                    if raw and " : " in raw:
                        parts = raw.split(" : ", 1)
                        link = icon_text.find("a")
                        zone["region"] = _clean(link.get_text()) if link else _clean(parts[0])
                        zone["departement"] = _clean(parts[1])

    return zone


def _extract_physique(soup: BeautifulSoup) -> dict:
    """
    Extrait la box neutre sans couleur :
    poids, dimensions, affinage, matiere_grasse.
    """
    physique = {}

    # La box physique n'a pas de classe couleur, on la trouve par les icônes
    icon_map = {
        "fa-weight-hanging":  "poids",
        "fa-ruler-horizontal": "dimensions",
        "fa-calendar":         "affinage",
        "fa-burger-lettuce":   "matiere_grasse",
    }

    for icon_class, key in icon_map.items():
        icon = soup.find("i", class_=lambda c: c and icon_class in c)
        if not icon:
            continue
        # Remonte au div parent et extrait le texte après l'icône
        parent_div = icon.find_parent("div")
        if parent_div:
            # Supprime les balises icon-text pour garder juste le texte de valeur
            text = parent_div.get_text(separator=" ")
            # Retire le label (avant le ":") pour ne garder que la valeur
            if ":" in text:
                value = text.split(":", 1)[1]
                physique[key] = _clean(value)

    return physique


puissance_labels = {
    1: "Ennuyeux",
    2: "Discret",
    3: "Suave",
    4: "Équilibré",
    5: "Typé",
    6: "Intense",
    7: "Ça déboite"
}

def _extract_puissance(soup: BeautifulSoup) -> int | None:
    """
    Extrait la puissance depuis gauge.set(X) dans les scripts.
    Retourne un entier entre 1 et 7.
    """
    scripts = soup.find_all("script")
    for script in scripts:
        if script.string and "gauge.set(" in script.string:
            match = re.search(r"gauge\.set\((\d+)\)", script.string)
            if match:
                valeur = int(match.group(1))
                return {"note": valeur, "label": puissance_labels.get(valeur, "")}
    return None


def _extract_mois_degustation(soup: BeautifulSoup) -> list[str]:
    """
    Extrait les mois de dégustation optimale.
    Un mois est "actif" si son icône est fa-solid fa-heart (plein),
    vs fa-regular fa-heart (vide = non recommandé).
    """
    mois_actifs = []

    # Cherche le bloc dégustation
    icon = soup.find("i", class_=lambda c: c and "fa-utensils" in c)
    if not icon:
        return mois_actifs

    box = icon.find_parent("div", class_="box")
    if not box:
        return mois_actifs

    for col in box.find_all("div", class_="column"):
        heart = col.find("i", class_=lambda c: c and "fa-heart" in c)
        if not heart:
            continue
        classes = " ".join(heart.get("class", []))
        # fa-solid = cœur plein = mois recommandé
        if "fa-solid" in classes and "fa-regular" not in classes:
            span = col.find("span", class_="has-text-weight-bold")
            if span:
                mois_actifs.append(_clean(span.get_text()))

    return mois_actifs


def _extract_fromages_similaires(soup: BeautifulSoup) -> list[str]:
    """
    Extrait les fromages similaires depuis le bloc "Si vous aimez ce fromage".
    Retourne une liste de noms (peut être vide).
    """
    similaires = []

    icon = soup.find("i", class_=lambda c: c and "fa-heart" in c and
                     "has-text-danger" in c)
    if not icon:
        return similaires

    box = icon.find_parent("div", class_="box")
    if not box:
        return similaires

    for a in box.find_all("a"):
        nom = _clean(a.get_text())
        if nom:
            similaires.append(nom)

    return similaires


def _extract_accompagnements(soup: BeautifulSoup) -> list[dict]:
    """
    Extrait les accords vins depuis la section "Accompagnements & accords"
    (div.my-assoaffitem). Chaque ligne du tableau (tr.my-zoneclic) contient :
    - td[0] : type de vin (Blanc / Rouge / Rosé...) dans un tag
    - td[1] : appellation (ex: "AOP Chablis")
    - td[2] : nom de la cuvée + attribut title (ex: "Vin blanc AOP Chablis")
    - td[3] : image (ignorée)
    - td[4] : prix (ex: "15.90 €")
    Retourne une liste de dicts (peut être vide).
    """
    accompagnements = []

    box = soup.find("div", class_="my-assoaffitem")
    if not box:
        return accompagnements

    for row in box.find_all("tr", class_="my-zoneclic"):
        cells = row.find_all("td")
        if len(cells) < 3:
            continue

        # Type de vin : dernier <span> du tag (après l'icône)
        type_vin = None
        tag = cells[0].find("div", class_="tag")
        if tag:
            spans = tag.find_all("span")
            if spans:
                type_vin = _clean(spans[-1].get_text())

        appellation = _clean(cells[1].get_text())
        nom = _clean(cells[2].get_text())

        # Prix : on récupère le texte de la cellule contenant le tag de prix
        prix = None
        for cell in cells[3:]:
            txt = _clean(cell.get_text())
            if txt and "€" in txt:
                prix = txt
                break

        item = {}
        if type_vin:
            item["type"] = type_vin
        if appellation:
            item["appellation"] = appellation
        if nom:
            item["nom"] = nom
        if prix:
            item["prix"] = prix

        if item:
            accompagnements.append(item)

    return accompagnements


def _extract_recettes(soup: BeautifulSoup) -> list[str]:
    """
    Extrait les titres de recettes depuis la section "Recettes avec ce fromage".
    Retourne une liste de titres (peut être vide).
    """
    recettes = []

    # Cherche le div.title contenant "Recettes"
    for title_div in soup.find_all("div", class_="title"):
        if "Recettes" in title_div.get_text():
            # Le bloc de recettes est dans le div.block suivant
            block = title_div.find_next_sibling("div", class_="block")
            if block:
                for a in block.find_all("a"):
                    titre = _clean(a.get_text())
                    if titre:
                        recettes.append(titre)
            break

    return recettes


def _extract_section_texte(soup: BeautifulSoup, titre: str) -> str | None:
    """
    Extrait le texte d'une section narrative (Présentation, Fabrication, etc.)
    identifiée par son titre dans un div.title.
    """
    for title_div in soup.find_all("div", class_="title"):
        if titre in title_div.get_text():
            block = title_div.find_next_sibling("div", class_="block")
            if block:
                content = block.find("div", class_="content")
                return _clean_block(content) if content else _clean_block(block)
    return None


def _extract_petit_truc(soup: BeautifulSoup) -> str | None:
    """
    Extrait le 'p'tit truc en plus' depuis la notification verte.
    """
    for title_div in soup.find_all("div", class_="title"):
        if "p'tit truc" in title_div.get_text().lower():
            notif = title_div.find_next_sibling("div", class_="notification")
            if notif:
                content = notif.find("div", class_="content")
                return _clean_block(content) if content else _clean_block(notif)
    return None


# ──────────────────────────────────────────────────────────────────────────────
# Parser principal
# ──────────────────────────────────────────────────────────────────────────────

def parse_file(filepath: Path) -> dict:
    """Parse un fichier HTML et retourne un dict structuré."""
    with open(filepath, "r", encoding="utf-8") as f:
        html = f.read()

    soup = BeautifulSoup(html, "html.parser")

    caract = _extract_caracteristiques(soup)
    caract.update(_extract_zone(soup))
    caract.update(_extract_physique(soup))

    puissance = _extract_puissance(soup)
    if puissance is not None:
        caract["puissance"] = puissance

    mois = _extract_mois_degustation(soup)
    if mois:
        caract["mois_degustation"] = mois

    similaires = _extract_fromages_similaires(soup)
    if similaires:
        caract["fromages_similaires"] = similaires

    recettes = _extract_recettes(soup)
    if recettes:
        caract["recettes"] = recettes

    accompagnements = _extract_accompagnements(soup)
    if accompagnements:
        caract["accompagnements"] = accompagnements

    record = {
        "nom":               _extract_nom(soup),
        "url":               _extract_url(filepath.name),
        "caracteristiques":  caract,
        "texte_presentation": _extract_section_texte(soup, "Présentation"),
        "texte_fabrication":  _extract_section_texte(soup, "Fabrication"),
        "texte_historique":   _extract_section_texte(soup, "Historique"),
        "texte_petit_truc":   _extract_petit_truc(soup),
    }

    return record


# ──────────────────────────────────────────────────────────────────────────────
# Orchestrateur
# ──────────────────────────────────────────────────────────────────────────────

def parse_all(input_dir: str, output_file: str) -> None:
    """Parse tous les .html du dossier et écrit le fichier JSON de sortie."""
    input_path = Path(input_dir)
    html_files = sorted(input_path.glob("*.html"))

    if not html_files:
        print(f"Aucun fichier .html trouvé dans '{input_dir}'")
        return

    print(f"[Parser] {len(html_files)} fichiers HTML trouvés")

    success = 0
    errors = 0

    records = []
    for filepath in html_files:
        try:
            record = parse_file(filepath)
            records.append(record)
            success += 1
            if success % 50 == 0:
                print(f"    ... {success} fromages traités")
        except Exception as e:
            print(f" Erreur sur {filepath.name} : {e}")
            errors += 1

    with open(output_file, "w", encoding="utf-8") as out:
        json.dump(records, out, ensure_ascii=False, indent=2)

    print(f"\n[Parser] {success} fromages exportés → '{output_file}'")
    if errors:
        print(f"[Parser]  {errors} fichiers en erreur")


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Parser HTML -> JSON pour Le Guide du Fromage")
    ap.add_argument("--input",  default="fromages_html", help="Dossier contenant les fichiers HTML")
    ap.add_argument("--output", default="fromages.json", help="Fichier JSON de sortie")
    args = ap.parse_args()

    parse_all(args.input, args.output)