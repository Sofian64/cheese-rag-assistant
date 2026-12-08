"""
parse_info_from_html.py
-----------------------
Parses the HTML files in fromages_html/ and writes fromages.json.

The JSON keys are kept in French (nom, lait, region...) because they mirror the
source website and are used as-is by the indexing step.

Usage:
    python parse_info_from_html.py
    python parse_info_from_html.py --input fromages_html --output fromages.json
"""

import re
import json
import argparse
from pathlib import Path

from bs4 import BeautifulSoup


BASE_URL = "https://www.leguidedufromage.com"

# ──────────────────────────────────────────────────────────────────────────────
# Cleaning helpers
# ──────────────────────────────────────────────────────────────────────────────

def _clean(text: str | None) -> str | None:
    """Collapses extra whitespace and stray line breaks."""
    if text is None:
        return None
    text = text.replace("\xa0", " ")          # &nbsp;
    text = re.sub(r"\s+", " ", text).strip()
    return text or None


def _clean_block(tag) -> str | None:
    """
    Extracts plain text from an HTML block (div.content), keeping paragraph
    breaks but removing markup.
    """
    if tag is None:
        return None
    # Replace <br> and <p> with line breaks before get_text
    for br in tag.find_all(["br", "p"]):
        br.replace_with("\n" + br.get_text())
    text = tag.get_text(separator="\n")
    # Drop empty lines
    lines = [line.strip() for line in text.splitlines()]
    lines = [l for l in lines if l]
    return "\n".join(lines) or None


# ──────────────────────────────────────────────────────────────────────────────
# Section extractors
# ──────────────────────────────────────────────────────────────────────────────

def _extract_nom(soup: BeautifulSoup) -> str:
    """Cheese name from <title> (more reliable than div.title)."""
    title = soup.find("title")
    return _clean(title.get_text()) if title else "Inconnu"


def _extract_url(filename: str) -> str:
    """Rebuilds the page URL from the file name."""
    # e.g. "abbaye-de-belloc-io106.html" -> full URL
    return f"{BASE_URL}/{filename}"


def _extract_caracteristiques(soup: BeautifulSoup) -> dict:
    """
    Green box (has-background-success-light):
    milk, treatment, family, farmhouse, shape.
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

    # No farmhouse icon = False
    caract.setdefault("fermier", False)
    return caract


def _extract_zone(soup: BeautifulSoup) -> dict:
    """
    Red box (has-background-danger-light):
    town, department, region.

    Two possible HTML layouts:
    - Normal case:   each line has an icon-text + a sibling <b>value</b>
    - Degraded case: a single div "Region : Department" with no <b> sibling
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

        # Normal case: the value is in a <b> sibling of the icon-text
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
                # Degraded case: "Region : Department" as plain text in the parent div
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
    Neutral (uncoloured) box:
    weight, dimensions, ageing, fat content.
    """
    physique = {}

    # This box has no colour class, so it is located through its icons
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
        # Go up to the parent div and read the text after the icon
        parent_div = icon.find_parent("div")
        if parent_div:
            # Get the text of the whole line
            text = parent_div.get_text(separator=" ")
            # Drop the label (before ":") and keep the value only
            if ":" in text:
                value = text.split(":", 1)[1]
                physique[key] = _clean(value)

    return physique


# Strength labels as displayed on the website (scale 1-7).
puissance_labels = {
    1: "Ennuyeux",
    2: "Discret",
    3: "Suave",
    4: "Équilibré",
    5: "Typé",
    6: "Intense",
    7: "Ça déboite"
}

def _extract_puissance(soup: BeautifulSoup) -> dict | None:
    """
    Strength, read from gauge.set(X) in the page scripts.
    Returns {"note": 1-7, "label": str}.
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
    Best months to eat the cheese.
    A month is "active" when its icon is fa-solid fa-heart (filled),
    as opposed to fa-regular fa-heart (empty = not recommended).
    """
    mois_actifs = []

    # Find the tasting block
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
        # fa-solid = filled heart = recommended month
        if "fa-solid" in classes and "fa-regular" not in classes:
            span = col.find("span", class_="has-text-weight-bold")
            if span:
                mois_actifs.append(_clean(span.get_text()))

    return mois_actifs


def _extract_fromages_similaires(soup: BeautifulSoup) -> list[str]:
    """
    Similar cheeses, from the "Si vous aimez ce fromage" block.
    Returns a list of names (possibly empty).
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
    Wine pairings, from the "Accompagnements & accords" section
    (div.my-assoaffitem). Each table row (tr.my-zoneclic) contains:
    - td[0]: wine type (Blanc / Rouge / Rosé...) inside a tag
    - td[1]: appellation (e.g. "AOP Chablis")
    - td[2]: cuvée name + title attribute (e.g. "Vin blanc AOP Chablis")
    - td[3]: image (ignored)
    - td[4]: price (e.g. "15.90 €")
    Returns a list of dicts (possibly empty).
    """
    accompagnements = []

    box = soup.find("div", class_="my-assoaffitem")
    if not box:
        return accompagnements

    for row in box.find_all("tr", class_="my-zoneclic"):
        cells = row.find_all("td")
        if len(cells) < 3:
            continue

        # Wine type: last <span> of the tag (after the icon)
        type_vin = None
        tag = cells[0].find("div", class_="tag")
        if tag:
            spans = tag.find_all("span")
            if spans:
                type_vin = _clean(spans[-1].get_text())

        appellation = _clean(cells[1].get_text())
        nom = _clean(cells[2].get_text())

        # Price: text of the cell that contains the price tag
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
    Recipe titles, from the "Recettes avec ce fromage" section.
    Returns a list of titles (possibly empty).
    """
    recettes = []

    # Find the div.title containing "Recettes"
    for title_div in soup.find_all("div", class_="title"):
        if "Recettes" in title_div.get_text():
            # The recipes are in the next div.block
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
    Text of a narrative section (Présentation, Fabrication, etc.),
    identified by its (French) title in a div.title.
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
    The "p'tit truc en plus" tip, from the green notification box.
    """
    for title_div in soup.find_all("div", class_="title"):
        if "p'tit truc" in title_div.get_text().lower():
            notif = title_div.find_next_sibling("div", class_="notification")
            if notif:
                content = notif.find("div", class_="content")
                return _clean_block(content) if content else _clean_block(notif)
    return None


# ──────────────────────────────────────────────────────────────────────────────
# Main parser
# ──────────────────────────────────────────────────────────────────────────────

def parse_file(filepath: Path) -> dict:
    """Parses one HTML file and returns a structured dict."""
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
# Orchestration
# ──────────────────────────────────────────────────────────────────────────────

def parse_all(input_dir: str, output_file: str) -> None:
    """Parses every .html file in the folder and writes the output JSON."""
    input_path = Path(input_dir)
    html_files = sorted(input_path.glob("*.html"))

    if not html_files:
        print(f"No .html file found in '{input_dir}'")
        return

    print(f"[Parser] {len(html_files)} HTML files found")

    success = 0
    errors = 0

    records = []
    for filepath in html_files:
        try:
            record = parse_file(filepath)
            records.append(record)
            success += 1
            if success % 50 == 0:
                print(f"    ... {success} cheeses processed")
        except Exception as e:
            print(f"Error on {filepath.name}: {e}")
            errors += 1

    with open(output_file, "w", encoding="utf-8") as out:
        json.dump(records, out, ensure_ascii=False, indent=2)

    print(f"\n[Parser] {success} cheeses exported -> '{output_file}'")
    if errors:
        print(f"[Parser] {errors} files failed")


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="HTML -> JSON parser for Le Guide du Fromage")
    ap.add_argument("--input",  default="fromages_html", help="Folder containing the HTML files")
    ap.add_argument("--output", default="fromages.json", help="Output JSON file")
    args = ap.parse_args()

    parse_all(args.input, args.output)