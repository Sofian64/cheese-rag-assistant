from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from webdriver_manager.chrome import ChromeDriverManager
import time
import os

# Commandes utiles :
# 1) Installer les dépendances :
#    pip install -r requirements.txt
# 2) Lancer l'extraction des pages HTML :
#    python extract_websites_html.py
# Résultat : les pages sont enregistrées dans le dossier fromages_html/.

# ===== CONFIGURATION =====
BASE_URL = "https://www.leguidedufromage.com"
PAGES_RANGE = range(1, 9)
OUTPUT_DIR = "fromages_html"
SCROLL_PAUSE_TIME = 1
MAX_SCROLLS = 5
DELAY = 1

HEADERS_UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"

COOKIES = [
    {"name": "adsConsent",       "value": "granted", "domain": ".leguidedufromage.com", "path": "/"},
    {"name": "bandeaucookies",   "value": "1",        "domain": ".leguidedufromage.com", "path": "/"},
    {"name": "userConsent",      "value": "all",      "domain": ".leguidedufromage.com", "path": "/"},
    {"name": "_pk_ses.1.592f",   "value": "1",        "domain": ".leguidedufromage.com", "path": "/"},
]

# ===== INITIALISER SELENIUM =====
chrome_options = webdriver.ChromeOptions()
chrome_options.add_argument("--headless")
chrome_options.add_argument("--disable-blink-features=AutomationControlled")
chrome_options.add_argument(f"user-agent={HEADERS_UA}")

driver = webdriver.Chrome(
    service=Service(ChromeDriverManager().install()),
    options=chrome_options
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ===== CHARGER LE DOMAINE ET INJECTER LES COOKIES =====
driver.get(f"{BASE_URL}/")
time.sleep(2)
for cookie in COOKIES:
    driver.add_cookie(cookie)
print("Cookies ajoutés")

# ===== UTILITAIRE : ACCEPTER LA BANNIÈRE COOKIES (une seule fois) =====
_banner_handled = False


def accept_cookie_banner():
    """Accepte la bannière cookies une seule fois pour toute la session."""
    global _banner_handled
    if _banner_handled:
        return
    try:
        btn = WebDriverWait(driver, 5).until(
            EC.element_to_be_clickable((
                By.XPATH,
                "//button[contains(text(), 'Accepter') or contains(text(), 'Tout accepter')]"
            ))
        )
        btn.click()
        time.sleep(2)
        print("Bannière cookies acceptée")
        _banner_handled = True
    except Exception:
        print(" Pas de bannière de cookies")
        _banner_handled = True

# ===== UTILITAIRE : SCROLL POUR CONTENU DYNAMIQUE =====
def scroll_to_bottom():
    """Fait défiler la page jusqu'en bas pour déclencher le chargement dynamique."""
    last_height = driver.execute_script("return document.body.scrollHeight")
    for _ in range(MAX_SCROLLS):
        driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
        time.sleep(SCROLL_PAUSE_TIME)
        new_height = driver.execute_script("return document.body.scrollHeight")
        if new_height == last_height:
            break
        last_height = new_height

# ===== EXTRAIRE LES LIENS FROMAGES D'UNE PAGE DE LISTE =====
def extract_cheese_links(page_num):
    """Récupère les URLs des fiches fromages pour une page d'index donnée."""
    url = f"{BASE_URL}/fromages-i.html?from={page_num}"
    print(f"\nPage {page_num} : {url}")
    driver.get(url)
    time.sleep(3)
    accept_cookie_banner()
    scroll_to_bottom()

    links = []
    for elem in driver.find_elements(By.TAG_NAME, "a"):
        href = elem.get_attribute("href") or ""
        # Garder uniquement les URLs de fiches fromages (même filtre que le script original)
        path = href.replace(BASE_URL, "")
        if path.startswith("/") and path.endswith(".html") and "-io" in path:
            filename = path.lstrip("/")
            links.append((href, filename))

    # Dédoublonner tout en gardant l'ordre
    seen = set()
    unique_links = []
    for item in links:
        if item[1] not in seen:
            seen.add(item[1])
            unique_links.append(item)

    print(f"📌 {len(unique_links)} fromages trouvés")
    return unique_links

# ===== TÉLÉCHARGER UNE PAGE FROMAGE =====
def download_cheese_page(url, filename):
    """Télécharge et sauvegarde la page HTML d'un fromage."""
    filepath = os.path.join(OUTPUT_DIR, filename)
    if os.path.exists(filepath):
        print(f"Déjà téléchargé : {filename}")
        return
    try:
        driver.get(url)
        time.sleep(3)
        accept_cookie_banner()
        scroll_to_bottom()
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(driver.page_source)
        print(f"Téléchargé : {filename}")
    except Exception as e:
        print(f"Erreur pour {url} : {e}")

# ===== BOUCLE PRINCIPALE =====
for page_num in PAGES_RANGE:
    cheese_links = extract_cheese_links(page_num)
    for url, filename in cheese_links:
        download_cheese_page(url, filename)
        time.sleep(DELAY)

driver.quit()
print("\nTéléchargement terminé !")