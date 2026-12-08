from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from webdriver_manager.chrome import ChromeDriverManager
import time
import os

# Downloads every cheese page of leguidedufromage.com into fromages_html/.
#
# Usage:
#    python extract_websites_html.py   (requires Google Chrome)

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

# ===== SELENIUM SETUP =====
chrome_options = webdriver.ChromeOptions()
chrome_options.add_argument("--headless")
chrome_options.add_argument("--disable-blink-features=AutomationControlled")
chrome_options.add_argument(f"user-agent={HEADERS_UA}")

driver = webdriver.Chrome(
    service=Service(ChromeDriverManager().install()),
    options=chrome_options
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ===== LOAD THE DOMAIN AND INJECT CONSENT COOKIES =====
driver.get(f"{BASE_URL}/")
time.sleep(2)
for cookie in COOKIES:
    driver.add_cookie(cookie)
print("Cookies added")

# ===== HELPER: ACCEPT THE COOKIE BANNER (once per session) =====
_banner_handled = False


def accept_cookie_banner():
    """Accepts the cookie banner once for the whole session."""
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
        print("Cookie banner accepted")
        _banner_handled = True
    except Exception:
        print("No cookie banner")
        _banner_handled = True

# ===== HELPER: SCROLL TO LOAD DYNAMIC CONTENT =====
def scroll_to_bottom():
    """Scrolls to the bottom of the page to trigger lazy-loaded content."""
    last_height = driver.execute_script("return document.body.scrollHeight")
    for _ in range(MAX_SCROLLS):
        driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
        time.sleep(SCROLL_PAUSE_TIME)
        new_height = driver.execute_script("return document.body.scrollHeight")
        if new_height == last_height:
            break
        last_height = new_height

# ===== COLLECT CHEESE LINKS FROM AN INDEX PAGE =====
def extract_cheese_links(page_num):
    """Returns the cheese page URLs listed on one index page."""
    url = f"{BASE_URL}/fromages-i.html?from={page_num}"
    print(f"\nPage {page_num} : {url}")
    driver.get(url)
    time.sleep(3)
    accept_cookie_banner()
    scroll_to_bottom()

    links = []
    for elem in driver.find_elements(By.TAG_NAME, "a"):
        href = elem.get_attribute("href") or ""
        # Keep cheese pages only (their paths end with "-io<id>.html")
        path = href.replace(BASE_URL, "")
        if path.startswith("/") and path.endswith(".html") and "-io" in path:
            filename = path.lstrip("/")
            links.append((href, filename))

    # Deduplicate while keeping order
    seen = set()
    unique_links = []
    for item in links:
        if item[1] not in seen:
            seen.add(item[1])
            unique_links.append(item)

    print(f"{len(unique_links)} cheeses found")
    return unique_links

# ===== DOWNLOAD ONE CHEESE PAGE =====
def download_cheese_page(url, filename):
    """Downloads and saves the HTML page of one cheese."""
    filepath = os.path.join(OUTPUT_DIR, filename)
    if os.path.exists(filepath):
        print(f"Already downloaded: {filename}")
        return
    try:
        driver.get(url)
        time.sleep(3)
        accept_cookie_banner()
        scroll_to_bottom()
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(driver.page_source)
        print(f"Downloaded: {filename}")
    except Exception as e:
        print(f"Error for {url}: {e}")

# ===== MAIN LOOP =====
for page_num in PAGES_RANGE:
    cheese_links = extract_cheese_links(page_num)
    for url, filename in cheese_links:
        download_cheese_page(url, filename)
        time.sleep(DELAY)

driver.quit()
print("\nDownload complete!")