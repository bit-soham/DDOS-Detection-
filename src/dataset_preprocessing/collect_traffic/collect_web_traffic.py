import time, random
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from webdriver_manager.chrome import ChromeDriverManager
from selenium.webdriver.common.by import By
from selenium.webdriver.common.action_chains import ActionChains

SITES = [
    "https://www.google.com", "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
    "https://www.amazon.com", "https://www.wikipedia.org", "https://www.reddit.com",
    "https://www.twitch.tv", "https://www.cnn.com", "https://stackoverflow.com",
    "https://github.com", "https://www.microsoft.com", "https://www.apple.com"
]

USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/115.0 Safari/537.36",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/115.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/15.1 Safari/605.1.15",
]

def build_driver(headless=True, user_agent=None):
    options = webdriver.ChromeOptions()
    if headless:
        options.add_argument("--headless=new")  # newer headless mode
    options.add_argument("--mute-audio")
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")
    if user_agent:
        options.add_argument(f"user-agent={user_agent}")
    # random window size
    w = random.randint(900, 1400); h = random.randint(700, 1200)
    options.add_argument(f"--window-size={w},{h}")
    return webdriver.Chrome(service=Service(ChromeDriverManager().install()), options=options)

def visit_and_interact(driver, site):
    try:
        driver.get(site)
    except Exception as e:
        print("nav error:", e); return
    # scroll and random pause
    for _ in range(random.randint(2,6)):
        y = random.randint(200, 1500)
        driver.execute_script(f"window.scrollBy(0, {y});")
        time.sleep(random.uniform(0.4, 1.6))
    # sometimes click first link (if exists)
    if random.random() < 0.35:
        try:
            a = driver.find_element(By.TAG_NAME, "a")
            ActionChains(driver).move_to_element(a).click(a).perform()
            time.sleep(random.uniform(1.0, 4.0))
        except Exception:
            pass
    # for YouTube autoplay short clips (careful: bandwidth)
    if "youtube.com/watch" in site:
        # ensure play by finding the button or rely on autoplay param in URL
        time.sleep(random.uniform(3,12))

def generate_benign_traffic(num_visits=500, parallel=1):
    drivers = [build_driver(headless=True, user_agent=random.choice(USER_AGENTS)) for _ in range(parallel)]
    try:
        for i in range(num_visits):
            d = random.choice(drivers)
            site = random.choice(SITES)
            print(f"[{i+1}/{num_visits}] {site}")
            visit_and_interact(d, site)
            # small global delay between visits
            time.sleep(random.uniform(0.5, 4.0))
    finally:
        for d in drivers:
            d.quit()

if __name__ == "__main__":
    generate_benign_traffic(num_visits=300, parallel=1)
