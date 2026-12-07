"""Browser end-to-end test of the DrugDesk app (real router, MCP tools, openFDA, LLM).

Needs: pip install playwright, Microsoft Edge installed, and the server running on a throwaway history DB:
    HISTORY_DB=e2e_history.db uvicorn api:app --port 8077      (in another terminal)
    python e2e_ui.py .                                          (screenshots go to the given folder)
Chat: clicks every example + types extra questions, checks pipeline/answer/badges/tabs.
Menu: History (list, search, open, delete), Activity log, Usage & cost (KPIs, chart, tooltip), System,
About, Settings (theme), mobile menu and the shareable ?q= link. Fails on any error box or browser JS error.
"""
import sys, time
from playwright.sync_api import sync_playwright
S = sys.argv[1] if len(sys.argv) > 1 else "."
URL = "http://127.0.0.1:8077/"
EXPECT = {  # example text -> (intent, drugs)
    "Can I take ibuprofen with warfarin?": ("interactions", "ibuprofen, warfarin"),
    "What is the usual adult dose of metformin?": ("dosage", "metformin"),
    "Can lisinopril cause a cough?": ("side effects", "lisinopril"),
    "What do patients say about sertraline?": ("reviews", "sertraline"),
    "What is montelukast used for?": ("general", "montelukast"),
    "What should I take for a headache?": (None, None),
}
EXTRA = ["warfarin and aspirin together ok?", "What are the side effects of Zoloft?", "max dose of acetaminophen per day"]
IDLE = "!document.querySelector('#go').disabled"
fails = []


def check(name, ok, info=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {info}")
    ok or fails.append(name)


def last_card(pg):
    c = pg.locator(".msg-bot").last
    steps = [c.locator(".tstep").nth(i).get_attribute("class") for i in range(4)]
    return c, steps, c.locator(".tstep").nth(0).locator(".tdet").inner_text()


with sync_playwright() as p:
    b = p.chromium.launch(channel="msedge", headless=True)
    pg = b.new_page(viewport={"width": 1366, "height": 900})
    errors = []
    pg.on("pageerror", lambda e: errors.append(str(e)))
    pg.on("console", lambda m: m.type == "error" and errors.append(m.text))
    pg.goto(URL)
    pg.wait_for_function("document.querySelector('#health-chip').textContent.includes('ready')", timeout=60000)
    print("health:", pg.inner_text("#health-chip"))
    pg.screenshot(path=f"{S}/ui-home.png")

    # ---- chat ----
    for i, (q, (intent, drugs)) in enumerate(EXPECT.items()):
        t = time.time()
        if i == 0:
            pg.locator(".chip", has_text=q).click()
        else:
            pg.fill("#q", q); pg.press("#q", "Enter")
        pg.wait_for_function(IDLE, timeout=180000)
        c, steps, route_d = last_card(pg)
        ans = c.locator(".answer").inner_text(); badges = c.locator(".badge").all_inner_texts()
        err = c.locator(".errbox").count()
        if intent:
            ok = (all("done" in s or "fail" in s for s in steps) and intent in route_d and drugs in route_d
                  and "not medical advice" in ans.lower() and not err and any("list price" in x for x in badges))
        else:
            ok = "mention the medicine" in ans and all("skip" in s for s in steps[1:]) and not err
        check(f"chat {time.time()-t:5.1f}s {q}", ok, f"| router: {route_d} | badges: {badges}")
        if i == 0:
            c.get_by_role("tab", name="Cost breakdown").click()
            check("cost tab shows LLM calls", c.locator(".panel.on tbody tr").count() >= 3)
            c.get_by_role("tab", name="Sources").click()
            check("sources tab", c.locator(".panel.on details.src").count() >= 1)
            pg.screenshot(path=f"{S}/ui-chat.png", full_page=True)
    for q in EXTRA:
        t = time.time(); pg.fill("#q", q); pg.click("#go"); pg.wait_for_function(IDLE, timeout=180000)
        c, _, route_d = last_card(pg)
        check(f"chat {time.time()-t:5.1f}s {q}", not c.locator(".errbox").count() and len(c.locator(".answer").inner_text()) > 40, f"| router: {route_d}")
    pg.fill("#q", "hi"); pg.press("#q", "Enter"); time.sleep(0.4)
    check("short question rejected client-side", pg.locator(".msg-user").count() == len(EXPECT) + len(EXTRA))
    total = len(EXPECT) + len(EXTRA)

    # ---- history ----
    pg.click("a.nav[data-view=history]"); pg.wait_for_selector("#h-list .row")
    check("history lists every chat", pg.locator("#h-list .row").count() == total, f"({pg.locator('#h-list .row').count()} rows)")
    check("nav count", pg.inner_text("#nav-count") == str(total))
    pg.fill("#h-search", "warfarin"); time.sleep(0.8)
    check("history search", pg.locator("#h-list .row").count() == 2, f"({pg.locator('#h-list .row').count()} match 'warfarin')")
    pg.fill("#h-search", ""); time.sleep(0.8)
    pg.locator("#h-list .row").first.click(); pg.wait_for_selector("#history-detail .msg-bot .answer")
    check("history detail opens", "#/history/" in pg.url and pg.locator("#history-detail .badge").count() >= 3)
    pg.screenshot(path=f"{S}/ui-history-detail.png", full_page=True)
    pg.once("dialog", lambda d: d.accept())
    pg.get_by_role("button", name="Delete").click(); pg.wait_for_url("**#/history"); pg.wait_for_selector("#h-list .row")
    time.sleep(0.5)
    check("delete chat", pg.locator("#h-list .row").count() == total - 1)
    pg.screenshot(path=f"{S}/ui-history.png")

    # ---- logs ----
    pg.click("a.nav[data-view=logs]"); pg.wait_for_selector("#log-body .step-tag")
    n = pg.locator("#log-body tr").count()
    check("activity log rows", n >= (total - 1) * 3, f"({n} rows)")
    pg.select_option("#log-filter", "check"); time.sleep(0.6)
    tags = set(pg.locator("#log-body .step-tag").all_inner_texts())
    check("log filter", tags == {"Validator"}, str(tags))
    pg.select_option("#log-filter", ""); time.sleep(0.6)
    pg.screenshot(path=f"{S}/ui-logs.png")

    # ---- usage & cost ----
    pg.click("a.nav[data-view=usage]"); pg.wait_for_selector("#cost-chart .bar"); time.sleep(1)
    kpis = pg.locator("#kpis .kpi .v").all_inner_texts()
    check("usage KPIs", len(kpis) == 4 and kpis[0].startswith("$") and kpis[0] != "$0", str(kpis))
    check("cost chart has a bar per chat", pg.locator("#cost-chart .bar").count() == total - 1)
    pg.locator("#cost-chart rect").last.hover(); time.sleep(0.3)
    check("chart tooltip", "$" in pg.inner_text("#cost-chart .tip") and pg.locator("#cost-chart .tip.on").count() == 1)
    check("by-model table", pg.locator("#model-body tr").count() >= 1 and pg.locator("#price-body tr").count() >= 2)
    pg.screenshot(path=f"{S}/ui-usage.png", full_page=True)

    # ---- system / about / settings ----
    pg.click("a.nav[data-view=system]"); pg.wait_for_selector("#checks .check")
    check("system checks all ok", pg.locator("#checks .ic.ok").count() == 4)
    check("share box", pg.locator("#share-box p").count() >= 1)
    pg.click("a.nav[data-view=about]"); pg.wait_for_selector("#view-about.on"); check("about view", pg.locator("#view-about.on .kpi").count() == 4)
    pg.click("a.nav[data-view=settings]")
    before = pg.evaluate("getComputedStyle(document.body).backgroundColor")
    pg.click("#theme-seg button[data-t=dark]"); time.sleep(0.3)
    after = pg.evaluate("getComputedStyle(document.body).backgroundColor")
    check("theme switch", before != after, f"{before} -> {after}")
    pg.click("a.nav[data-view=usage]"); pg.wait_for_selector("#cost-chart .bar"); time.sleep(1)
    pg.screenshot(path=f"{S}/ui-usage-dark.png", full_page=True)
    pg.click("a.nav[data-view=chat]"); pg.screenshot(path=f"{S}/ui-chat-dark.png")
    pg.evaluate("localStorage.clear()")

    # ---- mobile + shareable link ----
    m = b.new_page(viewport={"width": 390, "height": 844})
    m.on("pageerror", lambda e: errors.append(str(e)))
    m.goto(URL + "?q=Is%20Zoloft%20safe%20with%20tramadol%3F")
    m.wait_for_function(IDLE + " && document.querySelectorAll('.msg-bot .answer').length === 1", timeout=180000)
    check("mobile ?q= link answered", m.locator(".msg-bot .errbox").count() == 0)
    check("mobile no horizontal overflow", not m.evaluate("document.documentElement.scrollWidth > window.innerWidth"))
    m.screenshot(path=f"{S}/ui-mobile.png", full_page=True)
    m.click("#menu-btn"); time.sleep(0.4); m.screenshot(path=f"{S}/ui-mobile-menu.png")
    m.click("a.nav[data-view=history]"); time.sleep(0.5)
    check("mobile menu navigates + closes", "#/history" in m.url and "menu-open" not in (m.get_attribute("#app", "class") or ""))

    check("no browser JS errors", not errors, str(errors))
    b.close()
print("\nUI E2E:", "ALL PASS" if not fails else f"FAILED {fails}")
sys.exit(1 if fails else 0)
