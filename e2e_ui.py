"""Browser end-to-end test of the DrugDesk UI (real router, MCP tools, openFDA, LLM).

Needs: pip install playwright, Microsoft Edge installed, and the server running:
    uvicorn api:app --port 8077        (in another terminal)
    python e2e_ui.py .                 (screenshots go to the given folder)
Clicks every example, types 6 extra questions, checks the pipeline/answer/sources panels, theme toggle,
mobile layout and the shareable ?q= link, and fails on any error box or browser JS error.
"""
import sys, time
from playwright.sync_api import sync_playwright
S = sys.argv[1]; URL = "http://127.0.0.1:8077/"
EXPECT = {  # example text -> (intent, drugs, steps that must be done/skip)
    "Can I take ibuprofen with warfarin?": ("interactions", "ibuprofen, warfarin"),
    "What is the usual adult dose of metformin?": ("dosage", "metformin"),
    "Can lisinopril cause a cough?": ("side_effects", "lisinopril"),
    "What do patients say about sertraline?": ("reviews", "sertraline"),
    "What is montelukast used for?": ("general", "montelukast"),
    "What should I take for a headache?": (None, None),
}
fails = []
with sync_playwright() as p:
    b = p.chromium.launch(channel="msedge", headless=True)
    pg = b.new_page(viewport={"width": 1280, "height": 1500})
    errors = []; pg.on("pageerror", lambda e: errors.append(str(e))); pg.on("console", lambda m: m.type == "error" and errors.append(m.text))
    pg.goto(URL); pg.wait_for_function("document.querySelectorAll('#status .pill .dot.ok').length === 3", timeout=15000)
    print("status pills:", [t.strip() for t in pg.locator("#status .pill").all_inner_texts()])
    for q, (intent, drugs) in EXPECT.items():
        t = time.time()
        pg.get_by_role("button", name=q).click()
        pg.wait_for_function("document.querySelector('#go').textContent === 'Ask DrugDesk'", timeout=180000)
        steps = {s: pg.get_attribute(f"#s-{s}", "class") for s in ["route", "fetch", "answer", "check"]}
        ans = pg.inner_text("#answer"); badges = pg.locator("#badges .badge").all_inner_texts()
        nsrc = pg.locator("#sources details").count(); err = pg.inner_text("#error")
        route_d = pg.inner_text("#s-route .d")
        if intent:
            ok = (all("done" in c or "fail" in c for c in steps.values()) and f"intent: {intent}" in route_d and drugs in route_d
                  and nsrc >= 1 and "not medical advice" in ans.lower() and not err and any("validated" in x or "supported" in x for x in badges))
        else:
            ok = "mention the medicine" in ans and all("skip" in steps[s] for s in ["fetch", "answer", "check"]) and not err
        if not ok: fails.append(q)
        print(f"{'PASS' if ok else 'FAIL'} {time.time()-t:5.1f}s {q}\n     router: {route_d} | sources: {nsrc} | badges: {badges}")
        if q.startswith("Can I take ibuprofen"): pg.screenshot(path=f"{S}/ui-interaction.png", full_page=True)
    EXTRA = ["Is it safe to take Tylenol with alcohol-free cough syrup like dextromethorphan?", "warfarin and aspirin together ok?",
             "How do people rate escitalopram?", "What are the side effects of Zoloft?", "max dose of acetaminophen per day",
             "What is valacyclovir used for?"]
    for q in EXTRA:
        t = time.time(); pg.fill("#q", q); pg.click("#go")
        pg.wait_for_function("document.querySelector('#go').textContent === 'Ask DrugDesk'", timeout=180000)
        err = pg.inner_text("#error"); ans = pg.inner_text("#answer"); route_d = pg.inner_text("#s-route .d"); badges = pg.locator("#badges .badge").all_inner_texts()
        ok = not err and len(ans) > 40
        ok or fails.append(q)
        print(f"{'PASS' if ok else 'FAIL'} {time.time()-t:5.1f}s {q} || router: {route_d} | badges: {badges} {('| ERROR ' + err) if err else ''}")
    # theme toggle
    before = pg.evaluate("getComputedStyle(document.body).backgroundColor"); pg.click("#theme")
    after = pg.evaluate("getComputedStyle(document.body).backgroundColor"); print("theme toggle:", before, "->", after); (before == after) and fails.append("theme")
    pg.screenshot(path=f"{S}/ui-light.png", full_page=True)
    # validation: too short question shouldn't call the server
    pg.fill("#q", "hi"); pg.click("#go"); time.sleep(0.5); print("short question ignored:", pg.inner_text("#go") == "Ask DrugDesk")
    # mobile layout + shareable link
    m = b.new_page(viewport={"width": 390, "height": 844}); m.goto(URL + "?q=Is%20Zoloft%20safe%20with%20tramadol%3F")
    m.wait_for_function("document.querySelector('#go').textContent === 'Ask DrugDesk' && document.querySelector('#answer').textContent.length > 40", timeout=180000)
    overflow = m.evaluate("document.documentElement.scrollWidth > window.innerWidth"); merr = m.inner_text("#error")
    print("mobile ?q= link answered, horizontal overflow:", overflow, "| error:", merr or "none"); merr and fails.append("mobile error")
    overflow and fails.append("mobile overflow"); m.screenshot(path=f"{S}/ui-mobile.png", full_page=True)
    print("browser JS errors:", errors or "none"); errors and fails.append("js errors")
    b.close()
print("\nUI E2E:", "ALL PASS" if not fails else f"FAILED {fails}")
