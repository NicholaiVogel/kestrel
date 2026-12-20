"""Run with Playwright against the dev server or a deployed lab URL."""

import os
import sys

from playwright.sync_api import sync_playwright

url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:4141/"
with sync_playwright() as playwright:
    browser = playwright.chromium.launch(
        channel=os.getenv("BROWSER_CHANNEL", "chrome"),
        args=os.getenv("BROWSER_ARGS", "").split(),
    )
    p = browser.new_page(viewport={"width": 1400, "height": 920})
    errors = []
    p.on("pageerror", lambda e: errors.append(str(e)))
    p.add_init_script("""
        window.frames = []; window.ready = 0;
        window.Worker = class extends Worker {
          constructor(...args) {
            super(...args);
            this.addEventListener('message', ({data:d})=>{
              if (d.type==='ready') { window.ready++; window.backend=d.backend; }
              if (d.type==='frame') {
                const {tick, distance, fallen, hits, ball, xyz} = d.data;
                frames.push({tick, distance, fallen, hits, ball, z:xyz[5]});
                window.last = frames.at(-1);
              }
            });
          }
        };
    """)
    p.goto(url)
    wait, ev = p.wait_for_function, p.evaluate

    def click(key):
        p.click('[data-act="' + key + '"]')

    def stable(status):
        p.wait_for_selector('[data-status="' + status + '"]')
        p.wait_for_timeout(150)
        state = ev("last")
        p.wait_for_timeout(250)
        assert state == ev("last")
        return state

    wait("window.ready>0")
    p.wait_for_timeout(250)
    assert ev("last.tick") == 0, "started without user input"
    assert not p.locator("[data-toggle=loop]").count()
    print("Initial inference:", ev("backend"), flush=True)
    if os.getenv("EXPECT_BACKEND"):
        assert ev("backend") == os.environ["EXPECT_BACKEND"]
    click("play")
    wait("last.tick >= 235", timeout=18000)
    click("play")
    before = stable("Paused")
    assert abs(ev("frames.find(x=>x.tick===201).distance") - 406.1) < 2
    assert ev("frames.every((f,i)=>f.tick===i)")
    click("step")
    assert stable("Paused")["tick"] == before["tick"] + 1
    click("stop")
    frozen = stable("Stopped")
    p.click('[data-o=checkpoints] [data-v="25"]')
    wait("ready===2")
    assert stable("Stopped") == frozen
    p.select_option("#k-clip", "133_24")
    wait("ready===3")
    assert stable("Stopped") == frozen
    p.click("[data-toggle=gpu]")
    wait("ready===4")
    assert stable("Stopped") == frozen
    p.select_option("#k-clip", "08_04")
    wait("ready===5")
    click("reset")
    assert stable("Ready")["tick"] == 0
    click("play")
    wait("last.fallen", timeout=8000)
    fell = ev("last.tick")
    wait(f"last.tick>{fell}+220", timeout=19000)
    assert ev("last.z < 0.15 && last.tick > 201")
    p.locator("canvas.viewport").focus()
    p.keyboard.press("b")
    wait("last.ball")
    click("stop")
    frozen = stable("Stopped")
    click("hit")
    assert stable("Stopped") == frozen
    click("play")
    wait(f"last.tick > {frozen['tick']}+5")
    p.click('[data-o=checkpoints] [data-v="250"]')
    wait("ready===6")
    wait(f"last.tick > {frozen['tick']}+15")
    click("reset")
    assert stable("Ready")["tick"] == 0
    assert not ev("last.ball || last.fallen")
    assert not errors, errors
    print(
        "PASS: manual start, wrap, pause, step, stop, switching, fall, impact input, resume, reset",
        before,
        fell,
        frozen,
    )
    browser.close()
