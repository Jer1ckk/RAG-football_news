"""The search page in a real browser (headless Chrome or Edge); skipped when neither is installed."""

import json
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import unittest
from pathlib import Path

import uvicorn
from starlette.responses import HTMLResponse
from starlette.routing import Route

from sportsfinder.api.app import create_app
from tests.test_api import EchoLLM, fake_engine

BROWSER = next((found for name in ("google-chrome", "chromium", "chrome", "msedge",
                                   r"C:\Program Files\Google\Chrome\Application\chrome.exe",
                                   r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
                if (found := shutil.which(name))), None)

# Asks a question, clicks the first citation, runs another search, then goes Back to the answer.
SCRIPT = """<iframe id="page" src="/?q=salah+injury&method=bm25&ask=1"></iframe><script>
const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const report = {};
const win = document.getElementById("page").contentWindow;
const $ = (selector) => win.document.querySelector(selector);
const until = async (step, check) => {
  for (let i = 0; i < 200; i++) { if (check()) return; await wait(50); }
  throw new Error("timed out: " + step);
};
const answered = () => $("#answer")?.getAttribute("aria-busy") === "false" && $(".cite") && !$("#answer").hidden;
(async () => {
  try {
    await until("first answer", answered);
    $(".cite").click();
    await wait(700);  // time for an unwanted second question to start
    report.hash = win.location.hash;
    report.answerKept = Boolean(answered());
    report.callsAfterClick = (await (await fetch("/calls")).json());
    $("#q").value = "liverpool";
    $("button[value=search]").click();
    await until("second search", () => $("#answer").hidden && $("#status").textContent.includes("liverpool"));
    win.history.back();
    await until("answer after Back", answered);
    report.queryAfterBack = $("#q").value;
  } catch (error) { report.error = String(error); }
  await fetch("/report", { method: "POST", body: JSON.stringify(report) });
})();
</script>"""


@unittest.skipUnless(BROWSER, "requires Chrome or Edge")
class CitationClickTest(unittest.TestCase):
    def test_citation_click_does_not_ask_again(self):
        calls, reports, received = [], [], threading.Event()

        class CountingLLM(EchoLLM):
            def stream(self, messages):
                calls.append(1)
                yield from super().stream(messages)

        async def harness(request):
            return HTMLResponse(SCRIPT)

        async def count(request):
            return HTMLResponse(str(len(calls)))

        async def report(request):
            reports.append(json.loads(await request.body()))
            received.set()
            return HTMLResponse("")

        temp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)  # the browser may still hold its profile
        self.addCleanup(temp.cleanup)
        app = create_app(lambda: fake_engine(Path(temp.name), CountingLLM))
        app.router.routes[:0] = [Route("/harness", harness), Route("/calls", count),
                                 Route("/report", report, methods=["POST"])]
        listener = socket.create_server(("127.0.0.1", 0))
        server = uvicorn.Server(uvicorn.Config(app, log_level="error"))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        while not server.started and thread.is_alive():
            time.sleep(0.02)
        browser = subprocess.Popen(
            [BROWSER, "--headless=new", "--no-sandbox", "--disable-gpu", "--no-first-run",
             f"--user-data-dir={temp.name}/profile", "--remote-debugging-port=0",
             f"http://127.0.0.1:{listener.getsockname()[1]}/harness"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            self.assertTrue(received.wait(45), "the browser did not finish")
        finally:
            browser.terminate()
            browser.wait(10)
            server.should_exit = True
            thread.join(10)
        self.assertEqual(reports[0], {"hash": "#r-1", "answerKept": True, "callsAfterClick": 1,
                                      "queryAfterBack": "salah injury"})


if __name__ == "__main__":
    unittest.main()
