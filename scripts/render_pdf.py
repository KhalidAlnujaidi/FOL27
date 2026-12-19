"""Render docs/onepager.html (made by build_onepager.py) to the one-page PDF.

Run (from the repo root):
  pip install matplotlib playwright && playwright install chromium
  python scripts/build_onepager.py && python scripts/render_pdf.py
"""
import asyncio
import pathlib
from playwright.async_api import async_playwright


async def main():
    src = pathlib.Path("docs/onepager.html").resolve()
    async with async_playwright() as p:
        browser = await p.chromium.launch()
        page = await browser.new_page()
        await page.goto(src.as_uri())
        await page.pdf(path="docs/ascii-vs-dictionary-circle.pdf", format="A4",
                       print_background=True, prefer_css_page_size=True)
        await browser.close()


asyncio.run(main())
