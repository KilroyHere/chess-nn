"""One self-contained HTML page from PAPER.md and its figures.   python tools/paper_page.py <out.html>     (needs: pip install markdown)"""
import re, sys
import markdown
D = "experiments/interp/paper/"; t = open(D + "PAPER.md").read(); title, rest = t.split("\n", 1); title = title[2:]
rest = re.sub(r"\[([^\]]+)\]\(\.\./[^)]+\)", r"\1", rest)
h = markdown.markdown(rest, extensions=["tables", "sane_lists"])
h = re.sub(r'<p><img alt="([^"]*)" src="([^"]+)" /></p>', lambda m: f'<figure class="scroll">{open(D + m[2]).read()}</figure>', h)
h = re.sub(r"<table>", '<div class="scroll"><table>', h).replace("</table>", "</table></div>")
h = re.sub(r"\((−?[\d.]+–[\d.]+)\)", r'<span style="white-space:nowrap">(\1)</span>', h)
ids = {}
def hid(m): n = re.sub(r"[^a-z]+", "-", m[1].lower()).strip("-"); ids[n] = re.sub(r"^\d+\. ", "", m[1]); return f'<h2 id="{n}">{m[1]}</h2>'
h = re.sub(r"<h2>(.*?)</h2>", hid, h); nav = "".join(f'<a href="#{k}">{v}</a>' for k, v in ids.items())
css = """:root{color-scheme:light dark;--bg:light-dark(#fff,#0d0f14);--ink:light-dark(#191919,#efefef);--soft:light-dark(#5c5f66,#a2a6ae);--grid:light-dark(#e7e7e7,#303030);--base:light-dark(#c2c2c2,#474747);--surf:light-dark(#fff,#0d0f14);--zone:light-dark(#eef2ff,#171c2b);--s0:light-dark(#9a9a9a,#8a8a8a);--s1:light-dark(#257de0,#338ced);--s2:light-dark(#f47230,#e76624);--s3:light-dark(#00b894,#00a888);--link:light-dark(#1240e0,#8fa8ff)}
:root[data-theme=light]{color-scheme:light}:root[data-theme=dark]{color-scheme:dark}
*{box-sizing:border-box;min-width:0}html{scroll-padding-top:60px}body{margin:0;background:var(--bg);color:var(--ink);font:17px/1.6 Inter,system-ui,sans-serif;overflow-x:clip}
header{background:#1240e0;color:#fff;padding:clamp(28px,5vw,60px) max(16px,calc((100vw - 760px)/2))}h1{font:600 clamp(30px,4.6vw,46px)/1.08 "Space Grotesk",system-ui,sans-serif;margin:0;text-wrap:balance}
nav{display:flex;gap:20px;padding:12px max(16px,calc((100vw - 760px)/2));border-bottom:1px solid var(--grid);font-size:14.5px;background:var(--bg)}nav a{flex:none;color:var(--ink);text-decoration:none;padding:4px 0}nav a:hover{text-decoration:underline}
@media(min-width:900px){nav{position:sticky;top:0;z-index:2}}
main{max-width:792px;margin:0 auto;padding:20px 16px 80px}h2,h3{font-family:"Space Grotesk",system-ui,sans-serif;line-height:1.2}h2{font-size:27px;margin:52px 0 10px}h3{font-size:20px;margin:34px 0 8px}
#abstract{margin-top:18px}a{color:var(--link)}em{color:inherit}main>p:first-child{color:var(--soft);font-size:15px}
.scroll{overflow-x:auto}figure{margin:28px 0 10px}figure svg{display:block;max-width:100%;height:auto}@media(max-width:700px){figure svg{max-width:none}}
table{border-collapse:collapse;width:100%;font-size:15px;line-height:1.45;margin:14px 0;font-variant-numeric:tabular-nums}th{text-align:left;font-weight:600;border-bottom:2px solid var(--ink);padding:7px 14px 7px 0;vertical-align:bottom}td{border-bottom:1px solid var(--grid);padding:8px 14px 8px 0;vertical-align:top}@media(max-width:700px){td,th{min-width:104px;font-size:14px}}
code{font-size:14px;overflow-wrap:anywhere}li{margin:7px 0}"""
desc = "A paper-style research write-up on how two small searchless chess transformers weigh the opponent's reply. It shows an example position, a four-step circuit diagram, charts by layer and part, results tables, related work, corrections and limitations. Also called an interpretability paper or mechanistic interpretability report."
open(sys.argv[1], "w").write(f'''<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>The reply circuit</title><meta name="claude:search" content="{desc}"><meta name="viewport" content="width=device-width,initial-scale=1"><link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600&family=Space+Grotesk:wght@600&display=swap"><style>{css}</style></head><body><header><h1>{title}</h1></header><nav class="scroll" aria-label="Sections">{nav}</nav><main>{h}</main></body></html>''')
