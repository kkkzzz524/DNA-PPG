"""Render the nine audit chapters as a local browser report."""

import re
from pathlib import Path

import markdown

base = Path(__file__).parent
docs = sorted(base.glob("[0-9][0-9]_*.md"))
assert len(docs) == 9
order = docs[-1:] + docs[:-1]
titles = [
    "审计结论",
    "项目目录",
    "进度评分",
    "数据质量",
    "公式与架构",
    "预训练",
    "下游评估",
    "消融与基线",
    "问题与计划",
]
links = "".join(f'<a href="#s{i}">{name}</a>' for i, name in enumerate(titles))
body = []
for i, d in enumerate(order):
    text = d.read_text(encoding="utf8")
    for key in ("wave", "regression", "tsne"):
        if (base / "figures" / (key + ".png")).exists():
            marker = "<!-- private-" + key + " -->"
            text = text.replace(marker, f"![{key}](figures/{key}.png)")
    for j, other in enumerate(order):
        text = text.replace("](" + other.name + ")", f"](#s{j})")
    html = markdown.markdown(text, extensions=["tables", "fenced_code"])
    html = html.replace("<table>", '<div class="scroll"><table>').replace(
        "</table>", "</table></div>"
    )
    body.append(f'<section id="s{i}">{html}</section>')
page = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>DNA-PPG · 复现审计</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f5f5f7;color:#1d1d1f;font:16px/1.8 -apple-system,"Segoe UI","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}a{color:#0066c5;text-decoration:none}header{position:sticky;top:0;background:#fffffff0;backdrop-filter:blur(20px);border-bottom:1px solid #ddd;z-index:2}nav{display:flex;width:min(1160px,96%);margin:auto;align-items:center;overflow-x:auto;gap:6px;padding:12px 0;white-space:nowrap}nav a{padding:6px 12px;font-size:14px;color:#333}nav a.on{color:white;background:#1d1d1f;border-radius:22px}nav b{margin-right:auto;font-size:20px}main{width:min(1140px,96%);margin:26px auto}section{padding:clamp(17px,4vw,52px);border-radius:26px;margin-bottom:22px;background:white;overflow-wrap:anywhere;scroll-margin-top:90px}h1{font-size:clamp(26px,4vw,44px);margin:0 0 18px;line-height:1.35;letter-spacing:-.04em}h2,h3{margin-top:32px}img{max-width:100%;height:auto}pre,.scroll{overflow:auto}pre{background:#f6f7fb;padding:16px}table{border-collapse:collapse;width:100%;font-size:14px;line-height:1.65}td,th{border-bottom:1px solid #e1e5ed;padding:10px;min-width:72px;text-align:left}th{background:#edf4ff}tr:hover{background:#f4f8ff}li{margin-bottom:9px}section:first-child strong{color:#0052a4}summary{cursor:pointer}
@media print{header{display:none}section{padding:0;break-before:page}table{font-size:9pt}th,td{min-width:0;padding:4px}tr,img{break-inside:avoid}pre{white-space:pre-wrap}.scroll{overflow:visible}body{background:white;font-size:11pt}}
</style><header><nav><b>DNA-PPG</b>__LINKS__</nav></header><main>__CHAPTERS__</main>
<script>
const nav=[...document.querySelectorAll('nav a')],sec=[...document.querySelectorAll('section')];
function highlight(){
 const index=sec.reduce((n,s,i)=>s.getBoundingClientRect().top<=130?i:n,0);
 if(!nav[index].classList.contains('on')){
 nav.forEach((a,i)=>a.classList.toggle('on',i===index));
 const bar=nav[index].parentNode;
 bar.scrollLeft=nav[index].offsetLeft-bar.offsetLeft-bar.clientWidth/2+50;
 }}
addEventListener('scroll',highlight);highlight();
</script></html>"""
html = page.replace("__LINKS__", links).replace("__CHAPTERS__", "".join(body))
for url in re.findall(r'(?:src|href)="([^"]+)"', html):
    if not url.startswith(("https://", "#")):
        assert (base / url).is_file(), url
(base / "index.html").write_text(html, encoding="utf8")
print(
    "Chapters, tables, image references",
    len(order),
    html.count("<table>"),
    html.count("<img"),
)
