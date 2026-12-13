"""Fetch real CC0 / CC BY sound effects from Freesound previews (HQ mp3), with a manifest.
usage: python -I fetch_freesound.py <category> <per_query> "query 1" "query 2" ...
Skips anything tagged as AI-generated. Writes <category>/<id>_<slug>.mp3 and manifest.jsonl."""
import sys, re, json, time, pathlib, html, urllib.parse, requests
cat, per = sys.argv[1], int(sys.argv[2]); queries = sys.argv[3:]
root = pathlib.Path(__file__).resolve().parent; out = root / cat; out.mkdir(parents=True, exist_ok=True)
man = root / "manifest.jsonl"; seen = {json.loads(l)["id"] for l in man.read_text(encoding="utf-8").splitlines()} if man.exists() else set()
S = requests.Session(); S.headers["User-Agent"] = "sfx-library-fetch/1.0"
LIC = '(license:"Creative Commons 0" OR license:"Attribution")'
for q in queries:
    url = "https://freesound.org/search/?" + urllib.parse.urlencode({"q": q, "f": LIC, "s": "Downloads (most first)"})
    page = S.get(url, timeout=30).text
    ids = []
    for u, i in re.findall(r'href="/people/([^/"]+)/sounds/(\d+)/"', page):
        if (u, i) not in ids: ids.append((u, i))
    got = 0
    for user, sid in ids:
        if got >= per: break
        if sid in seen: continue
        sp = S.get(f"https://freesound.org/people/{user}/sounds/{sid}/", timeout=30).text
        tags = [t.lower() for t in re.findall(r'href="/browse/tags/([^/"]+)/"', sp)]
        if any(t in ("genai", "ai", "ai-generated", "aigenerated", "suno", "udio", "elevenlabs") for t in tags): continue
        m = re.search(r'(https://cdn\.freesound\.org/previews/\d+/\d+_\d+-hq\.mp3)', sp)
        lic = re.search(r'creativecommons\.org/(publicdomain/zero|licenses/by)/[\d.]+', sp)
        title = re.search(r'<meta property="og:title" content="([^"]+)"', sp)
        dur = re.search(r'"duration"[^\d]*([\d.]+)', sp)
        if not m or not lic: continue
        if "licenses/by-" in sp[lic.start():lic.start()+60]: continue  # NC/ND/SA variants
        name = html.unescape(title.group(1)) if title else sid
        slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")[:40]
        f = out / f"{sid}_{slug}.mp3"
        f.write_bytes(S.get(m.group(1), timeout=60).content)
        rec = {"id": sid, "file": str(f.relative_to(root)), "query": q, "title": name, "user": user,
               "licence": "CC0" if "zero" in lic.group(1) else "CC BY " + lic.group(0).split("/")[-1],
               "page": f"https://freesound.org/people/{user}/sounds/{sid}/", "tags": tags[:12]}
        with man.open("a", encoding="utf-8") as fh: fh.write(json.dumps(rec) + "\n")
        seen.add(sid); got += 1; time.sleep(1.0)
    print(f"{q}: {got} saved ({len(ids)} found)", flush=True)
    time.sleep(1.5)
