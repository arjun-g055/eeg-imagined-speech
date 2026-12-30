"""Read live LCSC price, stock, MPN and package for each LCSC line of the BOM and flag differences."""
import csv, json, urllib.request, time
for r in csv.DictReader(open("/Users/arjun/Documents/mitthink/hardware/BOM.csv")):
    c = r["supplier part number"]
    if r["supplier"] != "LCSC": continue
    u = "https://wmsc.lcsc.com/ftps/wm/product/detail?productCode=" + c
    try:
        d = json.load(urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"}), timeout=20))["result"]
        p = [(x["ladder"], x["usdPrice"]) for x in d["productPriceList"]]
        print(c, "| BOM", r["MPN"], r["value"], r["package"], r["unit price USD"], "| LCSC", d["productModel"], d["encapStandard"], "stock", d["stockNumber"], p[:2], "|", (d.get("productIntroEn") or "")[:110])
    except Exception as e:
        print(c, r["MPN"], "FAILED", repr(e)[:100])
    time.sleep(0.4)
