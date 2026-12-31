import pyxdf,glob,sys
for f in sorted(glob.glob("data/raw/nm000174/sourcedata/*/file_downloaded.xdf"))[:15]:
    st,h=pyxdf.load_xdf(f); print(f.split("/")[4][:8],h["info"].get("datetime"),[(x["info"]["name"][0],x["info"]["type"][0],x["info"]["nominal_srate"][0],len(x["time_stamps"]),x["info"]["created_at"][0], (round(x["time_stamps"][0],1) if len(x["time_stamps"]) else None), (x["time_series"][:3] if x["info"]["type"][0].lower().startswith("mark") else "")) for x in st])
