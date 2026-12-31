# Game labels in the original XDF against the BIDS events. Run: uv run --with pyxdf python verification/phase2/check_xdf_labels.py
import pyxdf,json,numpy as np,pandas as pd
p=json.load(open("data/raw/nm000174/sourcedata/sourcedata_provenance.json"))["files"]
for f in p:
    if not f["file"].endswith("xdf") or not f.get("subject"): continue
    s=f["subject"]; st,h=pyxdf.load_xdf("data/raw/nm000174/sourcedata/"+f["file"])
    m=[x for x in st if x["info"]["type"][0]=="Markers"][0]; e=[x for x in st if x["info"]["type"][0]=="EEG"][0]
    t=m["time_stamps"]-e["time_stamps"][0]; w=[x[0] for x in m["time_series"]]; im=np.array([not x.startswith("Spoken") for x in w])
    ev=pd.read_csv(f"data/raw/nm000174/sub-{s}/ses-2/eeg/sub-{s}_ses-2_task-imagery_run-0_events.tsv",sep="\t",encoding="utf-8-sig")
    lab=[x.lower() for x,i in zip(w,im) if i]; ti=t[im]; sp=[b-a for a,b,i,k in zip(t[:-1],t[1:],im[:-1],im[1:]) if i and not k]
    print(s,len(w),"imag",im.sum(),"labels eq",len(lab)==len(ev) and lab==list(ev.trial_type),"dt max",np.abs(ti-ev.onset).max().round(3) if len(ti)==len(ev) else None,"spoken delay",np.min(sp).round(3),np.max(sp).round(3),w[-3:],e["time_series"].shape, "eff rate",round((len(e["time_stamps"])-1)/np.ptp(e["time_stamps"]),2))
