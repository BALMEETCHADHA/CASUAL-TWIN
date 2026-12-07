"""Download the real AI4I 2020 dataset into data/ai4i2020.csv (needs internet)."""
import io, os, urllib.request, zipfile
URL = "https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "ai4i2020.csv")
try:
    print("Downloading from UCI ...")
    raw = urllib.request.urlopen(URL, timeout=60).read()
    z = zipfile.ZipFile(io.BytesIO(raw))
    name = [n for n in z.namelist() if n.endswith(".csv")][0]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "wb").write(z.read(name))
    print("Saved", OUT)
except Exception as e:
    print("Download failed:", e)
    print("Manual fix: download 'ai4i2020.csv' from https://archive.ics.uci.edu/dataset/601 "
          "(or Kaggle: 'AI4I 2020 Predictive Maintenance Dataset') and save it as data/ai4i2020.csv")
