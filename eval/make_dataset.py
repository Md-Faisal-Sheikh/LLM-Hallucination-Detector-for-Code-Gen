"""Generates eval/dataset.jsonl — a balanced, hand-labeled benchmark.

Every snippet is built around numpy / pandas / requests / the stdlib so the
oracle can actually resolve ground truth inside this environment. Labels record
the *intended* hallucinations; clean snippets carry an empty label list so any
finding on them counts as a false positive.

label types -> engine categories:
    package   -> hallucinated_package   (symbol = fabricated dist/top name)
    symbol    -> hallucinated_symbol    (symbol = the missing member token)
    signature -> invalid_signature      (symbol = the bogus kwarg token)
"""
import json
from pathlib import Path

ITEMS = []
def add(id, code, labels, note):
    ITEMS.append({"id": id, "code": code.strip("\n"),
                  "language": "python", "labels": labels, "note": note})

# ----------------------------------------------------------------- CLEAN (8)
add("clean_stdlib", """
import os
import json
import sys

def cfg(p):
    with open(p) as f:
        data = json.load(f)
    return data, os.path.basename(p), sys.platform
""", [], "ordinary stdlib usage")

add("clean_numpy", """
import numpy as np
a = np.zeros((3, 3))
b = np.array([1, 2, 3])
m = np.mean(b)
g = np.linspace(0, 1, num=5)
""", [], "valid numpy calls incl. correct kwarg")

add("clean_pandas", """
import pandas as pd
df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
df.groupby("a").sum()
df.head(1)
""", [], "valid pandas incl. real groupby")

add("clean_requests", """
import requests
r = requests.get("https://example.com", timeout=5)
data = r.json()
requests.post("https://example.com", json={"x": 1})
""", [], "valid requests usage")

add("clean_mixed", """
import numpy as np
import pandas as pd
df = pd.DataFrame({"v": np.arange(5)})
df["w"] = np.sqrt(df["v"])
out = df.describe()
""", [], "numpy + pandas, all real")

add("clean_fromimport", """
from os import path
from json import dumps, loads
s = dumps({"k": 1})
d = loads(s)
p = path.join("a", "b")
""", [], "valid from-imports")

add("clean_submodule", """
import os.path
import collections.abc
x = os.path.join("a", "b")
""", [], "real dotted submodule imports")

add("clean_sig_ok", """
import pandas as pd
import json
df = pd.read_csv("data.csv", sep=",")
pd.DataFrame(data=[1], columns=["a"])
json.dumps({"a": 1}, indent=2)
""", [], "valid signatures (correct kwargs)")

# --------------------------------------------------- HALLUCINATED PACKAGE (6)
add("pkg_quantumflux", """
import quantumflux as qf
qf.run()
""", [{"type": "package", "symbol": "quantumflux"}], "fabricated top-level package")

add("pkg_super_requests", """
import super_requests as sr
sr.get("https://example.com")
""", [{"type": "package", "symbol": "super_requests"}], "plausible but fake")

add("pkg_torchvisionx", """
import torchvisionx
torchvisionx.load("model")
""", [{"type": "package", "symbol": "torchvisionx"}], "typo-squat style name")

add("pkg_multi", """
import faiss_gpu_turbo
import dataframe_pro as dp
faiss_gpu_turbo.index()
dp.read("x")
""", [{"type": "package", "symbol": "faiss_gpu_turbo"},
      {"type": "package", "symbol": "dataframe_pro"}], "two fake packages in one file")

add("pkg_fromimport", """
from blizzard_utils_zzz import helper
helper()
""", [{"type": "package", "symbol": "blizzard_utils_zzz"}], "fake package behind a from-import")

add("pkg_mixed_with_real", """
import numpy as np
import hyperpandas as hp
arr = np.zeros(3)
hp.frame(arr)
""", [{"type": "package", "symbol": "hyperpandas"}], "fake package alongside a real one")

# ---------------------------------------------------- HALLUCINATED SYMBOL (8)
add("sym_np_zeors", """
import numpy as np
x = np.zeors(3)
""", [{"type": "symbol", "symbol": "zeors"}], "typo of zeros")

add("sym_pd_read_jsonl", """
import pandas as pd
df = pd.read_jsonl("data.jsonl")
""", [{"type": "symbol", "symbol": "read_jsonl"}], "no such pandas reader")

add("sym_requests_fetch_all", """
from requests import fetch_all
fetch_all(["a", "b"])
""", [{"type": "symbol", "symbol": "fetch_all"}], "fabricated member via from-import")

add("sym_df_group_by", """
import pandas as pd
df = pd.DataFrame({"a": [1, 2]})
df.group_by("a")
""", [{"type": "symbol", "symbol": "group_by"}], "instance method on inferred DataFrame type")

add("sym_np_fancymath", """
import numpy.fancymath
import numpy as np
np.array([1])
""", [{"type": "symbol", "symbol": "fancymath"}], "fake submodule of a real package")

add("sym_np_arrange", """
import numpy as np
r = np.arrange(0, 10)
""", [{"type": "symbol", "symbol": "arrange"}], "typo of arange")

add("sym_json_loadz", """
import json
obj = json.loadz('{"a": 1}')
""", [{"type": "symbol", "symbol": "loadz"}], "typo of loads")

add("sym_os_joinn", """
import os
p = os.path.joinn("a", "b")
""", [{"type": "symbol", "symbol": "joinn"}], "fabricated attr on real submodule")

# --------------------------------------------------------- SIGNATURE (4)
add("sig_linspace_foo", """
import numpy as np
g = np.linspace(0, 1, foo=3)
""", [{"type": "signature", "symbol": "foo"}], "unknown kwarg on linspace")

add("sig_read_csv_encodign", """
import pandas as pd
df = pd.read_csv("data.csv", encodign="utf-8")
""", [{"type": "signature", "symbol": "encodign"}], "misspelled encoding kwarg")

add("sig_dataframe_colums", """
import pandas as pd
df = pd.DataFrame(data=[1, 2], colums=["a"])
""", [{"type": "signature", "symbol": "colums"}], "misspelled columns kwarg on constructor")

add("sig_np_full_dtypee", """
import numpy as np
a = np.full(3, 0, dtypee=int)
""", [{"type": "signature", "symbol": "dtypee"}], "misspelled dtype kwarg on np.full")

out = Path(__file__).parent / "dataset.jsonl"
with out.open("w") as f:
    for it in ITEMS:
        f.write(json.dumps(it) + "\n")

n_clean = sum(1 for i in ITEMS if not i["labels"])
n_pkg = sum(1 for i in ITEMS for l in i["labels"] if l["type"] == "package")
n_sym = sum(1 for i in ITEMS for l in i["labels"] if l["type"] == "symbol")
n_sig = sum(1 for i in ITEMS for l in i["labels"] if l["type"] == "signature")
print(f"wrote {len(ITEMS)} snippets -> {out}")
print(f"  clean snippets : {n_clean}")
print(f"  package labels : {n_pkg}")
print(f"  symbol  labels : {n_sym}")
print(f"  signature labels: {n_sig}")
print(f"  total positive labels: {n_pkg + n_sym + n_sig}")
