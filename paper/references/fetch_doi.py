import json
import urllib.parse
import urllib.request

titles = [
    "Improved Deep Neural Networks with Domain Decomposition in Solving Partial Differential Equations",
    "Accuracy and Architecture Studies of Residual Neural Network Method for Ordinary Differential Equations",
    "Automatic Differentiation is Essential in Training Neural Networks for Solving Differential Equations",
    "Variational Physics Informed Neural Networks: the Role of Quadratures and Test Functions",
    "Transferable Neural Networks for Partial Differential Equations",
    "Mesh-Informed Neural Networks for Operator Learning in Finite Element Spaces",
]
for t in titles:
    q = urllib.parse.quote(t)
    url = f"https://api.crossref.org/works?query.title={q}&rows=1"
    try:
        data = json.loads(urllib.request.urlopen(url, timeout=25).read())["message"]["items"][0]
        print(data["DOI"], "|", data.get("title", [""])[0][:75])
    except Exception as e:
        print("FAIL", t[:50], e)
