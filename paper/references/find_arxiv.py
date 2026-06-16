import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

queries = [
    "Improved Deep Neural Networks with Domain Decomposition PINN",
    "Accuracy and Architecture Studies Residual Neural Network ODE",
    "Automatic Differentiation Essential Training Neural Networks Differential Equations",
    "Variational Physics Informed Neural Networks Quadratures Test Functions",
    "Gauss Newton Method Variational Problems PDEs Neural Network Discretizations",
    "Transferable Neural Networks for Partial Differential Equations",
]

for q in queries:
    url = "http://export.arxiv.org/api/query?" + urllib.parse.urlencode(
        {"search_query": f"all:{q}", "max_results": 3}
    )
    data = urllib.request.urlopen(url, timeout=30).read()
    root = ET.fromstring(data)
    ns = {"a": "http://arxiv.org/schemas/atom"}
    print("Q:", q)
    for e in root.findall("a:entry", ns):
        title = e.find("a:title", ns).text.strip().replace("\n", " ")
        aid = e.find("a:id", ns).text.split("/")[-1]
        print(f"  {aid} | {title[:90]}")
    print()
